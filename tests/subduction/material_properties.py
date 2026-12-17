import firedrake as fd
from scipy.constants import g
from ufl.core.expr import Expr

from gadopt import material_field

# isort: off
import parameters as prms
from rheology import (
    active_deformation,
    deviatoric_stress,
    plastic_deformation,
    shared_creep_laws,
    strain_rate_invariant,
    viscosity_strain_rate_balance,
    yield_strength,
    yielding,
)
from utility import tensor_second_invariant
# isort: on


def _blend(
    psi: list[fd.Function], values: dict[str, float | Expr], interface: str
) -> Expr:
    """Blends a value of each material phase over the phases of the run.

    The phases are stated once, in the order `parameters.materials` states them, whose
    first entry is the background phase that no level set encloses: `material_field`
    states both the blend and the shares it applies.

    Args:
      psi:
        The level-set fields, one per material phase excluding the background phase
      values:
        The value of each material phase, keyed by material
      interface:
        How the phases blend into one another, stated by `material_field`, which accepts
        `arithmetic`, `geometric`, `harmonic`, `sharp`, `sharp_adjoint`, and
        `sharp_smooth`

    Returns:
      The field of the property across the domain
    """
    return material_field(
        psi, [values[material] for material in prms.materials], interface
    )


def _mantle_blend(
    depth: Expr,
    psi: list[fd.Function],
    upper: dict[str, float | Expr],
    lower: dict[str, float | Expr] | Expr,
    interface: str,
) -> Expr:
    """Blends a value of each material phase over the phases, mantle by mantle.

    Each phase carries the pointwise choice between its upper and lower mantle entry,
    the phases being blended in a single `material_field`. A conditional selects
    pointwise, so switching the mantle inside each material's entry leaves the blended
    value unchanged and keeps the expression closer to the physics it states. The
    deformation mechanism, whose tags are categorical and must not be blended, follows
    the same arrangement.

    A lower mantle that states one value for every phase, which a mantle of a single set
    of creep laws yields, blends the upper mantle alone and selects the lower one after
    the blend. The choice is pointwise either way, so the value is the one the
    entry-per-phase form states, while the level sets do not enter the value the lower
    mantle states.

    Args:
      depth:
        The depth below the surface
      psi:
        The level-set fields, one per material phase excluding the background phase
      upper:
        The value of each material phase in the upper mantle
      lower:
        The value of each material phase in the lower mantle, or the one value every
        phase shares there
      interface:
        How `material_field` blends one phase into the next

    Returns:
      The field of the property across the domain
    """
    if not isinstance(lower, dict):
        return fd.conditional(
            depth <= prms.depth_lower_mantle, _blend(psi, upper, interface), lower
        )

    material_values = {
        material: fd.conditional(
            depth <= prms.depth_lower_mantle, upper[material], lower[material]
        )
        for material in prms.materials
    }

    return _blend(psi, material_values, interface)


def _material_bounds(psi: list[fd.Function]) -> dict[str, float | Expr]:
    """States the bounds the viscosity is clipped to, blending those stated per phase.

    A bound stated as a number applies to every phase, and the level sets do not enter
    it. A bound stated per phase is blended by `material_field`, and has to state
    one for every phase the run includes: a phase without a bound would otherwise
    take the bound of another, which is the mistake this check reports.

    Args:
      psi:
        The level-set fields, one per material phase excluding the background phase

    Returns:
      The `minimum` and `maximum` the viscosity is clipped to

    Raises:
      ValueError: A bound stated per phase omits a phase the run includes
    """
    bounds = {}
    for bound, values in prms.eta_bounds.items():
        if not isinstance(values, dict):
            bounds[bound] = values
            continue

        missing = [material for material in prms.materials if material not in values]
        if missing:
            raise ValueError(
                f"The {bound} viscosity bound omits {missing}, and a bound stated per "
                "phase states one for every phase: state the bound of each of them, or "
                "one number for all of them."
            )
        bounds[bound] = _blend(psi, values, "geometric")

    return bounds


def _shared_value(values: dict[str, float | Expr], shared: bool) -> dict | Expr:
    """States the value of each phase, as one value every phase shares.

    Args:
      values:
        The value of each material phase
      shared:
        Whether every phase of the mantle states one value, which collapses the
        dictionary to it

    Returns:
      The value of each material phase, or the one value every phase shares
    """
    return next(iter(values.values())) if shared else values


def material_heat_production(mesh: fd.MeshGeometry, psi: list[fd.Function]) -> Expr:
    """Volumetric radiogenic heating of the crust, in the units of the energy solver.

    The production follows `parameters.heat_production` over the phases listed in
    `parameters.crustal_phases` and vanishes elsewhere. Dividing it by
    `scales["Radiogenic heating"]` leaves the dimensionless heating rate that the energy
    equation integrates, the registered field applying that scale again for output.

    Args:
      mesh:
        The mesh the phases occupy, from which the depth below the surface follows
      psi:
        The level-set fields, one per material phase excluding the background phase

    Returns:
      The dimensionless volumetric heating of each material phase
    """
    depth = prms.domain_dims[1] - fd.SpatialCoordinate(mesh)[1]
    heat_productions = {
        material: (
            prms.heat_production(depth) if material in prms.crustal_phases else 0.0
        )
        for material in prms.materials
    }

    scale = prms.scales["Radiogenic heating"]

    return _blend(psi, heat_productions, "arithmetic") / scale


def material_viscosity(
    u: fd.Function,
    T: fd.Function,
    psi: list[fd.Function],
    settled: dict[tuple[str, str], Expr] | None = None,
) -> tuple[Expr, dict[str, Expr]]:
    """Evaluates the viscosity and the rheological fields of each material phase.

    The viscosity combines the viscous creep laws of the upper and lower mantle with the
    plastic yield criterion, when `parameters.plastic_deformation` enables it, and is
    made dimensionless last. The partition of the strain rate between the mechanisms of
    a phase is the balance `viscosity_strain_rate_balance` solves for the stress they
    share. The rheological diagnostics that the adaptivity and the output consume
    accompany it in a dictionary keyed by their registry name.

    Args:
      u:
        The velocity, from which the depth below the surface and the strain rate follow
      T:
        The temperature, in the units the model integrates
      psi:
        The level-set fields, one per material phase excluding the background phase
      settled:
        A dictionary a caller states to receive the mask of the partition of every phase,
        keyed by mantle and material, which `rheology.report_partition` measures; a phase
        of a single mechanism states no partition and so no entry

    Returns:
      The dimensionless viscosity and the dictionary of rheological fields
    """
    epsilon_dot = fd.sym(fd.grad(u))
    epsilon_dot_ii = strain_rate_invariant(epsilon_dot)
    # The creep laws are stated in 1/s, so the invariant leaves the units of the model,
    # where `time_scale` is the second
    epsilon_dot_sec_inv = epsilon_dot_ii / prms.time_scale

    depth = prms.domain_dims[1] - fd.SpatialCoordinate(u.ufl_domain())[1]
    # The following pressure and temperature are dimensional
    lith_pres = prms.rho["mantle"] * g * depth * prms.distance_scale
    # The adiabat is compressed to three quarters of its slope below the reference
    # depth of the lower mantle
    weighted_depth = (
        fd.min_value(depth, prms.depth_lower_mantle)
        + fd.max_value(depth - prms.depth_lower_mantle, 0.0) * 0.75
    )
    T_full = (
        prms.temperature_scaling(T, dimensional=False)
        + weighted_depth * prms.distance_scale * prms.adiab_grad
    )

    eta_bounds = _material_bounds(psi)

    eta_viscous = viscosity_strain_rate_balance(
        epsilon_dot_sec_inv,
        lith_pres,
        T_full,
        prms.viscous_creep_params,
        eta_bounds,
        settled=settled,
    )

    # The effective viscosity of each phase, its upper and lower mantle entries blended
    # where the phase crosses `parameters.depth_lower_mantle`. A lower mantle that
    # states one set of creep laws states one entry for every phase, which the blend
    # takes as a single value
    shared_lower = shared_creep_laws(prms.viscous_creep_params["lower"])
    eta_viscous_effective = {
        mantle: {
            material: eta_viscous[mantle][material]["effective"]
            for material in prms.materials
        }
        for mantle in ["upper", "lower"]
    }
    eta_viscous_effective_material = _mantle_blend(
        depth,
        psi,
        eta_viscous_effective["upper"],
        _shared_value(eta_viscous_effective["lower"], shared_lower),
        interface="geometric",
    )

    # The yield strength the friction law of each phase states, and the plastic
    # viscosity that strength implies
    yield_strength_values = {
        material: yield_strength(lith_pres, **prms.plastic_deformation_params[material])
        for material in prms.materials
    }
    yield_strength_material = _blend(psi, yield_strength_values, "geometric")
    eta_plastic_material = plastic_deformation(
        yield_strength_material, epsilon_dot_sec_inv, eta_bounds
    )

    yield_criterion = yielding(
        eta_viscous_effective_material, epsilon_dot_sec_inv, yield_strength_material
    )
    if prms.plastic_deformation:
        eta_material = fd.conditional(
            yield_criterion, eta_plastic_material, eta_viscous_effective_material
        )
        # The tag names the plastic mechanism only where the run states that law
        yield_tag = yield_criterion
    else:
        eta_material = eta_viscous_effective_material
        yield_tag = None

    # The mechanism that governs each phase in each mantle, then the ones the blend puts
    # in place, of which a shared lower mantle leaves one for every phase
    def_mech = {
        mantle: {
            material: active_deformation(
                material_laws[material]["mechanisms"],
                prms.def_mech_tags,
                eta_bounds,
                yield_tag,
                eta_material,
            )
            for material in prms.materials
        }
        for mantle, material_laws in eta_viscous.items()
    }
    def_mech_material = _mantle_blend(
        depth,
        psi,
        def_mech["upper"],
        _shared_value(def_mech["lower"], shared_lower),
        "sharp",
    )

    # The diagnostic reports the deviatoric stress of the viscous branch, the one the
    # yield criterion clips, at the viscosity made dimensionless by `viscosity_scale`
    tau_ii = tensor_second_invariant(
        deviatoric_stress(
            eta_viscous_effective_material / prms.viscosity_scale, epsilon_dot
        )
    )

    eta_material /= prms.viscosity_scale

    rheol_expr = {
        "Deformation mechanism": def_mech_material,
        "Deviatoric stress (second invariant)": tau_ii,
        "Strain-rate (second invariant)": epsilon_dot_ii,
        "Viscosity": eta_material,
    }

    return eta_material, rheol_expr
