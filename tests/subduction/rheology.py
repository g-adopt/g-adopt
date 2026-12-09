"""Constitutive laws of the subduction case.

Every law follows the convention that a material carries the deviatoric stress
`tau = 2 mu strain_rate` at the viscosity `mu`, the strain rate being the tensor or its
second invariant: `deviatoric_stress` states the relation, `plastic_deformation` inverts
it at the yield strength, and `yielding` compares the two. The creep law of a
mechanism, `strain_rate = A tau^n exp(-(E + p V) / (R T))`, enters as the viscosity
`viscous_creep` builds from it and as the balance `_newton_partition` solves in logs,
both of them dividing by the strain rate the mechanism carries.
"""

from collections.abc import Iterable, Sequence
from functools import reduce

import firedrake as fd
import numpy as np
from scipy.constants import R
from ufl.core.expr import Expr

# isort: off
import parameters as prms
from utility import clip_expression, tensor_second_invariant
# isort: on

# Largest exponent the Arrhenius term of a viscosity may take, so that `exp` of it stays
# finite far outside the conditions the creep laws were calibrated for: `exp(60)` is
# about 1e26. The strain rate of a mechanism carries the same energy at `n` times this
# exponent, so it scales the capped value rather than capping it again
EXPONENT_CAP = 60.0

# Distance, relative to a bound, within which a viscosity the clip set to that bound is
# taken to be the bound. The phases, and the bounds they are clipped to, are both
# blends, and the geometric mean of values at a bound states it to a few units in the
# last place, in either direction, so a comparison that reads the bound exactly follows
# that round-off wherever the blend lands short of it. `active_deformation` reads its
# bounds within this distance, so a cell at the cap names the cap rather than the
# mechanism the clip overrode
BOUND_TOLERANCE = 1e-12


def deviatoric_stress(viscosity: Expr, strain_rate: Expr) -> Expr:
    """Evaluates the deviatoric stress a viscosity carries at a strain rate.

    The strain rate is the tensor or its second invariant, so that the invariant of the
    stress is the invariant of the strain rate scaled by `2 viscosity`. The creep laws,
    the plastic law, and the yield criterion all rest on this relation, which states it
    once.

    Args:
      viscosity:
        The viscosity of the material
      strain_rate:
        The strain-rate tensor, or its second invariant

    Returns:
      The deviatoric stress, or its second invariant
    """
    return 2.0 * viscosity * strain_rate


def strain_rate_invariant(strain_rate: Expr) -> Expr:
    """Evaluates the second invariant of a dimensionless strain rate.

    The invariant is bounded away from zero, so that the creep laws and the plastic law,
    which divide by it, stay finite at a node of rigid motion, where the tensor
    vanishes.

    Args:
      strain_rate:
        The dimensionless strain-rate tensor

    Returns:
      The second invariant of the strain rate, in the units of `time_scale`
    """
    return tensor_second_invariant(strain_rate, 1e-25 * prms.time_scale)


def per_second(invariant: Expr) -> Expr:
    """Converts a second invariant in the units of `time_scale` to 1/s.

    Args:
      invariant:
        The second invariant of a dimensionless tensor

    Returns:
      The invariant, in 1/s
    """
    return invariant / prms.time_scale


def _viscosity_exponent(
    pressure: Expr,
    temperature: Expr,
    act_nrg: float,
    act_vol: float,
    n: float,
) -> Expr:
    """Evaluates the exponent the Arrhenius term of a viscosity raises `e` to.

    The viscosity of a mechanism grows as `exp` of `(E + p V) / (n R T)`, an exponent
    that `EXPONENT_CAP` bounds so that the exponential cannot overflow far outside the
    conditions the law was calibrated for. The strain rate of the mechanism carries that
    energy over `R T` alone, that is `n` times this exponent, so `_newton_partition`
    scales the value rather than capping it on its own.

    Args:
      pressure:
        The pressure the mechanism creeps at, which activates its volume term
      temperature:
        The absolute temperature it creeps at
      act_nrg:
        The activation energy of the mechanism, in J/mol
      act_vol:
        The activation volume of the mechanism, in m3/mol
      n:
        The stress exponent of the mechanism

    Returns:
      The capped Arrhenius exponent of the viscosity of the mechanism
    """
    exponent = (act_nrg + pressure * act_vol) / n / R / temperature

    return fd.min_value(exponent, EXPONENT_CAP)


def viscous_creep(
    pressure: Expr,
    temperature: Expr,
    strain_rate_sec_inv: Expr,
    prefactor: float,
    n: float,
    act_nrg: float,
    act_vol: float,
    bounds: dict[str, float | Expr] | None = None,
) -> Expr:
    """Evaluates the viscosity of a viscous creep mechanism.

    The mechanism follows the generic creep law, its activation energy and volume
    entering the Arrhenius term, whose exponent is capped so that the exponential cannot
    overflow far outside the conditions the law was calibrated for.

    Args:
      pressure:
        The pressure the mechanism creeps at, which activates its volume term
      temperature:
        The absolute temperature it creeps at
      strain_rate_sec_inv:
        The second invariant of the strain rate, in 1/s
      prefactor:
        The prefactor of the mechanism, in the units its stress exponent implies
      n:
        The stress exponent of the mechanism
      act_nrg:
        The activation energy of the mechanism, in J/mol
      act_vol:
        The activation volume of the mechanism, in m3/mol
      bounds:
        The `minimum` and `maximum` the viscosity is clipped to, when given

    Returns:
      The viscosity the mechanism creeps at
    """
    viscosity = prefactor ** (-1.0 / n) / 2.0 * strain_rate_sec_inv ** ((1.0 - n) / n)
    viscosity *= fd.exp(_viscosity_exponent(pressure, temperature, act_nrg, act_vol, n))
    if bounds is not None:
        viscosity = clip_expression(viscosity, **bounds)

    return viscosity


def effective_viscosity(
    values: Iterable[Expr], bounds: dict[str, float | Expr] | None = None
) -> Expr:
    """Combines the viscosities of the mechanisms that act together.

    Args:
      values:
        The viscosity of each mechanism
      bounds:
        The `minimum` and `maximum` the combination is clipped to, when given

    Returns:
      The harmonic sum of the viscosities, which the weakest mechanism dominates
    """
    viscosity = 1.0 / sum(1.0 / value for value in values)
    if bounds is not None:
        viscosity = clip_expression(viscosity, **bounds)

    return viscosity


def _log_strain_rate(
    mechanism_params: dict[str, dict[str, float]],
    energies: dict[str, Expr],
    log_tau: Expr,
) -> dict[str, Expr]:
    """Evaluates the log of the strain rate of every mechanism at a log stress.

    The creep law of a mechanism is `strain_rate = A tau^n exp(-energy)`, whose log the
    iteration of `_newton_partition` balances and whose viscosity it recovers.

    Args:
      mechanism_params:
        The creep law of every mechanism of the phase
      energies:
        The Arrhenius exponent of every mechanism, capped
      log_tau:
        The log of the stress the mechanisms share

    Returns:
      The log of the strain rate of every mechanism
    """
    return {
        mechanism: np.log(params["prefactor"])
        + params["n"] * log_tau
        - energies[mechanism]
        for mechanism, params in mechanism_params.items()
    }


def _newton_partition(
    pressure: Expr,
    temperature: Expr,
    strain_rate_sec_inv: Expr,
    mechanism_params: dict[str, dict[str, float]],
    bounds: dict[str, float | Expr],
    iterations: int = 8,
    tolerance: float | None = None,
) -> dict[str, Expr]:
    """Solves the partition of the mechanisms from the stress they share.

    The mechanisms of a phase share its stress, so their strain rates add to the strain
    rate of the phase: `sum_m strain_rate_m(stress) = strain_rate`. That equation has a
    single root, its left-hand side increasing with the stress, so Newton on the log of
    the stress converges to it at every node, whatever the spread of the stress
    exponents. Everything is evaluated in logs, the only form in which a stress exponent
    of 20 stays finite, and a node whose stress stops moving keeps the iterate it
    reached, so each node stops at its own tolerance.

    Args:
      pressure:
        The pressure the mechanisms creep at
      temperature:
        The absolute temperature they creep at
      strain_rate_sec_inv:
        The second invariant of the strain rate of the phase, in 1/s
      mechanism_params:
        The creep law of every mechanism of the phase
      bounds:
        The wide `minimum` and `maximum` each mechanism is clipped to
      iterations:
        The Newton iterations to unroll, each one a creep-law evaluation per mechanism
      tolerance:
        The change of the log stress that settles a node, defaulting to
        `parameters.partition_tolerance`

    Returns:
      The viscosity of every mechanism, at the stress it creeps at

    Raises:
      ValueError: The mechanisms do not form a partition, being fewer than two

    Notes:
      Writing `tau = exp(y)` for the stress the mechanisms share and `E_m` for the
      Arrhenius exponent of mechanism `m`, capped at `EXPONENT_CAP`, the creep law of
      that mechanism states the strain rate

          `strain_rate_m(tau) = prefactor_m tau**n_m exp(-n_m E_m)`,

      with `E_m = (act_nrg_m + pressure act_vol_m) / (n_m R temperature)`, and the
      partition is the root of the balance of the strain rates,

          `g(y) = ln(sum_m strain_rate_m(exp(y))) - ln(strain_rate) = 0`.

      Its derivative is the strain-rate weighted mean stress exponent

          `g'(y) = sum_m n_m strain_rate_m / sum_m strain_rate_m = n_bar`,

      so a Newton step is `y - g(y) / n_bar`, and the sum inside `g` is evaluated
      shifted by its largest term, which is the form that cannot overflow at an
      exponent of 20. The iteration starts from the harmonic sum of the mechanisms
      evaluated at the strain rate of the phase, that is from

          `y_0 = ln(2 strain_rate / sum_m 1 / viscosity_m(strain_rate))`,

      where `viscosity_m` is the viscosity `viscous_creep` states at that strain rate,
      and a node whose step `|y_next - y|` falls to `tolerance` keeps the stress `y` it
      reached. The viscosity the mechanisms then carry at that stress inverts the creep
      law,

          `viscosity_m = tau / (2 strain_rate_m(tau))`,

      evaluated as `exp(y - ln 2 - ln strain_rate_m)` and clipped by `bounds`. The
      stress bracket of `[-20, 80]` in logs, that is 2e-9 to 5e34 Pa, keeps a diverging
      node at a stress the creep laws still represent without binding a converging one.
    """
    if len(mechanism_params) < 2:
        raise ValueError("A partition needs at least two mechanisms.")

    tolerance = prms.partition_tolerance if tolerance is None else tolerance

    # The strain rate of a mechanism carries the energy over `R T` alone, that is `n`
    # times the exponent of its viscosity, which the cap bounds before the scaling
    energies = {}
    for mechanism, params in mechanism_params.items():
        exponent = _viscosity_exponent(
            pressure, temperature, params["act_nrg"], params["act_vol"], params["n"]
        )
        energies[mechanism] = params["n"] * exponent

    log_strain_rate = fd.ln(strain_rate_sec_inv)

    # The iteration starts from the stress the mechanisms imply when each of them is
    # evaluated at the strain rate of the phase. That state is artificial: every
    # mechanism carries the whole of the phase strain rate there, so their sum exceeds
    # it by a factor of their count. The guess only has to sit close enough for the
    # iteration below to pull it onto the stress the mechanisms actually share
    initial_viscosity = effective_viscosity(
        viscous_creep(
            pressure, temperature, strain_rate_sec_inv, **params, bounds=bounds
        )
        for params in mechanism_params.values()
    )
    log_tau = fd.ln(deviatoric_stress(initial_viscosity, strain_rate_sec_inv))

    # A node keeps the stress it reached once the iteration stops moving it, so the
    # tolerance applies per node rather than to the whole field. The mask below records
    # the nodes that have settled, and the first iteration starts it from nothing
    settled_nodes = None
    for _ in range(iterations):
        carried = _log_strain_rate(mechanism_params, energies, log_tau)
        # The sum of the strain rates is evaluated shifted by the largest, so that a
        # stress exponent of 20 cannot overflow it
        largest = reduce(fd.max_value, carried.values())
        portions = {name: fd.exp(value - largest) for name, value in carried.items()}
        total = sum(portions.values())
        mean_exponent = (
            sum(mechanism_params[name]["n"] * portions[name] for name in portions)
            / total
        )
        updated = log_tau - (largest + fd.ln(total) - log_strain_rate) / mean_exponent
        # The band is wide enough never to bind, its purpose being to keep a diverging
        # node at a stress the creep laws can still represent
        updated = clip_expression(updated, minimum=-20.0, maximum=80.0)
        settled = abs(updated - log_tau) <= tolerance
        if settled_nodes is None:
            settled_nodes = fd.conditional(settled, 1.0, 0.0)
        else:
            settled_nodes = fd.conditional(settled, 1.0, settled_nodes)
        log_tau = fd.conditional(settled_nodes > 0.5, log_tau, updated)

    # The viscosity of a mechanism at the shared stress, that is the inverse of the
    # relation `deviatoric_stress` states, taken in logs
    carried = _log_strain_rate(mechanism_params, energies, log_tau)

    return {
        mechanism: clip_expression(
            fd.exp(log_tau - np.log(2.0) - carried[mechanism]), **bounds
        )
        for mechanism in carried
    }


def viscosity_strain_rate_balance(
    strain_rate: Expr,
    pressure: Expr,
    temperature: Expr,
    viscous_creep_params: dict[str, dict[str, dict[str, dict[str, float]]]],
    bounds: dict[str, float | Expr],
    materials: Sequence[str] | None = None,
    formulation: str = "symbolic",
) -> dict[str, dict[str, dict[str, Expr]]]:
    """Evaluates the viscosity of every creep mechanism of every material phase.

    The mechanisms of a phase share its stress, so their strain rates add to the strain
    rate of the phase, and the partition between them is what `formulation` decides.
    Only the requested materials are computed, so that the creep laws may describe more
    phases than a given run includes.

    The formulation states how the partition is solved. "symbolic" sweeps the shares
    `parameters.partition_sweeps` times, which a node that settles early pays for and
    one that settles late is truncated by. "newton" solves the balance of the stresses
    the mechanisms share, which a node reaches in a handful of iterations whatever the
    spread of its stress exponents. Both stay symbolic, so the Newton iteration of the
    Stokes solve differentiates them as a whole.

    Args:
      strain_rate:
        The strain-rate tensor of the flow
      pressure:
        The pressure the mechanisms creep at
      temperature:
        The absolute temperature they creep at
      viscous_creep_params:
        The creep laws of every mechanism, keyed by mantle, material, and mechanism
      bounds:
        The `minimum` and `maximum` the effective viscosity is clipped to
      materials:
        The materials to evaluate, defaulting to those `parameters` requests
      formulation:
        How the partition of each phase is solved: "symbolic" or "newton"

    Returns:
      The viscosity of every mechanism and the effective viscosity of the phase, keyed
      by mantle and material

    Raises:
      ValueError: A requested material has no creep law in a mantle, or the formulation
        is not one of the two available
    """
    formulations = ("symbolic", "newton")
    if formulation not in formulations:
        raise ValueError(
            f"Unknown formulation {formulation!r}, expected one of {formulations}."
        )
    # Only the requested materials are computed, so that the creep-law parameters may
    # describe more phases than a given run includes
    materials = prms.materials if materials is None else materials

    strain_rate_ii = strain_rate_invariant(strain_rate)
    # The mechanisms are clipped only widely, so that the bounds the run requests apply
    # to the effective viscosity alone
    bounds_wide = {"minimum": 1e15, "maximum": 1e30}

    viscosity = {}
    for mantle, material_params in viscous_creep_params.items():
        missing = [
            material for material in materials if material not in material_params
        ]
        if missing:
            raise ValueError(
                f"No creep laws for material(s) {missing} in the {mantle} mantle."
            )

        viscosity[mantle] = {}
        for material in materials:
            mechanism_params = material_params[material]
            if formulation == "newton" and len(mechanism_params) > 1:
                # The partition solves the stress the mechanisms share, which states the
                # viscosity of each of them without a first guess to refine
                mechanisms = _newton_partition(
                    pressure,
                    temperature,
                    per_second(strain_rate_ii),
                    mechanism_params,
                    bounds_wide,
                    iterations=prms.partition_iterations,
                    tolerance=prms.partition_tolerance,
                )
            else:
                # Every mechanism at the strain rate of the phase, which the sweeps
                # below then redistribute over the stress the mechanisms share
                mechanisms = {
                    mechanism: viscous_creep(
                        pressure,
                        temperature,
                        per_second(strain_rate_ii),
                        **params,
                        bounds=bounds_wide,
                    )
                    for mechanism, params in mechanism_params.items()
                }
                if len(mechanism_params) > 1:
                    for _ in range(prms.partition_sweeps):
                        for mechanism, params in mechanism_params.items():
                            strain_rate_mechanism = (
                                effective_viscosity(mechanisms.values())
                                / mechanisms[mechanism]
                                * strain_rate
                            )
                            mechanisms[mechanism] = viscous_creep(
                                pressure,
                                temperature,
                                per_second(
                                    strain_rate_invariant(strain_rate_mechanism)
                                ),
                                **params,
                                bounds=bounds_wide,
                            )

            viscosity[mantle][material] = {
                "mechanisms": mechanisms,
                "effective": effective_viscosity(mechanisms.values(), bounds),
            }

    return viscosity


def yield_strength(
    pressure: Expr, surf_strength: float, max_strength: float, friction_coeff: float
) -> Expr:
    """Evaluates the yield strength of a plastic material.

    The strength starts from its surface value and grows with pressure at the friction
    coefficient, capped at the strength that coefficient cannot exceed.

    Args:
      pressure:
        The lithostatic pressure
      surf_strength:
        The strength at the surface
      max_strength:
        The strength the friction law cannot exceed
      friction_coeff:
        The friction coefficient

    Returns:
      The yield strength at that pressure
    """
    return fd.min_value(surf_strength + friction_coeff * pressure, max_strength)


def plastic_deformation(
    yield_strength: Expr,
    strain_rate_sec_inv: Expr,
    bounds: dict[str, float | Expr] | None = None,
) -> Expr:
    """Evaluates the viscosity a plastic material yields at.

    The viscosity that brings the deviatoric stress of the material to the yield
    strength, that is the inverse of the condition `yielding` tests.

    Args:
      yield_strength:
        The yield strength the material cannot exceed
      strain_rate_sec_inv:
        The second invariant of the strain rate, in 1/s
      bounds:
        The `minimum` and `maximum` the viscosity is clipped to, when given

    Returns:
      The viscosity that brings the stress to the yield strength at that strain rate
    """
    # The inverse of `deviatoric_stress`: the viscosity that carries the strength
    viscosity = yield_strength / (2.0 * strain_rate_sec_inv)
    if bounds is not None:
        viscosity = clip_expression(viscosity, **bounds)

    return viscosity


def yielding(viscosity: Expr, strain_rate_sec_inv: Expr, yield_strength: Expr) -> Expr:
    """States whether the deviatoric stress of a material reaches its yield strength.

    The material yields where the stress it carries at its viscous viscosity reaches the
    strength of its friction law, that is where the viscosity `plastic_deformation`
    states falls to or below the viscous one.

    Args:
      viscosity:
        The viscous viscosity of the material, in Pa s
      strain_rate_sec_inv:
        The second invariant of the strain rate, in 1/s
      yield_strength:
        The yield strength of the material, in Pa

    Returns:
      Whether the material yields
    """
    return deviatoric_stress(viscosity, strain_rate_sec_inv) >= yield_strength


def _dominant_creep(
    creep_laws: dict[str, Expr],
    deformation_tags: dict[str, int],
    visc_min: Expr | float,
    def_mech: Expr | int = -1,
) -> Expr:
    """Selects the mechanism of the lowest viscosity, one recursion per mechanism.

    The dictionary is consumed as the scan proceeds, hence the copy its caller makes.

    Args:
      creep_laws:
        The viscosity of each mechanism, consumed by the scan
      deformation_tags:
        The tag to report for each mechanism
      visc_min:
        The lowest viscosity met so far
      def_mech:
        The tag of the mechanism that holds it

    Returns:
      The tag of the mechanism of the lowest viscosity
    """
    creep, viscosity = creep_laws.popitem()
    # The minimum is raised before the test, so that the test asks whether this
    # mechanism holds the lowest viscosity met so far; against the previous minimum, it
    # would select the mechanism looked at before it
    visc_min = fd.min_value(viscosity, visc_min)
    def_mech = fd.conditional(viscosity <= visc_min, deformation_tags[creep], def_mech)

    if len(creep_laws) == 0:
        return def_mech

    return _dominant_creep(creep_laws, deformation_tags, visc_min, def_mech)


def active_deformation(
    creep_laws: dict[str, Expr],
    deformation_tags: dict[str, int],
    visc_bounds: dict[str, float | Expr],
    yield_criterion: Expr,
    viscosity: Expr,
) -> Expr:
    """Selects the deformation mechanism that governs a material phase.

    The mechanism is the one with the lowest viscosity, replaced by the plastic
    mechanism where the yield criterion holds, and by the bounding tags where the
    viscosity sits at one of the bounds the rheology clips it to. The bounds are applied
    last, so that they report what governs the phase rather than the mechanism it would
    otherwise have deformed by. Each bound is read within `BOUND_TOLERANCE`, since the
    value the phases blend states it only to within the round-off of the blend, and a
    comparison against the bound would report that round-off rather than the bound. The
    dictionary of mechanisms is left as it arrives.

    Args:
      creep_laws:
        The viscosity of every mechanism of the phase
      deformation_tags:
        The tag to report for every mechanism, and for the plastic and bounding cases
      visc_bounds:
        The `minimum` and `maximum` the viscosity is clipped to
      yield_criterion:
        Whether the stress reaches the yield strength
      viscosity:
        The viscosity the phase ends up with

    Returns:
      The tag of the mechanism that governs the phase
    """
    if len(creep_laws) == 1:
        (mechanism,) = creep_laws
        def_mech = deformation_tags[mechanism]
    else:
        def_mech = _dominant_creep(
            creep_laws.copy(), deformation_tags, len(creep_laws) * 1e30
        )
    if prms.plastic_deformation:
        def_mech = fd.conditional(
            yield_criterion, deformation_tags["plastic"], def_mech
        )
    def_mech = fd.conditional(
        viscosity <= visc_bounds["minimum"] * (1.0 + BOUND_TOLERANCE),
        deformation_tags["minimum"],
        def_mech,
    )
    def_mech = fd.conditional(
        viscosity >= visc_bounds["maximum"] * (1.0 - BOUND_TOLERANCE),
        deformation_tags["maximum"],
        def_mech,
    )

    return def_mech
