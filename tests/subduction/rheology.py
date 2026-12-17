"""Constitutive laws of the subduction case.

Every law follows the convention that a material carries the deviatoric stress
`tau = 2 mu strain_rate` at the viscosity `mu`, the strain rate being the tensor or its
second invariant: `deviatoric_stress` states the relation, `plastic_deformation` inverts
it at the yield strength, and `yielding` compares the two. The creep law of a
mechanism, `strain_rate = A tau^n exp(-(E + p V) / (R T))`, enters as the viscosity
`viscous_creep` builds from it and as the balance `_newton_partition` solves in logs,
both of them dividing by the strain rate the mechanism carries. The mask that balance
leaves records, at every node, whether the tolerance or the budget ended the iteration,
which `unsettled_partitions` measures and `report_partition` warns from.
"""

from collections.abc import Iterable, Sequence
from functools import reduce

import firedrake as fd
import numpy as np
from scipy.constants import R
from ufl.core.expr import Expr
from ufl.domain import extract_unique_domain

from gadopt import log
from gadopt.utility import WARNING

# isort: off
import parameters as prms
from utility import clip_expression, tensor_second_invariant
# isort: on

# Largest exponent the Arrhenius term of a viscosity may take, so that `exp` of it stays
# finite far outside the conditions the creep laws were calibrated for: `exp(60)` is
# about 1e26. The strain rate of a mechanism carries the same energy at `n` times this
# exponent, so it scales the capped value rather than capping it again
EXPONENT_CAP = 60.0

# Distance, relative to a bound, within which a viscosity at that bound is taken to be
# the bound, `active_deformation` reading its bounds within it so that a cell at the cap
# names the cap rather than the mechanism the clip overrode. Two things set it, and the
# first of them applies wherever a run states its bounds per phase. Such bounds are
# blends, so the geometric mean states one only to within the round-off of the blend,
# which an exact comparison would follow. And a creep law approaches a bound
# continuously, so a cell a part in 1e12 below the cap is not clipped yet reads as
# capped wherever the viscosity is pictured, while its tag names a mechanism, and the
# tag, being categorical where the viscosity is not, turns the edge of a bounded region
# into specks one cell at a time. A part in 1e4 covers both, three orders coarser than
# the 1e-7 a float32 output resolves and far finer than a plot shows
BOUND_TOLERANCE = 1e-4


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
    # The scan keeps the tag of the mechanism whose viscosity is the lowest met so far,
    # and a tie hands it to the mechanism the scan reaches next
    def_mech = fd.conditional(viscosity <= visc_min, deformation_tags[creep], def_mech)
    visc_min = fd.min_value(viscosity, visc_min)

    if len(creep_laws) == 0:
        return def_mech

    return _dominant_creep(creep_laws, deformation_tags, visc_min, def_mech)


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
        The Arrhenius energy of every mechanism over `R T`, that is its stress exponent
        times the capped exponent of its viscosity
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


def _mechanism_viscosities(
    mechanism_params: dict[str, dict[str, float]],
    strain_rate_sec_inv: Expr,
    pressure: Expr,
    temperature: Expr,
    bounds: dict[str, float | Expr],
    settled: list[Expr] | None = None,
) -> dict[str, Expr]:
    """Evaluates the viscosity of every creep mechanism of a phase.

    The mechanisms of a phase share its stress, so their strain rates add to the strain
    rate of the phase, and the partition between them is the balance `_newton_partition`
    solves, at every node and whatever the spread of its stress exponents. A phase of
    one mechanism partitions into nothing, and its creep law states the viscosity at the
    strain rate of the phase.

    Args:
      mechanism_params:
        The creep law of every mechanism of the phase
      strain_rate_sec_inv:
        The second invariant of the strain rate of the phase, in 1/s
      pressure:
        The pressure the mechanisms creep at
      temperature:
        The absolute temperature they creep at
      bounds:
        The wide `minimum` and `maximum` each mechanism is clipped to
      settled:
        A list this appends the mask of the partition to, where the phase states one,
        leaving it empty for a phase of a single mechanism

    Returns:
      The viscosity of every mechanism, at the stress it creeps at

    Raises:
      ValueError: The phase states no mechanism
    """
    if not mechanism_params:
        raise ValueError("A phase must state at least one creep mechanism.")

    if len(mechanism_params) > 1:
        return _newton_partition(
            pressure,
            temperature,
            strain_rate_sec_inv,
            mechanism_params,
            bounds,
            iterations=prms.partition_iterations,
            tolerance=prms.partition_tolerance,
            settled=settled,
        )

    # A phase of one mechanism partitions into nothing, so its creep law states the
    # viscosity at the strain rate of the phase
    return {
        mechanism: viscous_creep(
            pressure, temperature, strain_rate_sec_inv, **params, bounds=bounds
        )
        for mechanism, params in mechanism_params.items()
    }


def _named_creep_laws(
    mantle: str, mantle_params: dict[str, dict], materials: Sequence[str]
) -> dict[str, dict[str, dict[str, float]]]:
    """States the creep laws of every material of a mantle that names them.

    A mantle that states the laws of each material by name has to state them all: a
    material without laws would otherwise creep at nothing, or inherit the laws of
    another phase, which is the mistake this check reports. A mantle of one set of laws
    for every material does not come here, `viscosity_strain_rate_balance` evaluating it
    once for all of them.

    Args:
      mantle:
        The mantle the laws belong to, which a report of missing laws names
      mantle_params:
        The creep laws the mantle states, keyed by material
      materials:
        The materials the run includes

    Returns:
      The creep laws of every material

    Raises:
      ValueError: A material states no laws, in a mantle that names them
    """
    missing = [material for material in materials if material not in mantle_params]
    if missing:
        raise ValueError(
            f"No creep laws for material(s) {missing} in the {mantle} mantle, which "
            "states the laws of each material by name. State one for every material, "
            "or one set of laws for all of them, keyed by mechanism."
        )

    return {material: mantle_params[material] for material in materials}


def _newton_partition(
    pressure: Expr,
    temperature: Expr,
    strain_rate_sec_inv: Expr,
    mechanism_params: dict[str, dict[str, float]],
    bounds: dict[str, float | Expr],
    iterations: int | None = None,
    tolerance: float | None = None,
    settled: list[Expr] | None = None,
) -> dict[str, Expr]:
    """Solves the partition of the mechanisms from the stress they share.

    The mechanisms of a phase share its stress, so their strain rates add to the strain
    rate of the phase: `sum_m strain_rate_m(stress) = strain_rate`. That equation has a
    single root, its left-hand side increasing with the stress, so Newton on the log of
    the stress converges to it at every node, whatever the spread of the stress
    exponents. The iteration is evaluated in logs, the only form in which a stress
    exponent of 20 stays finite, and a node whose stress stops moving keeps the iterate
    it reached, so each node stops at its own tolerance.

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
        The Newton iterations to unroll, each one a creep-law evaluation per mechanism,
        defaulting to `parameters.partition_iterations`
      tolerance:
        The change of the log stress that settles a node, defaulting to
        `parameters.partition_tolerance`
      settled:
        A list the caller states to receive the mask of the partition: one where a
        node's change fell to `tolerance` at some iteration, and zero where the last one
        still moved it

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

    iterations = prms.partition_iterations if iterations is None else iterations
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
        is_settled = abs(updated - log_tau) <= tolerance
        if settled_nodes is None:
            settled_nodes = fd.conditional(is_settled, 1.0, 0.0)
        else:
            settled_nodes = fd.conditional(is_settled, 1.0, settled_nodes)
        log_tau = fd.conditional(settled_nodes > 0.5, log_tau, updated)

    # The mask states one where a node's change fell to the tolerance at some iteration
    # and zero where the last one still moved it, so a node the budget exhausted reads as
    # unsettled. A budget of no iteration states no mask, having settled no node
    if settled is not None and settled_nodes is not None:
        settled.append(settled_nodes)

    # The viscosity of a mechanism at the shared stress, that is the inverse of the
    # relation `deviatoric_stress` states, taken in logs
    carried = _log_strain_rate(mechanism_params, energies, log_tau)

    return {
        mechanism: clip_expression(
            fd.exp(log_tau - np.log(2.0) - carried[mechanism]), **bounds
        )
        for mechanism in carried
    }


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


def active_deformation(
    creep_laws: dict[str, Expr],
    deformation_tags: dict[str, int],
    visc_bounds: dict[str, float | Expr],
    yield_criterion: Expr | None,
    viscosity: Expr,
) -> Expr:
    """Selects the deformation mechanism that governs a material phase.

    The mechanism is the one with the lowest viscosity, replaced by the plastic
    mechanism where the yield criterion holds, and by the bounding tags where the
    viscosity sits at one of the bounds the rheology clips it to. The bounds are applied
    last, so that they report what governs the phase rather than the mechanism it would
    otherwise have deformed by. Each bound is read within `BOUND_TOLERANCE`, which
    covers the round-off of the blend that states it, and the band in which a mechanism
    approaches it without reaching it. The dictionary of mechanisms is left as it
    arrives.

    Args:
      creep_laws:
        The viscosity of every mechanism of the phase
      deformation_tags:
        The tag to report for every mechanism, and for the plastic and bounding cases
      visc_bounds:
        The `minimum` and `maximum` the viscosity is clipped to
      yield_criterion:
        Whether the stress reaches the yield strength, or `None` where the run states no
        plastic law, the tag then naming the viscous mechanism alone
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
    if yield_criterion is not None:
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


def report_partition(settled: dict[tuple[str, str], Expr]) -> None:
    """Warns where a partition left nodes of the domain unsettled.

    The tolerance `parameters.partition_tolerance` states when a node stops being
    updated, and `parameters.partition_iterations` decides how many iterations it may
    take, so a node the budget exhausts carries the viscosity of the iterate it reached
    rather than of the root. A partition that settles every node states nothing, the mask
    then reading one everywhere, and so states nothing where no phase holds one.

    The measure samples the quadrature points of `unsettled_partitions`, which are not
    the ones a solve chooses, so a share of zero states that the partition settled at the
    points read rather than at every point of the domain. It reads the state the fields
    hold, so a caller runs it once the step that used the masks has stated them, and
    `parameters.partition_check` states whether a run checks its partitions at all.

    Args:
      settled:
        The mask of every partition, keyed by mantle and material, as
        `viscosity_strain_rate_balance` filled it
    """
    if not prms.partition_check or not settled:
        return

    for (mantle, material), share in unsettled_partitions(settled).items():
        if share > 0.0:
            log(
                f"Partition of the {mantle} mantle in {material}: "
                f"{share:.3%} of the domain unsettled",
                level=WARNING,
            )


def shared_creep_laws(mantle_params: dict[str, dict]) -> bool:
    """States whether a mantle states one set of creep laws for every material.

    A mantle states the laws of every material, keyed by material, which a phase whose
    rheology differs from its neighbours requires, or one set of laws that every
    material creeps by, keyed by mechanism, which a mantle whose phases all creep alike
    states more directly. The entry of a material maps each mechanism to the parameters
    of its law, so its values are dictionaries, while the entry of a mechanism maps each
    parameter to a number. A mantle that mixes the two states neither, and is reported.

    Args:
      mantle_params:
        The creep laws a mantle states, keyed by material or by mechanism

    Returns:
      Whether the mantle states one set of laws for every material

    Raises:
      ValueError: The mantle states no law, or mixes the two ways of stating them
    """
    if not mantle_params:
        raise ValueError("A mantle must state at least one creep law.")

    # The entry of a mechanism maps each parameter of its law to a number, while the
    # entry of a material maps each mechanism to the parameters of its law, so the
    # values one level below the mantle state which of the two the mantle holds
    shapes = {
        not any(isinstance(value, dict) for value in params.values())
        for params in mantle_params.values()
    }
    if len(shapes) > 1:
        raise ValueError(
            "A mantle states its creep laws one way: keyed by material, each stating "
            "the mechanisms of its law, or keyed by mechanism, stating one set for "
            "every material. This one mixes the two, so it states neither."
        )

    return shapes.pop()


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


def unsettled_partitions(
    settled: dict[tuple[str, str], Expr], degree: int = 4
) -> dict[tuple[str, str], float]:
    """States the share of the domain each partition left short of every node settling.

    The mask of a partition states one where a node's change of log stress fell to
    `parameters.partition_tolerance` at some iteration and zero where the budget
    `parameters.partition_iterations` ran out first, so a node the budget left moving
    carries the stress it reached rather than the root. This states how much of the
    domain such a node covers, which is the figure a warning rests on: a partition that
    settles every node states zero, and nothing need be said.

    The mask is an expression of the fields a solve reads, so this measures the state the
    fields hold when it runs, at the quadrature points of `degree` rather than at the ones
    a solve chooses. A mantle that states one set of laws states one partition for every
    phase, which is measured once and stated for each phase that reads it.

    Args:
      settled:
        The mask of every partition, keyed by mantle and material
      degree:
        The quadrature degree the share is measured at

    Returns:
      The share of the domain left unsettled, keyed as `settled` is
    """
    measured: dict[int, float] = {}
    shares: dict[tuple[str, str], float] = {}
    for key, mask in settled.items():
        if id(mask) not in measured:
            mesh = extract_unique_domain(mask)
            unsettled = fd.assemble((1.0 - mask) * fd.dx(domain=mesh, degree=degree))
            domain = fd.assemble(fd.Constant(1.0) * fd.dx(domain=mesh))
            measured[id(mask)] = float(unsettled / domain)

        shares[key] = measured[id(mask)]

    return shares


def viscosity_strain_rate_balance(
    strain_rate_sec_inv: Expr,
    pressure: Expr,
    temperature: Expr,
    viscous_creep_params: dict[
        str, dict[str, dict[str, dict[str, float]]] | dict[str, dict[str, float]]
    ],
    bounds: dict[str, float | Expr],
    materials: Sequence[str] | None = None,
    settled: dict[tuple[str, str], Expr] | None = None,
) -> dict[str, dict[str, dict[str, Expr]]]:
    """Evaluates the viscosity of every creep mechanism of every material phase.

    The mechanisms of a phase share its stress, so their strain rates add to the strain
    rate of the phase, and the partition between them is the balance
    `_newton_partition` solves, at every node and whatever the spread of its stress
    exponents. A phase of one mechanism partitions into nothing, and its creep law
    states the viscosity at the strain rate of the phase. Only the requested materials
    are computed, so that the creep laws may describe more phases than a given run
    includes. A mantle that states one set of laws for every material evaluates them
    once, and every material then states that one expression, which the level sets do
    not enter. The expression stays symbolic, so the Newton iteration of the Stokes
    solve differentiates it as a whole.

    Args:
      strain_rate_sec_inv:
        The second invariant of the strain rate of the flow, in 1/s
      pressure:
        The pressure the mechanisms creep at
      temperature:
        The absolute temperature they creep at
      viscous_creep_params:
        The creep laws of every mechanism, keyed by mantle, then by material and
        mechanism, or by mechanism alone where a mantle states one set of laws for every
        material
      bounds:
        The `minimum` and `maximum` the effective viscosity is clipped to
      materials:
        The materials to evaluate, defaulting to those `parameters` requests
      settled:
        A dictionary a caller states to receive the mask of the partition of every phase,
        keyed by mantle and material: one where a node's change of log stress fell to
        `parameters.partition_tolerance` and zero where the budget
        `parameters.partition_iterations` ran out first. A phase of a single mechanism
        states no partition and so no entry

    Returns:
      The `mechanisms` of every phase and its `effective` viscosity, keyed by mantle and
      material

    Raises:
      ValueError: A mantle states no law, mixes the two ways of keying them, or states
        the laws of each material by name and a requested material has none
    """
    # Only the requested materials are computed, so that the creep-law parameters may
    # describe more phases than a given run includes
    materials = prms.materials if materials is None else materials

    # The mechanisms are clipped only widely, so that the bounds the run requests apply
    # to the effective viscosity alone
    bounds_wide = {"minimum": 1e15, "maximum": 1e30}

    viscosity = {}
    for mantle, mantle_params in viscous_creep_params.items():
        if shared_creep_laws(mantle_params):
            # One set of laws stands for every material, so they are evaluated once and
            # each material states the entry: the level sets do not enter the laws, and
            # the viscosity carries one copy of them rather than one per material
            masks: list[Expr] = []
            mechanisms = _mechanism_viscosities(
                mantle_params,
                strain_rate_sec_inv,
                pressure,
                temperature,
                bounds_wide,
                settled=masks,
            )
            entry = {
                "mechanisms": mechanisms,
                "effective": effective_viscosity(mechanisms.values(), bounds),
            }
            # Each material states the entry the shared laws were evaluated into, its
            # own dictionary holding the one expression
            viscosity[mantle] = {material: dict(entry) for material in materials}
            if settled is not None and masks:
                # One set of laws states one partition, which every material reads
                settled.update({(mantle, material): masks[0] for material in materials})
            continue

        material_params = _named_creep_laws(mantle, mantle_params, materials)
        viscosity[mantle] = {}
        for material in materials:
            masks: list[Expr] = []
            mechanisms = _mechanism_viscosities(
                material_params[material],
                strain_rate_sec_inv,
                pressure,
                temperature,
                bounds_wide,
                settled=masks,
            )
            viscosity[mantle][material] = {
                "mechanisms": mechanisms,
                "effective": effective_viscosity(mechanisms.values(), bounds),
            }
            if settled is not None and masks:
                settled[(mantle, material)] = masks[0]

    return viscosity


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


def yield_strength(
    pressure: Expr, surf_strength: float, max_strength: float, friction_coeff: float
) -> Expr:
    """Evaluates the yield strength of a plastic material.

    The strength starts from its surface value and grows with pressure at the friction
    coefficient, capped at the strength the friction law cannot exceed.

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
