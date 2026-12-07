"""A run in stages: the weight beta (and the length L) of the term in J fall stage by stage.

``run_continuation`` solves ``J + beta_k/2 a_k(m - m0, m - m0)`` for the regularised
stages of a schedule and then ``J`` alone (beta = 0) until the work budget ends. Each
stage is a new solver object (a new ``TAOSolver``, or a new ROL algorithm with a new
L-BFGS memory) that starts from the last accepted control of the stage before. One
``Recorder`` counts the whole run, so its rows and its work run on over the stages. The
plan is NOTES/team/next-ideas/PLAN.md (revision 2), section 4.3; ``stage_rule.py``
holds the end tests.

A length schedule (``stage_rule.length_schedule``, part 5: NOTES/team/next-ideas/PLAN-5.md
section 4) has beta = 0 in every stage and lowers L only. Its stages run as given (no
stage is appended), each ends at the first iteration whose run work reaches its end
work (or, for ROL with ``stall_ratio``, at the J-stall test), no stage is skipped, and
every other stage limit is off.

A restart costs one forward run and one gradient: the control is put on the tape with
``Control.update`` (no replay), and the new solver evaluates the functional and its
gradient at its first point. The trust radius carries over: TAO starts a stage with the
last trust radius of the stage before; ROL with ``min(radius of the arm, 10 x the step
norm of the last iteration that lowered J)`` (DECISIONS item 33), because pyrol does not
give its radius.
"""

import json

from firedrake import Function
from pyadjoint import stop_annotating

import stage_rule
from optimisers import Recorder, run
from problem import make_inner_product
from stage_rule import length_schedule  # noqa: F401 -- the parser of --length-schedule


def load_schedule(path, name):
    """The regularised stages ``[{"beta": ..., "L": ...}]`` of arm ``name`` in a beta.json."""
    with open(path) as f:
        data = json.load(f)
    try:
        stages = data["schedules"][name]
    except KeyError as error:
        raise ValueError(f"{path} holds no schedule {name!r}") from error
    for stage in stages:
        if set(stage) != {"beta", "L"} or stage["beta"] <= 0 or stage["L"] < 0:
            raise ValueError(f"a stage of {name!r} in {path} is not {{beta > 0, L >= 0}}: "
                             f"{stage!r}")
    return [dict(stage) for stage in stages]


def set_length(problem, length):
    """Give the control the metric ``(2/sigma^2)(M + L^2 K)`` with the Dirichlet form.

    The Riesz map of the control, the preconditioner (built from
    ``problem.inner_product`` by every TAO solver) and the term of the wrapper (which
    reads ``problem.inner_product.form``) all change with it.
    """
    sigma = problem.weights["prior_sigma"]
    ip = make_inner_product(problem.Tic.function_space(), "regularisation",
                            c_d=2.0 / sigma ** 2, c_s=2.0 * length ** 2 / sigma ** 2,
                            bcs=problem.inner_product.bcs)
    problem.inner_product = ip
    problem.control.riesz_map = ip.riesz_map


def rol_radius(rows, arm_radius):
    """``min(arm radius, 10 x snorm)`` of the last row whose J fell below the row before."""
    for before, row in zip(reversed(rows[:-1]), reversed(rows[1:])):
        if row.get("J") is not None and before.get("J") is not None and row["J"] < before["J"]:
            snorm = row.get("snorm")
            if snorm:
                return min(arm_radius, 10.0 * snorm)
    return arm_radius


def tao_radius(rows, arm_radius):
    """The trust radius of the last row of the stage, or the arm's radius."""
    for row in reversed(rows):
        radius = row.get("trust_radius")
        if radius:
            return float(radius)
    return arm_radius


def run_continuation(problem, variant, schedule, output=None, metadata=None,
                     work_budget=0.0, initial_radius=1e-2, max_it=5000, gradient_rtol=0.0,
                     limits=None, stall_ratio=None, **kwargs):
    """Run the regularised stages of ``schedule`` and then the stage with beta = 0.

    A length schedule (beta = 0 in every stage) runs its stages as given instead.

    Args:
        problem: an ``InverseProblem`` with a ``regulariser`` (``build_problem(...,
            regularised=True)``).
        variant: the optimiser, one of ``optimisers.VARIANTS``.
        schedule: the regularised stages, ``[{"beta": ..., "L": ...}]``.
        output, metadata, work_budget: as for ``optimisers.run``.
        initial_radius: the radius of the arm; the first stage starts with it.
        max_it: the iteration limit of every solver object.
        gradient_rtol: the relative gradient test of the stage with beta = 0.
        limits: the stage limits ``{"w0", "stage_work", "rtol", "iterations"}``; None
            takes ``stage_rule.default_limits``. The gate runs on the tiny state set
            small limits to make every end of a stage happen. A length schedule takes
            ``stage_rule.LENGTH_LIMITS`` (every limit off).
        stall_ratio: the J-stall test of the length stages (ROL), or None.
        **kwargs: the other arguments of ``optimisers.run``.

    Returns:
        Recorder, with ``final_diagnostics["stages"]`` the record of every stage.
    """
    wrapper = problem.regulariser
    if wrapper is None:
        raise ValueError("a continuation needs a problem built with regularised=True")
    kind = stage_rule.kind_of(variant)
    lengths_only = stage_rule.is_length_schedule(schedule)
    base = stage_rule.LENGTH_LIMITS if lengths_only else stage_rule.default_limits(kind)
    limits = dict(base, **(limits or {}))
    recorder = Recorder(problem, output=output, metadata=metadata or {},
                        work_budget=work_budget)
    recorder.attach()
    stages = stage_rule.stage_list(schedule, problem.weights["prior_L"])
    length = problem.weights["prior_L"]
    radius = initial_radius
    space = problem.Tic.function_space()
    with stop_annotating():
        m = Function(space).assign(problem.control.tape_value())
    records = []
    # The work of the last iteration of the run, for the prediction of W0 (stage_rule).
    last_cost = 0.0
    recorder.final_diagnostics["stages"] = records
    for index, stage in enumerate(stages):
        final = index == len(stages) - 1
        if (not final and not lengths_only
                and stage_rule.skip_stage(recorder.work(), last_cost, limits["w0"])):
            records.append({"stage": index, "beta": stage["beta"], "L": stage["L"],
                            "skipped": True, "start_work": recorder.work(),
                            "reason": stage_rule.skip_reason(recorder.work(), last_cost,
                                                             limits["w0"])})
            continue
        with stop_annotating():
            if stage["L"] != length:
                set_length(problem, stage["L"])
                length = stage["L"]
            wrapper.set_beta(stage["beta"])
            problem.control.update(m)
        recorder.row_extra = {"stage": index, "beta": stage["beta"], "prior_L": length}
        recorder.iteration_offset = (recorder.iterations[-1]["iteration"] + 1
                                     if recorder.iterations else 0)
        recorder.stop_reason = ""
        recorder.stage_reason = None
        start_work, start_rows = recorder.work(), len(recorder.iterations)
        counts = {"forward": recorder.forward, "adjoint": recorder.adjoint}
        monitor = None if final else stage_rule.StageMonitor(
            kind, start_work, w0=limits["w0"], stage_work=limits["stage_work"],
            rtol=limits["rtol"], iterations=limits["iterations"], last_cost=last_cost,
            end_work=stage.get("end_work"), stall_ratio=stall_ratio)
        run(problem, variant, recorder=recorder, stage_monitor=monitor,
            view_suffix=f"stage{index}", output=output, metadata=metadata,
            work_budget=work_budget, initial_radius=radius, max_it=max_it,
            gradient_rtol=gradient_rtol if final else 0.0, **kwargs)
        with stop_annotating():
            m = Function(space).assign(recorder.final_control)
        rows = recorder.iterations[start_rows:]
        records.append({"stage": index, "beta": stage["beta"], "L": length,
                        "skipped": False, "final": final, "start_work": start_work,
                        "end_work": recorder.work(), "start_radius": radius,
                        "start_counts": counts, "rows": len(rows),
                        "reason": recorder.stage_reason or recorder.stop_reason})
        if lengths_only:
            # The planned end work; ``end_work`` above is the work where the stage
            # really ended (the first iteration at or above the planned one).
            records[-1]["end_work_planned"] = stage.get("end_work")
        if monitor is not None:
            last_cost = monitor.last_cost
        recorder.write()
        if final or recorder.over_budget() or recorder.stop_reason.startswith("work budget"):
            break
        # Any other end of a regularised stage (its own test, or the optimiser's own
        # stop, such as a failed line search) moves on to the next stage.
        radius = (rol_radius(rows, initial_radius) if kind == "rol"
                  else tao_radius(rows, initial_radius))
    if not recorder.stop_reason:
        recorder.stop_reason = f"stage {records[-1]['stage']} ended: {records[-1]['reason']}"
    recorder.write()
    return recorder
