"""A run in two stages with a model switch (part 5, NOTES/team/next-ideas/PLAN-5.md 6.3).

Stage 1 runs one arm (forward model, optimiser, metric, radius) to the switch work W1;
stage 2 runs another arm, possibly in another forward model, from the last control of
stage 1 to the work budget. The arms V-RG, V-GG and H-TU are such runs. A JSON file in
``prior_campaign/gadi/`` (``--two-stage SPEC``) names the two arms with their full
settings; ``part5_rule.py`` checks that they equal the arms of ``ideas_rule.ARMS``.

The switch:

1. Stage 1 runs on ``build_problem(stage 1)`` with one ``Recorder`` for the whole run and
   a ``StageMonitor`` that ends it at the first iteration whose work reaches W1 (every
   other limit off).
2. The last control of stage 1 is copied into a numpy array in dof order, with the CG1
   node coordinates. Every reference to problem 1 is dropped. ``build_problem`` clears
   the one working tape and tapes stage 2; two problems cannot share a tape.
3. The run stops when the coordinates of the new space differ from the old ones in any
   bit. The stage-2 control is set from the array with ``Control.update`` (no replay).
4. ``Recorder.rebind`` attaches the recorder to the new reduced functional. The in-run
   work is not reset. The taping run of problem 2 counts as one forward run (the
   single-model arms do not count their taping run, so this is the true extra cost).
5. Stage 2 starts with the radius of its own arm.

The record holds one settings block per stage (``stage_settings``), the switch work, the
taping run, the md5 of the control before and after the transfer, E of the stage-1
control on problem 1, and the resident memory before and after the switch.
"""

import gc
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

# The settings that a stage of a SPEC must give, and the models.
STAGE_KEYS = ("arm", "model", "optimiser", "prior_L", "initial_radius", "krylov_max_it",
              "hessian", "tao_options", "surface", "alpha_u")
MODELS = {"T": ("free", 0.0), "TU": ("free", 0.1), "I": ("imposed", 0.0)}
SPEC_KEYS = {"name", "switch_work", "stages"}


class SpecError(ValueError):
    """A SPEC that the driver refuses."""


def model_of(surface, alpha_u):
    """The model name T, TU or I of a surface setting and a velocity weight."""
    for name, value in MODELS.items():
        if value == (surface, alpha_u):
            return name
    raise SpecError(f"no model has surface {surface!r} and alpha_u {alpha_u!r}")


def parse_spec(data, budget):
    """Check a SPEC (a dict from the JSON file) and return it.

    Raises:
        SpecError: unknown or missing keys, not two stages, a stage whose model does not
        match its surface and velocity weight, a ROL stage with TAO settings, or a switch
        work that is not positive and below the budget.
    """
    if set(data) != SPEC_KEYS:
        raise SpecError(f"a SPEC has the keys {sorted(SPEC_KEYS)}, got {sorted(data)}")
    stages = data["stages"]
    if not isinstance(stages, list) or len(stages) != 2:
        raise SpecError("a SPEC has exactly two stages")
    for k, stage in enumerate(stages):
        if set(stage) != set(STAGE_KEYS):
            raise SpecError(f"stage {k} has the keys {sorted(stage)}, it needs "
                            f"{sorted(STAGE_KEYS)}")
        if model_of(stage["surface"], stage["alpha_u"]) != stage["model"]:
            raise SpecError(f"stage {k}: model {stage['model']!r} does not match surface "
                            f"{stage['surface']!r} and alpha_u {stage['alpha_u']!r}")
        rol = stage["optimiser"].startswith("rol")
        if rol and (stage["hessian"] is not None or stage["tao_options"]):
            raise SpecError(f"stage {k}: a ROL stage takes no hessian and no TAO options")
        if not rol and stage["hessian"] is None:
            raise SpecError(f"stage {k}: a TAO stage needs its hessian choice")
    w1 = data["switch_work"]
    if not (isinstance(w1, (int, float)) and 0.0 < w1 < budget):
        raise SpecError(f"the switch work must be in (0, {budget}), got {w1!r}")
    return data


def load_spec(path, budget):
    return parse_spec(json.loads(Path(path).read_text()), budget)


def resident_memory_kb():
    """``(ru_maxrss in kB, current resident size in kB or None)``; the current size is
    read from ``/proc/self/statm`` (Linux only)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = int(peak // 1024) if sys.platform == "darwin" else int(peak)
    current = None
    try:
        import os
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        current = pages * os.sysconf("SC_PAGE_SIZE") // 1024
    except (OSError, ValueError, IndexError):
        pass
    return {"ru_maxrss_kb": peak, "rss_kb": current}


def array_md5(values):
    return hashlib.md5(np.ascontiguousarray(values, dtype=float).tobytes()).hexdigest()


def coordinates(problem):
    """The CG1 node coordinates of the control space, in dof order."""
    from firedrake import Function, SpatialCoordinate, VectorFunctionSpace
    mesh = problem.mesh
    X = Function(VectorFunctionSpace(mesh, "CG", 1)).interpolate(SpatialCoordinate(mesh))
    return np.array(X.dat.data_ro)


def transfer_control(values, old_coordinates, problem):
    """Put a control array of another problem on the tape of ``problem`` (no replay).

    Raises:
        RuntimeError: when the CG1 coordinates differ in any bit.
    """
    from firedrake import Function
    from pyadjoint import stop_annotating
    new = coordinates(problem)
    if new.shape != old_coordinates.shape or not np.array_equal(new, old_coordinates):
        raise RuntimeError("the CG1 node coordinates of the stage-2 problem differ from "
                           "those of stage 1; the control cannot be moved by dof array")
    with stop_annotating():
        m = Function(problem.Tic.function_space())
        m.dat.data[:] = values
        problem.control.update(m)
    return m


def stage_settings(stage, problem, record_settings):
    """The full settings block of one stage: what a single-run record holds at the top."""
    block = dict(record_settings(problem, stage))
    block.update(arm=stage["arm"], model=stage["model"], optimiser=stage["optimiser"],
                 initial_radius=stage["initial_radius"],
                 krylov_max_it=stage["krylov_max_it"], surface=stage["surface"],
                 alpha_u=stage["alpha_u"])
    return block


def run_two_stage(spec, build, run_kwargs, record_settings, output=None, metadata=None,
                  work_budget=0.0, max_it=5000, gradient_rtol=0.0):
    """Run the two stages of a SPEC.

    Args:
        spec: the parsed SPEC.
        build: ``build(stage) -> InverseProblem`` for one stage.
        run_kwargs: ``run_kwargs(stage, problem) -> dict`` of the optimiser arguments of a
            stage (the options of ``optimisers.run`` without the common ones).
        record_settings: ``record_settings(problem, stage) -> dict``, the settings of the
            stage as a single-run record writes them.
        output, metadata, work_budget, max_it, gradient_rtol: as for ``optimisers.run``.

    Returns:
        ``(recorder, problem)``: the recorder of the run and the stage-2 problem.
    """
    import stage_rule
    from firedrake import Function
    from pyadjoint import stop_annotating
    from optimisers import Recorder, run
    metadata = metadata if metadata is not None else {}
    stages = spec["stages"]
    problem = build(stages[0])
    recorder = Recorder(problem, output=output, metadata=metadata, work_budget=work_budget)
    recorder.attach()
    records = []
    settings = [stage_settings(stages[0], problem, record_settings)]
    metadata["stage_settings"] = settings
    metadata["switch_work"] = spec["switch_work"]
    recorder.final_diagnostics["stages"] = records
    for index, stage in enumerate(stages):
        final = index == 1
        if final:
            values = np.array(recorder.final_control.dat.data_ro, dtype=float)
            old_coordinates = coordinates(problem)
            with stop_annotating():
                error_before = float(problem.control_error(recorder.final_control))
            memory_before = resident_memory_kb()
            # Problem 1 is released: build_problem froze its tape objects (gc.freeze), and
            # cycles among frozen objects are never collected unless unfrozen first.
            recorder.problem = None
            recorder.final_control = None
            problem = None
            gc.unfreeze()
            gc.collect()
            t0 = time.perf_counter()
            problem = build(stage)
            taping_time = time.perf_counter() - t0
            m = transfer_control(values, old_coordinates, problem)
            recorder.rebind(problem)
            work_before = recorder.work()
            # The taping run of problem 2 is one forward run of the run's work.
            recorder.forward += 1
            settings.append(stage_settings(stage, problem, record_settings))
            metadata["switch"] = {
                "work_before": work_before, "work_after_taping": recorder.work(),
                "taping_forward": 1,
                "taping_time": taping_time, "control_md5_before": array_md5(values),
                "control_md5_after": array_md5(m.dat.data_ro),
                "control_error_before": error_before,
                "memory_before": memory_before, "memory_after": resident_memory_kb()}
        recorder.row_extra = {"stage": index, "model": stage["model"],
                              "optimiser": stage["optimiser"]}
        recorder.iteration_offset = (recorder.iterations[-1]["iteration"] + 1
                                     if recorder.iterations else 0)
        recorder.stop_reason = ""
        recorder.stage_reason = None
        start_work, start_rows = recorder.work(), len(recorder.iterations)
        counts = {"forward": recorder.forward, "adjoint": recorder.adjoint,
                  "hessian": recorder.hessian, "gn_hessian": recorder.gn_hessian}
        # Where the call times of this stage start: the rule prices each stage with the
        # times of its own model (the taping run has no entry in forward_times).
        times = {"forward": len(recorder.forward_times),
                 "gradient": len(recorder.gradient_times),
                 "hessian": len(recorder.hessian_times),
                 "gn_hessian": len(recorder.gn_hessian_times)}
        monitor = None if final else stage_rule.StageMonitor(
            stage_rule.kind_of(stage["optimiser"]), start_work,
            end_work=float(spec["switch_work"]), **stage_rule.LENGTH_LIMITS)
        run(problem, stage["optimiser"], recorder=recorder, stage_monitor=monitor,
            view_suffix=f"stage{index}", output=output, metadata=metadata,
            work_budget=work_budget, initial_radius=stage["initial_radius"], max_it=max_it,
            gradient_rtol=gradient_rtol, **run_kwargs(stage, problem))
        with stop_annotating():
            recorder.final_control = Function(problem.Tic.function_space()).assign(
                recorder.final_control)
        rows = recorder.iterations[start_rows:]
        records.append({"stage": index, "arm": stage["arm"], "model": stage["model"],
                        "optimiser": stage["optimiser"], "final": final,
                        "start_work": start_work, "end_work": recorder.work(),
                        "start_radius": stage["initial_radius"], "start_counts": counts,
                        "start_times": times, "rows": len(rows),
                        "reason": recorder.stage_reason or recorder.stop_reason})
        recorder.write()
        if not final and (recorder.over_budget()
                          or recorder.stop_reason.startswith("work budget")):
            # The budget ended stage 1: no stage 2 (a SPEC keeps W1 below the budget).
            break
    if not recorder.stop_reason:
        recorder.stop_reason = f"stage {records[-1]['stage']} ended: {records[-1]['reason']}"
    recorder.write()
    return recorder, problem
