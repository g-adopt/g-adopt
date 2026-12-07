"""Checks of part 5 of the box studies (NOTES/team/next-ideas/PLAN-5.md, revision 3, 12.2).

Usage (standard library):
    python check_part5.py records BASE --arms R-AL N-AL ... [--tiny] [--beta-json beta.json]
        [--reference N-L50=...] [--json checks.json]
    python check_part5.py length RECORD [--stall]                           (L1)
    python check_part5.py p1 PROBE.json --second S-T/second.json --first S-T-first/first.json
    python check_part5.py tiny-spec SPEC --switch-work W --out tiny-SPEC.json
    python check_part5.py strip-model FIRST.npz --out old-first.npz         (P3, numpy)
    python check_part5.py memory RECORD [--limit-gb 8]                     (L2, V3)

Usage (Firedrake, in the gate jobs on Gadi):
    python check_part5.py q1 TINY                    (J0 rescale of BQNKLS, with a negative control)
    python check_part5.py v2 TINY                    (J of the moved control on the stage-2 tape)
    python check_part5.py d2 TINY                    (the deflated Riesz map)
    python check_part5.py make-deflation TINY --out d1.npz       (gamma 0, for D1)
    python check_part5.py p2 TINY                    (first pass of model I independent of L)

Every check compares the same code path bitwise, or quantities whose difference is bounded
far below the threshold; none compares two Krylov paths beyond the first solve. Each prints
its values and exits with status 1 when it fails.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOX = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BOX))
import check_ideas as ci  # noqa: E402
import check_path as cp  # noqa: E402
import part5_rule as rule  # noqa: E402
import path_rule as pr  # noqa: E402
import stage_rule  # noqa: E402

SIGMA, L22 = pr.SIGMA, pr.L22
MEMORY_LIMIT_GB = 8.0
Q1_TOLERANCE = 1e-8
Q1_NEGATIVE = 1e-4
# The negative control needs a scale that differs from the current one; a scale of the
# update before within 10 percent of it is replaced by twice the current scale.
Q1_CLOSE = 0.1
RIESZ_TOLERANCE = 1e-10
V2_TOLERANCE = 1e-10
E_SWITCH_TOLERANCE = 1e-12
P1_TOLERANCE = 1e-8
FB_TOLERANCE = 1e-10
PROBE_E_TOLERANCE = 1e-10
# Steps that BNK takes in place of the quasi-Newton step; after them BQNK can reset its
# LMVM matrix (bnk.c, TaoBNKPerformLineSearch), and the replay of Q1 no longer applies.
FALLBACK_STEPS = ("BFGS", "Scaled gradient", "Gradient")


def load(path):
    with open(path) as f:
        return json.load(f)


_say = ci._say


# ---------------------------------------------------------------------------------
# Records (standard library)
# ---------------------------------------------------------------------------------

def tao_spec_of(spec):
    """The fields that ``check_path._check_tao`` and ``_check_rol`` read."""
    return {"family": spec["family"], "optimiser": spec["optimiser"],
            "krylov_max_it": spec["krylov_max_it"], "initial_radius": spec["initial_radius"],
            "hessian_choice": spec.get("hessian_choice"),
            "tao_options": spec.get("tao_options")}


def lateral_column_failures(record):
    rows = record.get("iterations") or []
    if any(rule.LATERAL not in row for row in rows):
        return [f"a row without the field {rule.LATERAL}"]
    if not rule.has_column(record):
        return [f"every {rule.LATERAL} is None"]
    return []


def metric_failures(spec, record):
    prior = record.get("prior") or {}
    if spec.get("L_h") is not None:
        planned = {"form_c_d": 2.0 / SIGMA ** 2, "form_c_h": 2.0 * spec["L_h"] ** 2 / SIGMA ** 2,
                   "form_c_v": 2.0 * spec["L_v"] ** 2 / SIGMA ** 2}
    else:
        planned = {"form_c_d": 2.0 / SIGMA ** 2, "form_c_s": 2.0 * spec["L"] ** 2 / SIGMA ** 2}
    out = []
    for key, value in planned.items():
        got = prior.get(key)
        wrong = got is None or (got != 0.0 if value == 0.0 else
                                pr.relative_difference(got, value) > 1e-12)
        if wrong:
            out.append(f"prior {key} {got!r}, planned {value!r} (to 1e-12)")
    return out


def q_failures(record):
    """Q2: every row increases ``forward`` by as much as ``adjoint`` (no extra objective
    call), every row with a new pair has ``j0_scale > 0``, and every row has
    ``fischer_burmeister_rel_diff`` below 1e-10 (the dual gradient that gamma is computed
    from belongs to the accepted iterate)."""
    out = []
    rows = record["iterations"]
    diffs = [r.get("fischer_burmeister_rel_diff") for r in rows]
    bad = [r["iteration"] for r, d in zip(rows, diffs) if d is None or not d < FB_TOLERANCE]
    if bad:
        out.append(f"rows with fischer_burmeister_rel_diff not below {FB_TOLERANCE:g}: "
                   f"{bad[:10]}")
    for a, b in zip(rows, rows[1:]):
        if b["forward"] - a["forward"] != b["adjoint"] - a["adjoint"]:
            out.append(f"row {b['iteration']}: forward +{b['forward'] - a['forward']}, "
                       f"adjoint +{b['adjoint'] - a['adjoint']}")
            break
    scales = [r.get("j0_scale") for r in rows if r.get("j0_scale") is not None]
    if not scales:
        out.append("no row holds a j0_scale")
    if any(not s > 0.0 for s in scales):
        out.append(f"a j0_scale that is not positive: {min(scales)!r}")
    return out


def two_stage_failures(record, info):
    """V1 on a two-stage record: the control moved bitwise, E across the switch, the
    taping run, the in-run work, one settings block per stage; the memory as a reading."""
    out = []
    switch = record.get("switch") or {}
    if switch.get("control_md5_before") != switch.get("control_md5_after") or \
            not switch.get("control_md5_before"):
        out.append("the stage-2 control is not the stage-1 control bitwise")
    rows = record["iterations"]
    first = next((r for r in rows if r.get("stage") == 1), None)
    if first is None:
        return out + ["no stage-2 row"]
    e = switch.get("control_error_before")
    if e is None or pr.relative_difference(first["control_error"], e) > E_SWITCH_TOLERANCE:
        out.append(f"E of the first stage-2 row {first['control_error']!r} against E of the "
                   f"stage-1 control {e!r} (1e-12)")
    if len(record.get("stage_settings") or []) != 2:
        out.append("not one settings block per stage")
    before, after = switch.get("memory_before") or {}, switch.get("memory_after") or {}
    info.append(f"resident memory before/after the switch: {before} / {after}")
    last = [r for r in rows if r.get("stage") == 0][-1]
    info.append(f"switch at work {last['work']:.2f}; in-run work {last['work']:.3f} -> "
                f"{first['work']:.3f}")
    return out


def check_run(arm, record, view, log, references=None, beta_json=None, tiny=False):
    """The checks of one part-5 run against its arm."""
    spec = rule.ARMS[arm]
    failures, info = [], []
    rows = record.get("iterations") or []
    if not rows:
        return {"failures": ["no iteration row"], "info": info}
    failures += [f"setting: {m}" for m in rule.validity(arm, record, references, beta_json,
                                                        tiny)]
    kind = pr.ur.end_kind(record.get("stop_reason"))
    info.append(f"stop reason {record.get('stop_reason')!r} ({kind}), {len(rows)} rows")
    if kind == "cut":
        failures.append("no stop reason: cut by the wall limit or a crash")
    if "final_control_error" not in record:
        failures.append("no final_control_error")
    deviation = max((max(g["wall_max_dev_bottom"], g["wall_max_dev_top"])
                     for g in record.get("gradients") or []), default=None)
    if deviation != 0.0:
        failures.append(f"largest wall deviation {deviation!r}, the walls are pinned")
    failures += lateral_column_failures(record)
    if record.get("peak_rss_kb") is None:
        failures.append("no peak_rss_kb in the record")
    else:
        info.append(f"peak memory {record['peak_rss_kb'] / 1e6:.2f} GB")
    if log is not None:
        petsc, tools = cp.unused_options(log)
        if petsc:
            failures.append(f"PETSc options left unused: {petsc}")
        tao_unused = [n for n in tools if "tao_" in n]
        if tao_unused:
            failures.append(f"TAO options left unused: {tao_unused}")
    else:
        info.append("no log: the unused-option checks did not run")
    for stage in record.get("stages") or []:
        info.append(f"stage {stage['stage']}: from work {stage.get('start_work')!r} to "
                    f"{stage.get('end_work')!r}, radius {stage.get('start_radius')!r}: "
                    f"{stage.get('reason')}")
    walls = {}
    if spec["kind"] == "two-stage":
        failures += two_stage_failures(record, info)
        first, second = spec["stages"]
        walls = ((record.get("stage_settings") or [{}])[-1].get("prior") or {}).get(
            "wall_treatment") or {}
        if first.startswith("R"):
            failures += cp._check_rol(tao_spec_of(rule.ir.ARMS[first]), log, info)
        failures += cp._check_tao(tao_spec_of(rule.ir.ARMS[second]), record, view,
                                  (walls.get("wall_nodes_bottom") or 0)
                                  + (walls.get("wall_nodes_top") or 0), tiny, info)
        return {"failures": failures, "info": info}
    failures += metric_failures(spec, record)
    walls = (record.get("prior") or {}).get("wall_treatment") or {}
    wall_count = (walls.get("wall_nodes_bottom") or 0) + (walls.get("wall_nodes_top") or 0)
    if spec["kind"] == "q":
        failures += q_failures(record)
    if spec["family"] == "R":
        failures += cp._check_rol(tao_spec_of(spec), log, info)
    else:
        failures += cp._check_tao(tao_spec_of(spec), record, view, wall_count, tiny, info)
        interior = [(s.get("active_lower") or 0) + (s.get("active_upper") or 0)
                    for s in cp.all_solves(record)]
        info.append(f"solves with interior nodes at a bound: {sum(1 for n in interior if n)} "
                    f"(largest {max(interior, default=0)})")
    return {"failures": failures, "info": info}


def check_records(base, arms, references=None, beta_json=None, tiny=False):
    out = {}
    for arm in arms:
        directory = Path(base) / arm
        if not (directory / "record.json").exists():
            out[arm] = {"failures": [f"no record in {directory}"], "info": []}
            continue
        record, view, log = cp.read_run(directory)
        out[arm] = check_run(arm, record, view, log, references, beta_json, tiny)
    return out


def check_length(record, stall=False):
    """L1: the stages of a tiny length run (the schedule of the record itself).

    Every row has beta 0.0, prior_term 0.0 and the L of its stage; each stage starts after
    the first row at or above the end work before it (with ``stall``: after the 6th
    accepted row of the stage, a row whose J is below the row before); every restart is
    one forward run and one gradient; the stage limits are written as null. A stage that
    the optimiser ended by its own test (a failed line search, for example; the stage
    reason names neither the end work nor the stall) moves on to the next stage, as
    ``continuation.run_continuation`` does; the check prints it and does not test its end.
    """
    schedule = record.get("schedule") or []
    ok = _say(stage_rule.is_length_schedule(schedule), "the schedule has beta 0 throughout",
              schedule, "length schedule")
    ok &= _say(record.get("stage_limits") == stage_rule.limits_record(stage_rule.LENGTH_LIMITS),
               "stage limits null", record.get("stage_limits"), "all null")
    rows = record["iterations"]
    bad = [r["iteration"] for r in rows
           if r.get("beta") != 0.0 or r.get("prior_term") != 0.0
           or r.get("stage") is None or r.get("prior_L") != schedule[r["stage"]]["L"]]
    ok &= _say(not bad, "rows with beta, prior_term or prior_L off their stage", bad, [])
    by_stage = {}
    for r in rows:
        by_stage.setdefault(r["stage"], []).append(r)
    stages = record.get("stages") or []
    reasons = {s["stage"]: s.get("reason") or "" for s in stages}
    for k, stage in enumerate(schedule[:-1]):
        mine = by_stage.get(k) or []
        if k + 1 not in by_stage:
            continue
        inner = [r for r in mine if (r.get("stage_iteration") or 0) >= 1]
        own = reasons.get(k, "")
        if "reached the end work" not in own and not own.startswith("J stalled"):
            print(f"info  stage {k} ended by the optimiser's own test: {own!r}")
            continue
        if stall:
            accepted = [b for a, b in zip(mine, mine[1:]) if b["J"] < a["J"]]
            ok &= _say(len(accepted) >= 6 and inner[-1] is accepted[5],
                       f"stage {k} ends at its 6th accepted row", len(accepted), ">= 6")
        else:
            end = stage["end_work"]
            fine = bool(inner) and inner[-1]["work"] >= end and all(
                r["work"] < end for r in inner[:-1])
            ok &= _say(fine, f"stage {k} ends at the first row at or above {end:g}",
                       [round(r["work"], 2) for r in inner[-2:]], end)
    for k in range(1, len(stages)):
        first = (by_stage.get(stages[k]["stage"]) or [None])[0]
        counts = stages[k]["start_counts"]
        restart = None if first is None else (first["forward"] - counts["forward"],
                                              first["adjoint"] - counts["adjoint"])
        ok &= _say(restart == (1, 1), f"stage {k} restart (forward, gradient)", restart, (1, 1))
    ok &= _say(bool(stages) and stages[-1].get("final"), "the last stage is the final one",
               len(stages), len(schedule))
    for k, stage in enumerate(stages):
        rows_k = by_stage.get(stage["stage"]) or []
        print(f"info  stage {k}: L {stage['L']:.4g}, rows {len(rows_k)}, work "
              f"{stage.get('start_work')!r} to {stage.get('end_work')!r}, planned end "
              f"{stage.get('end_work_planned')!r}, radius {stage.get('start_radius')!r}")
    return ok


def check_p1(probe, second, first):
    """P1: the probe of model T at the truth reproduces J of the first pass bitwise and the
    Ritz values of S-T (lambda_1 to 1e-8 relative; lambda_2, lambda_3 relative to lambda_1)."""
    ok = _say(probe["J"] == first["J"], "J of the probe against first.json (bitwise)",
              probe["J"], first["J"])
    lam, q = second["eigenvalues"], probe["rayleigh_quotients"]
    ok &= _say(abs(q[0] - lam[0]) / lam[0] <= P1_TOLERANCE, "RQ_1 against lambda_1",
               abs(q[0] - lam[0]) / lam[0], P1_TOLERANCE)
    for i in (1, 2):
        ok &= _say(abs(q[i] - lam[i]) / lam[0] <= P1_TOLERANCE,
                   f"RQ_{i + 1} against lambda_{i + 1}, relative to lambda_1",
                   abs(q[i] - lam[i]) / lam[0], P1_TOLERANCE)
    return ok


def check_probe_control(probe, record):
    """The tiny probe at a saved control: E of the loaded control equals the record's
    final control error (the saved control is the tape value at the end, put on the
    probe's mesh by its coordinates)."""
    e, final = probe.get("control_error"), record.get("final_control_error")
    ok = _say(e is not None and final is not None
              and pr.relative_difference(e, final) <= PROBE_E_TOLERANCE,
              "probe --point control: E of the loaded control against final_control_error",
              (e, final), PROBE_E_TOLERANCE)
    ok &= _say(str(probe.get("point", "")).startswith("control:"), "probe point is a control",
               probe.get("point"), "control:<file>")
    return ok


def tiny_spec(spec_path, switch_work, out, stage2_cap=None):
    """A copy of a SPEC with another switch work and, with ``stage2_cap``, another Krylov
    cap of stage 2 (the tiny and 64-cell gate runs; gate V3 keeps the stage-2 iterations
    short this way and compares only stage-1 rows)."""
    data = load(spec_path)
    data["switch_work"] = float(switch_work)
    if stage2_cap is not None:
        data["stages"][1]["krylov_max_it"] = int(stage2_cap)
    Path(out).write_text(json.dumps(data, indent=1))
    return data


def strip_model(npz, out):
    """A first pass without the model fields (the format of every part-1 file)."""
    import numpy as np
    data = dict(np.load(npz))
    data.pop("surface", None)
    data.pop("alpha_u", None)
    np.savez(out, **data)


def check_memory(record, limit_gb=MEMORY_LIMIT_GB):
    """L2 and V3: the peak memory below the limit; the peak at the end of each stage is
    printed (a reading)."""
    peaks = {}
    for row in record["iterations"]:
        if row.get("peak_rss_kb") is not None:
            peaks[row.get("stage", 0)] = row["peak_rss_kb"]
    first = next(iter(peaks.values()), None)
    for stage, kb in peaks.items():
        print(f"info  stage {stage}: peak {kb / 1e6:.3f} GB, over stage 0 "
              f"{kb / first:.4f}" if first else f"info  stage {stage}: {kb}")
    switch = record.get("switch") or {}
    if switch:
        print(f"info  resident memory before the switch {switch.get('memory_before')}, after "
              f"{switch.get('memory_after')}")
    peak = record.get("peak_rss_kb")
    return _say(peak is not None and peak / 1e6 < limit_gb, "peak memory (GB)",
                None if peak is None else peak / 1e6, limit_gb)


# ---------------------------------------------------------------------------------
# Firedrake checks
# ---------------------------------------------------------------------------------

def _build(state, window, **kwargs):
    return ci._build(state, window, **kwargs)


Q_OPTIONS = {"tao_bnk_ksp_max_it": 20, "tao_bnk_imax": "0", "tao_bnk_pmax": "0",
             "tao_bqnk_mat_type": "lmvmbfgs", "tao_bqnk_mat_lmvm_hist_size": "10",
             "tao_bqnk_mat_lmvm_scale_type": "none"}


def _fresh_lmvm(problem, B, history, scale):
    """A new LMVM BFGS matrix (memory 10, no rescale) with ``J0 = scale A`` and the updates
    ``history`` replayed in order."""
    from petsc4py import PETSc
    from pyadjoint.optimization.tao_solver import RieszMapMat
    import optimisers
    comm = B.getComm()
    sizes = B.getSizes()
    M = PETSc.Mat().create(comm=comm)
    M.setSizes(sizes)
    M.setType(PETSc.Mat.Type.LMVMBFGS)
    options = PETSc.Options()
    options.setValue("q1fresh_mat_lmvm_hist_size", 10)
    options.setValue("q1fresh_mat_lmvm_scale_type", "none")
    M.setOptionsPrefix("q1fresh_")
    M.setFromOptions()
    M.setUp()
    context = optimisers.InnerProductMatCtx(problem)
    context.scale = scale
    J0 = PETSc.Mat().createPython(sizes, context, comm=comm)
    J0.setOption(PETSc.Mat.Option.SYMMETRIC, True)
    J0.setUp()
    Minv = RieszMapMat(problem.reduced_functional.controls, comm=comm)

    class RieszPC:
        def apply(self, pc, x, y):
            Minv.mult(x, y)
            y.scale(1.0 / scale)
    pc = PETSc.PC().createPython(RieszPC(), comm=comm)
    pc.setOperators(J0)
    pc.setUp()
    ksp = PETSc.KSP().create(comm=comm)
    ksp.setType(PETSc.KSP.Type.PREONLY)
    ksp.setOperators(J0)
    ksp.setPC(pc)
    ksp.setTolerances(rtol=0.0, atol=0.0, divtol=None, max_it=1)
    ksp.setUp()
    M.setLMVMJ0(J0)
    M.setLMVMJ0KSP(ksp)
    x, f = B.createVecRight(), B.createVecRight()
    for xs, gs in history:
        x.array[:] = xs
        f.array[:] = gs
        M.updateLMVM(x, f)
    return M, (J0, Minv, pc, ksp, context)


def q1(state, window=5, iterations=12):
    """Q1: ``B^-1 v`` of the run's LMVM matrix with the rescaled J0 against a fresh LMVM
    matrix with the same updates and ``J0 = gamma A``; a negative control with the scale of
    the update before must differ by more than 1e-4."""
    import numpy as np
    import optimisers
    problem = _build(state, window, prior_L=L22)
    result = {}

    def after(tao, j0_refs, rescale):
        from recording import tao_view_text
        steps = cp.parse_tao_view(tao_view_text(tao) or "")["steps"]
        result["steps"] = steps
        B = tao.getLMVMMat()
        history = rescale.history
        # BQNK adds (x_k, g_k) at the start of iteration k + 1, so after the last monitor
        # call the matrix holds every entry but the last.
        updates = history[:-1]
        scale = j0_refs[0].getPythonContext().scale
        scales = [s for s in rescale.scales if s is not None]
        previous = scales[-2] if len(scales) > 1 else 1.0
        negative = previous if abs(previous / scale - 1.0) >= Q1_CLOSE else 2.0 * scale
        rng = np.random.default_rng(12)
        v = B.createVecRight()
        v.array[:] = rng.standard_normal(v.getLocalSize())
        out_run = B.createVecLeft()
        B.solve(v, out_run)
        values = {}
        for label, gamma in (("same", scale), ("negative", negative)):
            M, refs = _fresh_lmvm(problem, B, updates, gamma)
            out = M.createVecLeft()
            M.solve(v, out)
            values[label] = float(np.linalg.norm(out.array - out_run.array)
                                  / np.linalg.norm(out_run.array))
            del refs
        result.update(values, scale=scale, negative_scale=negative, updates=len(updates),
                      scales=len(scales))
    optimisers.run_tao(problem, "tao-bqnkls", max_it=iterations, initial_radius=0.2,
                       extra_options=dict(Q_OPTIONS), j0_rescale=True, after_solve=after)
    print(f"info  scale {result['scale']!r}, negative-control scale "
          f"{result['negative_scale']!r}, {result['updates']} updates, {result['scales']} "
          f"scales set; step counts of the view {result['steps']}")
    fallback = {k: result["steps"].get(k, 0) for k in FALLBACK_STEPS
                if result["steps"].get(k, 0)}
    if fallback:
        # BNK took a step in place of the quasi-Newton step, after which BQNK can reset
        # its matrix: the replay into a fresh matrix no longer holds the same pairs, so the
        # comparison cannot fail correct code only if it is not read.
        print(f"info  Q1 not evaluable: fallback steps {fallback} (the LMVM matrix can be "
              f"reset); differences {result['same']!r}, {result['negative']!r}")
        return _say(result["scales"] >= 2, "Q1 scales set during the run", result["scales"],
                    ">= 2")
    ok = _say(result["scales"] >= 2, "Q1 scales set during the run", result["scales"], ">= 2")
    ok &= _say(result["same"] < Q1_TOLERANCE, "Q1 B^-1 v against the fresh matrix",
               result["same"], Q1_TOLERANCE)
    ok &= _say(result["negative"] > Q1_NEGATIVE, "Q1 negative control differs",
               result["negative"], Q1_NEGATIVE)
    return ok


def v2(state, window=5):
    """V2: J of the stage-2 problem (TU) at a control moved from a stage-1 problem (I)
    against an off-tape TU forward run at that control."""
    import gc
    from firedrake import Function, assemble
    from pyadjoint import stop_annotating
    from problem import _dx, forward_steps
    import two_stage
    first = _build(state, window, prior_L=0.0, surface="imposed")
    with stop_annotating():
        m = Function(first.Tic.function_space()).assign(
            first.control.tape_value() + 0.01 * ci._interior_direction(first))
        values = m.dat.data_ro.copy()
    coordinates = two_stage.coordinates(first)
    first = m = None
    gc.unfreeze()
    gc.collect()
    problem = _build(state, window, alpha_u=0.1)
    moved = two_stage.transfer_control(values, coordinates, problem)
    model = problem.forward_model
    with stop_annotating():
        j_tape = float(problem.reduced_functional(moved))
        terms = []
        model["T"].project(moved, bcs=model["energy_solver"].strong_bcs)
        forward_steps(model, range(model["initial_timestep"], model["steps"]), terms)
        j_off = float(assemble((model["T"] - problem.Tobs) ** 2 * _dx))
        j_off += problem.velocity_weight * sum(float(t) for t in terms)
    ok = _say(pr.relative_difference(j_tape, j_off) < V2_TOLERANCE,
              "V2 J of the stage-2 tape at the moved control against an off-tape TU run",
              pr.relative_difference(j_tape, j_off), V2_TOLERANCE)
    ok &= _say(bool((moved.dat.data_ro == values).all()), "V2 moved control bitwise",
               True, True)
    return ok


def d2(state, window=5):
    """D2: ``dot(riesz(r), y) = r(y)`` for the deflated metric, and its Riesz map against a
    dense solve of ``A'`` on the free nodes, for gamma 0, 1, 142 and 1e4."""
    import numpy as np
    from firedrake import Cofunction, TestFunction, TrialFunction, action, assemble
    import deflated
    problem = _build(state, window, prior_L=0.0)
    base = problem.inner_product
    space = problem.Tic.function_space()
    free = ci._free_mask(problem)
    rng = np.random.default_rng(21)
    w = ci._interior_direction(problem, seed=4)
    w.assign(w / np.sqrt(base.dot(w, w)))
    A = assemble(base.form(TrialFunction(space), TestFunction(space))).petscmat
    A = A.convert("dense").getDenseArray()[np.ix_(free, free)]
    ok = True
    for gamma in (0.0, 1.0, 142.0, 1e4):
        ip = deflated.DeflatedInnerProduct(base, w, gamma)
        r = Cofunction(space.dual())
        r.dat.data[:] = rng.standard_normal(r.dat.data.shape)
        r.dat.data[~free] = 0.0
        y = ci._interior_direction(problem, seed=int(gamma) % 97 + 5)
        x = ip.riesz_map(r)
        lhs, rhs = ip.dot(x, y), float(assemble(action(r, y)))
        scale = np.sqrt(abs(ip.dot(x, x)) * abs(ip.dot(y, y)))
        ok &= _say(abs(lhs - rhs) <= RIESZ_TOLERANCE * scale,
                   f"D2 gamma {gamma:g}: dot(riesz(r), y) against r(y)", abs(lhs - rhs) / scale,
                   RIESZ_TOLERANCE)
        a0w = A @ w.dat.data_ro[free]
        dense = np.linalg.solve(A + gamma * np.outer(a0w, a0w), r.dat.data_ro[free])
        got = x.dat.data_ro[free]
        d = float(np.linalg.norm(got - dense) / np.linalg.norm(dense))
        ok &= _say(d <= RIESZ_TOLERANCE and not np.any(x.dat.data_ro[~free]),
                   f"D2 gamma {gamma:g}: Riesz map against a dense solve, walls zero", d,
                   RIESZ_TOLERANCE)
    return ok


def make_deflation(state, out, gamma=0.0, window=5):
    """A deflation file for the tiny state: an interior w with ``a_0(w, w) = 1`` and the
    given gamma, with the json that ``inverse.py --deflate`` checks (gate D1)."""
    import numpy as np
    import deflated
    import spectrum
    problem = _build(state, window, prior_L=0.0)
    w = ci._interior_direction(problem, seed=9)
    w.assign(w / np.sqrt(problem.inner_product.dot(w, w)))
    np.savez(out, w=np.array(w.dat.data_ro), gamma=float(gamma))
    meta = {"coordinates_md5": spectrum.coordinates_md5(problem), "point": deflated.POINT,
            "L": deflated.LENGTH, "model": "T", "gamma": float(gamma),
            "normalisation": problem.inner_product.dot(w, w), "second": None}
    deflated.json_path(out).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return True


def p2(state, window=5, directions=4):
    """P2: ``H_GN Omega`` of the imposed model at L 0 and L 0.5 is bitwise equal."""
    import numpy as np
    from pyadjoint import stop_annotating
    import randomised_eig as reig
    import spectrum as sp
    out = []
    omega = None
    for length in (0.0, 0.5):
        problem = _build(state, window, prior_L=length, surface="imposed")
        with stop_annotating():
            problem.reduced_functional(problem.control.tape_value())
            ops = sp.Operators(problem)
            n = problem.Tic.function_space().dim()
            if omega is None:
                omega = ops.binv(reig.gaussian_duals(n, directions, sp.SEED,
                                                     fixed=sp.walls(problem)))
            out.append(ops.products(omega, sp.gauss_newton_product(problem)))
    return _say(np.array_equal(out[0], out[1]), "P2 imposed H_GN Omega equal at L 0 and 0.5",
                bool(np.array_equal(out[0], out[1])), True)


# ---------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------

def parse_named(items):
    out = {}
    for text in items:
        name, sep, path = text.partition("=")
        if not sep:
            raise SystemExit(f"expected NAME=PATH, got {text!r}")
        out[name] = load(path)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command")
    r = sub.add_parser("records")
    r.add_argument("base")
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--tiny", action="store_true")
    r.add_argument("--beta-json", default=None)
    r.add_argument("--reference", action="append", default=[], metavar="NAME=PATH")
    r.add_argument("--json", default=None)
    q = sub.add_parser("length")
    q.add_argument("record")
    q.add_argument("--stall", action="store_true")
    q = sub.add_parser("p1")
    q.add_argument("probe")
    q.add_argument("--second", required=True)
    q.add_argument("--first", required=True)
    q = sub.add_parser("probe-control")
    q.add_argument("probe")
    q.add_argument("--record", required=True)
    q = sub.add_parser("tiny-spec")
    q.add_argument("spec")
    q.add_argument("--switch-work", type=float, required=True)
    q.add_argument("--stage2-cap", type=int, default=None)
    q.add_argument("--out", required=True)
    q = sub.add_parser("strip-model")
    q.add_argument("npz")
    q.add_argument("--out", required=True)
    q = sub.add_parser("memory")
    q.add_argument("record")
    q.add_argument("--limit-gb", type=float, default=MEMORY_LIMIT_GB)
    for name in ("q1", "v2", "d2", "p2"):
        q = sub.add_parser(name)
        q.add_argument("state")
    q = sub.add_parser("make-deflation")
    q.add_argument("state")
    q.add_argument("--out", required=True)
    q.add_argument("--gamma", type=float, default=0.0)
    args = p.parse_args(argv)
    if args.command is None:
        p.error("a command is needed")
    if args.command == "records":
        beta_json = load(args.beta_json) if args.beta_json else None
        result = check_records(args.base, args.arms, parse_named(args.reference), beta_json,
                               args.tiny)
        bad = 0
        for arm, entry in result.items():
            print(f"{arm}: {'PASS' if not entry['failures'] else 'FAIL'}")
            for line in entry["info"]:
                print(f"   {line}")
            for line in entry["failures"]:
                print(f"   FAIL {line}")
            bad += bool(entry["failures"])
        if args.json:
            Path(args.json).write_text(json.dumps(result, indent=1))
        return 1 if bad else 0
    if args.command == "length":
        return 0 if check_length(load(args.record), args.stall) else 1
    if args.command == "p1":
        return 0 if check_p1(load(args.probe), load(args.second), load(args.first)) else 1
    if args.command == "probe-control":
        return 0 if check_probe_control(load(args.probe), load(args.record)) else 1
    if args.command == "tiny-spec":
        tiny_spec(args.spec, args.switch_work, args.out, args.stage2_cap)
        return 0
    if args.command == "strip-model":
        strip_model(args.npz, args.out)
        return 0
    if args.command == "memory":
        return 0 if check_memory(load(args.record), args.limit_gb) else 1
    if args.command == "make-deflation":
        return 0 if make_deflation(args.state, args.out, args.gamma) else 1
    function = {"q1": q1, "v2": v2, "d2": d2, "p2": p2}[args.command]
    return 0 if function(args.state) else 1


if __name__ == "__main__":
    sys.exit(main())
