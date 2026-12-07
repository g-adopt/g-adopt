"""Checks of the second box study (NOTES/team/next-ideas/PLAN.md, revision 2).

Usage (standard library):
    python check_ideas.py records BASE --part 2 [--arms ...] [--tiny]
        [--beta-json beta.json] [--json checks.json]
    python check_ideas.py node RUN_DIR
    python check_ideas.py compare-tolerance A.json B.json [--tolerances 1e-8 1e-6 1e-4]
    python check_ideas.py stages RECORD --expect iterations [--kind tao]
    python check_ideas.py rejected RECORD [RECORD ...]
    python check_ideas.py memory-stages RECORD

Usage (Firedrake, in the gate jobs on Gadi):
    python check_ideas.py dense-spectrum TINY --json tol.json        (S1)
    python check_ideas.py first-pass-L TINY                          (S2)
    python check_ideas.py wrapper TINY                               (W1)
    python check_ideas.py rol-wrapper-gradient TINY                  (W3b)
    python check_ideas.py t-run STATE --t-record T-GN-R/record.json  (W2)
    python check_ideas.py m0 STATE                                   (W5)
    python check_ideas.py aniso TINY                                 (A1 to A3)
    python check_ideas.py twin STATE                                 (V1)
    python check_ideas.py replay TINY                                (V2, R4)
    python check_ideas.py share STATE                                (V3)
    python check_ideas.py lateral STATE                              (W8)

``records`` applies ``ideas_rule.validity`` and reads what each run used, with the
checks of ``check_path.py`` (the view after the run, every Krylov solve, the ROL table,
the unused options) and the metric the problem built. Each Firedrake check prints its
values and exits with status 1 when it fails; the thresholds are in the plan.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOX = HERE.parent
sys.path.insert(0, str(HERE))
import check_path as cp  # noqa: E402
import ideas_rule as ir  # noqa: E402
import path_rule as pr  # noqa: E402

SIGMA, L22 = pr.SIGMA, pr.L22


def load(path):
    with open(path) as f:
        return json.load(f)


def _say(ok, name, value, threshold):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value!r} (threshold {threshold!r})")
    return bool(ok)


# ---------------------------------------------------------------------------------
# Records (standard library)
# ---------------------------------------------------------------------------------

def metric_failures(arm, record, spec=None):
    """The coefficients of the metric that the problem built, against the arm."""
    spec = ir.ARMS[arm] if spec is None else spec
    prior = record.get("prior") or {}
    if spec["L_h"] is not None:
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
            out.append(f"prior {key} {got!r}, planned {value!r}")
    return out


def check_run(arm, record, view, log, beta_json=None, tiny=False, spec=None):
    """The checks of one run of the second box study against its arm.

    ``spec`` replaces ``ir.ARMS[arm]`` (part-5 arms in the form of ``ir.ARMS``).
    """
    spec = ir.ARMS[arm] if spec is None else spec
    failures, info = [], []
    rows = record.get("iterations") or []
    if not rows:
        return {"failures": ["no iteration row"], "info": info}
    failures += [f"setting: {m}" for m in ir.validity(arm, record, beta_json, tiny, spec)]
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
    failures += metric_failures(arm, record, spec)
    # Only the part-2 records come from the code of DECISIONS item 34; parts 3 and 4
    # ran before it and hold no lateral error.
    if spec["part"] == 2 and not ir.has_lateral(record):
        failures.append(f"a row without {ir.LATERAL} (DECISIONS item 34)")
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
    stages = record.get("stages")
    if spec["reg"] is not None and spec["reg"]["schedule"]:
        if not stages:
            failures.append("a continuation arm without a stages record")
        else:
            info.append("stages: " + "; ".join(_stage_text(s) for s in stages))
            if not stages[-1].get("final") and kind != "cut":
                failures.append("the run ended before its stage with beta = 0")
    walls = (record.get("prior") or {}).get("wall_treatment") or {}
    wall_count = (walls.get("wall_nodes_bottom") or 0) + (walls.get("wall_nodes_top") or 0)
    tao_spec = {"family": spec["family"], "optimiser": spec["optimiser"],
                "krylov_max_it": spec["krylov_max_it"],
                "initial_radius": spec["initial_radius"],
                "hessian_choice": spec["hessian_choice"],
                "tao_options": spec["tao_options"]}
    if spec["family"] == "R":
        failures += cp._check_rol(tao_spec, log, info)
    else:
        failures += cp._check_tao(tao_spec, record, view, wall_count, tiny, info)
        solves = cp.all_solves(record)
        interior = [s.get("active_lower", 0) + s.get("active_upper", 0) for s in solves]
        info.append(f"solves with interior nodes at a bound: "
                    f"{sum(1 for n in interior if n)} (largest {max(interior, default=0)})")
    return {"failures": failures, "info": info}


def _stage_text(stage):
    start = "skipped" if stage.get("skipped") else f"from work {stage['start_work']:.0f}"
    return (f"{stage['stage']} beta {stage['beta']:.4g} L {stage['L']:.4g} {start}: "
            f"{stage['reason']}")


def check_records(base, arms, beta_json=None, tiny=False):
    out = {}
    for arm in arms:
        directory = Path(base) / arm
        if not (directory / "record.json").exists():
            out[arm] = {"failures": [f"no record in {directory}"], "info": []}
            continue
        record, view, log = cp.read_run(directory)
        out[arm] = check_run(arm, record, view, log, beta_json, tiny)
    return out


# W2b tolerances by row. The two objectives agree to round-off; in row 2 a 21-product
# CG solve that has lost orthogonality (repeated Ritz values 1.296e5 and 4368) grows the
# round-off of 1e-16 to 1e-5 in the step, and the line search passes it to J (gate
# 186106914: J 1.0e-5, E 1.2e-6; REVIEW-IMPL.md round 4).
W2B_TOLERANCES = (1e-8, 1e-6, 1e-4)


def compare_tolerance(a, b, tolerances=W2B_TOLERANCES, keys=("J", "control_error")):
    """W2b: E and J of row i of two records to ``tolerances[i]``, and the same path.

    The same path: in every compared row both records hold the same Krylov solves, with
    equal iteration counts and stop reasons.
    """
    ok = True
    rows = len(tolerances)
    for i, (ra, rb) in enumerate(zip(a["iterations"][:rows], b["iterations"][:rows])):
        for key in keys:
            d = pr.relative_difference(ra[key], rb[key])
            ok &= _say(d <= tolerances[i], f"row {i} {key} relative difference", d,
                       tolerances[i])
        solves = [[(s.get("iterations"), s.get("reason_name"))
                   for s in r.get("krylov_solves") or []] for r in (ra, rb)]
        ok &= _say(solves[0] == solves[1], f"row {i} Krylov iterations and stop reasons",
                   solves, "equal")
    common = min(len(a["iterations"]), len(b["iterations"]))
    if common < rows:
        ok &= _say(False, "rows in both records", common, rows)
    return ok


STAGE_REASONS = {"W0": "reaches W0", "iterations": "iterations, the stage limit",
                 "fall": "convergence measure fell", "work": "work units in the stage",
                 "skipped": "skipped"}


def check_stages(record, expect, kind="tao"):
    """W4: the stages of a tiny continuation record.

    Every regularised stage ends by the expected reason (or is skipped after W0), the
    first row of every stage after the first comes after exactly one forward run and
    one gradient (the restart), each row carries the beta of its stage, the rows of the
    stage with beta = 0 have no prior term, and the last stage is the final one.
    """
    stages = record.get("stages") or []
    ok = _say(bool(stages) and stages[-1].get("final"), "the last stage has beta = 0",
              stages[-1].get("final") if stages else None, True)
    rows = record["iterations"]
    for s in stages:
        if s.get("final"):
            continue
        reason = s["reason"]
        wanted = STAGE_REASONS[expect]
        ok &= _say(wanted in reason or reason.startswith("skipped"),
                   f"stage {s['stage']} reason", reason, wanted)
    by_stage = {}
    for row in rows:
        by_stage.setdefault(row.get("stage"), []).append(row)
    for s in stages:
        if s.get("skipped"):
            continue
        first = by_stage.get(s["stage"], [None])[0]
        if first is None:
            ok &= _say(False, f"stage {s['stage']} has rows", 0, ">= 1")
            continue
        counts = s["start_counts"]
        restart = (first["forward"] - counts["forward"], first["adjoint"] - counts["adjoint"])
        ok &= _say(restart == (1, 1), f"stage {s['stage']} restart (forward, gradient)",
                   restart, (1, 1))
        betas = {row.get("beta") for row in by_stage[s["stage"]]}
        ok &= _say(betas == {s["beta"]}, f"stage {s['stage']} beta of its rows", betas,
                   s["beta"])
    final_rows = [r for r in rows if r.get("beta") == 0.0]
    prior = max((abs(r.get("prior_term") or 0.0) for r in final_rows), default=None)
    ok &= _say(prior == 0.0, "prior term in the stage with beta = 0", prior, 0.0)
    exact = max((pr.relative_difference(r["misfit_term"], r["J"]) for r in final_rows),
                default=None)
    ok &= _say(exact is not None and exact <= 1e-12,
               "J equals the misfit in the stage with beta = 0", exact, 1e-12)
    for s in stages:
        lengths = {row.get("prior_L") for row in by_stage.get(s["stage"], [])}
        if lengths:
            ok &= _say(lengths == {s["L"]}, f"stage {s['stage']} L of its rows", lengths,
                       s["L"])
    return ok


def check_rejected(*records):
    """W3a: at least one rejected ROL step (a forward run with no gradient after it) in
    any of the records."""
    grew = False
    for record in records:
        rows = record["iterations"]
        gaps = [r["forward"] - r["adjoint"] for r in rows]
        grew |= any(b > a for a, b in zip(gaps, gaps[1:]))
    return _say(grew, "forward - adjoint grows at some row (a rejected step)", grew, True)


def check_memory_stages(record, factor=1.1):
    """W7: the peak memory at the end of the run against the end of stage 0."""
    rows = record["iterations"]
    stage0 = [r for r in rows if r.get("stage") == 0]
    if not stage0 or len(stage0) == len(rows):
        return _say(False, "rows after stage 0", len(rows) - len(stage0), ">= 1")
    a, b = stage0[-1]["peak_rss_kb"], rows[-1]["peak_rss_kb"]
    return _say(b <= factor * a, "peak memory after the last stage over stage 0", b / a, factor)


# ---------------------------------------------------------------------------------
# Firedrake checks
# ---------------------------------------------------------------------------------

def _box():
    sys.path.insert(0, str(BOX))


def _build(state, window, **kwargs):
    _box()
    from problem import build_problem
    options = dict(window=window, alpha_d=0.0, alpha_s=0.0, inner_product="regularisation",
                   initial_guess="observed", prior_sigma=SIGMA, wall_treatment="pinned",
                   prior_wall_bc="dirichlet")
    if "prior_L_h" not in kwargs:
        options["prior_L"] = L22
    options.update(kwargs)
    return build_problem(state, **options)


def _interior_direction(problem, seed=7):
    import numpy as np
    from firedrake import Function
    h = Function(problem.Tic.function_space())
    h.dat.data[:] = np.random.default_rng(seed).standard_normal(h.dat.data.shape)
    for bc in problem.wall_value_bcs:
        h.dat.data[bc.nodes] = 0.0
    return h


def dense_spectrum(state, window=5, directions=30, out=None):
    """S1: the randomised method against a dense generalised eigensolve (tiny state).

    (a) With every interior direction the method gives every eigenvalue to 1e-8.
    (b) With ``directions`` smooth test vectors, for each tolerance of ``TOLS`` every
    index up to ``k_res(tol)`` has a true relative error below 0.1 and a Ritz value at
    or below the true one. (c) ``tol.json`` gets the largest tolerance for which (b)
    holds (the review, R3).
    """
    import numpy as np
    import scipy.linalg
    from pyadjoint import stop_annotating
    import randomised_eig as reig
    import spectrum as sp
    problem = _build(state, window)
    walls = sp.walls(problem)
    n = problem.Tic.function_space().dim()
    free = np.setdiff1d(np.arange(n), walls)
    ops = sp.Operators(problem)
    with stop_annotating():
        problem.reduced_functional(problem.control.tape_value())
        product = sp.gauss_newton_product(problem)
        E = np.zeros((n, len(free)))
        E[free, np.arange(len(free))] = 1.0
        H = ops.products(E, product)[free, :]
        A = ops.b(E)[free, :]
        truth = np.sort(scipy.linalg.eigh(0.5 * (H + H.T), 0.5 * (A + A.T),
                                          eigvals_only=True))[::-1]
        ok = True
        G = reig.gaussian_duals(n, len(free), sp.SEED, fixed=walls)
        full = reig.double_pass(ops.products(ops.binv(G), product), ops.binv, ops.b,
                                lambda X: ops.products(X, product))
        # A very small eigenvalue cannot fail the relative test.
        scale = np.maximum(np.abs(truth), 1e-6 * truth[0])
        err = np.max(np.abs(full["eigenvalues"] - truth) / scale)
        ok &= _say(err < 1e-8, "S1a full-rank eigenvalues, largest relative error", err, 1e-8)
        G = reig.gaussian_duals(n, directions, sp.SEED, fixed=walls)
        part = reig.double_pass(ops.products(ops.binv(G), product), ops.binv, ops.b,
                                lambda X: ops.products(X, product))
    good = []
    for tol in TOLS:
        k = reig.resolved_count(part["rho"], tol)
        ritz = part["eigenvalues"][:k]
        accurate = bool(np.all(np.abs(ritz - truth[:k]) / truth[:k] < 0.1))
        below = bool(np.all(ritz <= truth[:k] * (1 + 1e-10)))
        print(f"tol {tol}: k_res {k}, within 0.1 {accurate}, below the truth {below}")
        if accurate and below and k > 0:
            good.append(tol)
    ok &= _say(bool(good), "S1b a tolerance with accurate resolved indices", good, TOLS)
    tol = max(good) if good else None
    if out:
        Path(out).write_text(json.dumps({"tol": tol, "tested": list(TOLS), "accepted": good,
                                         "truth_top": truth[:20].tolist(),
                                         "ritz_top": part["eigenvalues"][:20].tolist(),
                                         "rho_top": part["rho"][:20].tolist()}, indent=1))
    return ok


TOLS = (0.05, 0.1, 0.2, 0.3)


def first_pass_independent_of_l(state, window=5, directions=4):
    """S2: ``H_GN Omega`` of problems built at L 0 and L 0.5 is bitwise equal."""
    import numpy as np
    from pyadjoint import stop_annotating
    import randomised_eig as reig
    import spectrum as sp
    out = []
    for length in (0.0, 0.5):
        problem = _build(state, window, prior_L=length)
        with stop_annotating():
            problem.reduced_functional(problem.control.tape_value())
            ops = sp.Operators(problem)
            n = problem.Tic.function_space().dim()
            # The same Omega for both: smooth vectors of the metric of the first problem.
            if not out:
                omega = ops.binv(reig.gaussian_duals(n, directions, sp.SEED, fixed=sp.walls(problem)))
            out.append(ops.products(omega, sp.gauss_newton_product(problem)))
    return _say(np.array_equal(out[0], out[1]), "S2 H_GN Omega equal at L 0 and 0.5",
                bool(np.array_equal(out[0], out[1])), True)


def wrapper_checks(state, window=5):
    """W1: Taylor tests of the wrapper, and Gauss-Newton plus the term at zero residual."""
    _box()
    import gn_checks
    from firedrake import Function
    from pyadjoint import stop_annotating, taylor_to_dict
    from gauss_newton import GaussNewtonOperator, expected_term_count_box
    ok = True
    for label, kwargs in (("term with the control metric",
                           dict(regularised=True, reg_beta=10.0, prior_mean="observed-average")),
                          ("term with its own metric (R-L2-B)",
                           dict(prior_L=0.0, regularised=True, reg_beta=10.0,
                                prior_mean="observed-average", reg_L=L22))):
        problem = _build(state, window, **kwargs)
        rf = problem.reduced_functional
        with stop_annotating():
            m = Function(problem.Tic.function_space()).assign(problem.control.tape_value())
            h = _interior_direction(problem)
            h.assign(0.01 * h)
            rates = taylor_to_dict(rf, m, h)
        r1, r2 = min(rates["R1"]["Rate"]), min(rates["R2"]["Rate"])
        ok &= _say(r1 > 1.95, f"W1 {label}: first-order Taylor rate", r1, 1.95)
        ok &= _say(r2 > 2.9, f"W1 {label}: second-order Taylor rate", r2, 2.9)
    # Gauss-Newton plus the term against the full Hessian plus the term at zero residual.
    problem = _build(state, window, regularised=True, reg_beta=10.0,
                     prior_mean="observed-average")
    with stop_annotating():
        problem.reduced_functional(problem.control.tape_value())
        gn_checks.zero_residual_box(_TapedView(problem))
        rf = problem.reduced_functional
        rf(problem.control.tape_value())
        rf.derivative()
        v = _interior_direction(problem, seed=3)
        full = gn_checks.cofunction_copy(rf.hessian(v))
        operator = GaussNewtonOperator(problem.taped_functional,
                                       expected_count=expected_term_count_box(problem.weights))
        gn = operator.action(v)
        gn.dat.data[:] += problem.regulariser.prior_action(v).dat.data_ro
        d = gn_checks.max_relative(gn, full)
    ok &= _say(d < 1e-7, "W1 Gauss-Newton + term against full + term at zero residual", d, 1e-7)
    return ok


class _TapedView:
    """The problem with its taped functional in place of the wrapper (for gn_checks)."""

    def __init__(self, problem):
        self._problem = problem
        self.reduced_functional = problem.taped_functional

    def __getattr__(self, name):
        return getattr(self._problem, name)


def rol_wrapper_gradient(state, window=5):
    """W3b: ROL's gradient with the wrapper equals the Riesz map of the summed derivative."""
    _box()
    import numpy as np
    import ROL
    from pyadjoint import MinimizationProblem, stop_annotating
    from gadopt.inverse import ROLSolver
    import optimisers
    problem = _build(state, window, regularised=True, reg_beta=10.0,
                     prior_mean="observed-average")
    rf, ip = problem.reduced_functional, problem.inner_product
    params = optimisers.rol_parameters("rol-lbfgs", 3, initial_radius=0.1)
    solver = ROLSolver(MinimizationProblem(rf, bounds=problem.bounds), params,
                       inner_product=ip.name, vector_class=optimisers.FormROLVector,
                       vector_args=[ip])
    with stop_annotating():
        x = solver.rolvector
        objective = solver.rolobjective
        objective.update(x, ROL.UpdateType.Initial, 0)
        g = x.clone()
        objective.gradient(g, x, 0.0)
        g_rol = np.array(g.dat[0].dat.data_ro)
        dual = problem.taped_functional.derivative(apply_riesz=False)
        dual = gn_copy(dual)
        dual.dat.data[:] += problem.regulariser.prior_derivative(x.dat[0]).dat.data_ro
        g_ref = np.array(ip.riesz_map(dual).dat.data_ro)
    d = float(np.linalg.norm(g_rol - g_ref) / np.linalg.norm(g_ref))
    return _say(d < 1e-12, "W3b ROL gradient against A^-1 (dJ + beta a(m - m0, .))", d, 1e-12)


def gn_copy(c):
    _box()
    import gn_checks
    return gn_checks.cofunction_copy(c)


def t_run(state, t_record, window=80):
    """W2: the wrapper with beta 1 and the true raw mean against the taped T-run objective."""
    _box()
    import gn_checks
    from firedrake import Function
    from pyadjoint import stop_annotating
    from gauss_newton import GaussNewtonOperator, expected_term_count_box
    from problem import build_problem
    weights = load(t_record)["weights"]
    values = {}
    for label in ("taped", "wrapper"):
        if label == "taped":
            problem = build_problem(state, window=window, alpha_d=weights["alpha_d"],
                                    alpha_s=weights["alpha_s"],
                                    inner_product="regularisation", initial_guess="observed",
                                    wall_treatment="pinned", prior_wall_bc="dirichlet")
        else:
            problem = _build(state, window, regularised=True, reg_beta=1.0,
                             prior_mean="true-average-raw")
        rf = problem.reduced_functional
        with stop_annotating():
            m = Function(problem.Tic.function_space()).assign(problem.control.tape_value())
            J = float(rf(m))
            g = gn_checks.cofunction_copy(rf.derivative())
            v = _interior_direction(problem, seed=5)
            H = gn_checks.cofunction_copy(rf.hessian(v))
            taped = problem.taped_functional
            operator = GaussNewtonOperator(taped, expected_count=expected_term_count_box(
                problem.weights))
            GN = operator.action(v)
            if problem.regulariser is not None:
                GN.dat.data[:] += problem.regulariser.prior_action(v).dat.data_ro
        free = _free_mask(problem)
        values[label] = {"J": J, "g": g.dat.data_ro[free].copy(),
                         "H": H.dat.data_ro[free].copy(), "GN": GN.dat.data_ro[free].copy()}
    import numpy as np
    a, b = values["taped"], values["wrapper"]
    # The taped term acts on T0 = project(Tic), the wrapper on m; the two agree to
    # round-off here (gate 186106914: 1e-15). The thresholds are looser than that, and a
    # wrong factor, sign or prior mean still shows at 1e-6.
    ok = _say(pr.relative_difference(b["J"], a["J"]) < 1e-8, "W2 J",
              pr.relative_difference(b["J"], a["J"]), 1e-8)
    for key in ("g", "H", "GN"):
        d = float(np.max(np.abs(a[key] - b[key])) / np.max(np.abs(a[key])))
        ok &= _say(d < 1e-6, f"W2 {key} on the free nodes", d, 1e-6)
    return ok


def _free_mask(problem):
    import numpy as np
    n = problem.Tic.function_space().dim()
    mask = np.ones(n, dtype=bool)
    mask[np.concatenate([problem.wall_nodes["bottom"], problem.wall_nodes["top"]])] = False
    return mask


def m0_check(state, window=80):
    """W5: ``m0_obs`` against the stored ``Average_Temperature`` of the last step."""
    _box()
    import numpy as np
    from firedrake import CheckpointFile
    from pyadjoint import stop_annotating
    problem = _build(state, window)
    with CheckpointFile(state, "r") as f:
        mesh = f.load_mesh("firedrake_default_extruded")
        steps = int(f.get_timestepping_history(mesh, "Temperature")["index"][-1])
        stored = f.load_function(mesh, "Average_Temperature", idx=steps - 1)
    m0 = problem.prior_mean("observed-average")
    free = _free_mask(problem)
    d = float(np.max(np.abs(m0.dat.data_ro[free] - stored.dat.data_ro[free])))
    # The stored average comes from the reference run, made with other compiled kernels;
    # agreement to 1e-10 is round-off of the quadrature.
    ok = _say(d < 1e-10, "W5 observed mean against Average_Temperature (free nodes)", d, 1e-10)
    rf = problem.reduced_functional
    with stop_annotating():
        for kind in ("observed-average", "true-average", "true-average-raw"):
            m = problem.prior_mean(kind)
            print(f"info  {kind}: E {float(problem.control_error(m)):.6g}, J {float(rf(m)):.6g}")
        first = problem.control.tape_value()
        print(f"info  first guess: E {float(problem.control_error(first)):.6g}")
    return ok


def aniso_checks(state, window=5):
    """A1 to A3: the anisotropic metric on the tiny state."""
    _box()
    import numpy as np
    from firedrake import Cofunction, TestFunction, TrialFunction, action, assemble
    from problem import make_inner_product
    problem = _build(state, window)
    Q1 = problem.Tic.function_space()
    c_d, c_s = 2.0 / SIGMA ** 2, 2.0 * L22 ** 2 / SIGMA ** 2
    iso = make_inner_product(Q1, "regularisation", c_d=c_d, c_s=c_s)
    ani = make_inner_product(Q1, "regularisation", c_d=c_d, c_h=c_s, c_v=c_s)
    u, v = TrialFunction(Q1), TestFunction(Q1)
    Mi = assemble(iso.form(u, v)).petscmat.convert("dense").getDenseArray()
    Ma = assemble(ani.form(u, v)).petscmat.convert("dense").getDenseArray()
    d = float(np.max(np.abs(Mi - Ma)) / np.max(np.abs(Ma)))
    ok = _say(d < 1e-14, "A1 anisotropic form with L_h = L_v against the isotropic form", d, 1e-14)
    rng = np.random.default_rng(1)
    for lh, lv in ((0.5, 0.1), (0.5, 0.025), (0.1, 0.5)):
        # Each build loads the mesh again, so every object below lives on the mesh of p.
        p = _build(state, window, prior_L=None, prior_L_h=lh, prior_L_v=lv)
        ip = p.inner_product
        Qp = p.Tic.function_space()
        walls = np.concatenate([p.wall_nodes["bottom"], p.wall_nodes["top"]])
        b = Cofunction(Qp.dual())
        b.dat.data[:] = rng.standard_normal(b.dat.data.shape)
        b.dat.data[walls] = 0.0
        x = ip.riesz_map(b)
        ax = assemble(ip.form(x, TestFunction(Qp)))
        free = _free_mask(p)
        r = np.linalg.norm(ax.dat.data_ro[free] - b.dat.data_ro[free]) / np.linalg.norm(
            b.dat.data_ro[free])
        ok &= _say(r < 1e-12 and np.max(np.abs(x.dat.data_ro[walls])) == 0.0,
                   f"A2 ({lh}, {lv}) Dirichlet solve residual, walls zero", float(r), 1e-12)
        a1, a2 = Cofunction(Qp.dual()), Cofunction(Qp.dual())
        a1.dat.data[:] = rng.standard_normal(a1.dat.data.shape)
        a2.dat.data[:] = rng.standard_normal(a2.dat.data.shape)
        a1.dat.data[walls] = a2.dat.data[walls] = 0.0
        r1, r2 = ip.riesz_map(a1), ip.riesz_map(a2)
        s12, s21 = float(assemble(action(a1, r2))), float(assemble(action(a2, r1)))
        sym = abs(s12 - s21) / max(abs(s12), abs(s21))
        descent = float(assemble(action(a1, r1)))
        ok &= _say(sym < 1e-12 and descent > 0, f"A3 ({lh}, {lv}) symmetry, a(R a) > 0",
                   (sym, descent), 1e-12)
    return ok


def twin(state, window=80):
    """V1: from the DQ2 truth, the free-slip and the imposed forward runs give Tobs."""
    _box()
    import numpy as np
    from firedrake import assemble, dx, inner
    from pyadjoint import stop_annotating
    import spectrum as sp
    ok = True
    results = {}
    for surface in ("free", "imposed"):
        problem = _build(state, window, surface=surface)
        model = problem.forward_model
        with stop_annotating():
            T = model["T"]
            T.assign(problem.Tic_true)
            worst = 0.0
            u = model["z"].subfunctions[0]
            for k in range(model["initial_timestep"], model["steps"]):
                if model["uobs"] is not None:
                    model["uobs"].assign(model["u_ref"][k - model["initial_timestep"]])
                model["stokes_solver"].solve()
                if model["u_ref"] is not None:
                    ref = model["u_ref"][k - model["initial_timestep"]]
                    worst = max(worst, float(np.sqrt(
                        assemble(inner(u - ref, u - ref) * dx) / assemble(inner(ref, ref) * dx))))
                model["energy_solver"].solve()
            final = float(np.sqrt(assemble((T - problem.Tobs) ** 2 * dx)
                                  / assemble(problem.Tobs ** 2 * dx)))
            j_truth = float(problem.reduced_functional(sp.pinned_truth(problem)))
        results[surface] = final
        print(f"info  {surface}: final temperature against Tobs {final:.3e}; J at the pinned "
              f"truth {j_truth:.6e} (J_floor of the path study 3.04e-11)")
        ok &= _say(final < 1e-8, f"V1 {surface}: final temperature against Tobs", final, 1e-8)
        if surface == "imposed":
            ok &= _say(worst < 1e-6, "V1 imposed: velocity against the stored one, worst step",
                       worst, 1e-6)
    # Both are round-off levels; the ratio is a reading only.
    print(f"info  imposed over free slip: "
          f"{results['imposed'] / max(results['free'], 1e-300):.3g}")
    return ok


def replay(state, window=5):
    """V2 and R4: Taylor tests and replays of the TU and I tapes on the tiny state."""
    _box()
    import gn_checks
    from firedrake import Function, assemble
    from pyadjoint import stop_annotating, taylor_to_dict
    from gauss_newton import GaussNewtonOperator, expected_term_count_box
    from problem import _dx, forward_steps
    ok = True
    for label, kwargs in (("TU", dict(alpha_u=0.1)), ("I", dict(surface="imposed"))):
        problem = _build(state, window, **kwargs)
        rf = problem.reduced_functional
        model = problem.forward_model

        def off_tape(m):
            terms = [] if problem.velocity_weight else None
            model["T"].project(m, bcs=model["energy_solver"].strong_bcs)
            forward_steps(model, range(model["initial_timestep"], model["steps"]), terms)
            value = float(assemble((model["T"] - problem.Tobs) ** 2 * _dx))
            if terms:
                value += problem.velocity_weight * sum(float(t) for t in terms)
            return value
        with stop_annotating():
            m = Function(problem.Tic.function_space()).assign(problem.control.tape_value())
            j_tape = model["taped_J"]
            j_rf = float(rf(m))
            j_off = off_tape(m)
            ok &= _say(pr.relative_difference(j_rf, j_tape) < 1e-10,
                       f"R4 {label}: rf(m) against the taping run", j_rf, j_tape)
            ok &= _say(pr.relative_difference(j_off, j_tape) < 1e-10,
                       f"R4 {label}: off-tape run against the taping run", j_off, j_tape)
            m2 = Function(m.function_space()).assign(m + 0.01 * _interior_direction(problem))
            j2_rf, j2_off = float(rf(m2)), off_tape(m2)
            ok &= _say(pr.relative_difference(j2_rf, j2_off) < 1e-10,
                       f"R4 {label}: rf(m2) against the off-tape run at m2", j2_rf, j2_off)
            h = _interior_direction(problem, seed=11)
            h.assign(0.01 * h)
            rates = taylor_to_dict(rf, m, h)
        ok &= _say(min(rates["R1"]["Rate"]) > 1.95, f"V2 {label}: first-order Taylor rate",
                   min(rates["R1"]["Rate"]), 1.95)
        ok &= _say(min(rates["R2"]["Rate"]) > 2.9, f"V2 {label}: second-order Taylor rate",
                   min(rates["R2"]["Rate"]), 2.9)
        with stop_annotating():
            rf(m)
            operator = GaussNewtonOperator(rf, expected_count=expected_term_count_box(
                problem.weights))
            ok &= _say(len(operator.terms) == expected_term_count_box(problem.weights),
                       f"V2 {label}: Gauss-Newton terms", len(operator.terms),
                       expected_term_count_box(problem.weights))
            v, w = _interior_direction(problem, 1), _interior_direction(problem, 2)
            vw = gn_checks.pairing(operator.action(w), v)
            wv = gn_checks.pairing(operator.action(v), w)
            sym = abs(vw - wv) / max(abs(vw), abs(wv))
            ok &= _say(sym < 1e-10, f"V2 {label}: Gauss-Newton symmetry", sym, 1e-10)
            if label == "I":
                gn_checks.zero_residual_box(problem)
                rf(m)
                rf.derivative()
                # The full product first: the release step of a Gauss-Newton product
                # clears the adjoint state that a full product needs.
                full = gn_checks.full_hessian(rf, v)
                operator = GaussNewtonOperator(rf, expected_count=1)
                d = gn_checks.max_relative(operator.action(v), full)
                ok &= _say(d < 1e-7, "V2 I: Gauss-Newton equals the full Hessian at zero "
                           "residual", d, 1e-7)
    return ok


def lateral(state, window=80):
    """W8: the lateral error of three controls, against what it must give.

    The pinned projection of the truth is close to the truth (below a fifth of the
    first guess); the true layer average has almost no lateral anomaly, so its error is
    near 1; the field is in the rows of a record of this code (checked in W6).
    """
    _box()
    from pyadjoint import stop_annotating
    import spectrum as sp
    problem = _build(state, window)
    with stop_annotating():
        first = problem.control.tape_value()
        values = {"first guess": problem.control_error_lateral(first),
                  "pinned truth": problem.control_error_lateral(sp.pinned_truth(problem)),
                  "true layer average": problem.control_error_lateral(
                      problem.prior_mean("true-average"))}
        e = {"first guess": float(problem.control_error(first))}
    print(f"info  lateral errors {values}; E of the first guess {e['first guess']:.4g}")
    ok = _say(values["pinned truth"] < values["first guess"] / 5,
              "W8 lateral error of the pinned truth below a fifth of the first guess",
              values["pinned truth"], values["first guess"] / 5)
    ok &= _say(abs(values["true layer average"] - 1.0) < 0.2,
               "W8 lateral error of the true layer average near 1",
               values["true layer average"], (0.8, 1.2))
    return ok


def share(state, window=80):
    """V3: the velocity share of J and of the gradient at the first guess (TU)."""
    _box()
    import numpy as np
    from pyadjoint import stop_annotating
    import gn_checks
    out = {}
    for label, kwargs in (("T", {}), ("TU", dict(alpha_u=0.1))):
        problem = _build(state, window, **kwargs)
        rf = problem.reduced_functional
        with stop_annotating():
            J = float(rf(problem.control.tape_value()))
            g = gn_checks.cofunction_copy(rf.derivative())
        out[label] = (J, np.array(g.dat.data_ro), problem)
    J_T, g_T, problem = out["T"]
    J_all, g_all, _ = out["TU"]
    J_U = J_all - J_T
    g_U = g_all - g_T
    ip = problem.inner_product
    from firedrake import Cofunction

    def dual_norm(values):
        c = Cofunction(problem.Tic.function_space().dual())
        c.dat.data[:] = values
        return float(ip.dual_norm(c))
    ratio = J_U / J_T
    print(f"info  J_T {J_T:.6e}, J_U {J_U:.6e}, J_U/J_T {ratio:.4g}; gradient norms "
          f"(A^-1) T {dual_norm(g_T):.4e}, U {dual_norm(g_U):.4e}")
    inside = 0.01 <= ratio <= 100.0
    # A reading: a share outside the band goes to Sia with the result, it does not stop
    # the gate.
    print(f"info  V3 J_U / J_T {'inside' if inside else 'OUTSIDE'} [0.01, 100]: {ratio:.4g}")
    return True


# ---------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    # No required=True: the node check runs under Python 3.6 on the Gadi login node.
    sub = p.add_subparsers(dest="command")
    r = sub.add_parser("records")
    r.add_argument("base")
    r.add_argument("--part", type=int, required=True)
    r.add_argument("--arms", nargs="*", default=None)
    r.add_argument("--tiny", action="store_true")
    r.add_argument("--beta-json", default=None)
    r.add_argument("--json", default=None)
    n = sub.add_parser("node")
    n.add_argument("directory")
    c = sub.add_parser("compare-tolerance")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--tolerances", type=float, nargs="+", default=list(W2B_TOLERANCES))
    s = sub.add_parser("stages")
    s.add_argument("record")
    s.add_argument("--expect", choices=sorted(STAGE_REASONS), required=True)
    s.add_argument("--kind", choices=("tao", "rol"), default="tao")
    q = sub.add_parser("rejected")
    q.add_argument("records", nargs="+")
    q = sub.add_parser("memory-stages")
    q.add_argument("record")
    for name in ("dense-spectrum", "first-pass-L", "wrapper", "rol-wrapper-gradient",
                 "m0", "aniso", "twin", "replay", "share", "lateral"):
        q = sub.add_parser(name)
        q.add_argument("state")
        q.add_argument("--json", default=None)
    t = sub.add_parser("t-run")
    t.add_argument("state")
    t.add_argument("--t-record", required=True)
    args = p.parse_args(argv)
    if args.command is None:
        p.error("a command is needed")

    if args.command == "records" and args.part == 5:
        # Part 5 has its own arms and checks (check_part5.py, PLAN-5.md section 12).
        import check_part5
        arms = args.arms or list(check_part5.rule.ARMS)
        extra = ["--beta-json", args.beta_json] if args.beta_json else []
        extra += ["--json", args.json] if args.json else []
        return check_part5.main(["records", args.base, "--arms", *arms, *extra]
                                + (["--tiny"] if args.tiny else []))
    if args.command == "records":
        beta_json = load(args.beta_json) if args.beta_json else None
        arms = args.arms or list(ir.PARTS[args.part]["new"])
        result = check_records(args.base, arms, beta_json, args.tiny)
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
    if args.command == "node":
        return cp.main(["node", args.directory])
    if args.command == "compare-tolerance":
        return 0 if compare_tolerance(load(args.a), load(args.b),
                                      tuple(args.tolerances)) else 1
    if args.command == "stages":
        return 0 if check_stages(load(args.record), args.expect, args.kind) else 1
    if args.command == "rejected":
        return 0 if check_rejected(*[load(r) for r in args.records]) else 1
    if args.command == "memory-stages":
        return 0 if check_memory_stages(load(args.record)) else 1
    if args.command == "t-run":
        return 0 if t_run(args.state, args.t_record) else 1
    function = {"dense-spectrum": lambda a: dense_spectrum(a.state, out=a.json),
                "first-pass-L": lambda a: first_pass_independent_of_l(a.state),
                "wrapper": lambda a: wrapper_checks(a.state),
                "rol-wrapper-gradient": lambda a: rol_wrapper_gradient(a.state),
                "m0": lambda a: m0_check(a.state),
                "aniso": lambda a: aniso_checks(a.state),
                "twin": lambda a: twin(a.state),
                "replay": lambda a: replay(a.state),
                "share": lambda a: share(a.state),
                "lateral": lambda a: lateral(a.state)}[args.command]
    return 0 if function(args) else 1


if __name__ == "__main__":
    sys.exit(main())
