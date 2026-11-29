"""Short checks of the cylindrical comparison driver. Each one can fail.

Usage:
    python checks.py rol-params
    python checks.py objective --rundir RUN --timesteps 5 --delta-t 1.2e-5 [--make-reference]
    python checks.py hvp       --rundir RUN --timesteps 5 --delta-t 1.2e-5
    python checks.py spd       --rundir RUN --timesteps 5 --delta-t 1.2e-5
    python checks.py timing    --rundir RUN --timesteps 125 --delta-t 1.2e-5
    python checks.py gn        --rundir RUN --timesteps 2 --delta-t 1.2e-5 [--make-reference]
    python checks.py gn-curvature --rundir RUN --timesteps 125 --delta-t 1.2e-5

Every check prints its numbers, a PASS or FAIL line against a threshold that is fixed
in this file, and writes a JSON file of its results with ``--json``. The process
exits with status 1 on a failure.

``rol-params``. The ROL parameter list of ``compare.py rol-lbfgs`` against the one of
``inverse.inverse()`` (g-adopt's ``minimisation_parameters`` with an initial radius
of 1e-3). Passes when the two differ only in the iteration limit, which the work
budget replaces. No PDE solve.

``objective``. The driver reproduces the ROL objective and gradient of
``inverse.py`` at the first iterate. The production path builds
``gadopt.inverse.ROLSolver`` on the reduced functional of
``generate_inverse_problem``, as ``LinMoreOptimiser`` does, and asks its ROL
objective for the value and the gradient at the first guess. The driver path does
the same through ``cylindrical_problem.build_problem`` and the ROL objects of
``optimisers.run_rol``, first with the L2 inner product of g-adopt, then with the
regularisation metric. Compared: J, the dual gradient (independent of the inner
product), ROL's gradient vector under L2, and ``A g_A = g`` for the metric gradient
``g_A``. The two tapes are recorded one after the other in the same process.

``hvp``. A Hessian-vector product through the driver's TAO matrices against
``tests/hessian/cylindrical_hvp_taylor.py``, both on the temperature-misfit
objective of the harness (case Tobs), in the rank-independent smooth direction
(``smooth-stable``, seed 1). The driver side builds ``TAOSolver`` with the
preconditioning matrix of ``riesz_hessian.py``, as ``run_tao`` does, and applies
pyadjoint's Hessian matrix and the metric-shifted matrix at zero shift. With
``--fd`` the driver also compares its product on the full production objective
against a central difference of the gradient.

``spd``. The preconditioning matrix and the Riesz operator on a free set of the
size BNK sees. Symmetry of ``Z^T A Z`` and of ``Z^T A^{-1} Z`` on random vectors;
the smallest eigenvalue of each, which must be positive; ``A^{-1} A = I`` through
the Riesz map; and ``A`` against the Hessian of the taped regularisation terms.

``gn``. The checks G1 to G7, G9, G11 (values only) and G13 of the Gauss-Newton
product (NOTES/team/gauss-newton/PLAN.md section 2.2) on the production objective, at
the given step count: the term list and the weights against the normalisations
computed from the data, the seeded gradient, the zero-residual comparison, symmetry,
positivity against the metric, the tangent-linear half, the stale-adjoint guard, the
curvature along the first CG direction, and the predicted-fall bookkeeping of three
one-iteration TAO runs. Serial. The routines are those of ``box/gn_checks.py``.

``gn-curvature``. The curvature of the production objective at the first guess along
``p = A^{-1} g``, the first CG direction: one gradient, one full product and one
Gauss-Newton product, with ``pHp/pAp``, ``pH_GN p/pAp``, the dropped term, the
per-call times and the peak memory per rank. Step 2 of the curvature job of section
5.2 of the plan, on any number of ranks. Fails only if a number is not finite.
"""

import argparse
import copy
import json
import sys
import time

import numpy as np
from mpi4py import MPI

import cylindrical_problem as cp  # sets the import paths; must come first
from cylindrical_problem import build_problem, prepare_reference

from firedrake import (DirichletBC, Function, TestFunction, TrialFunction, assemble,
                       dot, dx, grad)
from petsc4py import PETSc
from pyadjoint import MinimizationProblem, stop_annotating

import optimisers  # noqa: E402 -- demos/optimisation/box
from gadopt.inverse import ROLSolver, minimisation_parameters
from riesz_hessian import build_preconditioner_matrix, build_shifted_hessian
import compare

COMM = MPI.COMM_WORLD


def say(text):
    """Print on rank 0 and flush, so that a job log shows progress at once."""
    if COMM.rank == 0:
        print(text, flush=True)


def relative(a, b):
    """``||a - b|| / ||b||`` of two local arrays, global over the communicator."""
    diff = COMM.allreduce(float(np.dot(a - b, a - b)), op=MPI.SUM)
    ref = COMM.allreduce(float(np.dot(b, b)), op=MPI.SUM)
    return float(np.sqrt(diff / ref)) if ref > 0 else float(np.sqrt(diff))


def verdict(name, value, threshold, results):
    """Record one comparison against its threshold and print it."""
    ok = bool(value <= threshold)
    results.setdefault("tests", []).append(
        {"name": name, "value": value, "threshold": threshold, "pass": ok})
    say(f"  {'PASS' if ok else 'FAIL'}  {name}: {value:.3e} (threshold {threshold:.0e})")
    return ok


# ---------------------------------------------------------------------------------
# rol-params
# ---------------------------------------------------------------------------------

def flatten(tree, prefix=()):
    """``{path tuple: value}`` of a nested dictionary."""
    out = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            out.update(flatten(value, prefix + (key,)))
        else:
            out[prefix + (key,)] = value
    return out


def check_rol_params(args, results):
    """The driver's ROL parameter list against the one of ``inverse.inverse()``."""
    reference = copy.deepcopy(minimisation_parameters)
    # The two changes that inverse.inverse() makes.
    reference["Status Test"]["Iteration Limit"] = 5
    reference["Step"]["Trust Region"]["Initial Radius"] = 1e-3

    parsed = compare.parse_args(["--optimiser", "rol-lbfgs", "--rundir", "unused"])
    # optimiser_settings needs the number of control dofs only for TAO.
    kwargs, _ = compare.optimiser_settings(parsed, problem=_FakeProblem())
    rol_kwargs = {k: kwargs[k] for k in ("initial_radius", "krylov_max_it",
                                         "secant_storage", "krylov_rtol", "krylov_atol")}
    driver = optimisers.rol_parameters("rol-lbfgs", kwargs["max_it"], **rol_kwargs)

    a, b = flatten(reference), flatten(driver)
    differ = sorted({k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>")})
    for key in differ:
        say(f"  differs: {'/'.join(key)}: inverse.py {a.get(key, '<absent>')!r}, "
            f"driver {b.get(key, '<absent>')!r}")
    # The iteration limit is replaced by the work budget. "Use as Preconditioner" is
    # absent from g-adopt's list and False in the driver's; ROL reads it with the
    # default false (ROL_TypeB_LinMoreAlgorithm_Def.hpp:116,
    # ``get("Use as Preconditioner", false)``), so the two lists configure the same
    # algorithm. Any other difference fails the check.
    allowed = {("Status Test", "Iteration Limit")}
    if b.get(("General", "Secant", "Use as Preconditioner")) is False and \
            ("General", "Secant", "Use as Preconditioner") not in a:
        allowed.add(("General", "Secant", "Use as Preconditioner"))
    unexpected = [k for k in differ if k not in allowed]
    results["differences"] = {"/".join(k): [a.get(k), b.get(k)] for k in differ}
    return verdict("entries that differ beyond the iteration limit and a default",
                   float(len(unexpected)), 0.0, results)


class _FakeProblem:
    """The one attribute of a problem that ``optimiser_settings`` reads for ROL."""

    class _Space:
        def dim(self):
            return 66048

    class _Tic:
        def function_space(self):
            return _FakeProblem._Space()

    Tic = _Tic()


# ---------------------------------------------------------------------------------
# objective
# ---------------------------------------------------------------------------------

def rol_value_gradient(solver):
    """ROL's objective value and gradient vector at the first iterate of a solver.

    ``update`` with ``UpdateType.Initial`` is what ROL calls first: it replays the
    tape at the vector. ``gradient`` then runs the adjoint and applies the Riesz map
    of the control.

    Returns:
        ``(J, local array of the gradient vector)``
    """
    import ROL
    x = solver.rolvector
    objective = solver.rolobjective
    objective.update(x, ROL.UpdateType.Initial, 0)
    value = float(objective.value(x, 0.0))
    g = x.clone()
    objective.gradient(g, x, 0.0)
    return value, np.array(g.dat[0].dat.data_ro, dtype=float)


def check_objective(args, results):
    """The driver reproduces the ROL objective and gradient of inverse.py."""
    weights = dict(alpha_T=args.alpha_T, alpha_u=args.alpha_u, alpha_d=args.alpha_d,
                   alpha_s=args.alpha_s)
    params = copy.deepcopy(minimisation_parameters)
    params["Step"]["Trust Region"]["Initial Radius"] = 1e-3

    # ---- production: generate_inverse_problem + gadopt.inverse.ROLSolver -------------
    prepare_reference(args.rundir, args.timesteps, args.delta_t, make=args.make_reference)
    import inverse as production
    t0 = time.perf_counter()
    produced = production.generate_inverse_problem(checkpointing_schedule=None,
                                                   uimposed=False, **weights)
    t_tape = time.perf_counter() - t0
    rf = produced["reduced_functional"]
    Tic = produced["control"]
    lower = Function(Tic.function_space()).assign(0.0)
    upper = Function(Tic.function_space()).assign(1.0)
    with stop_annotating():
        solver = ROLSolver(MinimizationProblem(rf, bounds=(lower, upper)), params,
                           inner_product="L2")
        t0 = time.perf_counter()
        J_prod, g_prod = rol_value_gradient(solver)
        t_fg = time.perf_counter() - t0
        dual_prod = np.array(rf.derivative(apply_riesz=False).dat.data_ro, dtype=float)
    taped = float(produced["objective"])
    m0 = np.array(Tic.dat.data_ro, dtype=float)
    outside = COMM.allreduce(int(np.sum((m0 < 0.0) | (m0 > 1.0))), op=MPI.SUM)
    say(f"production: J taped {taped:.15e}, J replay {J_prod:.15e}; "
        f"taping {t_tape:.1f} s, replay + gradient {t_fg:.1f} s; "
        f"{outside} first-guess nodes outside [0, 1]")
    results.update(J_taped=taped, J_production=J_prod, first_guess_outside=outside,
                   time_taping=t_tape, time_replay_gradient=t_fg)

    # ---- driver, L2 inner product: the ROL objects of run_rol ---------------------
    out = {}
    for riesz in ("L2", "regularisation"):
        problem = build_problem(args.rundir, timesteps=args.timesteps,
                                delta_t=args.delta_t, inner_product=riesz, **weights)
        with stop_annotating():
            solver = ROLSolver(MinimizationProblem(problem.reduced_functional,
                                                   bounds=problem.bounds),
                               params, inner_product=problem.inner_product.name,
                               vector_class=optimisers.FormROLVector,
                               vector_args=[problem.inner_product])
            J_drv, g_drv = rol_value_gradient(solver)
            dual = problem.reduced_functional.derivative(apply_riesz=False)
            dual_drv = np.array(dual.dat.data_ro, dtype=float)
            # A g_A: the metric applied to ROL's gradient vector. It must give back
            # the dual gradient, because g_A = A^{-1} g.
            gA = Function(problem.Tic.function_space())
            gA.dat.data[:] = g_drv
            back = assemble(problem.inner_product.form(
                gA, TestFunction(problem.Tic.function_space())))
            back = np.array(back.dat.data_ro, dtype=float)
        out[riesz] = dict(J=J_drv, g=g_drv, dual=dual_drv, back=back,
                          weights=problem.weights, taped=problem.taped_objective)
        say(f"driver {riesz}: J replay {J_drv:.15e}, J taped {problem.taped_objective:.15e}")

    results["weights"] = out["regularisation"]["weights"]
    ok = True
    ok &= verdict("J taped, driver against production",
                  abs(out["L2"]["taped"] - taped) / abs(taped), 1e-12, results)
    ok &= verdict("J at the first iterate, driver L2 against production",
                  abs(out["L2"]["J"] - J_prod) / abs(J_prod), 1e-12, results)
    ok &= verdict("J at the first iterate, driver metric against production",
                  abs(out["regularisation"]["J"] - J_prod) / abs(J_prod), 1e-12, results)
    ok &= verdict("dual gradient, driver L2 against production",
                  relative(out["L2"]["dual"], dual_prod), 1e-10, results)
    ok &= verdict("dual gradient, driver metric against production",
                  relative(out["regularisation"]["dual"], dual_prod), 1e-10, results)
    ok &= verdict("ROL gradient vector under L2, driver against production",
                  relative(out["L2"]["g"], g_prod), 1e-8, results)
    ok &= verdict("A g_A against the dual gradient (metric Riesz map)",
                  relative(out["regularisation"]["back"], dual_prod), 1e-8, results)
    # The L2 representative must not coincide with the metric one: if it did, the
    # metric would not be reaching the gradient at all.
    gap = relative(out["regularisation"]["g"], out["L2"]["g"])
    say(f"  info  metric gradient vs L2 gradient vector: {gap:.3e} (must be O(1))")
    results["metric_vs_L2_gradient"] = gap
    ok &= verdict("metric and L2 gradient vectors differ (1 / gap)", 1.0 / max(gap, 1e-300),
                  1e3, results)
    return ok


# ---------------------------------------------------------------------------------
# hvp
# ---------------------------------------------------------------------------------

def tao_hessian_actions(problem, m, h):
    """Apply the driver's TAO Hessian matrices to ``h`` at the control value ``m``.

    The TAO object is built as ``run_tao`` builds it for ``tao-bnls-riesz``: the
    preconditioning matrix of ``riesz_hessian.py`` and ``TAOSolver``. The Hessian
    update callback replays the tape at ``m`` and runs the adjoint, which is what
    BNK triggers before its first Krylov solve.

    Returns:
        dict with the local arrays of pyadjoint's product and of the metric-shifted
        matrix at zero shift, and the same with a shift ``pert`` together with the
        reference ``H h + pert A h``.
    """
    from pyadjoint.optimization.tao_solver import PETScVecInterface, TAOSolver

    params = optimisers.tao_parameters("tao-bnls-riesz", 1, 1.0,
                                       {"tao_bnk_ksp_max_it": 1})
    pmat, pctx = build_preconditioner_matrix(problem)
    solver = TAOSolver(MinimizationProblem(problem.reduced_functional,
                                           bounds=problem.bounds), params, Pmat=pmat)
    tao = solver.tao
    H_py, P = tao.getHessian()[:2]
    interface = PETScVecInterface((problem.Tic,))
    x = interface.new_petsc()
    interface.to_petsc(x, (m,))
    hv = interface.new_petsc()
    interface.to_petsc(hv, (h,))
    y = hv.duplicate()

    out = {}
    t0 = time.perf_counter()
    type(H_py.getPythonContext()).update(tao, x, H_py, P)
    out["time_update"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    H_py.mult(hv, y)
    out["time_hvp"] = time.perf_counter() - t0
    out["pyadjoint"] = np.array(y.getArray(readonly=True), dtype=float)

    shifted, sctx = build_shifted_hessian(tao, pctx)
    sctx.update(tao, x, shifted, P)
    shifted.mult(hv, y)
    out["shifted_zero"] = np.array(y.getArray(readonly=True), dtype=float)
    # With a shift: H h + pert A h, against the two products computed apart.
    pert = 0.37
    sctx.shift(shifted, pert)
    shifted.mult(hv, y)
    out["shifted_pert"] = np.array(y.getArray(readonly=True), dtype=float)
    Ah = hv.duplicate()
    pctx.mult(None, hv, Ah)
    out["reference_pert"] = out["pyadjoint"] + pert * np.array(Ah.getArray(readonly=True))
    del solver, tao, pmat, shifted
    return out


def check_hvp(args, results):
    """The driver's Hessian-vector product against the harness."""
    from taylor_diagnostics import make_perturbation
    import cylindrical_hvp_taylor as harness

    prepare_reference(args.rundir, args.timesteps, args.delta_t, make=args.make_reference)

    # ---- harness: tests/hessian/cylindrical_hvp_taylor.py ------------------------
    rf_h, m_h = harness.build_reduced_functional("Tobs", args.timesteps, args.delta_t)
    h = make_perturbation(m_h.function_space(), "smooth-stable", 1)
    with stop_annotating():
        J_h = float(rf_h(m_h))
        rf_h.derivative()
        t0 = time.perf_counter()
        Hh_h = rf_h.hessian(h, apply_riesz=False)
        t_h = time.perf_counter() - t0
    Hh_h = np.array(Hh_h.dat.data_ro, dtype=float)
    h_arr = np.array(h.dat.data_ro, dtype=float)
    hHh_h = COMM.allreduce(float(np.dot(h_arr, Hh_h)), op=MPI.SUM)
    say(f"harness: J {J_h:.15e}, <h,Hh> {hHh_h:.15e}, product {t_h:.1f} s")

    # ---- driver, the same objective (Tobs alone) ------------------------------------
    problem = build_problem(args.rundir, timesteps=args.timesteps, delta_t=args.delta_t,
                            alpha_T=1.0, alpha_u=-1, alpha_d=-1, alpha_s=-1)
    h_d = make_perturbation(problem.Tic.function_space(), "smooth-stable", 1)
    with stop_annotating():
        acts = tao_hessian_actions(problem, problem.Tic, h_d)
    hHh_d = COMM.allreduce(float(np.dot(h_arr, acts["pyadjoint"])), op=MPI.SUM)
    say(f"driver: <h,Hh> {hHh_d:.15e}; update {acts['time_update']:.1f} s, "
        f"product {acts['time_hvp']:.1f} s")
    results.update(J_harness=J_h, hHh_harness=hHh_h, hHh_driver=hHh_d,
                   time_hvp_harness=t_h, time_hvp_driver=acts["time_hvp"])

    ok = True
    ok &= verdict("direction, driver against harness",
                  relative(np.array(h_d.dat.data_ro), h_arr), 1e-14, results)
    ok &= verdict("H h, driver (pyadjoint matrix) against harness",
                  relative(acts["pyadjoint"], Hh_h), 1e-10, results)
    ok &= verdict("H h, driver (metric-shifted matrix, zero shift) against harness",
                  relative(acts["shifted_zero"], Hh_h), 1e-10, results)
    ok &= verdict("<h,Hh>, driver against harness",
                  abs(hHh_d - hHh_h) / abs(hHh_h), 1e-10, results)
    ok &= verdict("(H + pert A) h, metric-shifted matrix against H h + pert A h",
                  relative(acts["shifted_pert"], acts["reference_pert"]), 1e-12, results)

    if args.fd:
        ok &= check_fd(args, results)
    return ok


def check_fd(args, results):
    """The driver's product on the full objective against a central difference.

    ``(g(m + eps h) - g(m - eps h)) / (2 eps)`` with ``g`` the dual gradient, at two
    epsilons. A decay of the relative difference by about 100 per decade of eps is
    truncation; the best value bounds the error of ``H h``. The ring options and
    ``--zero-rings`` apply here: the product is taken at the first guess of the run
    (``control.tape_value()``), in a direction that is zero on the rings when asked.
    """
    from taylor_diagnostics import make_perturbation
    problem = build_problem(args.rundir, timesteps=args.timesteps, delta_t=args.delta_t,
                            alpha_T=args.alpha_T, alpha_u=args.alpha_u,
                            alpha_d=args.alpha_d, alpha_s=args.alpha_s,
                            **wall_options(args))
    rf = problem.reduced_functional
    Q1 = problem.Tic.function_space()
    h = make_perturbation(Q1, "smooth-stable", 1)
    if args.zero_rings:
        # A direction that leaves the pinned ring nodes alone, the only kind that a
        # Krylov solve with pinned rings ever applies the Hessian to.
        with stop_annotating():
            for name in ("bottom", "top"):
                DirichletBC(Q1, 0.0, name).apply(h)
    # The first guess of the run: with ring values in it, the tape value of the
    # control. The Hessian update of ``tao_hessian_actions`` replays the tape at
    # this point before the product, because the tape still holds the free first
    # guess after ``build_problem``.
    m = Function(Q1).assign(problem.control.tape_value())
    with stop_annotating():
        acts = tao_hessian_actions(problem, m, h)
        Hh = acts["pyadjoint"]
        rows = []
        for eps in args.fd_eps:
            plus = Function(Q1).assign(m + eps * h)
            minus = Function(Q1).assign(m - eps * h)
            rf(plus)
            gp = np.array(rf.derivative(apply_riesz=False).dat.data_ro, dtype=float)
            rf(minus)
            gm = np.array(rf.derivative(apply_riesz=False).dat.data_ro, dtype=float)
            fd = (gp - gm) / (2 * eps)
            rows.append({"eps": eps, "relative": relative(Hh, fd)})
            say(f"  fd eps {eps:.0e}: ||Hh - fd|| / ||fd|| = {rows[-1]['relative']:.3e}")
    results["fd_full_objective"] = rows
    best = min(r["relative"] for r in rows)
    return verdict("full objective, H h against central difference (best eps)",
                   best, 1e-3, results)


# ---------------------------------------------------------------------------------
# spd
# ---------------------------------------------------------------------------------

def wall_options(args):
    """The ring options of ``build_problem`` from the command line."""
    return {"wall_treatment": args.wall_treatment, "prior_wall_bc": args.prior_wall_bc,
            "initial_guess_walls": args.initial_guess_walls, "riesz_pc": args.riesz_pc}


def ring_node_array(problem):
    """The local indices of the owned ring nodes, both rings, sorted; empty if none."""
    if not problem.wall_nodes:
        return np.array([], dtype=int)
    return np.sort(np.concatenate([np.asarray(problem.wall_nodes[name], dtype=int)
                                   for name in ("bottom", "top")]))


def spd_active_set(args, problem, rng):
    """The active set of the ``spd`` check, as a boolean mask over the nodes.

    ``--active-set``, with the default ``rings-all`` for pinned rings (BNK's fixed
    set, the free set of arms B and C of the wall plan) and ``first-guess`` otherwise:

    - ``first-guess``: every node of the first guess within 1e-3 of a
      bound, plus a random tenth of the rest, so that the set is not only the
      rings and the saturated regions;
    - ``rings-half``: a random half of each ring (seed 7 of the check's generator);
    - ``rings-file:<record>``: the ring nodes in BNK's active set at the first
      Krylov solve of a run record (``active_wall_bottom`` and ``active_wall_top``);
    - ``rings-all``: every ring node.

    With pinned rings every ring node is added, because BNK holds them all in its
    fixed set.
    """
    Q1 = problem.Tic.function_space()
    n = Q1.dim()
    bottom = DirichletBC(Q1, 1.0, "bottom").nodes
    top = DirichletBC(Q1, 0.0, "top").nodes
    rings = np.sort(np.concatenate([bottom, top]))
    choice = args.active_set
    if choice is None:
        choice = "rings-all" if args.wall_treatment == "pinned" else "first-guess"
    active = np.zeros(n, dtype=bool)
    if choice == "first-guess":
        m0 = np.array(problem.Tic.dat.data_ro, dtype=float)
        active = (m0 <= 1e-3) | (m0 >= 1 - 1e-3)
        active |= rng.random(n) < 0.1
    elif choice == "rings-half":
        half_rng = np.random.default_rng(7)
        for nodes in (np.sort(bottom), np.sort(top)):
            active[half_rng.choice(nodes, nodes.size // 2, replace=False)] = True
    elif choice == "rings-all":
        active[rings] = True
    elif choice.startswith("rings-file:"):
        record = json.loads(open(choice.split(":", 1)[1]).read())
        solves = [s for row in record["iterations"] for s in row.get("krylov_solves", [])]
        first = solves[0]
        listed = np.array(first["active_wall_bottom"] + first["active_wall_top"],
                          dtype=int)
        active[listed] = True
    else:
        raise SystemExit(f"unknown --active-set {choice!r}")
    if args.wall_treatment == "pinned":
        active[rings] = True
    return active


def lanczos_from_pcg(apply_A, apply_P, b, steps, tolerance=1e-14):
    """Ritz values of ``P A`` from the coefficients of preconditioned CG on ``A x = b``.

    CG with preconditioner ``P`` is the Lanczos process for ``P A`` in the ``P^{-1}``
    inner product. With the step lengths ``alpha_j`` and the coefficients
    ``beta_j``, the Lanczos matrix is tridiagonal with

        T_jj      = 1 / alpha_j + beta_{j-1} / alpha_{j-1},
        T_j,j+1   = sqrt(beta_j) / alpha_j,

    and its eigenvalues are the Ritz values. The extreme Ritz values converge
    first; a cluster of many eigenvalues is resolved only after as many steps.
    CG stops when the preconditioned residual norm falls below ``tolerance``
    times its first value.

    Returns:
        sorted numpy array of the Ritz values.
    """
    x = np.zeros_like(b)
    r = b.copy()
    z = apply_P(r)
    p = z.copy()
    rz = float(r @ z)
    rz0 = rz
    alphas, betas = [], []
    for _ in range(steps):
        Ap = apply_A(p)
        alpha = rz / float(p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        z = apply_P(r)
        rz_new = float(r @ z)
        alphas.append(alpha)
        beta = rz_new / rz
        if rz_new <= tolerance ** 2 * rz0:
            break
        betas.append(beta)
        p = z + beta * p
        rz = rz_new
    k = len(alphas)
    T = np.zeros((k, k))
    for j in range(k):
        T[j, j] = 1.0 / alphas[j] + (betas[j - 1] / alphas[j - 1] if j > 0 else 0.0)
        if j + 1 < k:
            T[j, j + 1] = T[j + 1, j] = np.sqrt(betas[j]) / alphas[j]
    return np.sort(np.linalg.eigvalsh(T))


def check_spd(args, results):
    """Symmetry and definiteness of the preconditioner, and its relation to ``A_II``.

    The preconditioning matrix of the run applies ``Z^T A Z`` on a free set ``I``
    (``A_II``), and the preconditioner applies ``P``: ``Z^T A^-1 Z`` for the
    default, ``Z^T A_D^-1 Z`` with the Dirichlet operator, ``A_II^-1`` for
    ``--riesz-pc inactive``. Checked here, against an independent scipy assembly:

    - symmetry of both and the definiteness of ``A_II`` and of ``A``;
    - the masked matrix against the assembled ``A_II``;
    - the D1 quantities of the wall plan: ``e1 = ||P x - A_II^-1 x|| / ||A_II^-1 x||``
      for 5 random ``x`` and for ``x = Z^T g`` (``g`` the gradient at the first
      guess), ``rho = p^T A_II p / p^T P^-1 p`` for ``p = P Z^T g``, and the Ritz
      values of ``P A_II`` from 200 steps of preconditioned CG (count above 2 and
      the largest). A pass condition for the arms whose ``P`` is the exact inverse
      of ``A_II`` (Dirichlet operator with pinned rings, or ``inactive``), printed
      for the others;
    - for the default arm, ``P`` against the principal block of ``A^-1``;
    - the Riesz map: ``A^-1 A x = x`` without a condition; with the Dirichlet
      operator, ``A g_A = g`` on the free nodes and ``g_A = 0`` on the rings (C5);
    - ``A`` against the Hessian of the taped regularisation terms.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    if COMM.size != 1:
        raise SystemExit("spd runs in serial: it assembles the operator with scipy")
    problem = build_problem(args.rundir, timesteps=args.timesteps, delta_t=args.delta_t,
                            alpha_T=args.alpha_T, alpha_u=args.alpha_u,
                            alpha_d=args.alpha_d, alpha_s=args.alpha_s,
                            **wall_options(args))
    Q1 = problem.Tic.function_space()
    ip = problem.inner_product
    n = Q1.dim()
    rng = np.random.default_rng(7)
    exact_inverse = (args.riesz_pc == "inactive"
                     or (args.prior_wall_bc == "dirichlet"
                         and args.wall_treatment == "pinned"))
    results.update(wall_settings=problem.wall_settings, exact_inverse_arm=exact_inverse)

    active = spd_active_set(args, problem, rng)
    results["active_set"] = args.active_set or ("rings-all" if args.wall_treatment
                                                == "pinned" else "first-guess")
    free = np.flatnonzero(~active).astype(PETSc.IntType)
    act = np.flatnonzero(active)
    say(f"free set: {free.size} of {n} nodes ({n - free.size} active); preconditioner "
        f"{'exact inverse of A_II' if exact_inverse else 'Z^T A^-1 Z'}")
    results.update(control_dofs=n, free=int(free.size))

    pmat, pctx = build_preconditioner_matrix(problem)
    iset = PETSc.IS().createGeneral(free, comm=PETSc.COMM_SELF)
    sub = pmat.createSubMatrix(iset, iset)
    sctx = sub.getPythonContext()

    def apply(kind, v):
        x = PETSc.Vec().createWithArray(np.ascontiguousarray(v, dtype=float))
        y = x.duplicate()
        if kind == "A":
            sub.mult(x, y)
        else:
            sctx.apply_riesz(x, y)
        return np.array(y.getArray(readonly=True), dtype=float)

    ok = True
    for kind, label in (("A", "Z^T A Z (preconditioning matrix)"),
                        ("P", "P (preconditioner)")):
        worst = 0.0
        for _ in range(5):
            x, y = rng.standard_normal(free.size), rng.standard_normal(free.size)
            Px, Py = apply(kind, x), apply(kind, y)
            # |y^T P x - x^T P y| against sqrt(x^T P x * y^T P y), the scale of a
            # bilinear form on these two vectors.
            asym = abs(np.dot(y, Px) - np.dot(x, Py)) / np.sqrt(
                abs(np.dot(x, Px) * np.dot(y, Py)))
            worst = max(worst, asym)
        ok &= verdict(f"symmetry of {label}", worst, 1e-12, results)

    # The assembled Neumann metric (``ip.form`` carries no condition). Its free
    # block is the operator that the masked matrix applies, also with the Dirichlet
    # operator, because the free set then excludes the rings.
    A = assemble(ip.form(TrialFunction(Q1), TestFunction(Q1))).petscmat
    indptr, indices, values = A.getValuesCSR()
    A_csr = sp.csr_matrix((values, indices, indptr), shape=(n, n))
    A_ff = A_csr[free][:, free].tocsc()
    x = rng.standard_normal(free.size)
    ok &= verdict("masked matrix against the assembled free block",
                  relative(apply("A", x), A_ff @ x), 1e-12, results)

    t0 = time.perf_counter()
    if not exact_inverse:
        # The default preconditioner against the principal free block of A^-1,
        # computed with an independent factorisation: solve A u = Z x and keep u on
        # the free set.
        lu = spla.splu(A_csr.tocsc())
        x = rng.standard_normal(free.size)
        full = np.zeros(n)
        full[free] = x
        ok &= verdict("preconditioner against the free block of A^-1 (scipy LU)",
                      relative(apply("P", x), lu.solve(full)[free]), 1e-10, results)

    # Eigenvalues of A_ff and of A, by shift-invert Lanczos for the smallest.
    def extremes(matrix):
        low = float(spla.eigsh(matrix, k=1, sigma=0.0, which="LM",
                               return_eigenvectors=False)[0])
        high = float(spla.eigsh(matrix, k=1, which="LA", return_eigenvectors=False)[0])
        return low, high

    lam_min, lam_max = extremes(A_ff)
    full_min, full_max = extremes(A_csr.tocsc())
    say(f"  A_ff eigenvalues in [{lam_min:.4e}, {lam_max:.4e}]; full A in "
        f"[{full_min:.4e}, {full_max:.4e}]; {time.perf_counter() - t0:.1f} s")
    results.update(A_ff_min=lam_min, A_ff_max=lam_max, A_min=full_min, A_max=full_max)
    # Positive means larger than roundoff on the scale of the largest eigenvalue.
    ok &= verdict("A_ff positive definite (-lambda_min / lambda_max)",
                  -lam_min / lam_max, -1e-12, results)
    ok &= verdict("A positive definite (-lambda_min / lambda_max)",
                  -full_min / full_max, -1e-12, results)
    rq = min(float(np.dot(v, apply("P", v)) / np.dot(v, v))
             for v in (rng.standard_normal(free.size) for _ in range(5)))
    results["P_min_rayleigh"] = rq
    ok &= verdict("P Rayleigh quotients positive (-min / upper bound)",
                  -rq * full_min, 0.0, results)

    # The Riesz map.
    if getattr(ip, "bcs", None):
        # C5: with the Dirichlet operator, g_A = A_D^-1 g is zero on the rings and
        # solves A g_A = g on the free rows.
        rings = ring_node_array(problem)
        gd = Function(Q1.dual())
        gd.dat.data[:] = rng.standard_normal(n)
        g_A = np.array(ip.riesz_map(gd).dat.data_ro, dtype=float)
        interior = np.setdiff1d(np.arange(n), rings)
        ok &= verdict("C5: Riesz map with the Dirichlet operator is zero on the rings",
                      float(np.max(np.abs(g_A[rings]))), 1e-12, results)
        ok &= verdict("C5: A g_A = g on the free nodes",
                      relative((A_csr @ g_A)[interior],
                               np.array(gd.dat.data_ro)[interior]), 1e-12, results)
    else:
        xf = Function(Q1)
        xf.dat.data[:] = rng.standard_normal(n)
        Ax = assemble(ip.form(xf, TestFunction(Q1)))
        back = ip.riesz_map(Ax)
        ok &= verdict("Riesz map: A^-1 A x = x", relative(np.array(back.dat.data_ro),
                                                          np.array(xf.dat.data_ro)),
                      1e-10, results)

    # ---- D1 of the wall plan: P against A_II^-1. A generator of its own, so that
    # the numbers above are drawn exactly as before the D1 part existed.
    rng_d1 = np.random.default_rng(11)
    lu_ff = spla.splu(A_ff)
    rf = problem.reduced_functional
    with stop_annotating():
        # The tape is replayed at the control value first, because with ring values
        # in the first guess it still holds the state of the free first guess.
        rf(problem.control.tape_value())
        g_full = np.array(rf.derivative(apply_riesz=False).dat.data_ro, dtype=float)
    g = g_full[free]
    e1_rows = []
    for k in range(6):
        xk = g if k == 5 else rng_d1.standard_normal(free.size)
        ref = lu_ff.solve(xk)
        e1_rows.append(relative(apply("P", xk), ref))
    e1 = max(e1_rows)
    # rho = p^T A_II p / p^T P^-1 p for p = P Z^T g. Since P^-1 p = Z^T g, the
    # denominator is p . g for every arm. For the default arm P^-1 is the Schur
    # complement S = A_II - A_IA A_AA^-1 A_AI, and p^T S p is also computed
    # independently as the energy y^T A y of p extended by the best values on the
    # active nodes (A_AA y_A = -A_AI p); the two must agree.
    p = apply("P", g)
    pAp = float(p @ (A_ff @ p))
    pPinvp = float(p @ g)
    rho = pAp / pPinvp
    pSp = pAp
    if act.size:
        A_AA = A_csr[act][:, act].tocsc()
        y_A = spla.spsolve(A_AA, -(A_csr[act][:, free] @ p))
        pSp = pAp + float(p @ (A_csr[free][:, act] @ y_A))
    if not exact_inverse:
        ok &= verdict("D1: p^T P^-1 p against p^T S p (Schur complement, scipy)",
                      abs(pPinvp - pSp) / abs(pSp), 1e-8, results)
    ritz = lanczos_from_pcg(lambda v: A_ff @ v, lambda v: apply("P", v),
                            rng_d1.standard_normal(free.size), 200)
    above2 = int(np.sum(ritz > 2.0))
    results.update(D1={"e1": e1, "e1_rows": e1_rows, "rho": rho, "pAp": pAp,
                       "pSp": pSp, "ritz_count": int(ritz.size),
                       "ritz_above_2": above2, "ritz_max": float(ritz[-1]),
                       "ritz_min": float(ritz[0])})
    say(f"  D1: e1 {e1:.3e}, rho {rho:.10g}, {ritz.size} Ritz values of P A_II in "
        f"[{ritz[0]:.10g}, {ritz[-1]:.6g}], {above2} above 2")
    if exact_inverse:
        ok &= verdict("D1: P against A_II^-1 (scipy LU), worst of 6 vectors", e1, 1e-10,
                      results)
        ok &= verdict("D1: |rho - 1|", abs(rho - 1.0), 1e-10, results)
        ok &= verdict("D1: largest |Ritz value of P A_II - 1|",
                      float(np.max(np.abs(ritz - 1.0))), 1e-8, results)

    # The metric against the Hessian of the taped regularisation terms. With no
    # misfit in the objective, generate_inverse_problem runs no time step, so this
    # tape is cheap. A smooth direction, as the Hessian harness uses.
    from taylor_diagnostics import make_perturbation
    import inverse as production
    produced = production.generate_inverse_problem(
        alpha_T=-1, alpha_u=-1, alpha_d=args.alpha_d, alpha_s=args.alpha_s,
        checkpointing_schedule=None, uimposed=False)
    rf_reg = produced["reduced_functional"]
    # generate_inverse_problem loads the mesh again, so this tape lives on a mesh
    # object of its own. The direction is made on each mesh from the same node
    # coordinates (smooth-stable), and the two meshes have the same numbering,
    # which the comparison of the two directions below confirms.
    Q1_reg = produced["control"].function_space()
    h_reg = make_perturbation(Q1_reg, "smooth-stable", 1)
    h = make_perturbation(Q1, "smooth-stable", 1)
    ok &= verdict("direction on the two meshes",
                  relative(np.array(h_reg.dat.data_ro), np.array(h.dat.data_ro)),
                  1e-14, results)
    with stop_annotating():
        rf_reg(produced["control"])
        rf_reg.derivative()
        H_reg = np.array(rf_reg.hessian(h_reg, apply_riesz=False).dat.data_ro,
                         dtype=float)
        Ah = np.array(assemble(ip.form(h, TestFunction(Q1))).dat.data_ro, dtype=float)
    h_arr = np.array(h.dat.data_ro, dtype=float)
    results.update(hAh=float(np.dot(h_arr, Ah)), hHreg_h=float(np.dot(h_arr, H_reg)))
    say(f"  <h, A h> {np.dot(h_arr, Ah):.12e}, <h, H_reg h> {np.dot(h_arr, H_reg):.12e}")
    ok &= verdict("A h against the Hessian of the taped regularisation",
                  relative(Ah, H_reg), 1e-6, results)
    return ok


# ---------------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------------

def peak_rss_gb():
    """Peak resident memory of this process in GB, and the maximum over the ranks.

    ``ru_maxrss`` is in bytes on macOS and in kilobytes on Linux.
    """
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1e-9 if sys.platform == "darwin" else 1e-6
    local = rss * scale
    return local, COMM.allreduce(local, op=MPI.MAX), COMM.allreduce(local, op=MPI.SUM)


def check_timing(args, results):
    """Cost of each call and memory per rank on the production objective.

    Not a correctness check: it measures what the run plan needs. Two calls each of
    the functional, the gradient and the Hessian-vector product, the second of each
    being the steady cost (the first builds solvers and kernels). It also prints
    ``<h, H h>`` of the full objective at the first guess in the smooth direction
    of the harness, with ``<h, A h>`` beside it: a negative value shows negative
    curvature that survives the regularisation. Fails only if a number is not finite.
    """
    from taylor_diagnostics import make_perturbation
    t0 = time.perf_counter()
    problem = build_problem(args.rundir, timesteps=args.timesteps, delta_t=args.delta_t,
                            alpha_T=args.alpha_T, alpha_u=args.alpha_u,
                            alpha_d=args.alpha_d, alpha_s=args.alpha_s,
                            make_reference=args.make_reference)
    results["time_build"] = time.perf_counter() - t0
    rss_after_tape = peak_rss_gb()
    rf = problem.reduced_functional
    Q1 = problem.Tic.function_space()
    m = Function(Q1).assign(problem.Tic)
    h = make_perturbation(Q1, "smooth-stable", 1)
    times = {"functional": [], "gradient": [], "hessian": []}
    with stop_annotating():
        for _ in range(2):
            t = time.perf_counter()
            J = float(rf(m))
            times["functional"].append(time.perf_counter() - t)
            t = time.perf_counter()
            rf.derivative(apply_riesz=False)
            times["gradient"].append(time.perf_counter() - t)
        for _ in range(2):
            t = time.perf_counter()
            Hh = rf.hessian(h, apply_riesz=False)
            times["hessian"].append(time.perf_counter() - t)
        Ah = assemble(problem.inner_product.form(h, TestFunction(Q1)))
    hHh = float(assemble(Hh(h)))
    hAh = float(assemble(Ah(h)))
    rss = peak_rss_gb()
    steady = {k: v[-1] for k, v in times.items()}
    results.update(J=J, hHh_full=hHh, hAh=hAh, times=times,
                   hessian_per_forward=steady["hessian"] / steady["functional"],
                   gradient_per_forward=steady["gradient"] / steady["functional"],
                   peak_rss_after_tape_gb={"rank0": rss_after_tape[0],
                                           "max": rss_after_tape[1],
                                           "sum": rss_after_tape[2]},
                   peak_rss_gb={"rank0": rss[0], "max": rss[1], "sum": rss[2]},
                   weights=problem.weights,
                   initial_misfit=problem.initial_misfit(),
                   initial_misfit_floor=problem.initial_misfit_floor)
    say(f"  J {J:.10e}; <h,Hh> full objective {hHh:.6e}, <h,Ah> {hAh:.6e}")
    say(f"  functional {times['functional']}, gradient {times['gradient']}, "
        f"hessian {times['hessian']} s; steady H/F {results['hessian_per_forward']:.2f}, "
        f"G/F {results['gradient_per_forward']:.2f}")
    say(f"  peak RSS per rank: max {rss[1]:.2f} GB, sum {rss[2]:.2f} GB "
        f"(after taping: max {rss_after_tape[1]:.2f} GB)")
    say(f"  initial misfit {results['initial_misfit']:.6e}, floor "
        f"{problem.initial_misfit_floor:.6e}; c_d {problem.weights['c_d']:.6e}, "
        f"c_s {problem.weights['c_s']:.6e}")
    finite = all(np.isfinite(v) for v in (J, hHh, hAh))
    return verdict("all numbers finite (0 = yes)", 0.0 if finite else 1.0, 0.0, results)


# ---------------------------------------------------------------------------------
# gn and gn-curvature
# ---------------------------------------------------------------------------------

def gn_directions(Q1, zero_rings=False):
    """``v``: the smooth-stable field with seed 1; ``w``: a random field with seed 2.

    ``w`` is scaled to a maximum of 0.1. It is drawn per rank, so it is the same
    field only on the same number of ranks; ``gn`` runs in serial. With
    ``zero_rings`` both are set to zero on the ring nodes: with pinned rings the
    Krylov solve applies the products only to such directions, and the Neumann
    regularisation Hessian and the Dirichlet metric agree on the free rows only
    for them.
    """
    from taylor_diagnostics import make_perturbation
    v = make_perturbation(Q1, "smooth-stable", 1)
    w = Function(Q1, name="Random_Direction")
    rng = np.random.default_rng(2)
    w.dat.data[:] = rng.standard_normal(w.dat.data.shape)
    scale = COMM.allreduce(float(np.max(np.abs(w.dat.data_ro))), op=MPI.MAX)
    w.dat.data[:] *= 0.1 / scale
    if zero_rings:
        with stop_annotating():
            for name in ("bottom", "top"):
                DirichletBC(Q1, 0.0, name).apply(v)
                DirichletBC(Q1, 0.0, name).apply(w)
    return v, w


def cylinder_weights(problem, timesteps, Tobs=None, u_last=None):
    """The outer weights of the cylindrical terms, computed from the data alone.

    In ``generate_inverse_problem`` the alpha weights are Real coefficients inside the
    forms, and the outer factors are ``norm_obs / norm_u_surface`` (velocity, one per
    step), 1 (temperature), ``norm_obs / norm_damping`` and ``norm_obs /
    norm_smoothing``, with

        norm_obs       = int Tobs^2 dx,
        norm_u_surface = int_top |uobs_{N-1}|^2 ds,
        norm_damping   = int (Tobs - Taverage)^2 dx,
        norm_smoothing = int |grad(Tobs - Taverage)|^2 dx.

    Args:
        problem: the ``CylindricalProblem``; the process is in its run directory.
        timesteps: the number of steps of the tape.
        Tobs: the observed temperature to use, default the reference state.
        u_last: the observed surface velocity of the last step, default the
            reference state.

    Returns:
        list of ``(description, weight)`` in tape order: the velocity terms of the
        time loop, then the temperature, damping and smoothing terms.
    """
    from firedrake import CheckpointFile
    from gadopt import ds_t
    weights = problem.weights
    with stop_annotating():
        if Tobs is None:
            Tobs = problem.Tobs
        if u_last is None:
            with CheckpointFile("Checkpoint_State.h5", "r") as f:
                u_last = f.load_function(problem.mesh, "Velocity", idx=timesteps - 1)
        Tav = problem.Taverage
        norm_obs = float(assemble(Tobs ** 2 * dx))
        norm_u = float(assemble(dot(u_last, u_last) * ds_t))
        norm_damping = float(assemble((Tobs - Tav) ** 2 * dx))
        norm_smoothing = float(assemble(dot(grad(Tobs - Tav), grad(Tobs - Tav)) * dx))
    out = []
    if weights["alpha_u"] > 0:
        out += [(f"velocity step {n}, norm_obs / norm_u_surface", norm_obs / norm_u)
                for n in range(timesteps)]
    if weights["alpha_T"] > 0:
        out.append(("temperature, 1", 1.0))
    if weights["alpha_d"] > 0:
        out.append(("damping, norm_obs / norm_damping", norm_obs / norm_damping))
    if weights["alpha_s"] > 0:
        out.append(("smoothing, norm_obs / norm_smoothing", norm_obs / norm_smoothing))
    return out


def build_gn_problem(args):
    """The production problem and its expected number of quadratic terms."""
    from gauss_newton import expected_term_count_cylinder
    problem = build_problem(args.rundir, timesteps=args.timesteps, delta_t=args.delta_t,
                            alpha_T=args.alpha_T, alpha_u=args.alpha_u,
                            alpha_d=args.alpha_d, alpha_s=args.alpha_s,
                            make_reference=args.make_reference, **wall_options(args))
    return problem, expected_term_count_cylinder(problem.weights, args.timesteps)


def check_gn(args, results):
    """G1 to G7, G9, G11 (values) and G13 of the Gauss-Newton product."""
    import gn_checks
    from gauss_newton import GaussNewtonOperator

    if COMM.size != 1:
        raise SystemExit("gn runs in serial")
    t0 = time.perf_counter()
    problem, count = build_gn_problem(args)
    results["time_taping"] = time.perf_counter() - t0
    # The reference state exists now; the second tape of G3 reads it.
    args.make_reference = False
    rf = problem.reduced_functional
    Q1 = problem.Tic.function_space()
    pinned = args.wall_treatment == "pinned"
    v, w = gn_directions(Q1, zero_rings=pinned)
    m0 = Function(Q1).assign(problem.control.tape_value())
    parts = set(args.gn_parts)
    ok = True
    if parts == {"G3"}:
        # The first tape is the tape of G3.
        return check_gn_zero_residual(args, results, problem, count)
    if "G1-G11" not in parts:
        if "G13" in parts:
            ok &= check_gn_predicted_fall(results, problem, count, m0)
        if "G3" in parts:
            problem, count = build_gn_problem(args)
            ok &= check_gn_zero_residual(args, results, problem, count)
        return ok
    with stop_annotating():
        rf(m0)
        operator = GaussNewtonOperator(rf, expected_count=count)
        say("## G1")
        ok &= gn_checks.check_terms(operator, cylinder_weights(problem, args.timesteps),
                                    results)
        say("## G2")
        ok &= gn_checks.check_first_variation(operator, problem.inner_product, results)
        say("## G4 to G7")
        _, metric = build_preconditioner_matrix(problem)
        regularisation = [t for t in operator.terms
                          if t.state.output.function_space()
                          == problem.Tic_true.function_space()
                          and t.state.output.name() == "T_0"]
        # With pinned rings the Neumann regularisation Hessian A_N v and the
        # Dirichlet metric agree on the free rows only, for directions that are zero
        # on the rings; the ring rows are left out of G6 as on the box.
        ok &= gn_checks.check_products(operator, metric, v, w, results,
                                       has_regularisation=True,
                                       regularisation_terms=regularisation,
                                       fixed_nodes=(ring_node_array(problem) if pinned
                                                    else None))
        say("## G9")
        ok &= gn_checks.check_stale_guard(problem, operator, v, results)
        say("## G11 (values only)")
        rf(m0)
        values = gn_checks.first_direction_curvature(problem, operator)
        results["G11"] = values
        say(f"    J {values['J']:.10e}, pAp {values['pAp']:.6e}, pHp/pAp "
            f"{values['pHp_over_pAp']:.6g}, pH_GN p/pAp {values['pHGNp_over_pAp']:.6g}, "
            f"dropped {values['dropped_over_pAp']:.6g}")
        ok &= verdict("G11 numbers finite (0 = yes)",
                      0.0 if all(np.isfinite(list(values.values()))) else 1.0, 0.0, results)

    if "G13" in parts:
        ok &= check_gn_predicted_fall(results, problem, count, m0)
    if "G3" in parts:
        problem, count = build_gn_problem(args)
        ok &= check_gn_zero_residual(args, results, problem, count)
    return ok


def check_gn_predicted_fall(results, problem, count, m0):
    """G13 on the cylinder: three one-iteration TAO runs from the first guess."""
    import gn_checks
    rf = problem.reduced_functional
    say("## G13")

    def build_again():
        # One tape for the three runs: each starts at the first guess again.
        with stop_annotating():
            rf(m0)
        return problem, count
    # The cylinder cases: the converged Gauss-Newton solve with a tolerance of 0.5
    # (a product costs about 1.6 forward runs here, and the box already tests the
    # tolerance 1e-2), the solve cut at a small radius, and a full solve of at most
    # three products.
    cases = (("gn, inside the radius", "gn", 1e4, 20, "CONVERGED_RTOL",
              {"tao_bnk_ksp_rtol": 0.5}),
             ("gn, on the radius", "gn", 1e-3, 20, "CONVERGED_STEP_LENGTH"),
             ("full", "full", 0.79, 3, None))
    return gn_checks.check_predicted_fall(build_again, results, cases=cases)


def check_gn_zero_residual(args, results, problem, count):
    """G3 on the cylinder, on a tape of its own, because the data change for good."""
    import gn_checks
    from gauss_newton import GaussNewtonOperator
    say("## G3 (on a new tape, the data change for good)")
    ok = True
    rf = problem.reduced_functional
    Q1 = problem.Tic.function_space()
    v, w = gn_directions(Q1)
    with stop_annotating():
        rf(Function(Q1).assign(problem.Tic))
        first = GaussNewtonOperator(rf, expected_count=count)
        labels, data_terms = gn_checks.zero_residual_cylinder(problem, first)
        operator = GaussNewtonOperator(rf, expected_count=count)
        # The weights after the change, against the data after the change: the new
        # observed temperature is the final temperature, and the new surface
        # velocity of the last step is that of the last mixed state.
        velocity_terms = [t for t in operator.terms if len(t.state.output.function_space()) > 1]
        T_final = problem.T.block_variable.saved_output
        u_final = (velocity_terms[-1].state.saved_output.subfunctions[0]
                   if velocity_terms else None)
        changed = cylinder_weights(problem, args.timesteps, Tobs=T_final, u_last=u_final)
        sub = {}
        ok &= gn_checks.check_terms(operator, changed, sub, check_id="G3-weights")
        results["G3_weights"] = sub
        results.setdefault("tests", []).extend(sub.get("tests", []))
        ok &= gn_checks.check_zero_residual(operator, data_terms, v, w, results)
    return ok


def check_gn_curvature(args, results):
    """Curvature along the first CG direction at the first guess, on any rank count."""
    import gn_checks
    from gauss_newton import GaussNewtonOperator

    t0 = time.perf_counter()
    problem, count = build_gn_problem(args)
    results["time_taping"] = time.perf_counter() - t0
    rss_tape = peak_rss_gb()
    rf = problem.reduced_functional
    with stop_annotating():
        rf(Function(problem.Tic.function_space()).assign(problem.Tic))
        t0 = time.perf_counter()
        operator = GaussNewtonOperator(rf, expected_count=count)
        results["time_operator"] = time.perf_counter() - t0
        values = gn_checks.first_direction_curvature(problem, operator)
    rss = peak_rss_gb()
    results.update(values)
    results.update(gn_terms=operator.describe(), weights=problem.weights,
                   linear_defect=operator.linear_defects,
                   peak_rss_after_tape_gb={"rank0": rss_tape[0], "max": rss_tape[1],
                                           "sum": rss_tape[2]},
                   peak_rss_gb={"rank0": rss[0], "max": rss[1], "sum": rss[2]},
                   control_dofs=problem.Tic.function_space().dim())
    say(f"  J {values['J']:.10e}; pAp {values['pAp']:.6e}; pHp/pAp "
        f"{values['pHp_over_pAp']:.6g}; pH_GN p/pAp {values['pHGNp_over_pAp']:.6g}; "
        f"dropped (pHp - pH_GN p)/pAp {values['dropped_over_pAp']:.6g}")
    say(f"  times: forward {values['time_forward']:.1f} s, gradient "
        f"{values['time_gradient']:.1f} s, full product {values['time_full_product']:.1f} s, "
        f"GN product {values['time_gn_product']:.1f} s; peak RSS per rank max "
        f"{rss[1]:.2f} GB, sum {rss[2]:.2f} GB")
    finite = all(np.isfinite([values[k] for k in ("J", "pAp", "pHp", "pHGNp")]))
    with stop_annotating():
        for path in args.control_files or []:
            row = control_ring_values(problem, path)
            results.setdefault("controls", []).append(row)
            finite &= bool(np.isfinite(row["delta_ring"]))
        if args.curvature_at_control:
            row = curvature_at_control(problem, operator, args.curvature_at_control)
            results["curvature_at_control"] = row
            values = [row[k] for k in ("J", "pAp", "pHp", "pHGNp")]
            finite &= bool(np.all(np.isfinite(values)))
    return verdict("all numbers finite (0 = yes)", 0.0 if finite else 1.0, 0.0, results)


def load_control_onto(problem, path):
    """A saved control moved onto the problem's control space by node coordinates.

    The file holds its own copy of the mesh, which firedrake loads as a separate
    mesh object with its own numbering and, in parallel, its own distribution.
    Every rank gathers the coordinates and values of all nodes of the loaded field
    (66 048 nodes, about 2 MB) and takes, for each of its own nodes, the value of
    the nearest loaded node. The largest match distance is returned; it is 0 when
    the two meshes are the same.

    Returns:
        ``(m, distance, iteration)``: a Function in the control space, the largest
        match distance over the ranks, and the file's ``iteration`` attribute or
        None.
    """
    from firedrake import CheckpointFile, VectorFunctionSpace
    from scipy.spatial import cKDTree
    with CheckpointFile(str(path), "r") as f:
        mesh_b = f.load_mesh("firedrake_default_extruded")
        x_b = f.load_function(mesh_b, "Control")
        try:
            iteration = int(f.get_attr("/", "iteration"))
        except Exception:  # noqa: BLE001 -- the final-control files carry none
            iteration = None
    xy_b = Function(VectorFunctionSpace(mesh_b, "CG", 1)).interpolate(mesh_b.coordinates)
    n_b = x_b.function_space().nodes.owned.local_size
    coords = np.concatenate(COMM.allgather(np.array(xy_b.dat.data_ro[:n_b])))
    values = np.concatenate(COMM.allgather(np.array(x_b.dat.data_ro[:n_b])))
    Q1 = problem.Tic.function_space()
    xy = Function(VectorFunctionSpace(problem.mesh, "CG", 1)).interpolate(
        problem.mesh.coordinates)
    # Every local node, ghosts included, gets its value, so no halo exchange is
    # needed afterwards.
    distance, index = cKDTree(coords).query(np.array(xy.dat.data_ro_with_halos))
    m = Function(Q1, name="Loaded_Control")
    m.dat.data_wo_with_halos[:] = values[index]
    largest = COMM.allreduce(float(np.max(distance)) if distance.size else 0.0,
                             op=MPI.MAX)
    return m, largest, iteration


def control_ring_values(problem, path):
    """J of a saved control as saved and with the ring values imposed (forward runs only).

    ``Delta_ring = J(pinned) - J(as saved)`` is an upper bound of the rise of the
    floor of J that pinning causes at this control. The rings are set with the
    values of the temperature conditions, bottom 1 and top 0.
    """
    m, distance, iteration = load_control_onto(problem, path)
    rf = problem.reduced_functional
    J_saved = float(rf(m))
    reg_saved = problem.prior_term(m)
    pinned = Function(m.function_space()).assign(m)
    for name, value in (("bottom", 1.0), ("top", 0.0)):
        DirichletBC(m.function_space(), value, name).apply(pinned)
    J_pinned = float(rf(pinned))
    reg_pinned = problem.prior_term(pinned)
    row = {"control": str(path), "iteration": iteration, "match_distance": distance,
           "J_saved": J_saved, "J_pinned": J_pinned, "delta_ring": J_pinned - J_saved,
           "regularisation_saved": reg_saved, "regularisation_pinned": reg_pinned,
           "delta_reg": reg_pinned - reg_saved}
    say(f"  control {path} (iteration {iteration}, match distance {distance:.1e}): "
        f"J {J_saved:.10e} as saved, {J_pinned:.10e} with the rings at 1 and 0; "
        f"Delta_ring {row['delta_ring']:+.4e} (regularisation part "
        f"{row['delta_reg']:+.4e})")
    return row


def curvature_at_control(problem, operator, path):
    """Curvature along ``p = A_N^-1 g`` at a saved control, free rings, Neumann metric.

    The same quantities as ``gn_checks.first_direction_curvature`` at the first
    guess, at another point: J, the gradient, ``pAp``, ``pHp / pAp``,
    ``pH_GN p / pAp`` and the dropped term ``(pHp - pH_GN p) / pAp``. The metric is
    the Neumann ``2 c_d M + 2 c_s K`` of the free-ring runs, built here beside the
    problem's metric, because the problem can carry the Dirichlet operator.
    """
    import gn_checks
    from cylindrical_problem import make_inner_product
    m, distance, iteration = load_control_onto(problem, path)
    w = problem.weights
    ip = make_inner_product(problem.Tic.function_space(), "regularisation",
                            c_d=2 * w["metric_c_d"], c_s=2 * w["metric_c_s"])
    rf = operator.rf
    out = {"control": str(path), "iteration": iteration, "match_distance": distance}
    t0 = time.perf_counter()
    out["J"] = float(rf(m))
    out["time_forward"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    g = gn_checks.cofunction_copy(rf.derivative(apply_riesz=False))
    out["time_gradient"] = time.perf_counter() - t0
    p = ip.riesz_map(g)
    pAp = float(assemble(ip.form(p, p)))
    t0 = time.perf_counter()
    Hp = gn_checks.full_hessian(rf, p)
    out["time_full_product"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    Gp = operator.action(p)
    out["time_gn_product"] = time.perf_counter() - t0
    pHp, pGp = gn_checks.pairing(Hp, p), gn_checks.pairing(Gp, p)
    out.update(gradient_dual_norm=float(np.sqrt(gn_checks.pairing(g, p))), pAp=pAp,
               pHp=pHp, pHGNp=pGp, pHp_over_pAp=pHp / pAp, pHGNp_over_pAp=pGp / pAp,
               dropped_over_pAp=(pHp - pGp) / pAp)
    say(f"  at control {path} (iteration {iteration}): J {out['J']:.10e}, |g|_A^-1 "
        f"{out['gradient_dual_norm']:.4e}, pHp/pAp {out['pHp_over_pAp']:.6g}, "
        f"pH_GN p/pAp {out['pHGNp_over_pAp']:.6g}, dropped "
        f"{out['dropped_over_pAp']:.6g}")
    return out


# ---------------------------------------------------------------------------------
# ring-report and walls-step: the ring values of saved controls, off the tape
# ---------------------------------------------------------------------------------

# The coefficients and the regularisation terms of the first gradient row of the
# P-ROL-L2 record (125 steps of 1.2e-5, production weights). The rebuild of the
# objective from the reference state must give these numbers before any other number
# of ``ring-report`` or ``walls-step`` is used. The row belongs to the first guess
# clipped into the bounds [0, 1]: both ROL and TAO project their first point onto the
# bounds, and 17 nodes of the first guess lie outside [0, 1] by at most 1.53e-5. That
# clip changes the smoothing term by 9.5e-8 (6e-7 relative), which is also the
# difference between ``taped_objective`` and the J of the first gradient row.
P_RECORD_C_D = 0.19942932282518036
P_RECORD_C_S = 0.0031385769401102276
P_RECORD_DAMPING_0 = 0.015375649655004403
P_RECORD_SMOOTHING_0 = 0.1564697773263818


class OffTapeObjective:
    """The regularisation part of the cylindrical objective, rebuilt from a reference state.

    ``build_problem`` tapes the forward model, which at 125 steps does not fit a
    short check. The two regularisation terms need no forward model: they are exact
    quadratic forms of the control,

        damping   = c_d int (T0 - Taverage)^2 dx,
        smoothing = c_s int |grad(T0 - Taverage)|^2 dx,

    with ``T0`` the L2 projection of the Q1 control into DQ2 (``inverse.py``, the
    damping and smoothing terms) and ``c_d = alpha_d norm_obs / norm_damping``,
    ``c_s = alpha_s norm_obs / norm_smoothing`` (``cylindrical_problem.build_problem``).
    This class reads the mesh, the observed final temperature and the layer average
    from ``Checkpoint_State.h5`` and builds exactly these numbers, and the first
    guess of ``inverse.py``, the Q1 projection of the observed final temperature.

    Serial only: the node matching of ``load_control`` and the scipy matrix of
    ``metric_matrix`` work on the whole mesh in one process.

    Args:
        rundir: directory that holds ``Checkpoint_State.h5`` of the trajectory.
        timesteps: the number of steps of that trajectory.
        alpha_d, alpha_s: the production weights of the two terms.
    """

    def __init__(self, rundir, timesteps, alpha_d=1e-2, alpha_s=1e-1):
        from pathlib import Path
        from firedrake import (CheckpointFile, DirichletBC, FunctionSpace,
                               VectorFunctionSpace)
        if COMM.size != 1:
            raise SystemExit("ring-report and walls-step run in serial")
        path = Path(rundir) / "Checkpoint_State.h5"
        with CheckpointFile(str(path), "r") as f:
            self.mesh = f.load_mesh("firedrake_default_extruded")
            self.mesh.cartesian = False
            self.Tobs = f.load_function(self.mesh, "Temperature", idx=timesteps - 1)
            self.Taverage = f.load_function(self.mesh, "Average_Temperature", idx=0)
        self.Q1 = FunctionSpace(self.mesh, "CG", 1)
        self.DQ = FunctionSpace(self.mesh, "DQ", 2)
        # The first guess of inverse.py: the L2 projection of the observed final
        # temperature into Q1, with the default solver of ``project``.
        self.first_guess = Function(self.Q1, name="First_Guess").project(self.Tobs)
        # The point at which every optimiser evaluates its first gradient: the
        # first guess projected onto the bounds [0, 1].
        self.first_guess_clipped = Function(self.Q1, name="First_Guess_Clipped")
        self.first_guess_clipped.dat.data[:] = np.clip(self.first_guess.dat.data_ro,
                                                       0.0, 1.0)
        Tobs, Tav = self.Tobs, self.Taverage
        norm_obs = float(assemble(Tobs ** 2 * dx))
        norm_damping = float(assemble((Tobs - Tav) ** 2 * dx))
        norm_smoothing = float(assemble(dot(grad(Tobs - Tav), grad(Tobs - Tav)) * dx))
        self.c_d = alpha_d * norm_obs / norm_damping
        self.c_s = alpha_s * norm_obs / norm_smoothing
        # The two rings: node indices of the Q1 space on r = 1.22 ("bottom", T = 1)
        # and r = 2.22 ("top", T = 0), the boundaries of ``temp_bcs`` in inverse.py.
        self.rings = {"bottom": np.sort(DirichletBC(self.Q1, 1.0, "bottom").nodes),
                      "top": np.sort(DirichletBC(self.Q1, 0.0, "top").nodes)}
        self.ring_values = {"bottom": 1.0, "top": 0.0}
        xy = Function(VectorFunctionSpace(self.mesh, "CG", 1)).interpolate(
            self.mesh.coordinates)
        self.node_xy = np.array(xy.dat.data_ro, dtype=float)

    def regularisation_terms(self, m):
        """``(damping, smoothing)`` of the objective at the Q1 control ``m``."""
        with stop_annotating():
            T0 = Function(self.DQ).project(m)
            damping = self.c_d * float(assemble((T0 - self.Taverage) ** 2 * dx))
            smoothing = self.c_s * float(assemble(
                dot(grad(T0 - self.Taverage), grad(T0 - self.Taverage)) * dx))
        return damping, smoothing

    def check_against_record(self, results):
        """The pass condition before any number of the report is used.

        ``c_d`` and ``c_s`` against the P-ROL-L2 record to 1e-10 relative, and the
        two terms of the rebuilt first guess, clipped into [0, 1], against its first
        gradient row to 1e-8.
        """
        damping, smoothing = self.regularisation_terms(self.first_guess_clipped)
        results.update(c_d=self.c_d, c_s=self.c_s, first_guess_damping=damping,
                       first_guess_smoothing=smoothing)
        ok = verdict("c_d against the P-ROL-L2 record",
                     abs(self.c_d - P_RECORD_C_D) / P_RECORD_C_D, 1e-10, results)
        ok &= verdict("c_s against the P-ROL-L2 record",
                      abs(self.c_s - P_RECORD_C_S) / P_RECORD_C_S, 1e-10, results)
        ok &= verdict("damping of the first guess against iteration 0 of P-ROL-L2",
                      abs(damping - P_RECORD_DAMPING_0) / P_RECORD_DAMPING_0, 1e-8,
                      results)
        ok &= verdict("smoothing of the first guess against iteration 0 of P-ROL-L2",
                      abs(smoothing - P_RECORD_SMOOTHING_0) / P_RECORD_SMOOTHING_0,
                      1e-8, results)
        return ok

    def load_control(self, path):
        """A saved control moved onto this mesh by node coordinates.

        A control file holds its own copy of the mesh, which firedrake loads as a
        separate mesh object with its own node numbering. The nodes are matched by
        their coordinates (nearest neighbour), and the largest match distance is
        returned so that the caller can see that the two meshes are the same.

        Returns:
            ``(m, distance, iteration)``: the control as a Q1 Function on this mesh,
            the largest match distance, and the ``iteration`` attribute of the file
            or None.
        """
        from firedrake import CheckpointFile, FunctionSpace, VectorFunctionSpace
        from scipy.spatial import cKDTree
        with CheckpointFile(str(path), "r") as f:
            mesh_b = f.load_mesh("firedrake_default_extruded")
            x_b = f.load_function(mesh_b, "Control")
            try:
                iteration = int(f.get_attr("/", "iteration"))
            except Exception:  # noqa: BLE001 -- the final-control files carry none
                iteration = None
        xy_b = Function(VectorFunctionSpace(mesh_b, "CG", 1)).interpolate(
            mesh_b.coordinates)
        if x_b.function_space().ufl_element() != FunctionSpace(mesh_b, "CG", 1).ufl_element():
            raise ValueError(f"the control of {path} is not a Q1 field")
        distance, index = cKDTree(np.array(xy_b.dat.data_ro)).query(self.node_xy)
        m = Function(self.Q1, name="Control")
        m.dat.data[:] = np.array(x_b.dat.data_ro)[index]
        return m, float(np.max(distance)), iteration

    def pinned(self, m):
        """A copy of ``m`` with the ring values imposed: 1 on the bottom, 0 on the top."""
        out = Function(self.Q1).assign(m)
        for name, nodes in self.rings.items():
            out.dat.data[nodes] = self.ring_values[name]
        return out

    def ring_statistics(self, m, tolerance=1e-12):
        """Deviation of ``m`` from the ring values, and the ring nodes at a bound.

        A node is at a bound when it lies within ``tolerance`` of 0 or of 1, the
        bounds of every run. On the bottom ring the upper bound is the wall value,
        on the top ring the lower bound.
        """
        values = np.array(m.dat.data_ro, dtype=float)
        out = {}
        for name, nodes in self.rings.items():
            dev = values[nodes] - self.ring_values[name]
            out[name] = {"max_abs_dev": float(np.max(np.abs(dev))),
                         "rms_dev": float(np.sqrt(np.mean(dev ** 2))),
                         "at_lower": int(np.sum(values[nodes] <= tolerance)),
                         "at_upper": int(np.sum(values[nodes] >= 1 - tolerance)),
                         "inside": int(np.sum((values[nodes] > tolerance)
                                              & (values[nodes] < 1 - tolerance)))}
        return out

    def metric_form(self, u, v):
        """The Neumann metric ``2 c_d (u, v) + 2 c_s (grad u, grad v)`` of the runs."""
        return (2 * self.c_d * u * v + 2 * self.c_s * dot(grad(u), grad(v))) * dx

    def metric_matrix(self):
        """The assembled Neumann metric as a scipy CSR matrix."""
        import scipy.sparse as sp
        A = assemble(self.metric_form(TrialFunction(self.Q1),
                                      TestFunction(self.Q1))).petscmat
        indptr, indices, values = A.getValuesCSR()
        n = self.Q1.dim()
        return sp.csr_matrix((values, indices, indptr), shape=(n, n))


def check_ring_report(args, results):
    """Step 0b: the ring values of saved controls and the change of the regularisation.

    For every file of ``--control-files`` and for the first guess: the deviation of
    the ring values from 1 (bottom) and 0 (top), the ring nodes at a bound, and
    ``Delta_reg``, the change of damping plus smoothing when the ring values are
    set to 1 and 0. ``Delta_reg`` is exact, because both terms are quadratic forms
    of the control. It is one part of the change of J by pinning; the misfit part
    needs a forward run. Fails only when the rebuild does not reproduce the record.
    """
    objective = OffTapeObjective(args.rundir, args.timesteps)
    say(f"rebuilt: c_d {objective.c_d:.17g}, c_s {objective.c_s:.17g}")
    if not objective.check_against_record(results):
        say("  the rebuild does not reproduce the P-ROL-L2 record; no report")
        return False
    controls = [("first guess", objective.first_guess, 0.0, None),
                ("first guess clipped into [0, 1]", objective.first_guess_clipped,
                 0.0, None)]
    for path in args.control_files or []:
        m, distance, iteration = objective.load_control(path)
        controls.append((str(path), m, distance, iteration))
    rows = []
    for label, m, distance, iteration in controls:
        damping, smoothing = objective.regularisation_terms(m)
        damping_p, smoothing_p = objective.regularisation_terms(objective.pinned(m))
        row = {"control": label, "iteration": iteration, "match_distance": distance,
               "rings": objective.ring_statistics(m),
               "damping": damping, "smoothing": smoothing,
               "damping_pinned": damping_p, "smoothing_pinned": smoothing_p,
               "delta_reg": (damping_p + smoothing_p) - (damping + smoothing)}
        rows.append(row)
        say(f"  {label} (iteration {iteration}, match distance {distance:.1e}):")
        for name, stats in row["rings"].items():
            say(f"    {name:6s} ring: max |dev| {stats['max_abs_dev']:.4e}, rms "
                f"{stats['rms_dev']:.4e}, at 0: {stats['at_lower']}, at 1: "
                f"{stats['at_upper']}, inside: {stats['inside']}")
        say(f"    damping {damping:.10e} -> {damping_p:.10e}, smoothing "
            f"{smoothing:.10e} -> {smoothing_p:.10e}, Delta_reg {row['delta_reg']:+.4e}")
    results["controls"] = rows
    return True


def check_walls_step(args, results):
    """D3: where the saved free-ring Gauss-Newton step lies, as a report.

    ``d = m_1 - m_0`` with ``m_1`` the control after the step (``--step-control``)
    and ``m_0`` the first guess clipped into [0, 1], the point at which TAO starts
    (BNK projects the first point onto the bounds). Reported, with no pass
    condition on the values:

    - the share of the metric energy ``int (2 c_d d^2 + 2 c_s |grad d|^2) dx`` in
      the cells of the first 1, 2, 4 and 16 radial layers at the rings, and the
      share of the nodal norm squared in the nodes of those layers;
    - for two active sets close to the one of the solve (the ring nodes at a bound
      after the step, and a random half of each ring, seed 7): the same shares for
      ``d_I``, the step with zeros on the active nodes, whose metric energy is
      ``d_I^T A_II d_I``; the same shares for ``y``, the step with the best values
      on the active nodes (``A_AA y_A = -A_AI d_I``), whose metric energy is
      ``d_I^T S d_I`` with ``S`` the Schur complement that the preconditioner
      inverts; and the quotient ``d_I^T A_II d_I / d_I^T S d_I``.
    """
    import scipy.sparse.linalg as spla
    from firedrake import FunctionSpace
    objective = OffTapeObjective(args.rundir, args.timesteps)
    if not objective.check_against_record(results):
        say("  the rebuild does not reproduce the P-ROL-L2 record; no report")
        return False
    m1, distance, _ = objective.load_control(args.step_control)
    m0 = np.array(objective.first_guess_clipped.dat.data_ro, dtype=float)
    d_values = np.array(m1.dat.data_ro, dtype=float) - m0
    results["match_distance"] = distance
    results["clip_change_of_first_guess"] = float(np.linalg.norm(
        m0 - np.array(objective.first_guess.dat.data_ro)))

    # Radial levels of the nodes and radial layers of the cells. The annulus is an
    # extruded mesh, so the node radii take one value per level (129 levels for 128
    # cell layers); a cell lies between two consecutive levels, and its midpoint
    # radius gives its layer.
    radius = np.hypot(objective.node_xy[:, 0], objective.node_xy[:, 1])
    levels = np.unique(np.round(radius, 8))
    n_layers = levels.size - 1
    node_level = np.searchsorted(levels, np.round(radius, 8))
    DG0 = FunctionSpace(objective.mesh, "DQ", 0)
    from firedrake import SpatialCoordinate, sqrt
    X = SpatialCoordinate(objective.mesh)
    r_mid = np.array(Function(DG0).interpolate(sqrt(X[0] ** 2 + X[1] ** 2)).dat.data_ro)
    cell_layer = np.searchsorted(levels, r_mid) - 1
    say(f"  {levels.size} radial node levels, {n_layers} cell layers; match distance "
        f"{distance:.1e}; nodal norm of the clip of the first guess "
        f"{results['clip_change_of_first_guess']:.2e}")
    results.update(node_levels=int(levels.size), cell_layers=int(n_layers))

    depths = (1, 2, 4, 16)
    indicators = {}
    for L in depths:
        for side, mask in (("bottom", cell_layer < L),
                           ("top", cell_layer >= n_layers - L)):
            chi = Function(DG0)
            chi.dat.data[:] = mask.astype(float)
            indicators[(L, side)] = chi

    def shares(values):
        """Energy and nodal-norm shares of the field with these nodal values."""
        u = Function(objective.Q1)
        u.dat.data[:] = values
        density = 2 * objective.c_d * u * u + 2 * objective.c_s * dot(grad(u), grad(u))
        total = float(assemble(density * dx))
        nodal_total = float(np.dot(values, values))
        out = {"energy": total, "nodal_norm_sq": nodal_total}
        for L in depths:
            e = {side: float(assemble(indicators[(L, side)] * density * dx)) / total
                 for side in ("bottom", "top")}
            near = {"bottom": node_level <= L, "top": node_level >= n_layers - L}
            nn = {side: float(np.dot(values[near[side]], values[near[side]])) / nodal_total
                  for side in ("bottom", "top")}
            out[f"E{L}"] = e["bottom"] + e["top"]
            out[f"E{L}_bottom"], out[f"E{L}_top"] = e["bottom"], e["top"]
            out[f"N{L}"] = nn["bottom"] + nn["top"]
            out[f"N{L}_bottom"], out[f"N{L}_top"] = nn["bottom"], nn["top"]
        return out

    def show(label, s):
        say(f"    {label}: energy {s['energy']:.4e}, nodal {s['nodal_norm_sq']:.4e}; "
            + ", ".join(f"E{L} {s[f'E{L}']:.3f}" for L in depths) + "; "
            + ", ".join(f"N{L} {s[f'N{L}']:.3f}" for L in depths))

    results["step"] = shares(d_values)
    show("d (the step)", results["step"])

    A = objective.metric_matrix().tocsr()
    n = A.shape[0]
    rng = np.random.default_rng(7)
    ring_all = np.concatenate([objective.rings["bottom"], objective.rings["top"]])
    m1_values = np.array(m1.dat.data_ro, dtype=float)
    at_bound = ring_all[(m1_values[ring_all] <= 1e-12) | (m1_values[ring_all] >= 1 - 1e-12)]
    half = np.concatenate([rng.choice(nodes, nodes.size // 2, replace=False)
                           for nodes in objective.rings.values()])
    results["active_sets"] = {}
    for label, active in (("ring nodes at a bound after the step", at_bound),
                          ("a random half of each ring (seed 7)", half)):
        active = np.sort(active)
        free = np.setdiff1d(np.arange(n), active)
        d_I = d_values.copy()
        d_I[active] = 0.0
        # The best values on the active nodes for these free values: the minimiser
        # of y^T A y over y with y_I = d_I, which gives y^T A y = d_I^T S d_I.
        A_AA = A[active][:, active].tocsc()
        A_AI = A[active][:, free]
        y = d_I.copy()
        y[active] = spla.spsolve(A_AA, -(A_AI @ d_I[free]))
        e_I = float(d_I @ (A @ d_I))
        e_S = float(y @ (A @ y))
        entry = {"active_count": int(active.size), "dIAd_I": e_I, "dISd_I": e_S,
                 "quotient": e_I / e_S, "d_I": shares(d_I), "y": shares(y)}
        results["active_sets"][label] = entry
        say(f"  active set: {label}, {active.size} nodes; d_I^T A_II d_I / d_I^T S d_I "
            f"= {e_I:.4e} / {e_S:.4e} = {e_I / e_S:.4g}")
        show("d_I (zero on the active nodes)", entry["d_I"])
        show("y (best values on the active nodes)", entry["y"])
    return True


# ---------------------------------------------------------------------------------
# profile: where the time of a forward run and of a Gauss-Newton product goes
# ---------------------------------------------------------------------------------

def live_lu_solvers():
    """Every KSP of this process whose preconditioner is an LU factorisation.

    The solvers of the forward model and of the tangent-linear and adjoint sweeps
    are not returned by ``generate_inverse_problem``, so they are found among the
    live Python objects: every petsc4py KSP, and the KSP of every petsc4py SNES.
    The tape objects are frozen after taping (``build_problem``), and
    ``gc.get_objects`` does not list frozen objects, so the search unfreezes them
    and freezes them again afterwards. KSPs are told apart by their PETSc handle.

    Returns:
        dict ``{handle: KSP}``.
    """
    import gc
    found = {}
    gc.unfreeze()
    objects = gc.get_objects()
    gc.freeze()
    for obj in objects:
        try:
            if isinstance(obj, PETSc.SNES):
                ksp = obj.getKSP()
            elif isinstance(obj, PETSc.KSP):
                ksp = obj
            else:
                continue
            if ksp.handle and ksp.getPC().getType() == "lu":
                found.setdefault(ksp.handle, ksp)
        except Exception:  # noqa: BLE001 -- a destroyed object has no PC
            continue
    del objects
    return found


class SolveCounter:
    """Count the linear solves and the numeric factorisations of a set of KSPs.

    A KSP pre-solve and post-solve hook on each solver. A solve whose
    preconditioning matrix has a new PETSc object state (``PetscObjectStateGet``)
    since the last solve of that KSP triggers a new numeric LU factorisation in
    ``PCSetUp``; a solve with the same state reuses the factors. ``KSPSolve`` sets
    the KSP up, factorisation included, before it calls the pre-solve hook, so the
    time between the two hooks is the substitution and the Krylov work only.

    The hooks only read state, so the solves are unchanged.
    """

    def __init__(self, solvers):
        self.solvers = solvers
        self.last_state = {}
        self.reset()
        for handle, ksp in solvers.items():
            ksp.setPreSolve(self._pre(handle))
            ksp.setPostSolve(self._post(handle))

    def reset(self):
        """Start a new count."""
        self.solves = {h: 0 for h in self.solvers}
        self.factorisations = {h: 0 for h in self.solvers}
        self.solve_time = {h: 0.0 for h in self.solvers}
        self._t0 = {}

    def _pre(self, handle):
        def hook(ksp, rhs, x):
            P = ksp.getOperators()[1]
            state = (P.handle, P.stateGet())
            if self.last_state.get(handle) != state:
                self.factorisations[handle] += 1
                self.last_state[handle] = state
            self.solves[handle] += 1
            self._t0[handle] = time.perf_counter()
        return hook

    def _post(self, handle):
        def hook(ksp, rhs, x):
            self.solve_time[handle] += time.perf_counter() - self._t0.pop(handle)
        return hook


def factorisation_cost(ksp, repeats=3):
    """Time and memory of one LU factorisation and one solve with the operator of ``ksp``.

    A new KSP with MUMPS LU on the same assembled matrix. Timed, each the smallest
    of ``repeats`` runs: the first ``setUp`` (symbolic analysis plus numeric
    factorisation); a numeric factorisation alone, forced by a new matrix state with
    the same nonzero pattern (``MatAssemblyEnd`` increases the state, and ``PCSetUp``
    then reuses the symbolic analysis), which is what each solve of the forward model
    and of the sweeps pays when its matrix changed; and one ``solve`` (forward and
    backward substitution, ``MatSolve``). The MUMPS statistics of the factor:
    ``INFOG(29)`` the entries in the factors (negative: millions), ``INFOG(18)`` and
    ``INFOG(19)`` the memory in MB allocated for the factorisation on the largest
    process and summed over the processes.

    The matrix of the solver gets a new state, so its own solver factorises again at
    its next solve; the profile stages are timed before this function runs.
    """
    A, P = ksp.getOperators()
    out = {"size": int(P.getSize()[0])}
    new = PETSc.KSP().create(comm=ksp.getComm())
    new.setOperators(A, P)
    new.setType("preonly")
    pc = new.getPC()
    pc.setType("lu")
    pc.setFactorSolverType("mumps")
    t0 = time.perf_counter()
    new.setUp()
    out["first_setup_time"] = time.perf_counter() - t0
    numeric, solve = float("inf"), float("inf")
    b, x = P.createVecs()
    b.setRandom()
    for _ in range(repeats):
        P.assemble()
        t0 = time.perf_counter()
        new.setUp()
        numeric = min(numeric, time.perf_counter() - t0)
        t0 = time.perf_counter()
        new.solve(b, x)
        solve = min(solve, time.perf_counter() - t0)
    F = pc.getFactorMatrix()
    entries = int(F.getMumpsInfog(29))
    out.update(factor_time=numeric, solve_time=solve,
               factor_entries=entries if entries >= 0 else -entries * 10 ** 6,
               mumps_memory_mb_max=int(F.getMumpsInfog(18)),
               mumps_memory_mb_sum=int(F.getMumpsInfog(19)))
    new.destroy()
    return out


def check_profile(args, results):
    """Candidate 1, step 1a: the factorisation share of a forward run and of a GN product.

    PETSc's event log cannot be used in this environment: with logging on, the
    compiled pyop3 kernels begin an unregistered event (id -1) and PETSc reports an
    error at every kernel call. The shares are measured instead with hooks on the
    linear solvers:

    1. after a warm-up (one forward run, one gradient and one Gauss-Newton product,
       so that the solvers and kernels exist), every live KSP with an LU
       preconditioner gets a ``SolveCounter``;
    2. one forward run and one Gauss-Newton product are timed, each with the number
       of linear solves, of numeric factorisations (a new matrix state) and the time
       inside the solves, for each solver;
    3. for each solver, one factorisation and one solve on its present matrix are
       timed apart (``factorisation_cost``).

    The factorisation share of a stage is then the sum over the solvers of
    (factorisations x time of one numeric factorisation) over the wall time of the
    stage. The time between the solve hooks is the substitution (the factorisation
    runs before the pre-solve hook). The rest of the stage is assembly, the tape and
    Python. Fails only if a number is not finite.
    """
    from gauss_newton import GaussNewtonOperator
    problem, count = build_gn_problem(args)
    rf = problem.reduced_functional
    Q1 = problem.Tic.function_space()
    m0 = Function(Q1).assign(problem.control.tape_value())
    v, _ = gn_directions(Q1)
    with stop_annotating():
        t0 = time.perf_counter()
        rf(m0)
        rf.derivative(apply_riesz=False)
        operator = GaussNewtonOperator(rf, expected_count=count)
        operator.action(v)
        results["time_warm_up"] = time.perf_counter() - t0
        solvers = live_lu_solvers()
        counter = SolveCounter(solvers)
        stages = {}
        for name, call in (("forward", lambda: rf(m0)),
                           ("gn_product", lambda: operator.action(v))):
            counter.reset()
            t0 = time.perf_counter()
            call()
            wall = time.perf_counter() - t0
            stages[name] = {"wall": wall, "solves": dict(counter.solves),
                            "factorisations": dict(counter.factorisations),
                            "solve_time": dict(counter.solve_time)}
        costs = {h: factorisation_cost(ksp) for h, ksp in solvers.items()}
    ok = True
    names = {}
    for k, (h, ksp) in enumerate(sorted(solvers.items(), key=lambda kv: -costs[kv[0]]["size"])):
        names[h] = f"solver{k}"
        c = costs[h]
        say(f"  solver{k}: size {c['size']}, prefix {ksp.getOptionsPrefix()}, first "
            f"set-up {c['first_setup_time']:.3f} s, one numeric factorisation "
            f"{c['factor_time']:.3f} s, one solve {c['solve_time']:.4f} s, "
            f"factor entries {c['factor_entries']:.4e}, MUMPS memory "
            f"{c['mumps_memory_mb_max']} MB")
    results["solvers"] = {names[h]: {**costs[h], "prefix": solvers[h].getOptionsPrefix()}
                          for h in solvers}
    for name, st in stages.items():
        lu = sum(st["factorisations"][h] * costs[h]["factor_time"] for h in solvers)
        subst = sum(st["solve_time"].values())
        inside = lu + subst
        entry = {"wall": st["wall"], "lu_estimate": lu, "lu_share": lu / st["wall"],
                 "substitution_estimate": subst,
                 "substitution_share": subst / st["wall"],
                 "time_inside_solves": inside, "inside_share": inside / st["wall"],
                 "per_solver": {names[h]: {"solves": st["solves"][h],
                                           "factorisations": st["factorisations"][h],
                                           "time": st["solve_time"][h]}
                                for h in solvers}}
        results[name] = entry
        ok &= bool(np.isfinite(entry["lu_share"]))
        say(f"  {name}: wall {st['wall']:.2f} s; estimated factorisation {lu:.2f} s "
            f"({100 * entry['lu_share']:.1f} %), substitution (measured between the "
            f"hooks) {subst:.2f} s ({100 * entry['substitution_share']:.1f} %), linear "
            f"solves together {100 * entry['inside_share']:.1f} %")
        for h in solvers:
            if st["solves"][h]:
                say(f"      {names[h]}: {st['solves'][h]} solves, "
                    f"{st['factorisations'][h]} factorisations, {st['solve_time'][h]:.2f} s")
    rss = peak_rss_gb()
    results["peak_rss_gb"] = {"rank0": rss[0], "max": rss[1], "sum": rss[2]}
    return verdict("all numbers finite (0 = yes)", 0.0 if ok else 1.0, 0.0, results)


# ---------------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("check", choices=("rol-params", "objective", "hvp", "spd", "timing",
                                          "gn", "gn-curvature", "ring-report",
                                          "walls-step", "profile"))
    parser.add_argument("--rundir", default=None)
    parser.add_argument("--timesteps", type=int, default=5)
    parser.add_argument("--delta-t", type=float, default=1.2e-5)
    parser.add_argument("--make-reference", action="store_true")
    parser.add_argument("--alpha-T", type=float, default=cp.PRODUCTION_WEIGHTS["alpha_T"])
    parser.add_argument("--alpha-u", type=float, default=cp.PRODUCTION_WEIGHTS["alpha_u"])
    parser.add_argument("--alpha-d", type=float, default=cp.PRODUCTION_WEIGHTS["alpha_d"])
    parser.add_argument("--alpha-s", type=float, default=cp.PRODUCTION_WEIGHTS["alpha_s"])
    parser.add_argument("--fd", action="store_true",
                        help="hvp: also check the full objective against a central "
                             "difference of the gradient")
    parser.add_argument("--fd-eps", type=float, nargs="+", default=[1e-3, 1e-4])
    parser.add_argument("--json", default=None, help="write the results here")
    parser.add_argument("--gn-parts", nargs="+", default=["G1-G11", "G13", "G3"],
                        choices=("G1-G11", "G13", "G3"),
                        help="gn: the parts to run (default all). G1-G11 is G1, G2, G4 "
                             "to G7, G9 and G11 on one tape; G13 the three TAO runs on "
                             "the same tape; G3 a tape of its own")
    parser.add_argument("--control-files", nargs="+", default=None, metavar="PATH",
                        help="ring-report and gn-curvature: saved control files "
                             "(CheckpointFile with a 'Control' field) to report; "
                             "gn-curvature evaluates J as saved and with the ring "
                             "values imposed")
    parser.add_argument("--curvature-at-control", default=None, metavar="PATH",
                        help="gn-curvature: also the curvature along A_N^-1 g at this "
                             "saved control, free rings, Neumann metric")
    parser.add_argument("--wall-treatment", default="free", choices=("free", "pinned"),
                        help="ring bounds, as compare.py")
    parser.add_argument("--prior-wall-bc", default="none", choices=("none", "dirichlet"),
                        help="condition of the metric on the rings, as compare.py")
    parser.add_argument("--initial-guess-walls", action="store_true",
                        help="ring values in the first guess, as compare.py")
    parser.add_argument("--riesz-pc", default="schur", choices=("schur", "inactive"),
                        help="preconditioner on the inactive set, as compare.py")
    parser.add_argument("--active-set", default=None,
                        help="spd: first-guess, rings-half, rings-all or "
                             "rings-file:<record>; default rings-all with pinned rings, "
                             "first-guess otherwise")
    parser.add_argument("--zero-rings", action="store_true",
                        help="hvp --fd: a direction that is zero on the rings")
    parser.add_argument("--step-control", default=None, metavar="PATH",
                        help="walls-step: the control after the saved Gauss-Newton step")
    args = parser.parse_args(argv)
    if args.check != "rol-params" and args.rundir is None:
        parser.error("--rundir is needed for this check")
    from pathlib import Path
    json_path = Path(args.json).resolve() if args.json else None

    results = {"check": args.check, "argv": sys.argv, "ranks": COMM.size,
               "timesteps": args.timesteps, "delta_t": args.delta_t}
    t0 = time.perf_counter()
    say(f"### check {args.check}")
    ok = {"rol-params": check_rol_params, "objective": check_objective,
          "hvp": check_hvp, "spd": check_spd, "timing": check_timing,
          "gn": check_gn, "gn-curvature": check_gn_curvature,
          "ring-report": check_ring_report,
          "walls-step": check_walls_step,
          "profile": check_profile}[args.check](args, results)
    results["pass"] = bool(ok)
    results["wall_time"] = time.perf_counter() - t0
    say(f"### {args.check}: {'PASS' if ok else 'FAIL'} in {results['wall_time']:.1f} s")
    if json_path is not None and COMM.rank == 0:
        json_path.write_text(json.dumps(results, indent=1, default=str))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
