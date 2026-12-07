"""Driver of the box optimisation benchmark.

Builds the inverse problem from a reference state, runs one optimiser, and writes a
JSON record of the run. The record holds the twin-experiment measures at every
gradient evaluation and at every optimiser iteration, together with the tape sweep
counts, so that runs with different optimisers can be compared by forward-solve
budget and not by iteration count.

Usage:
    python inverse.py --optimiser rol-lbfgs [--checkpoint reference-state.h5]
                      [--window 10] [--max-it 20] [--riesz L2|regularisation]
                      [--alpha-d 1e-3] [--alpha-s 1e-3] [--initial-radius 1e-2]
                      [--tao-opt key=value ...] [--output run.json]

Optimiser names are listed in ``optimisers.VARIANTS``. The default output name is
built from the optimiser and the Riesz map, so a sweep over both writes distinct files.

Taping happens in ``problem.build_problem`` and nowhere else. This file never touches
the tape.
"""

import argparse
import os
import sys
from pathlib import Path

from mpi4py import MPI

from gadopt import *
from gauss_newton import (add_gauss_newton_arguments, expected_term_count_box,
                          gauss_newton_record, gauss_newton_settings)
from optimisers import VARIANTS, run
from problem import build_problem


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--optimiser", default="rol-lbfgs", choices=VARIANTS)
    parser.add_argument("--checkpoint", default="reference-state.h5",
                        help="reference state from forward.py")
    parser.add_argument("--window", type=int, default=10,
                        help="timesteps inverted, counted from the end of the trajectory")
    parser.add_argument("--max-it", type=int, default=20, help="optimiser iteration limit")
    parser.add_argument("--riesz", default="L2", choices=("L2", "regularisation"),
                        help="inner product on the control space")
    parser.add_argument("--alpha-d", type=float, default=1e-3, help="damping weight")
    parser.add_argument("--alpha-s", type=float, default=1e-3, help="smoothing weight")
    parser.add_argument("--initial-radius", type=float, default=1e-2,
                        help="initial trust-region radius, ROL and TAO")
    parser.add_argument("--initial-guess", default="average",
                        choices=("average", "observed", "true"),
                        help="'observed' is the first guess of the paper")
    parser.add_argument("--metric-alpha-d", type=float, default=None,
                        help="mass weight of the regularisation inner product; "
                             "defaults to --alpha-d. Set it when the objective has "
                             "no regularisation, where the default would be zero "
                             "and the Riesz solve singular")
    parser.add_argument("--metric-alpha-s", type=float, default=None,
                        help="stiffness weight of the regularisation inner product; "
                             "defaults to --alpha-s")
    parser.add_argument("--prior-sigma", type=float, default=None,
                        help="formal standard deviation sigma of the prior statement "
                             "of the regularisation inner product; needs --prior-L "
                             "and --riesz regularisation, and replaces "
                             "--metric-alpha-d and --metric-alpha-s. It sets "
                             "metric_c_d = 1/sigma^2. sigma is formal: it is NOT a "
                             "pointwise standard deviation, and it is relative to an "
                             "observation covariance of the identity (the misfit "
                             "term has weight 1)")
    parser.add_argument("--prior-L", type=float, default=None,
                        help="correlation length L of the prior statement, in the "
                             "non-dimensional length of the box; needs "
                             "--prior-sigma. It sets metric_c_s = L^2/sigma^2. "
                             "Compute sigma and L from the doubles of a record "
                             "(sigma = 1/sqrt(metric_c_d), L = "
                             "sqrt(metric_c_s/metric_c_d)), never from rounded digits")
    parser.add_argument("--prior-L-h", type=float, default=None,
                        help="lateral length of an anisotropic metric; needs "
                             "--prior-L-v and --prior-sigma, and replaces --prior-L. "
                             "The stiffness term is L_h^2 (d_x u, d_x v) + "
                             "L_v^2 (d_z u, d_z v), over sigma^2")
    parser.add_argument("--prior-L-v", type=float, default=None,
                        help="vertical length of an anisotropic metric; see --prior-L-h")
    parser.add_argument("--reg-beta", type=float, default=None,
                        help="add beta/2 a(m - m0, m - m0) to J, off the tape, with a "
                             "the metric of the control (or of --reg-L); needs pinned "
                             "walls, --riesz regularisation and --prior-sigma")
    parser.add_argument("--reg-L", type=float, default=None,
                        help="length of the term's own metric (2/sigma^2)(M + L^2 K); "
                             "default: the metric of the control")
    parser.add_argument("--prior-mean", default="true-average",
                        choices=("true-average", "observed-average", "true-average-raw"),
                        help="m0 of the term: the stored layer average at the window "
                             "start with the wall values (default), the layer average "
                             "of the observed temperature with the wall values, or the "
                             "stored average without the wall values (the T runs)")
    parser.add_argument("--continuation", default=None, metavar="BETA_JSON",
                        help="run in stages: the schedule --schedule of this beta.json "
                             "(spectrum_rule.py), then beta = 0 to the budget")
    parser.add_argument("--schedule", default=None,
                        help="the name of the schedule in --continuation")
    parser.add_argument("--stage-w0", type=float, default=None,
                        help="continuation: the work at which the stage with beta = 0 "
                             "starts at the latest (default 400); for gate runs only")
    parser.add_argument("--stage-work", type=float, default=None,
                        help="continuation: the work limit of a regularised stage "
                             "(default 150); for gate runs only")
    parser.add_argument("--stage-iterations", type=int, default=None,
                        help="continuation: the iteration limit of a regularised stage "
                             "(default 3 for TAO, 25 for ROL); for gate runs only")
    parser.add_argument("--stage-rtol", type=float, default=None,
                        help="continuation: the fall of the convergence measure that "
                             "ends a regularised stage (default 0.1); for gate runs only")
    parser.add_argument("--length-schedule", default=None, metavar="SPEC",
                        help="part 5: lower L over the run with beta = 0 in every stage, "
                             "'L0:W0,L1:W1,...,Ln' (W the absolute run work at which a "
                             "stage ends; the last L runs to the budget). Runs through "
                             "the wrapper at beta 0; --prior-L must equal L0; excludes "
                             "--continuation, --reg-beta and the --stage-* limits")
    parser.add_argument("--stage-stall-ratio", type=float, default=None,
                        help="part 5, ROL with --length-schedule: end a length stage at "
                             "accepted row k when J_k / J_(k-5) is above this ratio")
    parser.add_argument("--j0-rescale", action="store_true",
                        help="part 5, TAO bqnk types: J0 = gamma_k A with gamma_k = "
                             "(y^T A^-1 y) / (s^T y) of the newest pair (the ROL rule), "
                             "set in the monitor; every row records j0_scale")
    parser.add_argument("--two-stage", default=None, metavar="SPEC",
                        help="part 5: a run in two stages with a model switch at the "
                             "switch work; SPEC is a JSON file of gadi/ with the settings "
                             "of both stages (two_stage.py). The per-stage flags "
                             "(--optimiser, --prior-L, --surface, --alpha-u, "
                             "--initial-radius, --krylov-max-it, --hessian, --tao-opt) "
                             "come from SPEC and must not be given")
    parser.add_argument("--deflate", default=None, metavar="NPZ",
                        help="part 5, arm R-D1 (ROL, L = 0): the metric A_0 + gamma (A_0 "
                             "w)(A_0 w)^T with w and gamma of NPZ (deflated.py make); the "
                             "json beside NPZ must name this mesh, the truth and L 0")
    parser.add_argument("--surface", default="free", choices=("free", "imposed"),
                        help="'imposed' imposes the stored reference velocity of each "
                             "step on the top boundary; 'free' keeps free slip (default)")
    parser.add_argument("--alpha-u", type=float, default=0.0,
                        help="weight of the surface velocity misfit at every step, with "
                             "the normalisation of the cylinder test; 0 leaves it out "
                             "(default); needs --surface free")
    parser.add_argument("--wall-treatment", default="free", choices=("free", "pinned"),
                        help="'pinned' gives the top and bottom wall nodes equal "
                             "lower and upper bounds at the wall values (bottom 1, "
                             "top 0), so BNK keeps them in its fixed set; the first "
                             "guess then carries the wall values too. 'free' keeps "
                             "the bounds [0, 1] everywhere (default)")
    parser.add_argument("--prior-wall-bc", default="none", choices=("none", "dirichlet"),
                        help="'dirichlet' puts a homogeneous Dirichlet condition on "
                             "the top and bottom walls into the regularisation "
                             "operator (Riesz map and preconditioner); needs "
                             "--wall-treatment pinned, because with free walls the "
                             "operator is a singular preconditioner. 'none' keeps "
                             "the Neumann operator (default)")
    parser.add_argument("--initial-guess-walls", action="store_true",
                        help="set the wall nodes of the first guess to the wall "
                             "values without pinning them")
    parser.add_argument("--work-budget", type=float, default=0.0,
                        help="stop when forward replays plus adjoint sweeps plus the "
                             "measured cost of the Hessian-vector products passes "
                             "this number; 0 removes the limit. Every method gets "
                             "the same budget, so that methods with very different "
                             "costs per iteration are read at the same total cost")
    parser.add_argument("--gradient-rtol", type=float, default=0.0,
                        help="stop when the convergence measure falls to this "
                             "fraction of its starting value; 0 runs to --max-it")
    parser.add_argument("--krylov-max-it", type=int, default=20,
                        help="inner Krylov iteration limit (ROL truncated CG, TAO BNK KSP)")
    parser.add_argument("--no-riesz-j0", action="store_true",
                        help="TAO bqnk types: leave the LMVM initial Hessian as the identity")
    parser.add_argument("--bnk-shift", default="identity", choices=("identity", "metric"),
                        help="how the bounded Newton types of TAO apply their Hessian "
                             "shift pert: 'identity' adds pert * I in nodal "
                             "coordinates (PETSc's behaviour); 'metric' adds pert * A, "
                             "with A the metric of the control (needs a -riesz "
                             "optimiser)")
    parser.add_argument("--tao-opt", action="append", default=[], metavar="KEY=VALUE",
                        help="extra PETSc option for TAO, repeatable; KEY alone sets a flag")
    add_gauss_newton_arguments(parser)
    parser.add_argument("--rol-shift", type=float, default=0.0, metavar="FACTOR",
                        help="ROL only: shift the Hessian action by FACTOR times the "
                             "gradient norm, as PETSc BNK does "
                             "(pert = min(1e2, max(1e-4, 0.1|g|))). 0 applies no "
                             "shift. Use 0.1 to match BNK's initial rule. The misfit "
                             "Hessian with no regularisation is indefinite, and ROL "
                             "has no way to regularise it from inside the library")
    parser.add_argument("--rol-opt", action="append", default=[], metavar="PATH=VALUE",
                        help="override one entry of the ROL parameter list, repeatable. "
                             "PATH is the slash-separated path through the nested "
                             "parameter dictionary, for example "
                             "'Step/Trust Region/Radius Growing Rate=2.5'. The value is "
                             "read as a Python literal, so 2.5 is a float, 5 is an "
                             "integer and true is the string; write True for the boolean")
    parser.add_argument("--output", default=None, help="JSON output file")
    parser.add_argument("--save-control", action="store_true",
                        help="write the final control to <output stem>.h5")
    return parser.parse_args(argv)


def provenance():
    """Record which code produced a run.

    ``demos/optimisation/`` is untracked at the moment, so the commit alone does not
    identify the demo code. The dictionary therefore holds the commit of the worktree
    and the hash of every Python file of this demo, so that a result can always be
    matched to the code that made it.

    Returns:
        dict with ``commit`` and ``demo_files``. Missing information is recorded as
        None instead of raising, because a run must never fail over its own metadata.
    """
    import hashlib
    import subprocess

    def git_head(directory):
        """HEAD of the repository that holds ``directory``, or None."""
        try:
            return subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                  capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return None

    here = Path(__file__).resolve().parent
    demo_files = {}
    for path in sorted(here.glob("*.py")):
        try:
            demo_files[path.name] = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
        except OSError:
            demo_files[path.name] = None

    # Which firedrake produced the run. The two environments on this machine give
    # different costs per call, so a result is meaningless without it.
    import firedrake
    import pyadjoint
    firedrake_path = Path(firedrake.__file__).resolve().parent

    # The library versions. The Setonix container and the reunion environment run
    # different PETSc releases, and a comparison across machines must name both.
    from importlib import metadata
    from petsc4py import PETSc

    def package_version(name):
        """Installed version of a distribution, or None."""
        try:
            return metadata.version(name)
        except Exception:
            return None

    return {
        # A Gadi code copy is a ``git archive`` without a repository; its job passes
        # the commit of CODE_STATE in CODE_COMMIT.
        "commit": os.environ.get("CODE_COMMIT") or git_head(here),
        "demo_files": demo_files,
        "firedrake": str(firedrake_path),
        "firedrake_commit": git_head(firedrake_path),
        "pyadjoint": str(Path(pyadjoint.__file__).resolve().parent),
        "python": sys.executable,
        "petsc_version": ".".join(str(v) for v in PETSc.Sys.getVersion()),
        "petsc4py_version": package_version("petsc4py"),
        "firedrake_version": package_version("firedrake"),
        "pyadjoint_version": package_version("pyadjoint-ad"),
    }


def prior_record(problem, riesz):
    """The ``prior`` block of the run record.

    The prior-covariance campaign states the regularisation, the Riesz map and the
    Krylov preconditioner as one operator, a prior covariance ``B`` with a standard
    deviation ``sigma``, a correlation length ``L``, an order, a wall treatment and a
    mean ``m0``. The inner product of this code is the first-order metric
    ``a(u, v) = 2 c_d (u, v) + 2 c_s (grad u, grad v)``. Its two coefficients come
    either from ``--prior-sigma`` and ``--prior-L`` (``c_d = 1/sigma^2``,
    ``c_s = L^2/sigma^2``) or from the legacy weights ``--metric-alpha-d`` and
    ``--metric-alpha-s``, which scale by data norms.

    ``sigma`` and ``L`` hold the flag values when the flags were given, and None
    otherwise. ``sigma_implied`` and ``L_implied`` hold the values that the
    coefficients imply in either case, ``1/sqrt(c_d)`` and ``sqrt(c_s/c_d)``, so a
    legacy record can be restated as a prior without a new run. Every quantity that
    does not exist in the code yet is None.

    Args:
        problem: the ``InverseProblem``.
        riesz: the ``--riesz`` choice, ``"L2"`` or ``"regularisation"``.

    Returns:
        dict
    """
    import math
    weights = problem.weights
    sigma, length = weights.get("prior_sigma"), weights.get("prior_L")
    if riesz != "regularisation":
        kind = "L2"
    elif sigma is not None:
        kind = "sigma-L"
    else:
        kind = "legacy-metric"
    block = {
        "kind": kind,
        # ``metric_c_d`` and ``metric_c_s`` are the coefficients of the records;
        # the form that the Riesz map inverts carries twice these values
        # (``problem.py``, ``make_inner_product(..., c_d=2 * m_c_d, c_s=2 * m_c_s)``).
        "metric_c_d": weights.get("metric_c_d"),
        "metric_c_s": weights.get("metric_c_s"),
        "form_c_d": None,
        "form_c_s": None,
        "sigma": sigma,
        "L": length,
        "sigma_implied": None,
        "L_implied": None,
        # The first-order form ``c_d M + c_s K`` is outside the autoregressive
        # family of firedrake's covariance operator, so no order is stated.
        "order": None,
        # The bounds on the wall nodes, the condition in the operator, and whether
        # the first guess carries the wall values. The defaults are the state of
        # every record before step S2: free, none, False.
        "wall_treatment": dict(problem.wall_settings) or None,
        # The prior mean is defined but enters no term of the objective yet.
        "m0": "layer average at the window start, wall values imposed (bottom 1, top 0); "
              "not in the objective",
        "m0_norm": None,
        "sigma_obs": None,
        "pointwise_std_measured": None,
    }
    if problem.m0 is not None:
        from firedrake import assemble, dx
        block["m0_norm"] = float(assemble(problem.m0 ** 2 * dx) ** 0.5)
    if weights.get("prior_L_h") is not None:
        # The anisotropic metric of part 3 of the second box study: no single L.
        block["kind"] = "sigma-Lh-Lv"
        block["L_h"] = weights["prior_L_h"]
        block["L_v"] = weights["prior_L_v"]
        block["form_c_h"] = 2 * weights["metric_c_h"]
        block["form_c_v"] = 2 * weights["metric_c_v"]
        block["form_c_d"] = 2 * weights["metric_c_d"]
        block["sigma_implied"] = 1.0 / math.sqrt(weights["metric_c_d"])
        return block
    if riesz == "regularisation":
        c_d, c_s = weights["metric_c_d"], weights["metric_c_s"]
        block["form_c_d"] = 2 * c_d
        block["form_c_s"] = 2 * c_s
        block["sigma_implied"] = 1.0 / math.sqrt(c_d)
        block["L_implied"] = math.sqrt(c_s / c_d)
    return block


def parse_tao_options(items):
    """Turn ``["a=1", "b"]`` into ``{"a": "1", "b": None}``."""
    options = {}
    for item in items:
        key, sep, value = item.partition("=")
        options[key] = value if sep else None
    return options


def parse_rol_options(items):
    """Turn ``["A/B=2.5"]`` into ``{("A", "B"): 2.5}``.

    The ROL parameter list is a nested dictionary, so an override needs the whole
    path to the entry and not only its name. The path is split on "/" and the value
    is read with ``ast.literal_eval``, which gives a float for 2.5, an integer for 5
    and a boolean for True. A value that is not a Python literal is kept as the
    string it was written as, which is what ROL wants for entries such as
    ``Subproblem Model``.

    Args:
        items: the raw ``PATH=VALUE`` strings from the command line.

    Returns:
        dict mapping a tuple of keys to the value to write there.
    """
    import ast
    options = {}
    for item in items:
        path, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--rol-opt needs PATH=VALUE, and got {item!r}")
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            parsed = value
        options[tuple(path.split("/"))] = parsed
    return options


def file_md5(path):
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.output or f"{args.optimiser}_{args.riesz}.json")
    if args.two_stage:
        return main_two_stage(args, output)
    # The options of the Hessian product are checked before the tape is built, so
    # that a wrong combination fails in seconds and not after the taping.
    gn_settings = gauss_newton_settings(args)
    schedule = None
    import stage_rule
    stage_flags = (args.stage_w0, args.stage_work, args.stage_iterations, args.stage_rtol)
    if args.length_schedule:
        if args.continuation or args.reg_beta is not None:
            raise SystemExit("--length-schedule excludes --continuation and --reg-beta")
        if any(v is not None for v in stage_flags):
            raise SystemExit("--length-schedule turns every --stage-* limit off; do not "
                             "give them")
        try:
            schedule = stage_rule.length_schedule(args.length_schedule)
        except ValueError as error:
            raise SystemExit(f"--length-schedule: {error}")
        if args.prior_L is None or args.prior_L != schedule[0]["L"]:
            raise SystemExit(f"--prior-L must equal the first L of --length-schedule "
                             f"({schedule[0]['L']!r}), got {args.prior_L!r}")
    if args.stage_stall_ratio is not None and not (
            args.length_schedule and args.optimiser.startswith("rol")):
        raise SystemExit("--stage-stall-ratio needs --length-schedule and a ROL optimiser")
    if args.j0_rescale and args.optimiser not in ("tao-bqnkls", "tao-bqnktr"):
        raise SystemExit("--j0-rescale applies to the TAO bqnk types only")
    if args.deflate and not (args.optimiser.startswith("rol") and args.prior_L == 0.0):
        raise SystemExit("--deflate needs a ROL optimiser and --prior-L 0")
    if args.continuation:
        if args.reg_beta is not None or not args.schedule:
            raise SystemExit("--continuation needs --schedule and excludes --reg-beta")
        from continuation import load_schedule
        schedule = load_schedule(args.continuation, args.schedule)
    regularised = args.reg_beta is not None or schedule is not None
    if regularised and args.prior_sigma is None:
        raise SystemExit("a term in J needs --prior-sigma")
    if args.optimiser.startswith("rol") and (args.hessian != "full" or args.krylov_ew
                                             or args.krylov_rtol is not None):
        raise SystemExit("--hessian, --krylov-ew and --krylov-rtol apply to the TAO "
                         "types only")

    problem = build_problem(
        args.checkpoint, window=args.window,
        alpha_d=args.alpha_d, alpha_s=args.alpha_s,
        inner_product=args.riesz, initial_guess=args.initial_guess,
        metric_alpha_d=args.metric_alpha_d, metric_alpha_s=args.metric_alpha_s,
        prior_sigma=args.prior_sigma, prior_L=args.prior_L,
        wall_treatment=args.wall_treatment, prior_wall_bc=args.prior_wall_bc,
        initial_guess_walls=args.initial_guess_walls,
        prior_L_h=args.prior_L_h, prior_L_v=args.prior_L_v,
        surface=args.surface, alpha_u=args.alpha_u,
        regularised=regularised,
        reg_beta=args.reg_beta if args.reg_beta is not None else (
            schedule[0]["beta"] if schedule else 0.0),
        prior_mean=args.prior_mean, reg_L=args.reg_L,
    )
    deflation = None
    if args.deflate:
        from firedrake import Function
        from deflated import NORMALISATION_TOLERANCE, DeflatedInnerProduct
        from deflated import load as load_deflation
        from spectrum import coordinates_md5
        try:
            w_values, gamma, meta = load_deflation(args.deflate, coordinates_md5(problem))
        except ValueError as error:
            raise SystemExit(f"--deflate: {error}")
        w = Function(problem.Tic.function_space(), name="Deflation_Direction")
        w.dat.data[:] = w_values
        ip = DeflatedInnerProduct(problem.inner_product, w, gamma)
        if abs(ip.normalisation - 1.0) > NORMALISATION_TOLERANCE:
            raise SystemExit(f"--deflate: a_0(w, w) is {ip.normalisation!r}, not 1")
        problem.inner_product = ip
        problem.control.riesz_map = ip.riesz_map
        deflation = dict(meta, file=str(args.deflate), md5=file_md5(args.deflate),
                         normalisation=ip.normalisation)
    log(f"Problem built: window {problem.window} steps, control dofs "
        f"{problem.Tic.function_space().dim()}, inner product {problem.inner_product.name}, "
        f"initial control error {problem.control_error():.4e}")

    # The settings are assembled before the run, so that the recorder can write a
    # complete record after every iteration. A run stopped by a wall-clock limit
    # then still leaves everything up to its last iteration on disk.
    record = {
        "optimiser": args.optimiser,
        "riesz": args.riesz,
        "window": problem.window,
        "weights": problem.weights,
        "control_dofs": problem.Tic.function_space().dim(),
        "ranks": MPI.COMM_WORLD.size,
        "max_it": args.max_it,
        "initial_radius": args.initial_radius,
        "norm_obs": problem.norm_obs,
        "norm_ic": problem.norm_ic,
        "initial_guess": args.initial_guess,
        "gradient_rtol": args.gradient_rtol,
        "work_budget_requested": args.work_budget,
        "checkpoint": str(args.checkpoint),
        "provenance": provenance(),
        # The timestep and the physical length of the window; ``window`` is a count.
        "delta_t": problem.delta_t,
        "window_time": problem.window_time,
        "krylov_max_it": args.krylov_max_it,
        # How BNK's Hessian shift is applied: nodal identity or the metric.
        "bnk_shift": args.bnk_shift,
        "prior": prior_record(problem, args.riesz),
    }
    if args.surface != "free" or args.alpha_u > 0:
        # Only the new forward models carry these, so older records stay as they were.
        record["surface"] = args.surface
        record["alpha_u"] = args.alpha_u
    if regularised:
        record["reg_beta"] = args.reg_beta
        record["reg_L"] = args.reg_L
        record["prior_mean"] = args.prior_mean
        record["schedule"] = schedule
        record["schedule_name"] = args.schedule
        if args.length_schedule:
            record["length_schedule"] = args.length_schedule
            record["stall_ratio"] = args.stage_stall_ratio
            run_limits = dict(stage_rule.LENGTH_LIMITS)
            record["stage_limits"] = stage_rule.limits_record(run_limits)
        elif schedule is not None:
            limits = stage_rule.default_limits(stage_rule.kind_of(args.optimiser))
            for key, value in (("w0", args.stage_w0), ("stage_work", args.stage_work),
                               ("iterations", args.stage_iterations),
                               ("rtol", args.stage_rtol)):
                if value is not None:
                    limits[key] = value
            run_limits = limits
            record["stage_limits"] = limits
        record["prior"]["m0"] = args.prior_mean
        from firedrake import assemble, dx
        record["prior"]["m0_norm"] = float(
            assemble(problem.regulariser.m0 ** 2 * dx) ** 0.5)
    if not args.optimiser.startswith("rol"):
        # The product of the Krylov solve and its tolerance, for the TAO types; the
        # choice of --hessian under ``hessian_choice``.
        record.update(gauss_newton_record(gn_settings))
    if args.j0_rescale:
        record["j0_rescale"] = True
    if deflation is not None:
        record["deflate"] = deflation

    kwargs = {"max_it": args.max_it, "initial_radius": args.initial_radius,
              "output": output, "metadata": record,
              "gradient_rtol": args.gradient_rtol,
              "work_budget": args.work_budget}
    if args.optimiser.startswith("rol"):
        kwargs["krylov_max_it"] = args.krylov_max_it
        kwargs["overrides"] = parse_rol_options(args.rol_opt)
        kwargs["hessian_shift"] = args.rol_shift
    else:
        extra = {"tao_bnk_ksp_max_it": args.krylov_max_it}
        extra.update(parse_tao_options(args.tao_opt))
        kwargs["extra_options"] = extra
        kwargs["riesz_initial_hessian"] = not args.no_riesz_j0
        kwargs["bnk_shift"] = args.bnk_shift
        kwargs.update(gn_settings)
        kwargs["gn_expected_terms"] = expected_term_count_box(problem.weights)
        if args.j0_rescale:
            kwargs["j0_rescale"] = True

    if schedule is not None:
        from continuation import run_continuation
        recorder = run_continuation(problem, args.optimiser, schedule, limits=run_limits,
                                    stall_ratio=args.stage_stall_ratio, **kwargs)
    else:
        recorder = run(problem, args.optimiser, **kwargs)

    # Final dump: the same record plus the measures that only exist at the end.
    record["final_control_error"] = float(problem.control_error())
    record["tao_options"] = kwargs.get("extra_options")
    # The ROL overrides are recorded with their paths joined back into one string, so
    # that the JSON keeps a form that can be pasted straight onto a command line.
    record["rol_shift"] = args.rol_shift
    record["rol_options"] = {"/".join(path): value
                             for path, value in (kwargs.get("overrides") or {}).items()}
    record["final_initial_misfit"] = problem.initial_misfit()
    recorder.metadata = record
    recorder.write()
    record.update(recorder.summary())
    cost = recorder.summary()["call_cost"]
    log(f"Run finished: {recorder.forward} forward, {recorder.adjoint} adjoint, "
        f"{recorder.hessian} Hessian-vector products; final control error "
        f"{record['final_control_error']:.4e}; written to {output}")
    log(f"Call cost: forward {cost['mean_forward_time'] or float('nan'):.1f} s, "
        f"gradient x{cost['gradient_per_forward'] or float('nan'):.2f}, "
        f"Hessian-vector product x{cost['hessian_per_forward'] or float('nan'):.2f}; "
        f"stop: {recorder.stop_reason}")

    if args.save_control:
        with CheckpointFile(str(output.with_suffix(".h5")), "w") as f:
            f.save_mesh(problem.mesh)
            final = Function(problem.Tic.function_space(), name="Control").assign(
                problem.control.tape_value())
            f.save_function(final, name="Control")


# The flags that a two-stage run takes from its SPEC or ignores; giving one is refused, so
# that nothing is ignored without a message.
TWO_STAGE_FLAGS = {"prior_L": None, "surface": "free", "alpha_u": 0.0,
                   "initial_radius": 1e-2, "krylov_max_it": 20, "hessian": "full",
                   "tao_opt": [], "optimiser": "rol-lbfgs", "length_schedule": None,
                   "continuation": None, "reg_beta": None, "deflate": None,
                   "j0_rescale": False, "rol_opt": [], "rol_shift": 0.0,
                   "prior_L_h": None, "prior_L_v": None, "metric_alpha_d": None,
                   "metric_alpha_s": None, "initial_guess_walls": False,
                   "bnk_shift": "identity", "krylov_rtol": None, "krylov_ew": False,
                   "tr_norm": "nodal", "no_riesz_j0": False, "prior_mean": "true-average",
                   "reg_L": None, "schedule": None, "stage_w0": None, "stage_work": None,
                   "stage_iterations": None, "stage_rtol": None, "stage_stall_ratio": None,
                   "gn_switch_it": 5, "gn_switch_gtol": 0.0}


def main_two_stage(args, output):
    """``--two-stage SPEC``: the two stages of ``two_stage.py`` with a model switch."""
    import two_stage
    for key, default in TWO_STAGE_FLAGS.items():
        if getattr(args, key) != default:
            raise SystemExit(f"--two-stage takes --{key.replace('_', '-')} from SPEC; do "
                             "not give it")
    try:
        spec = two_stage.load_spec(args.two_stage, args.work_budget)
    except two_stage.SpecError as error:
        raise SystemExit(f"--two-stage {args.two_stage}: {error}")

    def build(stage):
        return build_problem(
            args.checkpoint, window=args.window, alpha_d=args.alpha_d, alpha_s=args.alpha_s,
            inner_product=args.riesz, initial_guess=args.initial_guess,
            prior_sigma=args.prior_sigma, prior_L=stage["prior_L"],
            wall_treatment=args.wall_treatment, prior_wall_bc=args.prior_wall_bc,
            surface=stage["surface"], alpha_u=stage["alpha_u"])

    def tao_settings(stage):
        return {"hessian": stage["hessian"], "gn_switch_it": 5, "gn_switch_gtol": 0.0,
                "krylov_rtol": 1e-2, "krylov_ew": False, "tr_norm": "nodal"}

    def extra_options(stage):
        return dict({"tao_bnk_ksp_max_it": stage["krylov_max_it"]},
                    **(stage["tao_options"] or {}))

    def run_kwargs(stage, problem):
        if stage["optimiser"].startswith("rol"):
            return {"krylov_max_it": stage["krylov_max_it"], "overrides": {},
                    "hessian_shift": 0.0}
        return dict(tao_settings(stage), extra_options=extra_options(stage),
                    riesz_initial_hessian=True, bnk_shift="identity",
                    gn_expected_terms=expected_term_count_box(problem.weights))

    def record_settings(problem, stage):
        block = {"riesz": args.riesz, "weights": problem.weights,
                 "prior": prior_record(problem, args.riesz), "rol_shift": 0.0,
                 "rol_options": {}, "norm_obs": problem.norm_obs,
                 "norm_ic": problem.norm_ic,
                 "control_dofs": problem.Tic.function_space().dim()}
        if stage["optimiser"].startswith("rol"):
            block["tao_options"] = None
        else:
            block["tao_options"] = extra_options(stage)
            block.update(gauss_newton_record(tao_settings(stage)))
        return block

    record = {"optimiser": "two-stage", "riesz": args.riesz, "window": args.window,
              "ranks": MPI.COMM_WORLD.size, "max_it": args.max_it,
              "initial_guess": args.initial_guess, "gradient_rtol": args.gradient_rtol,
              "work_budget_requested": args.work_budget, "checkpoint": str(args.checkpoint),
              "provenance": provenance(), "bnk_shift": "identity",
              "two_stage": spec, "two_stage_file": str(args.two_stage),
              "two_stage_md5": file_md5(args.two_stage)}
    recorder, problem = two_stage.run_two_stage(
        spec, build, run_kwargs, record_settings, output=output, metadata=record,
        work_budget=args.work_budget, max_it=args.max_it, gradient_rtol=args.gradient_rtol)
    record["final_control_error"] = float(problem.control_error())
    record["final_initial_misfit"] = problem.initial_misfit()
    record["delta_t"], record["window_time"] = problem.delta_t, problem.window_time
    recorder.metadata = record
    recorder.write()
    log(f"Two-stage run finished: {recorder.forward} forward, {recorder.adjoint} adjoint, "
        f"{recorder.gn_hessian} Gauss-Newton products; stop: {recorder.stop_reason}")
    if args.save_control:
        with CheckpointFile(str(output.with_suffix(".h5")), "w") as f:
            f.save_mesh(problem.mesh)
            final = Function(problem.Tic.function_space(), name="Control").assign(
                problem.control.tape_value())
            f.save_function(final, name="Control")
    return 0


if __name__ == "__main__":
    main()
