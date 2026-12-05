"""Spectrum of the Gauss-Newton Hessian of the box problem relative to the metric A.

The generalised eigenproblem ``H_GN v = lambda A v`` on the free nodes (walls pinned,
A in its Dirichlet form), at one point of the control, by the randomised double pass
of ``randomised_eig.py``. The plan is NOTES/team/next-ideas/PLAN.md, part 1.

Usage:
    python spectrum.py first STATE --out first.npz [--point first-guess|truth]
        [--directions 80] [--seed 20261205] [--omega-L 0.22071129807892717]
    python spectrum.py second STATE --first first.npz --prior-L L --out second.npz
        --json second.json [--hessian gn|full]
    python spectrum.py second STATE --first first.npz --prior-L-h LH --prior-L-v LV ...
    python spectrum.py combine --gn second-gn.npz --full second-full.npz --json out.json

``first`` replays the tape at the point, draws ``Omega = A_omega^-1 g`` (g Gaussian
duals, zero on the walls, A at ``--omega-L``) and applies ``H_GN`` to every column. It
needs no metric of its own: ``H_GN`` reads only the tape. ``second`` builds the problem
with the metric of one L, checks that it replays the same point (J bitwise and the
md5 of the CG1 node coordinates), and runs the second pass with the Gauss-Newton
product (``gn``) or pyadjoint's full Hessian (``full``). It saves the Ritz pairs and
``H Q`` first, then writes the residual of every pair, the single-pass estimates, the
anisotropy of the leading Ritz vectors and, at the truth only, the bias table of
section 3.2 of the plan; an error in a reading goes into the JSON. ``combine`` needs numpy
only: from a ``gn`` and a ``full`` run at one L it gives ``v_i^T H v_i / lambda_i``,
the full-Hessian curvature over the Gauss-Newton curvature along each Ritz vector.

The problem is always J = temperature misfit (``alpha_d = alpha_s = 0``), the first
guess ``observed``, pinned walls and the Dirichlet metric with sigma 31.594..., the
settings of the path study.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import randomised_eig as reig

SIGMA = 31.594026758304967
L22 = 0.22071129807892717
DIRECTIONS = 80
SEED = 20261205
# The grid of beta for the bias table: 10^(j/4), j = -12..24.
BETA_GRID = tuple(10.0 ** (j / 4.0) for j in range(-12, 25))
# Number of leading Ritz vectors whose anisotropy index is written.
ANISOTROPY_COUNT = 20
PRIOR_MEANS = ("observed-average", "true-average", "true-average-raw")


def build(state, window, length=None, length_h=None, length_v=None):
    """The box problem of the path study with the metric of one length (or two)."""
    from problem import build_problem
    return build_problem(state, window=window, alpha_d=0.0, alpha_s=0.0,
                         inner_product="regularisation", initial_guess="observed",
                         prior_sigma=SIGMA, prior_L=length, prior_L_h=length_h,
                         prior_L_v=length_v, wall_treatment="pinned",
                         prior_wall_bc="dirichlet")


def pinned_truth(problem):
    """The L2 projection of the true initial temperature with the wall values imposed."""
    from firedrake import Function
    from pyadjoint import stop_annotating
    with stop_annotating():
        return Function(problem.Tic.function_space()).project(
            problem.Tic_true, bcs=problem.wall_value_bcs)


def point_value(problem, point):
    """The control at the named point: ``first-guess`` or ``truth``."""
    from firedrake import Function
    if point == "first-guess":
        return Function(problem.Tic.function_space()).assign(problem.control.tape_value())
    if point == "truth":
        return pinned_truth(problem)
    raise ValueError(f"unknown point {point!r}")


def coordinates_md5(problem):
    """md5 of the CG1 node coordinates: the same dof order in every job."""
    from firedrake import Function, SpatialCoordinate, VectorFunctionSpace
    mesh = problem.mesh
    X = Function(VectorFunctionSpace(mesh, "CG", 1)).interpolate(SpatialCoordinate(mesh))
    return hashlib.md5(np.ascontiguousarray(X.dat.data_ro).tobytes()).hexdigest()


class Operators:
    """The callables of ``randomised_eig`` on the box control space (serial).

    Each takes and returns an ``(n, k)`` array, one column per vector, in the order
    of the dat of the CG1 control space.
    """

    def __init__(self, problem, inner_product=None):
        from firedrake import TestFunction
        self.problem = problem
        self.ip = inner_product or problem.inner_product
        self.space = problem.Tic.function_space()
        self.test = TestFunction(self.space)
        self.product_times = []

    def function(self, column):
        from firedrake import Function
        f = Function(self.space)
        f.dat.data[:] = column
        return f

    def cofunction(self, column):
        from firedrake import Cofunction
        c = Cofunction(self.space.dual())
        c.dat.data[:] = column
        return c

    def binv(self, X):
        """``A^-1`` of dual columns: the Dirichlet Riesz map (zero on the walls)."""
        out = np.empty_like(X)
        for j in range(X.shape[1]):
            out[:, j] = self.ip.riesz_map(self.cofunction(X[:, j])).dat.data_ro
        return out

    def b(self, X):
        """``A`` of primal columns: the form without conditions (the operator on
        vectors that vanish on the walls)."""
        from firedrake import assemble
        out = np.empty_like(X)
        for j in range(X.shape[1]):
            out[:, j] = assemble(self.ip.form(self.function(X[:, j]), self.test)).dat.data_ro
        return out

    def products(self, X, product):
        """``H`` of primal columns, with ``product(Function) -> Cofunction``."""
        out = np.empty_like(X)
        for j in range(X.shape[1]):
            t0 = time.perf_counter()
            out[:, j] = product(self.function(X[:, j])).dat.data_ro
            self.product_times.append(time.perf_counter() - t0)
            print(f"product {j + 1}/{X.shape[1]}: {self.product_times[-1]:.1f} s", flush=True)
        return out


def gauss_newton_product(problem):
    """``v -> H_GN v`` at the current tape point."""
    from gauss_newton import GaussNewtonOperator, expected_term_count_box
    operator = GaussNewtonOperator(problem.reduced_functional,
                                   expected_count=expected_term_count_box(problem.weights))
    return operator.action


def full_product(problem):
    """``v -> H v``, pyadjoint's Hessian at the current tape point (one gradient first)."""
    from firedrake import Cofunction
    rf = problem.reduced_functional
    rf.derivative()

    def product(v):
        out = Cofunction(v.function_space().dual())
        out.assign(rf.hessian(v, apply_riesz=False))
        return out
    return product


def walls(problem):
    return np.concatenate([problem.wall_nodes["bottom"], problem.wall_nodes["top"]])


def first_pass(args):
    from problem import make_inner_product
    from pyadjoint import stop_annotating
    problem = build(args.state, args.window, length=L22)
    with stop_annotating():
        m = point_value(problem, args.point)
        J = float(problem.reduced_functional(m))
        omega_ip = make_inner_product(problem.Tic.function_space(), "regularisation",
                                      c_d=2.0 / SIGMA ** 2,
                                      c_s=2.0 * args.omega_L ** 2 / SIGMA ** 2,
                                      bcs=problem.inner_product.bcs)
        ops = Operators(problem, omega_ip)
        n = problem.Tic.function_space().dim()
        md5 = coordinates_md5(problem)
        G = reig.gaussian_duals(n, args.directions, args.seed, fixed=walls(problem))
        Omega = ops.binv(G)
        Ybar = ops.products(Omega, gauss_newton_product(problem))
    np.savez(args.out, omega=Omega, ybar=Ybar, J=J, point=args.point, seed=args.seed,
             omega_L=args.omega_L, coordinates_md5=md5,
             window=args.window, product_times=np.array(ops.product_times))
    info = {"step": "first", "point": args.point, "J": J, "directions": args.directions,
            "seed": args.seed, "omega_L": args.omega_L, "n": int(n),
            "product_times": ops.product_times, "coordinates_md5": md5}
    _write_json(info, args.json)
    return 0


def bias_table(problem, V, lam, m_true):
    """``E_pred(beta)`` for every prior mean, from the A-orthonormal Ritz pairs.

    The linear model at ``m_true`` gives the minimiser of
    ``J + beta/2 a(m - m0, m - m0)`` as ``m_true + e(beta)`` with
    ``e(beta) = e0 - sum_i lambda_i / (lambda_i + beta) c_i v_i``, ``c_i = a(v_i, e0)``
    and ``e0`` the A-projection of ``m0 - m_true`` on the free nodes. The directions
    outside the Ritz vectors keep all of ``e0``, so the value is an upper estimate
    when beta is below the smallest resolved eigenvalue. ``e`` vanishes on the walls
    and the pinned projection error of the truth is M-orthogonal to such functions, so
    the floor adds in quadrature.
    """
    from firedrake import Function, TestFunction, assemble
    from problem import _dx
    ip = problem.inner_product
    space = problem.Tic.function_space()
    floor = problem.initial_misfit(m_true)
    out = {"floor": floor, "norm_ic": problem.norm_ic, "beta": list(BETA_GRID), "E_pred": {}}
    for kind in PRIOR_MEANS:
        m0 = problem.prior_mean(kind)
        e0 = ip.riesz_map(assemble(ip.form(Function(space).assign(m0 - m_true),
                                           TestFunction(space))))
        e0_vec = np.array(e0.dat.data_ro)
        ops = Operators(problem)
        c = (ops.b(e0_vec[:, None])[:, 0]) @ V
        values = []
        for beta in BETA_GRID:
            e = e0_vec - V @ (lam / (lam + beta) * c)
            norm2 = float(assemble(ops.function(e) ** 2 * _dx))
            values.append(float(np.sqrt((norm2 + floor) / problem.norm_ic)))
        out["E_pred"][kind] = values
        out.setdefault("E_m0", {})[kind] = float(np.sqrt(
            (float(assemble(ops.function(e0_vec) ** 2 * _dx)) + floor) / problem.norm_ic))
    return out


def anisotropy(problem, V, count=ANISOTROPY_COUNT):
    """``||d_x v||^2 / ||d_z v||^2`` of the leading Ritz vectors (above 1: lateral)."""
    from firedrake import assemble, dx
    ops = Operators(problem)
    out = []
    for j in range(min(count, V.shape[1])):
        v = ops.function(V[:, j])
        out.append(float(assemble(v.dx(0) ** 2 * dx)) / float(assemble(v.dx(1) ** 2 * dx)))
    return out


def second_pass(args):
    from pyadjoint import stop_annotating
    first = np.load(args.first)
    problem = build(args.state, int(first["window"]), length=args.prior_L,
                    length_h=args.prior_L_h, length_v=args.prior_L_v)
    md5 = coordinates_md5(problem)
    if md5 != str(first["coordinates_md5"]):
        print(f"the first pass {args.first} has another mesh or dof order", file=sys.stderr)
        return 2
    point = str(first["point"])
    with stop_annotating():
        m = point_value(problem, point)
        J = float(problem.reduced_functional(m))
        if J != float(first["J"]):
            print(f"J at the point is {J!r}, the first pass had {float(first['J'])!r}",
                  file=sys.stderr)
            return 2
        product = (gauss_newton_product(problem) if args.hessian == "gn"
                   else full_product(problem))
        ops = Operators(problem)
        Omega, Ybar = first["omega"], first["ybar"]
        result = reig.double_pass(Ybar, ops.binv, ops.b, lambda X: ops.products(X, product))
        lam = result["eigenvalues"]
        # The products are saved before any reading, so that a failed reading cannot
        # lose them.
        np.savez(args.out, V=result["V"], Q=result["Q"], T=result["T"], U=result["U"],
                 HQ=result["HQ"], eigenvalues=lam, rho=result["rho"], hessian=args.hessian)
        single = aniso = bias = None
        reading_errors = []
        if args.hessian == "gn":
            try:
                single = reig.single_pass(Ybar, Omega, result["Q"], ops.b).tolist()
                aniso = anisotropy(problem, result["V"])
                if point == "truth":
                    # The bias table is the linear model at the truth only.
                    positive = lam > 0
                    bias = bias_table(problem, result["V"][:, positive], lam[positive], m)
            except Exception as error:  # noqa: BLE001 -- a reading never loses the pass
                reading_errors.append(f"{type(error).__name__}: {error}")
    info = {"step": "second", "hessian": args.hessian, "point": point, "J": J,
            "L": args.prior_L, "L_h": args.prior_L_h, "L_v": args.prior_L_v,
            "sigma": SIGMA, "directions": int(Omega.shape[1]),
            "eigenvalues": lam.tolist(), "rho": result["rho"].tolist(),
            "single_pass": single, "anisotropy": aniso, "bias": bias,
            "product_times": ops.product_times, "first": str(args.first),
            "coordinates_md5": md5, "reading_errors": reading_errors}
    _write_json(info, args.json)
    return 0


def combine(args):
    """``v_i^T H v_i / lambda_i`` along the Gauss-Newton Ritz vectors (numpy only)."""
    gn, full = np.load(args.gn), np.load(args.full)
    # Two jobs build Q from one first pass; 1e-10 allows round-off between nodes.
    difference = np.max(np.abs(gn["Q"] - full["Q"])) / np.max(np.abs(gn["Q"]))
    if not difference <= 1e-10:
        print(f"the two runs have different bases Q (relative difference {difference:.3e}; "
              "another first pass or L)", file=sys.stderr)
        return 2
    U, lam = gn["U"], gn["eigenvalues"]
    curvature = np.diag(U.T @ full["T"] @ U)
    full_ritz = np.sort(np.linalg.eigvalsh(full["T"]))[::-1]
    info = {"gn_eigenvalues": lam.tolist(), "full_curvature": curvature.tolist(),
            "full_over_gn": (curvature / lam).tolist(), "full_ritz": full_ritz.tolist(),
            "negative_full_ritz": int(np.sum(full_ritz < 0))}
    _write_json(info, args.json)
    return 0


def _write_json(info, path):
    text = json.dumps(info, indent=1)
    if path:
        Path(path).write_text(text)
    print(text if len(text) < 4000 else text[:4000] + "\n...")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("first")
    p.add_argument("state")
    p.add_argument("--out", required=True)
    p.add_argument("--json", default=None)
    p.add_argument("--window", type=int, default=80)
    p.add_argument("--point", choices=("first-guess", "truth"), default="first-guess")
    p.add_argument("--directions", type=int, default=DIRECTIONS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--omega-L", type=float, default=L22)
    p = sub.add_parser("second")
    p.add_argument("state")
    p.add_argument("--first", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--json", default=None)
    p.add_argument("--prior-L", type=float, default=None)
    p.add_argument("--prior-L-h", type=float, default=None)
    p.add_argument("--prior-L-v", type=float, default=None)
    p.add_argument("--hessian", choices=("gn", "full"), default="gn")
    p = sub.add_parser("combine")
    p.add_argument("--gn", required=True)
    p.add_argument("--full", required=True)
    p.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    if args.command == "second" and (args.prior_L is None) == (args.prior_L_h is None):
        parser.error("second needs --prior-L, or --prior-L-h with --prior-L-v")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == "combine":
        return combine(args)
    return {"first": first_pass, "second": second_pass}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
