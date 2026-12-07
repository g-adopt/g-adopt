"""The deflated metric of arm R-D1 (part 5, NOTES/team/next-ideas/PLAN-5.md section 11.3).

``A' = A_0 + gamma (A_0 w)(A_0 w)^T`` with ``A_0`` the metric of the control (L = 0,
Dirichlet rows), ``w`` the first Ritz vector of the spectrum S-T-L0 (``w^T A_0 w = 1``,
zero on the walls) and ``gamma = lambda_1 / lambda_2 - 1``, so that the curvature along
``w`` relative to ``A'`` is ``lambda_1 / (1 + gamma) = lambda_2``. The Riesz map is the
Sherman-Morrison form

    A'^-1 r = A_0^-1 r - gamma / (1 + gamma) w (w^T r),

which holds because ``w^T A_0 w = 1``. The rank-one term is always added after the base
term, so ``gamma = 0`` adds exactly nothing and gives the path of R-L2 bitwise (gate D1).

Usage (numpy only):
    python deflated.py make --second S-T-L0/second.npz --second-json S-T-L0/second.json \
        --out deflate.npz

``make`` writes ``w`` and ``gamma`` into ``deflate.npz`` and the identity of the spectrum
(``coordinates_md5``, point, L, ``lambda_1``, ``lambda_2``) into ``deflate.json`` beside
it, which ``inverse.py --deflate`` checks.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# The spectrum that w comes from: the pinned truth, metric at L = 0.
POINT = "truth"
LENGTH = 0.0
# |w^T A_0 w - 1| allowed for the Ritz vector of a double pass.
NORMALISATION_TOLERANCE = 1e-8


def sherman_morrison(base_solution, w, w_dot_r, gamma):
    """``A_0^-1 r - gamma / (1 + gamma) w (w^T r)`` on numpy arrays (the formula of the
    Riesz map, for the tests)."""
    return base_solution - (gamma / (1.0 + gamma)) * w_dot_r * w


def rank_one_dot(base_value, a0w_x, a0w_y, gamma):
    """``a_0(x, y) + gamma (A_0 w . x)(A_0 w . y)``, the base term first."""
    return base_value + gamma * a0w_x * a0w_y


def json_path(npz):
    """The json beside a deflation npz."""
    return Path(npz).with_suffix(".json")


def make(second_npz, second_json, out):
    """``w = V[:, 0]`` and ``gamma = lambda_1 / lambda_2 - 1`` of a second pass at L 0.

    Raises:
        ValueError: when the spectrum is not at the truth or not at L 0, or when
        ``lambda_1 <= lambda_2``.
    """
    data = np.load(second_npz)
    info = json.loads(Path(second_json).read_text())
    if info.get("point") != POINT or info.get("L") != LENGTH:
        raise ValueError(f"the deflation needs the spectrum at the {POINT} with L {LENGTH}, "
                         f"got point {info.get('point')!r} and L {info.get('L')!r}")
    lam = np.asarray(data["eigenvalues"], dtype=float)
    if not lam[0] > lam[1] > 0.0:
        raise ValueError(f"lambda_1 {lam[0]!r} must exceed lambda_2 {lam[1]!r} > 0")
    w = np.array(data["V"][:, 0], dtype=float)
    gamma = float(lam[0] / lam[1] - 1.0)
    np.savez(out, w=w, gamma=gamma)
    meta = {"coordinates_md5": info.get("coordinates_md5"), "point": info["point"],
            "L": info["L"], "model": info.get("model", "T"), "lambda_1": float(lam[0]),
            "lambda_2": float(lam[1]), "gamma": gamma, "second": str(second_npz)}
    json_path(out).write_text(json.dumps(meta, indent=1))
    return meta


def load(npz, coordinates_md5=None):
    """``(w, gamma, meta)`` of a deflation file, with the checks of ``--deflate``.

    Raises:
        ValueError: when the json beside the file is missing, names another mesh (when
        ``coordinates_md5`` is given), another point than the truth or another L than 0.
    """
    meta_path = json_path(npz)
    if not meta_path.exists():
        raise ValueError(f"{meta_path} is missing: a deflation file needs its json")
    meta = json.loads(meta_path.read_text())
    if coordinates_md5 is not None and meta.get("coordinates_md5") != coordinates_md5:
        raise ValueError(f"{npz} was made on another mesh or dof order")
    if meta.get("point") != POINT or meta.get("L") != LENGTH:
        raise ValueError(f"{npz} is not from the spectrum at the {POINT} with L {LENGTH}")
    data = np.load(npz)
    return np.array(data["w"], dtype=float), float(data["gamma"]), meta


class DeflatedInnerProduct:
    """The inner product ``A'`` with the interface of ``problem.InnerProduct``.

    ``form`` stays the base form (the Krylov preconditioner of the TAO types reads it;
    R-D1 is a ROL arm). ``dot``, ``norm``, ``dual_norm`` and ``riesz_map`` carry the
    rank-one term.

    Args:
        base: the ``InnerProduct`` of the control (L = 0, Dirichlet rows).
        w: a Function of the control space with ``a_0(w, w) = 1``, zero on the walls.
        gamma: the weight of the rank-one term, >= 0.
    """

    def __init__(self, base, w, gamma):
        from firedrake import TestFunction, assemble
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma!r}")
        self.base = base
        self.name = base.name
        self.form = base.form
        self.bcs = base.bcs
        self.w = w
        self.gamma = float(gamma)
        space = w.function_space()
        # A_0 w as a Cofunction: (A_0 w . x) = a_0(w, x).
        self.a0w = assemble(base.form(w, TestFunction(space)))
        self.normalisation = float(assemble(base.form(w, w)))
        self.riesz_map = _DeflatedRiesz(self)

    def _a0w(self, x):
        from firedrake import action, assemble
        return float(assemble(action(self.a0w, x)))

    def dot(self, x, y):
        """``a_0(x, y) + gamma (A_0 w . x)(A_0 w . y)``."""
        return rank_one_dot(self.base.dot(x, y), self._a0w(x), self._a0w(y), self.gamma)

    def norm(self, x):
        from firedrake import assemble, sqrt
        return sqrt(assemble(self.form(x, x)) + self.gamma * self._a0w(x) ** 2)

    def dual_norm(self, g):
        from firedrake import action, assemble, sqrt
        return sqrt(assemble(action(g, self.riesz_map(g))))


class _DeflatedRiesz:
    """The Riesz map of ``A'``: a Cofunction to its representer (Sherman-Morrison), a
    Function to ``A' x``. Called the way a firedrake ``RieszMap`` is called."""

    def __init__(self, ip):
        self.ip = ip

    def __call__(self, value):
        import ufl
        from firedrake import Cofunction, Function, action, assemble
        ip = self.ip
        if ufl.duals.is_dual(value):
            base = ip.base.riesz_map(value)
            w_dot_r = float(assemble(action(value, ip.w)))
            out = Function(base.function_space())
            out.assign(base - (ip.gamma / (1.0 + ip.gamma)) * w_dot_r * ip.w)
            return out
        base = ip.base.riesz_map(value)
        out = Cofunction(base.function_space())
        out.assign(base + ip.gamma * ip._a0w(value) * ip.a0w)
        return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make")
    m.add_argument("--second", required=True)
    m.add_argument("--second-json", required=True)
    m.add_argument("--out", required=True)
    args = p.parse_args(argv)
    meta = make(args.second, args.second_json, args.out)
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
