"""Tests of the numpy parts of the part-5 drivers (NOTES/team/next-ideas/PLAN-5.md).

``bfgs.py`` (item B2), ``deflated.py`` (R-D1), the SPEC parser of ``two_stage.py``
(items V and H-TU), and the identity checks and Rayleigh quotients of ``spectrum.py
probe`` (item B4). Firedrake is not needed; the Firedrake parts run first in the gate
jobs on Gadi.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import bfgs
import deflated
import spectrum
import two_stage

GADI = Path(__file__).resolve().parent / "prior_campaign" / "gadi"


def spd(n, rng, spread=1e3):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q @ np.diag(np.geomspace(1.0, spread, n)) @ Q.T


# ---- bfgs.py ----

def test_compact_inverse_with_scaled_j0_equals_the_two_loop_recursion():
    rng = np.random.default_rng(1)
    n = 12
    A, H = spd(n, rng, 50.0), spd(n, rng, 1e3)
    pairs = []
    for _ in range(6):
        s = rng.standard_normal(n)
        pairs.append((s, H @ s))
    s, y = pairs[-1]
    gamma, sy = bfgs.rol_gamma(s, y, np.linalg.solve(A, y))
    assert sy > 0 and gamma > 0
    h0 = np.linalg.inv(A) / gamma
    dense = bfgs.compact_inverse(pairs, h0)
    for _ in range(3):
        g = rng.standard_normal(n)
        reference = bfgs.two_loop(g, pairs, lambda q: h0 @ q)
        assert np.linalg.norm(dense @ g - reference) <= 1e-12 * np.linalg.norm(reference)


def test_gamma_by_hand():
    s, y = np.array([1.0, 0.0]), np.array([2.0, 1.0])
    # A = diag(1, 4): A^-1 y = (2, 0.25); y^T A^-1 y = 4.25; s^T y = 2.
    gamma, sy = bfgs.rol_gamma(s, y, np.array([2.0, 0.25]))
    assert (gamma, sy) == (4.25 / 2.0, 2.0)
    assert bfgs.rol_gamma(s, -y, np.array([-2.0, -0.25]))[0] is None


def test_gamma_does_not_depend_on_sigma():
    rng = np.random.default_rng(2)
    A = spd(5, rng)
    s, y = rng.standard_normal(5), rng.standard_normal(5)
    y = y if np.dot(s, y) > 0 else -y
    g1, _ = bfgs.rol_gamma(s, y, np.linalg.solve(A, y))
    # A scaled by 1/sigma^2: gamma scales by sigma^2, so gamma A is unchanged.
    g2, _ = bfgs.rol_gamma(s, y, np.linalg.solve(A / 7.0 ** 2, y))
    assert g2 == pytest.approx(g1 * 7.0 ** 2, rel=1e-12)


# ---- deflated.py ----

def test_sherman_morrison_inverts_the_rank_one_metric():
    rng = np.random.default_rng(3)
    n = 9
    A0 = spd(n, rng, 20.0)
    w = rng.standard_normal(n)
    w /= np.sqrt(w @ A0 @ w)
    for gamma in (0.0, 1.0, 142.0, 1e4):
        Ap = A0 + gamma * np.outer(A0 @ w, A0 @ w)
        r = rng.standard_normal(n)
        x = deflated.sherman_morrison(np.linalg.solve(A0, r), w, w @ r, gamma)
        assert np.linalg.norm(Ap @ x - r) <= 1e-10 * np.linalg.norm(r)
        # the curvature along w relative to A' is lambda_1 / (1 + gamma)
        assert (w @ A0 @ w) / (w @ Ap @ w) == pytest.approx(1.0 / (1.0 + gamma), rel=1e-12)


def test_gamma_zero_adds_exactly_nothing():
    base = np.array([0.1, -3.0, 7.25e-17, 2.0])
    w = np.array([1.0, 2.0, -1.0, 0.5])
    assert np.array_equal(deflated.sherman_morrison(base, w, 3.7, 0.0), base)
    assert deflated.rank_one_dot(0.123456789, 3.0, -2.0, 0.0) == 0.123456789


def write_second(directory, point="truth", length=0.0, lam=(4.63e7, 3.2e5, 1e4)):
    directory.mkdir(parents=True, exist_ok=True)
    V = np.eye(4)[:, :3]
    np.savez(directory / "second.npz", V=V, eigenvalues=np.array(lam))
    (directory / "second.json").write_text(json.dumps(
        {"point": point, "L": length, "coordinates_md5": "abc", "eigenvalues": list(lam)}))
    return directory / "second.npz", directory / "second.json"


def test_make_and_load_a_deflation(tmp_path):
    npz, js = write_second(tmp_path / "S-T-L0")
    meta = deflated.make(npz, js, tmp_path / "deflate.npz")
    assert meta["gamma"] == pytest.approx(4.63e7 / 3.2e5 - 1.0)
    w, gamma, meta2 = deflated.load(tmp_path / "deflate.npz", coordinates_md5="abc")
    assert np.array_equal(w, np.eye(4)[:, 0]) and gamma == meta["gamma"]
    with pytest.raises(ValueError, match="another mesh"):
        deflated.load(tmp_path / "deflate.npz", coordinates_md5="other")


@pytest.mark.parametrize("point, length", [("first-guess", 0.0), ("truth", 0.22)])
def test_make_refuses_another_spectrum(tmp_path, point, length):
    npz, js = write_second(tmp_path / "S", point=point, length=length)
    with pytest.raises(ValueError):
        deflated.make(npz, js, tmp_path / "deflate.npz")


def test_load_refuses_without_json(tmp_path):
    np.savez(tmp_path / "d.npz", w=np.zeros(3), gamma=0.0)
    with pytest.raises(ValueError, match="json"):
        deflated.load(tmp_path / "d.npz")


# ---- two_stage.py ----

def stage(arm, model, optimiser, length, radius, cap, hessian=None, tao=None):
    surface, alpha_u = two_stage.MODELS[model]
    return {"arm": arm, "model": model, "optimiser": optimiser, "prior_L": length,
            "initial_radius": radius, "krylov_max_it": cap, "hessian": hessian,
            "tao_options": tao, "surface": surface, "alpha_u": alpha_u}


def good_spec():
    return {"name": "V-RG", "switch_work": 200.0,
            "stages": [stage("R-I", "I", "rol-lbfgs", 0.0, 0.04476205496665118, 20),
                       stage("G-TU", "TU", "tao-bnls-riesz", 0.22071129807892717, 12.8, 100,
                             "gn", {"tao_bnk_imax": "0"})]}


def test_spec_parser_accepts_a_good_spec():
    assert two_stage.parse_spec(good_spec(), 800.0)["switch_work"] == 200.0


@pytest.mark.parametrize("damage", [
    lambda s: s.update(switch_work=800.0),
    lambda s: s.update(switch_work=0.0),
    lambda s: s.update(extra=1),
    lambda s: s["stages"].pop(),
    lambda s: s["stages"][0].update(model="TU"),
    lambda s: s["stages"][0].update(hessian="gn"),
    lambda s: s["stages"][1].update(hessian=None),
    lambda s: s["stages"][1].pop("alpha_u"),
    lambda s: s["stages"][1].update(surface="imposed"),
])
def test_spec_parser_refusals(damage):
    spec = good_spec()
    damage(spec)
    with pytest.raises(two_stage.SpecError):
        two_stage.parse_spec(spec, 800.0)


@pytest.mark.parametrize("name", ["V-RG", "V-GG", "H-TU"])
def test_the_spec_files_parse(name):
    path = GADI / f"two_stage_{name}.json"
    if not path.exists():
        pytest.skip(f"{path} absent")
    spec = two_stage.load_spec(path, 800.0)
    assert spec["name"] == name and spec["switch_work"] == 200.0


def test_array_md5_is_bitwise():
    a = np.array([0.1, 0.2])
    b = a.copy()
    b[1] = np.nextafter(b[1], 1.0)
    assert two_stage.array_md5(a) == two_stage.array_md5(a.copy())
    assert two_stage.array_md5(a) != two_stage.array_md5(b)


# ---- spectrum.py probe (numpy parts) ----

def test_probe_identity_checks():
    info = {"coordinates_md5": "m", "point": "truth", "L": 0.22, "model": "T"}
    assert spectrum.probe_identity_errors(info, "m", "truth", 0.22) == []
    assert spectrum.probe_identity_errors(info, "x", "truth", 0.22)
    assert spectrum.probe_identity_errors(info, "m", "first-guess", 0.22)
    assert spectrum.probe_identity_errors(info, "m", "truth", 0.0)
    assert spectrum.probe_identity_errors(info, "m", "first-guess", 0.22,
                                          allow_other_point=True) == []


def test_model_of_an_old_first_pass_is_t():
    assert spectrum.model_of({"J": 1.0}) == ("free", 0.0)
    assert spectrum.model_of({"surface": "imposed", "alpha_u": 0.0}) == ("imposed", 0.0)
    assert spectrum.model_name("free", 0.1) == "TU"
    path = Path.home() / "runs/next-ideas/part1/S-T-first/first.npz"
    if path.exists():
        assert spectrum.model_of(np.load(path)) == ("free", 0.0)


def test_rayleigh_quotients_of_exact_eigenvectors():
    rng = np.random.default_rng(4)
    n = 8
    A, H = spd(n, rng, 10.0), spd(n, rng, 1e4)
    import scipy.linalg
    lam, V = scipy.linalg.eigh(H, A)
    q, r = spectrum.rayleigh(V, H @ V, A @ V, lambda X: np.linalg.solve(A, X))
    assert np.allclose(q, lam, rtol=1e-10)
    assert np.max(r) < 1e-10


# ---- inverse.py --two-stage (read from the source: inverse.py imports Firedrake) ----

def inverse_defaults():
    """The default of every command-line flag of inverse.py and gauss_newton.py, by dest."""
    import ast
    out = {}
    here = Path(__file__).resolve().parent
    for name in ("inverse.py", "gauss_newton.py"):
        tree = ast.parse((here / name).read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value.startswith("--")):
                keywords = {k.arg: k.value for k in node.keywords}
                dest = node.args[0].value[2:].replace("-", "_")
                if "default" in keywords:
                    out[dest] = ast.literal_eval(keywords["default"])
                elif getattr(keywords.get("action"), "value", None) == "store_true":
                    out[dest] = False
                else:
                    out[dest] = None
    return out, tree


def two_stage_flags():
    import ast
    tree = ast.parse((Path(__file__).resolve().parent / "inverse.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "TWO_STAGE_FLAGS":
            return ast.literal_eval(node.value)


def test_two_stage_flags_hold_the_argparse_defaults():
    defaults, _ = inverse_defaults()
    flags = two_stage_flags()
    for key, value in flags.items():
        assert defaults[key] == value, key


def test_two_stage_refuses_every_flag_it_does_not_read():
    defaults, _ = inverse_defaults()
    # read by main_two_stage (common settings of both stages) or output flags
    used = {"checkpoint", "window", "max_it", "riesz", "alpha_d", "alpha_s", "initial_guess",
            "prior_sigma", "wall_treatment", "prior_wall_bc", "work_budget", "gradient_rtol",
            "output", "save_control", "two_stage"}
    assert set(defaults) - used == set(two_stage_flags())
