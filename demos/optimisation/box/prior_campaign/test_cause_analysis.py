"""Tests of ``cause_analysis.py`` (PLAN-5.md sections 5.3, 8.4 and 11.2).

The guards run on the real records of the path study and of part 4 (copies on reunion;
the tests skip when they are absent), and on constructed records where the answer is
known.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

import cause_analysis as ca

PATH_STUDY = Path(os.path.expanduser("~/runs/path-study"))
PART4 = Path(os.path.expanduser("~/runs/next-ideas/part4"))


def real(name):
    base = PART4 if name in ("G-I", "R-I", "G-TU", "R-TU") else PATH_STUDY
    path = base / name / "record.json"
    if not path.exists():
        pytest.skip(f"{path} absent")
    return json.loads(path.read_text())


# ---- B1 ----

@pytest.mark.parametrize("name, failed, total", [("N-L10", 6, 14), ("N-L22-R", 7, 13),
                                                 ("G-L22", 3, 6)])
def test_b1_guard_model_fails_at_the_radius(name, failed, total):
    # REVIEW-5 S8: shares over rows with work in [2, 200]: 0.43, 0.54, 0.50.
    out = ca.b1(real(name), real("R-L2"))
    assert (out["failed"], out["iterations"]) == (failed, total)
    assert "m" in out["causes"]


def test_b1_e_ratios_on_the_records():
    ref = real("R-L2")
    n = ca.b1(real("N-L10"), ref)["e_ratio"]
    g = ca.b1(real("G-L22"), ref)["e_ratio"]
    assert [round(v, 1) for v in n.values()] == [0.5, 2.2, 1.4]
    assert [round(v, 1) for v in g.values()] == [0.3, 1.8, 1.2]


def test_b1_skips_the_re_evaluation_at_the_old_point():
    record = real("N-L10")
    first = ca.iterations(record)[0]
    before = record["iterations"][0]
    assert first["J_trial"] != before["J"]


def synthetic_b1(rho=0.9, cut_every=10, reason="CONVERGED_STEP_LENGTH", n=30):
    """Rows at 6 work units each; every trial point has rho_full = ``rho``."""
    rows, grads = [{"iteration": 0, "work": 2.0, "J": 1.0, "adjoint": 1}], []
    J = 1.0
    for k in range(1, n):
        cg = -0.1 * J
        trial = J - rho * (-cg)
        # the full-Hessian arms record the old point first; it must be skipped
        grads.append({"adjoint": rows[-1]["adjoint"] + 1, "J": J})
        grads.append({"adjoint": rows[-1]["adjoint"] + 2, "J": trial})
        J = trial
        rows.append({"iteration": k, "work": 2.0 + 6.0 * k, "J": J,
                     "adjoint": rows[-1]["adjoint"] + 2,
                     "step_length": 0.5 if k % cut_every == 0 else 1.0,
                     "krylov_solves": [{"reason_name": reason, "cg_objective": cg}]})
    return {"iterations": rows, "gradients": grads}


def test_b1_synthetic_trust_region_bound():
    reference = synthetic_b1(rho=1.0, cut_every=1000)
    out = ca.b1(synthetic_b1(rho=0.9, cut_every=10), reference)
    assert out["median_rho_full"] == pytest.approx(0.9)
    assert out["cut_fraction"] < 1 / 3 and out["W_r_share"] == 1.0
    assert out["causes"] == ["a"]


def test_b1_synthetic_long_solves_and_none():
    reference = synthetic_b1(rho=1.0, cut_every=1000)
    # all solves on the tolerance, rho fine, but e of those iterations half of ROL's
    slow = synthetic_b1(rho=0.9, cut_every=1000, reason="CONVERGED_RTOL")
    for row in slow["iterations"][1:]:
        row["work"] = 2.0 + 30.0 * row["iteration"]
    assert ca.b1(slow, reference)["causes"] == ["b"]
    # the same rows on the radius with many cuts: none of (a), (m), (b)
    other = synthetic_b1(rho=0.9, cut_every=2)
    assert ca.b1(other, reference)["causes"] == ["d"]


def test_rho_is_one_on_a_quadratic():
    rng = np.random.default_rng(5)
    n = 6
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    H = Q @ np.diag(np.linspace(1, 10, n)) @ Q.T
    b = rng.standard_normal(n)

    def J(x):
        return 0.5 * x @ H @ x - b @ x
    x0, s = rng.standard_normal(n), rng.standard_normal(n)
    g = H @ x0 - b
    s = -s if g @ s > 0 else s
    cg = g @ s + 0.5 * s @ H @ s
    record = {"iterations": [{"work": 2.0, "J": J(x0), "adjoint": 1},
                             {"work": 6.0, "J": J(x0 + s), "adjoint": 2, "step_length": 1.0,
                              "krylov_solves": [{"reason_name": "CONVERGED_STEP_LENGTH",
                                                 "cg_objective": cg}]}],
              "gradients": [{"adjoint": 2, "J": J(x0 + s)}]}
    assert ca.iterations(record)[0]["rho_full"] == pytest.approx(1.0, rel=1e-12)


# ---- B2 ----

def test_t_is_the_truncation_fraction_on_a_quadratic():
    rng = np.random.default_rng(6)
    n = 7
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    B = Q @ np.diag(np.linspace(1, 50, n)) @ Q.T
    r = rng.standard_normal(n)
    p = np.linalg.solve(B, r)          # first CG direction with the exact preconditioner
    for t in (1.0, 0.3, 1e-4):
        x = t * p
        bs = r @ x
        cg = -r @ x + 0.5 * x @ B @ x
        assert ca.truncation_fraction(cg, bs) == pytest.approx(t, rel=1e-10)


@pytest.mark.parametrize("name", ["Q-L0", "Q-L10", "Q-L22", "Q-L50", "Q-L22-S"])
def test_b2_every_q_record_has_the_stall(name):
    out = ca.b2(real(name))
    assert out["stall_present"] is True


def test_b2_q_l22_s_median_t():
    out = ca.b2(real("Q-L22-S"))
    assert out["median_t_late"] == pytest.approx(3.5e-4, rel=0.05)


def test_b2_stall_absent_on_a_record_without_truncation():
    record = {"iterations": [
        {"work": 2.0 + 10 * k, "step_length": 1.0,
         "krylov_solves": [{"iterations": 1, "rhs_dot_sol": 1.0, "cg_objective": -0.5,
                            "trust_radius": 1.0, "step_norm": 1.0}]} for k in range(80)]}
    out = ca.b2(record)
    assert out["median_t_late"] == pytest.approx(1.0) and out["stall_present"] is False


# ---- B5 ----

def test_b5_record_parts_hold_on_the_records():
    records = {n: real(n) for n in ("G-I", "G-L22", "R-I", "R-L2", "N-L10")}
    out = ca.b5(records)
    assert out["P2"]["holds"] and out["P3"]["holds"]
    assert out["P3"]["ratio_early"] == pytest.approx(1.11, abs=0.02)
    assert out["P3"]["ratio_late"] == pytest.approx(1.82, abs=0.02)
    assert out["answer"] == "P1 needs the probe and S-I-T"


@pytest.mark.parametrize("quotient, dominance, answer", [
    (0.04 * 4.63e7, 5.0, "consistent with (S)"),
    (0.2 * 4.63e7, 5.0, "(S) not supported"),
    (0.04 * 4.63e7, 20.0, "(S) not supported"),
])
def test_b5_p1_rule(quotient, dominance, answer):
    records = {n: real(n) for n in ("G-I", "G-L22", "R-I", "R-L2", "N-L10")}
    probe = {"rayleigh_quotients": [quotient], "vectors_eigenvalues": [4.63e7]}
    spectrum = {"eigenvalues": [dominance * 1e5, 1e5]}
    assert ca.b5(records, probe, spectrum)["answer"] == answer


def test_main_writes_json(tmp_path, capsys):
    r = PATH_STUDY / "R-L2" / "record.json"
    g = PATH_STUDY / "G-L22" / "record.json"
    if not (r.exists() and g.exists()):
        pytest.skip("records absent")
    out = tmp_path / "b1.json"
    assert ca.main(["b1", "--run", f"G-L22={g}", "--reference", f"R-L2={r}",
                    "--json", str(out)]) == 0
    assert "the model fails at the radius" in capsys.readouterr().out
    assert json.loads(out.read_text())["G-L22"]["causes"] == ["m"]
