"""Tests of ``spectrum_rule.py``. Standard library and pytest only.

Real curves: the Ritz values of the Krylov records of the path study and of the T runs
(skipped when the copies on reunion are absent).
"""

import json
import os
from pathlib import Path

import pytest

import spectrum_rule as sr

PATH_STUDY = Path(os.path.expanduser("~/runs/path-study"))
T_RUNS = Path(os.path.expanduser("~/runs/prior-campaign/GN"))


def spectrum(values, rho=None, point="first-guess", hessian="gn", bias=None):
    return {"eigenvalues": list(values), "rho": list(rho or [0.0] * len(values)),
            "point": point, "hessian": hessian, "bias": bias, "anisotropy": [1.0]}


def power_law(n, top=1.29e5):
    return [top] + [4332.0 * ((i + 1) / 2.0) ** -1.84 for i in range(1, n)]


def four(values, rho=None):
    return {L: spectrum(values, rho) for L in (0.0, 0.1, sr.L22, 0.5)}


# ---- rule 1 and 2 ----

def test_resolved_count_stops_at_the_first_large_residual():
    assert sr.resolved_count([0.01, 0.05, 0.2, 0.01], 0.1) == 2
    assert sr.resolved_count([None, 0.01], 0.1) == 0


def test_measured_refuses_an_increasing_spectrum():
    with pytest.raises(sr.RuleError):
        sr.measured(spectrum([1.0, 2.0]), 0.1)


def test_counts_with_lower_bound():
    counts = sr.counts_above([1e4, 500.0, 50.0, 5.0])
    assert counts[1e3] == (1, False)
    assert counts[10.0] == (3, False)
    # The smallest measured value is above 1, so more values above 1 can exist.
    assert counts[1.0] == (4, True)
    counts = sr.counts_above([1e4, 500.0, 50.0, 0.5])
    assert counts[1.0] == (3, False)


def test_decay_slope_of_a_geometric_spectrum():
    assert sr.decay_slope([10.0 ** -i for i in range(10)]) == pytest.approx(-1.0)
    assert sr.decay_slope([5.0]) is None


def test_r_rel_is_scale_free():
    values = power_law(60)
    assert sr.r_rel(values) == sr.r_rel([v * 1e6 for v in values])


# ---- rules 3 and 4 ----

def test_beta_c_is_lambda_20_of_l22():
    values = power_law(60)
    out = sr.apply(four(values), tol=0.1)
    assert out["beta_c"] == values[19]
    assert out["beta_fixed"] == 1.0
    assert not [f for f in out["flags"] if f.startswith("beta_c")]


def test_beta_c_with_too_few_measured_values_is_flagged():
    values = power_law(60)
    rho = [0.0] * 12 + [0.5] * 48
    out = sr.apply(four(values, rho), tol=0.1)
    assert out["beta_c"] == values[11]
    assert any("lambda_12 used in place of lambda_20" in f for f in out["flags"])


def test_fallbacks_without_measured_values():
    out = sr.apply(four(power_law(10), [1.0] * 10), tol=0.1)
    assert out["beta_c"] == sr.FALLBACK_BETA_C
    assert out["schedules"]["G-C"][0]["beta"] == sr.FALLBACK_BETA_0


def test_schedules():
    spectra = {L: spectrum([v * (1 + L) for v in power_law(40)]) for L in (0.0, 0.1, sr.L22, 0.5)}
    out = sr.apply(spectra, tol=0.1)
    gc = out["schedules"]["G-C"]
    assert len(gc) == 5
    lam5 = spectra[sr.L22]["eigenvalues"][4]
    assert [s["beta"] for s in gc] == pytest.approx([lam5 * 10.0 ** -k for k in range(5)])
    assert all(s["L"] == sr.L22 for s in gc)
    assert out["schedules"]["R-C"] == gc
    cl = out["schedules"]["G-CL"]
    assert [s["L"] for s in cl] == list(sr.CL_LENGTHS)
    for k, s in enumerate(cl):
        expected = spectra[s["L"]]["eigenvalues"][4] * 10.0 ** -k
        assert s["beta"] == pytest.approx(expected)


def test_no_tol_json_is_flagged():
    out = sr.apply(four(power_law(30)))
    assert out["tol"] == sr.DEFAULT_TOL
    assert any("tol.json" in f for f in out["flags"])


def test_refuses_a_spectrum_of_the_wrong_kind():
    spectra = four(power_law(30))
    spectra[0.5]["hessian"] = "full"
    with pytest.raises(sr.RuleError):
        sr.apply(spectra, tol=0.1)


# ---- rule 5, readings ----

def bias(e_raw_at_1, lowest):
    betas = [10.0 ** (j / 4.0) for j in range(-12, 25)]
    table = {kind: [0.01] * len(betas) for kind in ("observed-average", "true-average",
                                                    "true-average-raw")}
    table["true-average-raw"][12] = e_raw_at_1
    values = power_law(40)
    values[-1] = lowest
    values = sorted(values, reverse=True)
    return spectrum(values, point="truth",
                    bias={"beta": betas, "E_pred": table, "E_m0": {}})


def test_bias_guard_holds_and_fires():
    holds = sr.bias_reading(bias(0.0009, 0.5), 0.1)
    assert holds["guard"].startswith("holds")
    fires = sr.bias_reading(bias(0.003, 0.5), 0.1)
    assert fires["guard"].startswith("fires")
    outside = sr.bias_reading(bias(0.0009, 2.0), 0.1)
    assert outside["guard"].startswith("not evaluable")


def test_truth_must_be_a_truth_spectrum():
    with pytest.raises(sr.RuleError):
        sr.apply(four(power_law(30)), tol=0.1, truth=spectrum(power_law(30)))


def test_full_reading_cut_to_k_res():
    full = {"full_over_gn": [0.9] * 80, "negative_full_ritz": 3, "full_ritz": list(range(80))}
    rho = [0.0] * 25 + [1.0] * 15
    out = sr.apply(four(power_law(40), rho), tol=0.1, full=full)
    assert len(out["full"]["full_over_gn"]) == 25


def test_command_line(tmp_path):
    paths = []
    for L in (0.0, 0.1, sr.L22, 0.5):
        path = tmp_path / f"s{L}.json"
        path.write_text(json.dumps(spectrum(power_law(30))))
        paths += ["--spectrum", f"{L!r}={path}"]
    tol = tmp_path / "tol.json"
    tol.write_text(json.dumps({"tol": 0.2}))
    out = tmp_path / "beta.json"
    assert sr.main(paths + ["--tol-json", str(tol), "--json", str(out)]) == 0
    beta = json.loads(out.read_text())
    assert beta["tol"] == 0.2
    assert set(beta["schedules"]) == {"R-C", "G-C", "G-CL"}


# ---- real curves ----

def real_record(path):
    if not path.exists():
        pytest.skip(f"{path} absent")
    return json.loads(path.read_text())


@pytest.mark.parametrize("arm", ["G-L22", "N-L22-R"])
def test_ritz_values_of_the_path_study_as_input(arm):
    record = real_record(PATH_STUDY / arm / "record.json")
    first = sr.first_long_solve_ritz(record)
    assert first is not None
    values = first["ritz"]
    assert values == sorted(values, reverse=True)
    raw = [s for row in record["iterations"] for s in (row.get("krylov_solves") or [])
           if s.get("solve") == first["solve"]][0]["ritz_values"]
    # Merging repeats never adds a value and keeps the largest one.
    assert len(values) <= len(raw) and values[0] == max(raw)
    summary = sr.summarise(spectrum(values), 0.1)
    for tau, c in summary["counts"].items():
        assert c["count"] == sum(1 for v in values if v > float(tau))
    assert summary["slope"] < 0


def test_g_l22_first_long_solve_matches_the_review():
    """The review quotes 1.29e5, 4332, 3536, 1392 for solve 2 of G-L22."""
    record = real_record(PATH_STUDY / "G-L22" / "record.json")
    first = sr.first_long_solve_ritz(record)
    assert first["solve"] == 2 or first["iterations"] >= 10
    assert first["ritz"][0] == pytest.approx(1.29e5, rel=1e-2)


def test_repeated_ritz_values_of_t_gn_r_are_merged():
    record = real_record(T_RUNS / "T-GN-R" / "record.json")
    solves = [s for row in record["iterations"] for s in (row.get("krylov_solves") or [])
              if (s.get("iterations") or 0) >= 70 and s.get("ritz_values")]
    assert solves
    raw = solves[-1]["ritz_values"]
    merged = sr.distinct(raw)
    assert len(merged) <= len(raw)
    assert all(abs(a - b) > sr.RITZ_MERGE_RTOL * abs(a) for a, b in zip(merged, merged[1:]))


# ---- part 5, B4a: the probe rule ----

S_T = Path(os.path.expanduser("~/runs/next-ideas/part1/S-T/second.json"))


def probe_json(model, point, quotients, eigenvalues, vectors_model="T", vectors_point="truth"):
    return {"model": model, "point": point, "vectors_model": vectors_model,
            "vectors_point": vectors_point, "rayleigh_quotients": list(quotients),
            "vectors_eigenvalues": list(eigenvalues)}


def test_probe_equal_to_the_t_eigenvalues_is_not_removed():
    if not S_T.exists():
        pytest.skip(f"{S_T} absent")
    lam = json.loads(S_T.read_text())["eigenvalues"][:10]
    out = sr.probe_rule(probe_json("I", "truth", lam, lam))
    assert out["r_1"] == 1.0 and out["class"] == "not removed"


@pytest.mark.parametrize("r, cls", [(0.034, "removed"), (0.1, "removed"), (0.2, "partly"),
                                    (0.5, "not removed")])
def test_probe_classes(r, cls):
    lam = [4.63e7, 3.2e5, 1.1e4]
    out = sr.probe_rule(probe_json("I", "truth", [r * lam[0]] + lam[1:], lam))
    assert out["class"] == cls


def test_probe_tu_readings_and_refusal():
    lam = [4.63e7, 3.2e5, 1.1e4]
    tu = probe_json("TU", "truth", [1.2 * v for v in lam], lam)
    out = sr.probe_rule(probe_json("I", "truth", [0.03 * lam[0]] + lam[1:], lam),
                        tu_truth=tu)
    assert out["TU_at_least_one"] and out["TU_first_against_rest"][0] == pytest.approx(1.2)
    with pytest.raises(sr.RuleError):
        sr.probe_rule(probe_json("TU", "truth", lam, lam))
    with pytest.raises(sr.RuleError):
        sr.probe_rule(probe_json("I", "truth", lam, lam, vectors_point="first-guess"))


def test_probe_main(tmp_path, capsys):
    lam = [4.63e7, 3.2e5]
    path = tmp_path / "p.json"
    path.write_text(json.dumps(probe_json("I", "truth", [0.04 * lam[0], lam[1]], lam)))
    assert sr.main(["probe", "--i-truth", str(path), "--json", str(tmp_path / "o.json")]) == 0
    assert "removed" in capsys.readouterr().out
