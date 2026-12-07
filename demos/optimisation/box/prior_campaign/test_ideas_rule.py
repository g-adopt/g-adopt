"""Tests of ``ideas_rule.py``. Standard library and pytest only.

Most tests build the records of the new arms from the real records of the path study
and the T runs (copies on reunion; the tests skip when they are absent), with the
settings fields set to the arm. So every guard runs on real curves.
"""

import copy
import json
import os
import subprocess
from pathlib import Path

import pytest

import ideas_rule as ir
import path_rule as pr

PATH_STUDY = Path(os.path.expanduser("~/runs/path-study"))
T_RUNS = Path(os.path.expanduser("~/runs/prior-campaign/GN"))
E_FLOOR = 6.801565905012254e-04
HERE = Path(__file__).resolve().parent


def real(name):
    path = (T_RUNS if name.startswith("T-") else PATH_STUDY) / name / "record.json"
    if not path.exists():
        pytest.skip(f"{path} absent")
    return json.loads(path.read_text())


SCHEDULES = {"R-C": [{"beta": 1000.0 * 10.0 ** -k, "L": pr.L22} for k in range(5)],
             "G-C": [{"beta": 1000.0 * 10.0 ** -k, "L": pr.L22} for k in range(5)],
             "G-CL": [{"beta": b * 10.0 ** -k, "L": length} for k, (b, length) in
                      enumerate([(800.0, 0.5), (1000.0, pr.L22), (1500.0, 0.1),
                                 (1500.0, 0.1), (1500.0, 0.1)])]}
BETA_JSON = {"beta_c": 37.5, "beta_fixed": 1.0, "schedules": SCHEDULES, "bias": None}

BASE = {"R-B": "R-A22", "N-B": "N-L22-R", "G-B": "G-L22", "G-Bc": "G-L22", "R-C": "R-A22",
        "G-C": "G-L22", "G-CL": "G-L22", "R-L2-B": "R-L2", "A-5-1": "G-L22",
        "A-5-025": "G-L50", "A-1-5": "G-L22", "R-TU": "R-L2", "R-I": "R-L2",
        "G-TU": "G-L22", "G-I": "G-L22", "R-C-T": "R-A22", "G-C-T": "G-L22"}


def make(name, base=None, beta_json=BETA_JSON):
    """A record of new arm ``name`` built from a real record."""
    spec = ir.ARMS[name]
    record = copy.deepcopy(real(base or BASE[name]))
    record["provenance"] = dict(record.get("provenance") or {}, commit="c0ffee00")
    record["prior"] = dict(record["prior"], sigma=spec["sigma"], L=spec["L"])
    if spec["L_h"] is not None:
        record["prior"].update(L_h=spec["L_h"], L_v=spec["L_v"])
    record["initial_radius"] = spec["initial_radius"]
    if spec["surface"] != "free" or spec["alpha_u"] > 0:
        record["surface"], record["alpha_u"] = spec["surface"], spec["alpha_u"]
    reg = spec["reg"]
    if reg is not None:
        record.update(prior_mean=reg["mean"], reg_L=reg["reg_L"],
                      reg_beta=ir.planned_beta(spec, beta_json))
        if reg["schedule"]:
            schedule = beta_json["schedules"][reg["schedule"]]
            record.update(schedule=schedule, schedule_name=reg["schedule"], reg_beta=None,
                          stage_limits=ir.stage_rule.default_limits(
                              ir.stage_rule.kind_of(spec["optimiser"])))
            betas = [s["beta"] for s in schedule] + [0.0]
            rows = record["iterations"]
            for i, row in enumerate(rows):
                stage = min(i * len(betas) // len(rows), len(betas) - 1)
                row.update(stage=stage, beta=betas[stage])
    return record


def records_of(part, beta_json=BETA_JSON):
    out = {name: real(name) for name in ir.PARTS[part]["reused"]}
    for name in ir.PARTS[part]["new"]:
        out[name] = make(name, beta_json=beta_json)
    return out


# ---- validity ----

@pytest.mark.parametrize("part", [2, 3, 4])
def test_every_arm_built_from_real_records_is_valid(part):
    out = ir.apply(part, records_of(part), E_FLOOR, BETA_JSON)
    assert all(out["valid"].values()), {n: m for n, m in out["validity"].items() if m}


def test_verdict_equals_the_path_study_for_the_same_curve():
    out = ir.apply(2, records_of(2), E_FLOOR, BETA_JSON)
    # G-B is the G-L22 curve: the path study gave "faster" against R-L2.
    assert out["verdicts"]["G-B"] == "faster"
    assert out["verdicts"]["G-L22"] == "faster"
    assert out["pairs"][("G-B", "G-L22")]["verdict"] == "no difference shown"


@pytest.mark.parametrize("change, text", [
    (lambda r: r.update(reg_beta=2.0), "reg_beta"),
    (lambda r: r.update(prior_mean="true-average"), "prior_mean"),
    (lambda r: r["iterations"][3].update(J=r["iterations"][3]["J"] * 1.001), "sum of its parts"),
    (lambda r: r["provenance"].update(commit=None), "commit is missing"),
    (lambda r: r.update(initial_radius=0.2), "initial_radius"),
    (lambda r: r["iterations"][0].update(control_error=0.39), "row 0 E"),
    (lambda r: r.update(recording_errors=["x"]), "recording error"),
    (lambda r: r.update(surface="imposed"), "surface"),
])
def test_invalid_fixed_beta_record(change, text):
    records = records_of(2)
    change(records["G-B"])
    out = ir.apply(2, records, E_FLOOR, BETA_JSON)
    assert not out["valid"]["G-B"]
    assert any(text in m for m in out["validity"]["G-B"])
    assert out["verdicts"]["G-B"].startswith("no verdict")


def test_beta_c_from_beta_json():
    records = records_of(2)
    assert records["G-Bc"]["reg_beta"] == 37.5
    other = dict(BETA_JSON, beta_c=40.0)
    out = ir.apply(2, records, E_FLOOR, other)
    assert not out["valid"]["G-Bc"]


@pytest.mark.parametrize("change, text", [
    (lambda r: r["iterations"][5].update(beta=123.0), "beta"),
    (lambda r: r["iterations"][-1].update(stage=0), "stage 0 after"),
    (lambda r: r.update(schedule=r["schedule"][:4]), "schedule"),
    (lambda r: r["iterations"][2].pop("stage"), "stage None"),
    (lambda r: r["stage_limits"].update(w0=20.0), "stage limits"),
])
def test_invalid_continuation_record(change, text):
    records = records_of(2)
    change(records["G-C"])
    out = ir.apply(2, records, E_FLOOR, BETA_JSON)
    assert any(text in m for m in out["validity"]["G-C"]), out["validity"]["G-C"]


def test_reused_record_through_path_rule():
    records = records_of(2)
    records["G-L22"]["krylov_max_it"] = 20
    out = ir.apply(2, records, E_FLOOR, BETA_JSON)
    assert not out["valid"]["G-L22"]


def test_refusals():
    records = records_of(2)
    with pytest.raises(ir.RuleError):
        ir.apply(2, {k: v for k, v in records.items() if k != "R-L2"}, E_FLOOR, BETA_JSON)
    with pytest.raises(ir.RuleError):
        ir.apply(3, records, E_FLOOR, BETA_JSON)
    with pytest.raises(ir.RuleError):
        ir.planned_beta(ir.ARMS["G-Bc"], None)


# ---- convergence from the rows (review finding 6) and the bias note ----

@pytest.mark.parametrize("name, converged", [("T-GN-R", True), ("T-N", True),
                                             ("T-N-R", True), ("T-ROL", False)])
def test_converged_from_rows_on_the_t_runs(name, converged):
    assert ir.converged_from_rows(real(name)["iterations"]) is converged


def test_bias_note_does_not_fire_for_a_converged_run_near_the_truth():
    records = records_of(2)
    records["G-B"] = make("G-B", base="T-GN-R")
    out = ir.apply(2, records, E_FLOOR, BETA_JSON)
    b = out["bias"]["G-B"]
    assert b["source"] == "converged"
    assert b["E_beta"] == pytest.approx(0.000977, rel=1e-2)
    assert not any(b["bias_limited"].values())


def test_bias_note_fires_with_a_large_predicted_bias():
    betas = [10.0 ** (j / 4.0) for j in range(-12, 25)]
    table = {k: [0.02] * len(betas) for k in ("observed-average", "true-average",
                                              "true-average-raw")}
    # Beta 1 inside the measured range at the truth (smallest measured 0.5).
    beta_json = dict(BETA_JSON, bias={"beta": betas, "E_pred": table},
                     truth={"measured": [100.0, 10.0, 0.5]})
    out = ir.apply(2, records_of(2, beta_json), E_FLOOR, beta_json)
    b = out["bias"]["G-B"]
    assert b["source"] == "predicted" and b["E_beta"] == 0.02
    # E of R-L2 is 0.047 at 200, 0.038 at 400 and 0.026 at 800 (path study).
    assert b["bias_limited"] == {200.0: False, 400.0: True, 800.0: True}


def test_upper_estimate_below_the_measured_range_gives_no_note():
    """REVIEW-RESULT-1.md finding 4: beta 1 below the smallest measured eigenvalue at the
    truth (30.59 in part 1) reads the unresolved part of m0 - m_true, 0.032."""
    betas = [10.0 ** (j / 4.0) for j in range(-12, 25)]
    table = {k: [0.032] * len(betas) for k in ("observed-average", "true-average",
                                               "true-average-raw")}
    beta_json = dict(BETA_JSON, bias={"beta": betas, "E_pred": table},
                     truth={"measured": [4.63e7, 3.2e5, 30.58596519825067]})
    out = ir.apply(2, records_of(2, beta_json), E_FLOOR, beta_json)
    for name in ("G-B", "N-B", "R-B", "R-L2-B"):
        b = out["bias"][name]
        assert b["source"].startswith("upper estimate"), b["source"]
        assert not any(b["bias_limited"].values())
    # beta_c 37.5 of the test beta.json lies inside the measured range: a prediction.
    g = out["bias"]["G-Bc"]
    assert g["source"] == "predicted" and g["bias_limited"][800.0]
    assert "bias-limited at []" in ir.report(out)


def test_upper_estimate_without_a_truth_spectrum():
    betas = [10.0 ** (j / 4.0) for j in range(-12, 25)]
    table = {k: [0.032] * len(betas) for k in ("observed-average", "true-average",
                                               "true-average-raw")}
    beta_json = dict(BETA_JSON, bias={"beta": betas, "E_pred": table})
    out = ir.apply(2, records_of(2, beta_json), E_FLOOR, beta_json)
    assert out["bias"]["G-B"]["source"].startswith("upper estimate")
    assert not any(out["bias"]["G-B"]["bias_limited"].values())


def test_bias_unknown_without_convergence_or_prediction():
    out = ir.apply(2, records_of(2), E_FLOOR, BETA_JSON)
    assert out["bias"]["G-B"]["source"] == "unknown"
    assert not any(out["bias"]["G-B"]["bias_limited"].values())


def test_stage_ends_and_t_readings():
    records = records_of(2)
    readings = {"T-GN-R": real("T-GN-R"), "T-N-R": real("T-N-R"), "T-ROL": real("T-ROL")}
    out = ir.apply(2, records, E_FLOOR, BETA_JSON, readings=readings)
    ends = out["stages"]["G-C"]
    assert [s for s, _, _ in ends] == [0, 1, 2, 3, 4, 5]
    start = out["final_stage_start"]["G-C"]
    first_final = [r for r in records["G-C"]["iterations"] if r["beta"] == 0.0][0]
    assert start["pooled_work"] is not None and start["record_work"] is None
    assert start["pooled_work"] >= first_final["work"] * 0.5
    assert "beta = 0 from work" in ir.report(out)
    assert ("G-B", "T-GN-R") in out["readings"]
    assert ("R-L2-B", "T-ROL") in out["readings"]


def test_report_and_json(tmp_path):
    records = records_of(2)
    out = ir.apply(2, records, E_FLOOR, BETA_JSON)
    text = ir.report(out)
    assert "Test 1 against R-L2" in text and "class at 200 not read" in text
    json.dumps(ir._json_ready(out), default=str)


# ---- part 3 ----

def scaled(record, factor):
    for row in record["iterations"]:
        row["control_error"] *= factor if row["iteration"] > 0 else 1.0
    return record


def test_anisotropy_statement():
    records = records_of(3)
    out = ir.apply(3, records, E_FLOOR)
    assert out["anisotropy_helps"] is False
    records["A-5-1"] = scaled(records["A-5-1"], 0.3)
    out = ir.apply(3, records, E_FLOOR)
    assert out["pairs"][("A-5-1", "G-L22")]["verdict"] == "faster"
    assert out["anisotropy_helps"] is True


def test_a_1_5_alone_does_not_make_the_statement():
    records = records_of(3)
    records["A-1-5"] = scaled(records["A-1-5"], 0.3)
    assert ir.apply(3, records, E_FLOOR)["anisotropy_helps"] is False


# ---- part 4 ----

def test_part_4_prices_per_model():
    records = records_of(4)
    for name in ("R-TU", "G-TU"):
        records[name]["forward_times"] = [t * 1.3 for t in records[name]["forward_times"]]
    out = ir.apply(4, records, E_FLOOR)
    assert set(out["prices"]) == {"T", "TU", "I"}
    assert out["prices"]["TU"]["forward"] > out["prices"]["T"]["forward"]
    assert out["runs"]["G-I"]["model"] == "I"


def test_part_4_equal_prices_give_no_price_note():
    out = ir.apply(4, records_of(4), E_FLOOR)
    assert not any("price-dependent" in n for notes in out["notes"].values() for n in notes)


# ---- the flags of the Gadi scripts ----

def test_ideas_flags_equal_arms():
    script = HERE / "gadi" / "ideas_flags.sh"
    if not script.exists():
        pytest.skip("ideas_flags.sh absent")
    for name, spec in ir.ARMS.items():
        text = subprocess.run(
            ["bash", "-c", f"source {script} && BETA_JSON=/x/beta.json BETA_C=37.5 "
                           f"ideas_args {name}"],
            capture_output=True, text=True, check=True).stdout.split("\n")
        args = [a for a in text if a]

        def value(flag):
            return args[args.index(flag) + 1] if flag in args else None
        assert value("--optimiser") == spec["optimiser"]
        assert float(value("--initial-radius")) == spec["initial_radius"]
        assert int(value("--krylov-max-it")) == spec["krylov_max_it"]
        assert float(value("--prior-sigma")) == spec["sigma"]
        if spec["L"] is None:
            assert float(value("--prior-L-h")) == spec["L_h"]
            assert float(value("--prior-L-v")) == spec["L_v"]
        else:
            assert float(value("--prior-L")) == spec["L"]
        assert (value("--hessian") or None) == spec["hessian_choice"]
        reg = spec["reg"]
        if reg is None:
            assert "--reg-beta" not in args and "--continuation" not in args
        elif reg["schedule"]:
            assert value("--schedule") == reg["schedule"]
            assert value("--continuation") == "/x/beta.json"
        else:
            beta = 37.5 if reg["beta"] == "beta_c" else reg["beta"]
            assert float(value("--reg-beta")) == beta
            assert (float(value("--reg-L")) if value("--reg-L") else None) == reg["reg_L"]
        if reg is not None:
            assert value("--prior-mean") == reg["mean"]
        assert (value("--surface") or "free") == spec["surface"]
        assert float(value("--alpha-u") or 0.0) == spec["alpha_u"]
        for common in ("--wall-treatment", "--prior-wall-bc", "--save-control"):
            assert common in args
        options = [args[i + 1] for i, a in enumerate(args) if a == "--tao-opt"]
        assert options == (["tao_bnk_imax=0"] if spec["tao_options"] else [])


def test_part_1_beta_json_gives_upper_estimates_at_beta_1():
    """The real beta.json of part 1 (copy on reunion): beta 1 is below the smallest
    measured eigenvalue at the truth, beta_c is above it."""
    path = Path(os.path.expanduser("~/runs/next-ideas/part1/beta.json"))
    if not path.exists():
        pytest.skip(f"{path} absent")
    beta_json = json.loads(path.read_text())
    assert ir.smallest_measured_at_truth(beta_json) == pytest.approx(30.586, rel=1e-4)
    out = ir.apply(2, records_of(2, beta_json), E_FLOOR, beta_json)
    assert out["bias"]["G-B"]["source"].startswith("upper estimate")
    assert not any(out["bias"]["G-B"]["bias_limited"].values())
    assert out["bias"]["G-Bc"]["source"] == "predicted"


def test_real_part_2_pairs():
    """The real part-2 records (copies on reunion). G-CL against G-C is "no gain shown"
    forward and "undecided" in reverse (REVIEW-RESULT-2 finding 2), so it is no tie;
    the three pairs of the term in J stay ties."""
    part2 = Path(os.path.expanduser("~/runs/next-ideas/part2"))
    beta_path = Path(os.path.expanduser("~/runs/next-ideas/part1/beta.json"))
    if not (part2 / "G-CL" / "record.json").exists() or not beta_path.exists():
        pytest.skip(f"{part2} or {beta_path} absent")
    records = {n: json.loads((part2 / n / "record.json").read_text())
               for n in ir.PARTS[2]["new"]}
    records.update({n: real(n) for n in ir.PARTS[2]["reused"]})
    out = ir.apply(2, records, E_FLOOR, json.loads(beta_path.read_text()))
    assert all(out["valid"].values())
    pair = out["pairs"][("G-CL", "G-C")]
    assert pair["classes"][400.0] == pair["classes"][800.0] == "no gain shown"
    assert pair["reverse_classes"][400.0] == "undecided"
    assert pair["reverse_verdict"] == "undecided"
    assert pair["verdict"] == "no gain shown; reverse verdict undecided"
    for first, second in (("R-B", "R-A22"), ("N-B", "N-L22-R"), ("G-B", "G-L22")):
        assert out["pairs"][(first, second)]["verdict"] == "no difference shown"
        assert out["pairs"][(first, second)]["reverse_verdict"] == "no gain shown"
    text = ir.report(out)
    assert "G-CL against G-C: no gain shown; reverse verdict undecided" in text


# ---- DECISIONS item 34: the true-mean continuations and the lateral error ----

def test_prior_mean_per_arm():
    records = records_of(2)
    assert records["G-C-T"]["prior_mean"] == "true-average"
    assert ir.apply(2, records, E_FLOOR, BETA_JSON)["valid"]["G-C-T"]
    records["G-C-T"]["prior_mean"] = "observed-average"
    records["G-C"]["prior_mean"] = "true-average"
    out = ir.apply(2, records, E_FLOOR, BETA_JSON)
    assert any("prior_mean" in m for m in out["validity"]["G-C-T"])
    assert any("prior_mean" in m for m in out["validity"]["G-C"])


def test_true_mean_pairs_and_readings():
    records = records_of(2)
    readings = {"T-GN-R": real("T-GN-R"), "T-ROL": real("T-ROL"), "T-N-R": real("T-N-R")}
    out = ir.apply(2, records, E_FLOOR, BETA_JSON, readings=readings)
    for pair in (("R-C-T", "R-C"), ("G-C-T", "G-C"), ("R-C-T", "R-A22"),
                 ("G-C-T", "G-L22")):
        assert out["pairs"][pair]["verdict"] != "absent"
    assert ("G-C-T", "T-GN-R") in out["readings"]
    assert ("R-C-T", "T-ROL") in out["readings"]
    assert out["final_stage_start"]["G-C-T"]["pooled_work"] is not None


def with_lateral(record, factor):
    for row in record["iterations"] + record.get("gradients", []):
        row[ir.LATERAL] = row["control_error"] * factor
    return record


def test_lateral_reading():
    records = records_of(2)
    for name in ir.PARTS[2]["new"]:
        with_lateral(records[name], 0.5)
    with_lateral(records["G-C-T"], 0.1)
    offline = {"G-L22": {"lateral": 0.02}, "G-C-T": {"lateral": 0.003}}
    out = ir.apply(2, records, E_FLOOR, BETA_JSON, lateral_offline=offline)
    values = out["lateral"]["values"]
    assert values["G-C"]["rows"] and not values["G-L22"]["rows"]
    assert values["G-L22"]["final_offline"] == 0.02
    assert values["G-C-T"]["last"] == pytest.approx(
        records["G-C-T"]["iterations"][-1]["control_error"] * 0.1)
    pairs = out["lateral"]["pairs"]
    # Both hold it per row: a class; the reused partner does not: no class.
    assert pairs[("G-C-T", "G-C")]["verdict"] == "faster"
    assert ("G-C-T", "G-L22") not in pairs
    assert ("G-C-T", "R-L2") not in pairs
    # The verdicts stay on E: the same as without the lateral field.
    plain = ir.apply(2, records_of(2), E_FLOOR, BETA_JSON)
    assert out["verdicts"] == plain["verdicts"]
    text = ir.report(out)
    assert "Lateral error (reading; verdicts stay on E)" in text
    assert "lateral prior mean: G-C-T against G-C: faster" in text


def test_has_lateral_needs_every_row():
    record = with_lateral(records_of(2)["G-C"], 0.5)
    assert ir.has_lateral(record)
    record["iterations"][3].pop(ir.LATERAL)
    assert not ir.has_lateral(record)
    record = with_lateral(records_of(2)["G-C"], 0.5)
    record["iterations"][2][ir.LATERAL] = None
    assert not ir.has_lateral(record)
