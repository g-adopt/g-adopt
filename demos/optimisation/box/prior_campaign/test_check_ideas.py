"""Tests of the standard-library parts of ``check_ideas.py``.

The record checks run on records built from the real path-study records with their
views and logs (copies on reunion; skipped when absent).
"""

import copy
import json
import os
from pathlib import Path

import pytest

import check_ideas as ci
import check_path as cp
import test_ideas_rule as t


def real_run(arm):
    directory = t.PATH_STUDY / arm
    if not (directory / "record.json").exists():
        pytest.skip(f"{directory} absent")
    return cp.read_run(directory)


def new_record(name, base):
    record = t.make(name, base=base)
    record["peak_rss_kb"] = 3_000_000
    return t.with_lateral(record, 0.5)


def test_check_run_passes_on_a_valid_gauss_newton_arm():
    _, view, log = real_run("G-L22")
    result = ci.check_run("G-B", new_record("G-B", "G-L22"), view, log, t.BETA_JSON)
    assert result["failures"] == [], result["failures"]


def test_check_run_passes_on_a_valid_rol_arm():
    _, view, log = real_run("R-L2")
    result = ci.check_run("R-L2-B", new_record("R-L2-B", "R-L2"), view, log, t.BETA_JSON)
    assert result["failures"] == [], result["failures"]


@pytest.mark.parametrize("change, text", [
    (lambda r: r.pop("peak_rss_kb"), "peak_rss_kb"),
    (lambda r: r["iterations"][1].pop("control_error_lateral"), "control_error_lateral"),
    (lambda r: r["prior"].update(form_c_s=1e-3), "form_c_s"),
    (lambda r: r["gradients"][2].update(wall_max_dev_top=1e-3), "wall deviation"),
    (lambda r: r.update(stop_reason=""), "cut by the wall limit"),
    (lambda r: r.update(reg_beta=3.0), "setting: reg_beta"),
])
def test_check_run_failures(change, text):
    _, view, log = real_run("G-L22")
    record = new_record("G-B", "G-L22")
    change(record)
    result = ci.check_run("G-B", record, view, log, t.BETA_JSON)
    assert any(text in f for f in result["failures"]), result["failures"]


def test_anisotropic_metric_coefficients():
    _, view, log = real_run("G-L22")
    record = new_record("A-5-1", "G-L22")
    record["prior"].update(form_c_h=2 * 0.25 / t.pr.SIGMA ** 2,
                           form_c_v=2 * 0.01 / t.pr.SIGMA ** 2)
    assert ci.metric_failures("A-5-1", record) == []
    record["prior"]["form_c_v"] *= 1.01
    assert ci.metric_failures("A-5-1", record)


def test_continuation_arm_needs_a_final_stage():
    _, view, log = real_run("G-L22")
    record = new_record("G-C", "G-L22")
    record["stages"] = [{"stage": 0, "beta": 1000.0, "L": t.pr.L22, "skipped": False,
                         "final": False, "start_work": 2.0, "reason": "x"}]
    result = ci.check_run("G-C", record, view, log, t.BETA_JSON)
    assert any("before its stage with beta = 0" in f for f in result["failures"])


def test_compare_tolerance():
    record = t.real("R-L2")
    other = copy.deepcopy(record)
    assert ci.compare_tolerance(record, other)
    other["iterations"][1]["J"] *= 1 + 1e-7
    assert ci.compare_tolerance(record, other)
    other["iterations"][2]["J"] *= 1 + 5e-5
    assert ci.compare_tolerance(record, other)
    other["iterations"][2]["J"] *= 1 + 5e-4
    assert not ci.compare_tolerance(record, other)
    other = copy.deepcopy(record)
    other["iterations"][0]["J"] *= 1 + 1e-7
    assert not ci.compare_tolerance(record, other)


def test_compare_tolerance_needs_the_same_krylov_path():
    record = t.real("G-L22")
    other = copy.deepcopy(record)
    assert ci.compare_tolerance(record, other)
    solve = other["iterations"][2]["krylov_solves"][0]
    solve["iterations"] += 1
    assert not ci.compare_tolerance(record, other)
    other = copy.deepcopy(record)
    other["iterations"][1]["krylov_solves"][0]["reason_name"] = "CONVERGED_RTOL"
    assert not ci.compare_tolerance(record, other)


def test_compare_tolerance_on_the_gate_records():
    """The two W2b records of gate 186106914 (row 2 differs by 1.0e-5 in J after a
    21-product solve): they pass with the row tolerances 1e-8, 1e-6, 1e-4."""
    base = Path(os.path.expanduser("~/runs/next-ideas/part2/gates-w2b-186106914"))
    if not (base / "w2b-taped.json").exists():
        pytest.skip(f"{base} absent")
    taped = json.loads((base / "w2b-taped.json").read_text())
    wrapper = json.loads((base / "w2b-wrapper.json").read_text())
    assert ci.compare_tolerance(taped, wrapper)
    assert not ci.compare_tolerance(taped, wrapper, (1e-8, 1e-6, 1e-6))


def staged_record(reason, restart=(1, 1)):
    rows, stages = [], []
    forward = adjoint = 0
    for stage, beta in enumerate((100.0, 10.0, 0.0)):
        stages.append({"stage": stage, "beta": beta, "L": 0.2, "skipped": False,
                       "final": beta == 0.0, "start_counts": {"forward": forward,
                                                              "adjoint": adjoint},
                       "start_work": 0.0, "reason": reason if beta else "budget"})
        forward += restart[0]
        adjoint += restart[1]
        for _ in range(3):
            prior = 0.0 if beta == 0.0 else 0.1
            rows.append({"stage": stage, "beta": beta, "prior_L": 0.2, "forward": forward,
                         "adjoint": adjoint, "J": 1.0 + prior, "misfit_term": 1.0,
                         "prior_term": prior})
            forward += 2
            adjoint += 1
    return {"iterations": rows, "stages": stages}


def test_check_stages():
    assert ci.check_stages(staged_record("3 iterations, the stage limit of TAO"), "iterations")
    assert not ci.check_stages(staged_record("3 iterations, the stage limit of TAO"), "W0")
    assert not ci.check_stages(staged_record("3 iterations, the stage limit of TAO",
                                             restart=(2, 1)), "iterations")
    w0 = "work 351.0 plus the cost 60.0 of the last iteration reaches W0 400"
    assert ci.check_stages(staged_record(w0), "W0")
    record = staged_record(w0)
    record["iterations"][-1]["prior_term"] = 0.5
    assert not ci.check_stages(record, "W0")


def test_rejected_step_in_rol():
    assert ci.check_rejected(t.real("R-A22"))
    rows = [{"forward": i + 1, "adjoint": i + 1} for i in range(5)]
    assert not ci.check_rejected({"iterations": rows})


def test_memory_stages():
    rows = [{"stage": 0, "peak_rss_kb": 100}, {"stage": 1, "peak_rss_kb": 105}]
    assert ci.check_memory_stages({"iterations": rows})
    rows[-1]["peak_rss_kb"] = 120
    assert not ci.check_memory_stages({"iterations": rows})


def test_records_command(tmp_path):
    _, view, log = real_run("G-L22")
    directory = tmp_path / "G-B"
    directory.mkdir()
    (directory / "record.json").write_text(json.dumps(new_record("G-B", "G-L22")))
    (directory / "record.tao_view.txt").write_text(view)
    (directory / "pbs.log").write_text(log)
    beta = tmp_path / "beta.json"
    beta.write_text(json.dumps(t.BETA_JSON))
    out = tmp_path / "checks.json"
    assert ci.main(["records", str(tmp_path), "--part", "2", "--arms", "G-B",
                    "--beta-json", str(beta), "--json", str(out)]) == 0
    assert json.loads(out.read_text())["G-B"]["failures"] == []


def test_parts_3_and_4_need_no_lateral_error():
    _, view, log = real_run("G-L22")
    record = t.make("G-TU", base="G-L22")
    record["peak_rss_kb"] = 3_000_000
    result = ci.check_run("G-TU", record, view, log, t.BETA_JSON)
    assert not any("control_error_lateral" in f for f in result["failures"])
