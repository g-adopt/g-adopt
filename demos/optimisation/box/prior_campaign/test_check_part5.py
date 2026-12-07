"""Tests of the standard-library parts of ``check_part5.py`` (PLAN-5.md section 12.2).

The records come from the builders of ``test_part5_rule.py`` (real records of the path
study and of part 4 with the settings of the part-5 arms), with the real ``-tao_view``
texts and logs of their base runs, so that the gate checks run on what a run writes.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

import check_part5 as c5
import check_path as cp
import part5_rule as rule
import stage_rule
import test_part5_rule as t5

PATH_STUDY = t5.PATH_STUDY


def complete(record, arm):
    """What the new code writes and the old records lack: peak_rss_kb and the metric of
    the arm's first L in the prior block."""
    spec = rule.ARMS[arm]
    record["peak_rss_kb"] = 3_000_000
    record["prior"] = dict(record["prior"], form_c_d=2.0 / c5.SIGMA ** 2,
                           form_c_s=2.0 * spec["L"] ** 2 / c5.SIGMA ** 2)
    return record


def view_and_log(base):
    directory = PATH_STUDY / base
    if not (directory / "record.json").exists():
        pytest.skip(f"{directory} absent")
    _, view, log = cp.read_run(directory)
    return view, log


def test_check_run_passes_on_a_built_length_record():
    record = complete(t5.make_length("N-AL", "N-L50"), "N-AL")
    record["stages"][-1]["final"] = True
    view, log = view_and_log("N-L50")
    out = c5.check_run("N-AL", record, view, log, {"N-L50": t5.real("N-L50")})
    assert out["failures"] == [], out["failures"]


def test_check_run_rol_length_record_reads_the_rol_table():
    record = complete(t5.make_length("R-AL", "R-A22"), "R-AL")
    view, log = view_and_log("R-A22")
    out = c5.check_run("R-AL", record, view, log)
    assert out["failures"] == [], out["failures"]
    assert any(line.startswith("ROL:") for line in out["info"])


def test_check_run_fails_without_the_lateral_field():
    record = complete(t5.make_length("N-AL", "N-L50"), "N-AL")
    record["iterations"][4].pop(rule.LATERAL)
    view, log = view_and_log("N-L50")
    out = c5.check_run("N-AL", record, view, log, {"N-L50": t5.real("N-L50")})
    assert any("without the field" in f for f in out["failures"])


def test_q2_on_the_q_l22_rows():
    record = t5.make_qj()
    assert c5.q_failures(record) == []
    bad = copy.deepcopy(record)
    for row in bad["iterations"][10:]:
        row["forward"] += 1
    assert any("forward +" in f for f in c5.q_failures(bad))
    none = copy.deepcopy(record)
    for row in none["iterations"]:
        row["j0_scale"] = None
    assert c5.q_failures(none) == ["no row holds a j0_scale"]
    negative = copy.deepcopy(record)
    negative["iterations"][5]["j0_scale"] = -1.0
    assert any("not positive" in f for f in c5.q_failures(negative))
    fb = copy.deepcopy(record)
    fb["iterations"][7]["fischer_burmeister_rel_diff"] = 1e-6
    assert any("fischer_burmeister_rel_diff" in f for f in c5.q_failures(fb))


def test_fischer_burmeister_diff_holds_on_every_q_l22_row():
    record = t5.real("Q-L22")
    assert max(r["fischer_burmeister_rel_diff"] for r in record["iterations"]) < 1e-10


def test_probe_control_check():
    probe = {"point": "control:r0-a.h5", "control_error": 0.31234567}
    assert c5.check_probe_control(probe, {"final_control_error": 0.31234567})
    assert not c5.check_probe_control(probe, {"final_control_error": 0.3123457})
    assert not c5.check_probe_control(dict(probe, point="truth"),
                                      {"final_control_error": 0.31234567})


def test_check_run_q_j_with_the_real_view():
    view, log = view_and_log("Q-L22")
    out = c5.check_run("Q-J", complete(t5.make_qj(), "Q-J"), view, log)
    assert out["failures"] == [], out["failures"]


def test_length_check_on_a_built_record():
    record = t5.make_length("G-AL", "G-L50")
    record["stages"][-1]["final"] = True
    for stage in record["stages"]:
        stage.setdefault("start_work", 0.0)
        stage["reason"] = "work 1.0 reached the end work 1"
    assert c5.check_length(record)
    bad = copy.deepcopy(record)
    bad["iterations"][-1]["prior_L"] = 0.5
    assert not c5.check_length(bad)
    bad = copy.deepcopy(record)
    bad["stage_limits"] = stage_rule.default_limits("tao")
    assert not c5.check_length(bad)
    bad = copy.deepcopy(record)
    bad["stages"][1]["start_counts"]["adjoint"] -= 1
    assert not c5.check_length(bad)
    early = copy.deepcopy(record)
    for row in early["iterations"]:
        if row["stage"] == 0 and row["stage_iteration"] > 0:
            row["work"] *= 0.5
    assert not c5.check_length(early)
    # the same early end by the optimiser's own test is printed, not tested
    early["stages"][0]["reason"] = "TAO converged reason -6"
    assert c5.check_length(early)


def stall_record():
    """Three length stages, each ending at its sixth accepted row (J below the row
    before), with rejected rows between."""
    schedule = stage_rule.length_schedule("0.5:1000,0.2:2000,0.1")
    rows, stages, work, J, forward, adjoint = [], [], 2.0, 1.0, 1, 1
    for k in range(3):
        stages.append({"stage": k, "L": schedule[k]["L"], "start_work": work,
                       "start_counts": {"forward": forward - 1, "adjoint": adjoint - 1},
                       "final": k == 2, "reason": "J stalled: J_k / J_(k-5) = 0.95"})
        rows.append({"iteration": len(rows), "stage": k, "stage_iteration": 0, "J": J,
                     "work": work, "beta": 0.0, "prior_term": 0.0,
                     "prior_L": schedule[k]["L"], "forward": forward, "adjoint": adjoint})
        accepted, i = 0, 1
        while accepted < 6 and not (k == 2 and accepted == 3):
            reject = i % 3 == 0
            J = J if reject else J * 0.99
            accepted += not reject
            forward += 1
            adjoint += not reject
            work += 2.0
            rows.append({"iteration": len(rows), "stage": k, "stage_iteration": i, "J": J,
                         "work": work, "beta": 0.0, "prior_term": 0.0,
                         "prior_L": schedule[k]["L"], "forward": forward, "adjoint": adjoint})
            i += 1
        forward += 1
        adjoint += 1
        work += 2.0
    return {"schedule": schedule, "iterations": rows, "stages": stages,
            "stage_limits": stage_rule.limits_record(stage_rule.LENGTH_LIMITS)}


def test_length_check_with_the_stall_test():
    record = stall_record()
    assert c5.check_length(record, stall=True)
    # the same rows read as end-work stages fail: no stage reached its end work
    as_end = copy.deepcopy(record)
    for stage in as_end["stages"]:
        stage["reason"] = "work 1.0 reached the end work 1000"
    assert not c5.check_length(as_end)
    early = copy.deepcopy(record)
    rows0 = [r for r in early["iterations"] if r["stage"] == 0]
    early["iterations"].remove(rows0[-1])
    assert not c5.check_length(early, stall=True)


def test_p1_check():
    second = {"eigenvalues": [4.63e7, 3.2e5, 1.07e4]}
    first = {"J": 3.0445e-11}
    probe = {"J": 3.0445e-11, "rayleigh_quotients": [4.63e7 * (1 + 1e-12), 3.2e5 + 0.1,
                                                     1.07e4 - 0.2]}
    assert c5.check_p1(probe, second, first)
    assert not c5.check_p1(dict(probe, J=3.0446e-11), second, first)
    assert not c5.check_p1(dict(probe, rayleigh_quotients=[4.63e7 * 1.001, 3.2e5, 1.07e4]),
                           second, first)


def test_two_stage_gate_checks():
    record = t5.make_two_stage("V-GG")
    record["switch"].update(control_md5_before="a", control_md5_after="a",
                            control_error_before=next(r for r in record["iterations"]
                                                      if r["stage"] == 1)["control_error"],
                            memory_before={"rss_kb": 1}, memory_after={"rss_kb": 2})
    info = []
    assert c5.two_stage_failures(record, info) == []
    assert any("resident memory" in line for line in info)
    moved = copy.deepcopy(record)
    moved["switch"]["control_md5_after"] = "b"
    assert any("bitwise" in f for f in c5.two_stage_failures(moved, []))
    other = copy.deepcopy(record)
    other["switch"]["control_error_before"] *= 1 + 1e-10
    assert any("E of the first stage-2 row" in f for f in c5.two_stage_failures(other, []))


def test_tiny_spec_passes_validity_with_its_own_switch_work(tmp_path):
    spec = Path(__file__).resolve().parent / "gadi" / "two_stage_V-RG.json"
    out = tmp_path / "tiny.json"
    data = c5.tiny_spec(spec, 6.0, out)
    assert json.loads(out.read_text())["switch_work"] == 6.0 == data["switch_work"]
    record = t5.make_two_stage("V-RG")
    record["two_stage"]["switch_work"] = 6.0
    assert any("SPEC" in m for m in rule.validity("V-RG", record, None))
    messages = rule.validity("V-RG", record, None, tiny=True)
    assert not any("SPEC" in m for m in messages)
    # the switch row is then tested against 6
    assert any("switch row" in m for m in messages)


def test_strip_model(tmp_path):
    np.savez(tmp_path / "f.npz", J=1.0, surface="imposed", alpha_u=0.0, omega=np.eye(2))
    c5.strip_model(tmp_path / "f.npz", tmp_path / "old.npz")
    data = np.load(tmp_path / "old.npz")
    assert "surface" not in data.files and "omega" in data.files


def test_memory_check():
    record = {"peak_rss_kb": 5_000_000, "iterations": [
        {"stage": 0, "peak_rss_kb": 2_000_000}, {"stage": 1, "peak_rss_kb": 2_200_000}]}
    assert c5.check_memory(record)
    assert not c5.check_memory(dict(record, peak_rss_kb=9_000_000))


def test_check_ideas_routes_part_5(tmp_path, capsys):
    import check_ideas
    record = complete(t5.make_qj(), "Q-J")
    directory = tmp_path / "Q-J"
    directory.mkdir()
    (directory / "record.json").write_text(json.dumps(record))
    view, log = view_and_log("Q-L22")
    (directory / "record.tao_view.txt").write_text(view)
    (directory / "pbs.log").write_text(log)
    assert check_ideas.main(["records", str(tmp_path), "--part", "5", "--arms", "Q-J"]) == 0
    assert "Q-J: PASS" in capsys.readouterr().out
