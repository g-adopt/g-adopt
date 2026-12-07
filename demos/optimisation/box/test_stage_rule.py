"""Tests of ``stage_rule.py``: each end test, and the rules on the rows of real runs.

The real curves (review of the plan, finding 2 and R9): T-GN-R and T-N-R (beta = 1,
Gauss-Newton and Newton) and R-A22 (ROL with A), from the copies on reunion; skipped
when the copies are absent. Run with ``-s`` to see the stage boundaries.
"""

import json
import os
from pathlib import Path

import pytest

import stage_rule as sr

RECORDS = {
    "T-GN-R": (Path(os.path.expanduser("~/runs/prior-campaign/GN/T-GN-R/record.json")),
               "tao", "tao_gnorm"),
    "T-N-R": (Path(os.path.expanduser("~/runs/prior-campaign/GN/T-N-R/record.json")),
              "tao", "tao_gnorm"),
    "R-A22": (Path(os.path.expanduser("~/runs/path-study/R-A22/record.json")),
              "rol", "rol_gnorm"),
    "G-L22": (Path(os.path.expanduser("~/runs/path-study/G-L22/record.json")),
              "tao", "tao_gnorm"),
    "G-L50": (Path(os.path.expanduser("~/runs/path-study/G-L50/record.json")),
              "tao", "tao_gnorm"),
    "N-L22-R": (Path(os.path.expanduser("~/runs/path-study/N-L22-R/record.json")),
                "tao", "tao_gnorm"),
}
# The work at which the stage with beta = 0 starts on each record, with the predicted
# W0 test (the table of item 6 of NOTES/team/next-ideas/REVIEW-IMPL.md; record work).
FINAL_START = {"T-GN-R": 301.5, "G-L22": 369.6, "G-L50": 373.8, "T-N-R": 218.6,
               "N-L22-R": 215.7, "R-A22": 222.0}


def test_iteration_zero_never_ends_a_stage():
    m = sr.StageMonitor("tao", 0.0)
    assert m.check(0, 1.0, 1000.0) is None


def test_each_end_test():
    m = sr.StageMonitor("tao", 100.0)
    m.check(0, 1.0, 100.0)
    assert m.check(1, 0.5, 120.0) is None
    w0 = sr.StageMonitor("tao", 100.0)
    w0.check(0, 1.0, 100.0)
    assert "W0" in w0.check(1, 0.9, 400.0)
    it = sr.StageMonitor("tao", 0.0)
    it.check(0, 1.0, 0.0)
    assert "iterations" in it.check(3, 0.9, 10.0)
    rol = sr.StageMonitor("rol", 0.0)
    rol.check(0, 1.0, 0.0)
    assert rol.check(24, 0.9, 10.0) is None
    assert "iterations" in rol.check(25, 0.9, 10.0)
    g = sr.StageMonitor("tao", 0.0)
    g.check(0, 1.0, 0.0)
    assert "fell" in g.check(1, 0.1, 10.0)
    w = sr.StageMonitor("tao", 0.0)
    w.check(0, 1.0, 0.0)
    assert "work units" in w.check(1, 0.9, 150.0)


def test_w0_is_predicted_from_the_last_iteration():
    m = sr.StageMonitor("tao", 300.0, iterations=100, stage_work=1e9)
    m.check(0, 1.0, 300.0)
    # 300 -> 360 costs 60, and 360 + 60 reaches 400 before the work itself does.
    reason = m.check(1, 0.9, 360.0)
    assert "plus the cost 60.0 of the last iteration reaches W0" in reason
    m = sr.StageMonitor("tao", 300.0, iterations=100, stage_work=1e9)
    m.check(0, 1.0, 300.0)
    assert m.check(1, 0.9, 340.0) is None
    assert m.last_cost == 40.0


def test_skip_uses_the_same_prediction():
    assert sr.skip_stage(350.0, 60.0)
    assert not sr.skip_stage(350.0, 40.0)
    assert sr.skip_reason(350.0, 60.0).startswith("skipped: work 350.0 plus the cost 60.0")


def test_w0_comes_before_the_other_tests():
    m = sr.StageMonitor("tao", 300.0)
    m.check(0, 1.0, 300.0)
    assert "W0" in m.check(5, 0.01, 460.0)


def test_skip_stage():
    assert sr.skip_stage(400.0) and not sr.skip_stage(399.9)
    assert sr.skip_stage(399.9, 0.1)
    assert sr.kind_of("rol-lbfgs") == "rol" and sr.kind_of("tao-bnls-riesz") == "tao"


def synthetic_rows(n, step_work, gnorms=None):
    return [{"work": 2.0 + i * step_work, "g": (gnorms or [1.0] * n)[i]} for i in range(n)]


def test_simulate_five_stages_and_the_final_start():
    out = sr.simulate(synthetic_rows(40, 10.0), "tao", "g")
    assert len(out["stages"]) == 5
    assert all("iterations" in s["reason"] for s in out["stages"])
    assert [s["end_row"] - s["start_row"] for s in out["stages"]] == [3] * 5
    assert out["final_start_work"] == pytest.approx(2.0 + 15 * 10.0)


def test_simulate_skips_stages_after_w0():
    out = sr.simulate(synthetic_rows(10, 150.0), "tao", "g")
    reasons = [s["reason"] for s in out["stages"]]
    assert any(r.startswith("skipped") for r in reasons)
    assert len(out["stages"]) == 5
    # 2 -> 152: 152 + 150 is below 400; 302 + 150 reaches it.
    assert out["final_start_work"] == pytest.approx(302.0)


def test_simulate_rows_too_short():
    out = sr.simulate(synthetic_rows(3, 1.0), "tao", "g")
    assert out["final_start_work"] is None


@pytest.mark.parametrize("name", list(RECORDS))
def test_rules_on_real_curves(name):
    path, kind, key = RECORDS[name]
    if not path.exists():
        pytest.skip(f"{path} absent")
    rows = json.loads(path.read_text())["iterations"]
    out = sr.simulate(rows, kind, key)
    print(f"\n{name}: the stage at beta = 0 starts at work {out['final_start_work']}")
    for s in out["stages"]:
        print(f"   rows {s['start_row']}-{s['end_row']} work {s['start_work']:.1f}-"
              f"{s['end_work']:.1f}: {s['reason']}")
    assert len(out["stages"]) == sr.REGULARISED_STAGES
    largest_iteration = max(b["work"] - a["work"] for a, b in zip(rows, rows[1:]))
    # The tests run at the end of an iteration: the beta = 0 stage starts by W0 plus
    # the cost of the longest iteration of the run.
    assert out["final_start_work"] <= sr.W0 + largest_iteration
    assert out["final_start_work"] == pytest.approx(FINAL_START[name], abs=0.05)


# ---- length stages (part 5, NOTES/team/next-ideas/PLAN-5.md section 4) ----

PATH_STUDY = Path(os.path.expanduser("~/runs/path-study"))
L22 = 0.22071129807892717


def path_rows(name):
    path = PATH_STUDY / name / "record.json"
    if not path.exists():
        pytest.skip(f"{path} absent")
    return json.loads(path.read_text())["iterations"]


def test_length_schedule_parse():
    stages = sr.length_schedule(f"0.5:150,{L22!r}:350,0")
    assert stages == [{"beta": 0.0, "L": 0.5, "end_work": 150.0},
                      {"beta": 0.0, "L": L22, "end_work": 350.0},
                      {"beta": 0.0, "L": 0.0, "end_work": None}]


@pytest.mark.parametrize("spec", ["0.5:150,0.22:350,0.1:800", "0.5,0.22:350,0.1",
                                  "0.5:350,0.22:150,0.1", "0.5:150,-0.1", "0.5", "",
                                  "0.5:150,,0.1", "0.5:0,0.1", "0.5:150,0.2:150,0.1"])
def test_length_schedule_refusals(spec):
    with pytest.raises(ValueError):
        sr.length_schedule(spec)


def test_no_limit_is_not_the_default():
    # None takes the default of the kind (3 TAO iterations); NO_LIMIT turns it off
    # (REVIEW-5 finding 5).
    default = sr.StageMonitor("tao", 0.0, w0=1e9, stage_work=1e9, rtol=0.0)
    default.check(0, 1.0, 0.0)
    assert "iterations" in default.check(3, 1.0, 3.0)
    off = sr.StageMonitor("tao", 0.0, **sr.LENGTH_LIMITS)
    off.check(0, 1.0, 0.0)
    assert all(off.check(i, 1e-9, 1e6 + i) is None for i in range(1, 500))


def test_limits_record_is_strict_json():
    text = json.dumps(sr.limits_record(sr.LENGTH_LIMITS), allow_nan=False)
    assert json.loads(text) == {"w0": None, "stage_work": None, "iterations": None,
                                "rtol": None}
    # The limits of the beta path are written unchanged.
    assert sr.limits_record(sr.default_limits("tao")) == sr.default_limits("tao")


def synthetic_length_rows(n=40, step=10.0):
    # J falls by 1 percent per row, so the stall test at 0.97 fires and other tests do
    # not interfere.
    return [{"work": 2.0 + step * i, "J": 0.99 ** i} for i in range(n)]


def test_no_length_stage_ends_before_its_end_work():
    rows = synthetic_length_rows()
    out = sr.simulate_length(rows, [150.0, 350.0])
    assert len(out["stages"]) == 2
    for stage, end in zip(out["stages"], [150.0, 350.0]):
        assert stage["end_work"] >= end
        # the end row is the first row of the stage at or above its end work
        inside = [r["work"] for r in rows[stage["start_row"] + 1:stage["end_row"]]]
        assert all(w < end for w in inside)
        assert "end work" in stage["reason"]
    assert out["final_start_work"] == pytest.approx(352.0)


def test_end_work_already_passed_still_runs_one_iteration():
    m = sr.StageMonitor("tao", 400.0, end_work=350.0, **sr.LENGTH_LIMITS)
    assert m.check(0, 1.0, 400.0) is None
    assert "end work 350" in m.check(1, 1.0, 470.0)


def test_stall_test_on_accepted_rows_only():
    m = sr.StageMonitor("rol", 0.0, stall_ratio=0.0, **sr.LENGTH_LIMITS)
    m.check(0, 1.0, 0.0, J=1.0)
    js = [0.9, 0.9, 0.8, 0.8, 0.7, 0.6, 0.6, 0.5]
    reasons = [m.check(i + 1, 1.0, float(i + 1), J=j) for i, j in enumerate(js)]
    # accepted rows: 0.9, 0.8, 0.7, 0.6, 0.5: the sixth accepted row would be next;
    # with only five accepted rows the test never fires.
    assert reasons == [None] * len(js)
    assert "accepted row 6" in m.check(len(js) + 1, 1.0, 99.0, J=0.4)


def test_stall_off_without_ratio():
    m = sr.StageMonitor("rol", 0.0, **sr.LENGTH_LIMITS)
    m.check(0, 1.0, 0.0, J=1.0)
    assert all(m.check(i, 1.0, float(i), J=1.0 - 1e-6 * i) is None for i in range(1, 50))


@pytest.mark.parametrize("name, work", [("R-L2", 79.0), ("R-A22", 71.0)])
def test_stall_first_fires_on_the_rol_records(name, work):
    # REVIEW-5 finding 7 (accepted rows): first fire at work 79 on R-L2, 71 on R-A22.
    out = sr.simulate_length(path_rows(name), [1e9], stall_ratio=0.97)
    assert out["stages"][0]["end_work"] == pytest.approx(work, abs=0.5)
    assert out["stages"][0]["reason"].startswith("J stalled")


@pytest.mark.parametrize("name", ["N-L0", "N-L10", "N-L22", "N-L50", "N-L22-R", "N-L22-K20",
                                  "G-L22", "G-L50"])
def test_stall_never_fires_on_the_newton_records(name):
    out = sr.simulate_length(path_rows(name), [1e9], stall_ratio=0.97)
    assert out["stages"] == []


@pytest.mark.parametrize("name", ["R-L2", "R-A22", "N-L22", "N-L50", "N-L10", "G-L22",
                                  "G-L50"])
def test_length_stages_on_real_rows(name):
    rows = path_rows(name)
    out = sr.simulate_length(rows, [150.0, 350.0])
    ends = "; ".join(f"{s['start_work']:.1f}-{s['end_work']:.1f}" for s in out["stages"])
    print(f"\n{name}: {ends}; last stage from {out['final_start_work']:.1f}")
    for stage, end in zip(out["stages"], [150.0, 350.0]):
        assert stage["end_work"] >= end
        assert all(r["work"] < end for r in rows[stage["start_row"] + 1:stage["end_row"]])
    if name == "G-L22":
        # The Gauss-Newton overshoot of the plan (rows at 235 and 370).
        assert out["stages"][1]["end_work"] == pytest.approx(369.6, abs=0.1)


def test_beta_path_keeps_its_stage_list_on_the_part1_schedules():
    path = Path(os.path.expanduser("~/runs/next-ideas/part1/beta.json"))
    if not path.exists():
        pytest.skip(f"{path} absent")
    data = json.loads(path.read_text())
    for name, schedule in data["schedules"].items():
        stages = sr.stage_list(schedule, 0.5)
        assert stages[:-1] == schedule
        assert stages[-1] == {"beta": 0.0, "L": schedule[-1]["L"]}
        assert not sr.is_length_schedule(schedule)
    lengths = sr.length_schedule(f"0.5:150,{L22!r}:350,0.1")
    assert sr.is_length_schedule(lengths) and sr.stage_list(lengths, 0.5) == lengths
    assert sr.default_limits("tao") == {"w0": 400.0, "stage_work": 150.0, "rtol": 0.1,
                                        "iterations": 3}
