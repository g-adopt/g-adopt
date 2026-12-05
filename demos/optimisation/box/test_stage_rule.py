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
}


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


def test_w0_comes_before_the_other_tests():
    m = sr.StageMonitor("tao", 300.0)
    m.check(0, 1.0, 300.0)
    assert "W0" in m.check(5, 0.01, 460.0)


def test_skip_stage():
    assert sr.skip_stage(400.0) and not sr.skip_stage(399.9)
    assert sr.kind_of("rol-lbfgs") == "rol" and sr.kind_of("tao-bnls-riesz") == "tao"


def synthetic_rows(n, step_work, gnorms=None):
    return [{"work": 2.0 + i * step_work, "g": (gnorms or [1.0] * n)[i]} for i in range(n)]


def test_simulate_five_stages_and_the_final_start():
    out = sr.simulate(synthetic_rows(40, 10.0), "tao", "g")
    assert len(out["stages"]) == 5
    assert [s["end_row"] - s["start_row"] for s in out["stages"]] == [3] * 5
    assert out["final_start_work"] == pytest.approx(2.0 + 15 * 10.0)


def test_simulate_skips_stages_after_w0():
    out = sr.simulate(synthetic_rows(10, 150.0), "tao", "g")
    reasons = [s["reason"] for s in out["stages"]]
    assert any(r.startswith("skipped") for r in reasons)
    assert len(out["stages"]) == 5
    assert out["final_start_work"] <= 400.0 + 150.0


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
    assert out["final_start_work"] < 800.0
