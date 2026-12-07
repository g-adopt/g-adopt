"""Tests of ``check_replay.py`` (PLAN-5.md section 2.3) on real records of the path study
and of part 4: a replay is built from the old record with new times, a new work, the
lateral column and new provenance, which must not count, and with single changes that
must."""

import copy
import json
import math
import os
from pathlib import Path

import pytest

import check_replay as cr

PATH_STUDY = Path(os.path.expanduser("~/runs/path-study"))
PART4 = Path(os.path.expanduser("~/runs/next-ideas/part4"))
SOURCES = {"R-L2": PATH_STUDY, "N-L10": PATH_STUDY, "G-L22": PATH_STUDY, "R-I": PART4,
           "G-TU": PART4}


def real(name):
    path = SOURCES[name] / name / "record.json"
    if not path.exists():
        pytest.skip(f"{path} absent")
    return json.loads(path.read_text())


def replay_of(old):
    """What a correct replay holds: the same path, other times, the lateral column."""
    new = copy.deepcopy(old)
    new["provenance"] = {"commit": "f" * 40}
    for table in ("iterations", "gradients"):
        for k, row in enumerate(new[table]):
            row["time"] = row.get("time", 0.0) * 1.07
            if "work" in row:
                row["work"] = row["work"] * 1.01
            row["peak_rss_kb"] = 2_000_000 + k
            row[cr.LATERAL] = 0.9 - 1e-3 * k
    new["forward_times"] = [t * 1.02 for t in new.get("forward_times") or []]
    return new


@pytest.mark.parametrize("name", list(SOURCES))
def test_identical_replay_passes_and_merges(name, tmp_path):
    old = real(name)
    new = replay_of(old)
    assert cr.differences(old, new) == []
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(new))
    out = cr.merged(old, new, path, "186000000")
    assert {k: out["lateral_source"][k] for k in ("job", "file", "md5")} == \
        {"job": "186000000", "file": str(path), "md5": cr.file_md5(path)}
    assert out["lateral_source"]["lateral_rows"] == len(old["iterations"])
    assert [r[cr.LATERAL] for r in out["iterations"]] == \
        [r[cr.LATERAL] for r in new["iterations"]]
    # the verdict fields stay those of the old record
    assert [r["work"] for r in out["iterations"]] == [r["work"] for r in old["iterations"]]


def test_one_bit_in_e_fails():
    old = real("G-L22")
    new = replay_of(old)
    row = new["iterations"][5]
    row["control_error"] = math.nextafter(row["control_error"], 1.0)
    found = cr.differences(old, new)
    assert len(found) == 1 and "iteration row 5: control_error" in found[0]


def test_one_bit_in_a_gradient_row_fails():
    old = real("R-L2")
    new = replay_of(old)
    new["gradients"][100]["J"] = math.nextafter(new["gradients"][100]["J"], 0.0)
    assert any("gradient row 100: J" in line for line in cr.differences(old, new))


def test_one_more_krylov_iteration_fails():
    old = real("N-L10")
    new = replay_of(old)
    new["iterations"][7]["krylov_solves"][0]["iterations"] += 1
    found = cr.differences(old, new)
    assert any("iteration row 7: Krylov" in line for line in found)


def test_another_stop_reason_of_a_solve_fails():
    old = real("G-TU")
    new = replay_of(old)
    new["iterations"][3]["krylov_solves"][0]["reason"] = -3
    assert any("Krylov" in line for line in cr.differences(old, new))


def shorter(record, rows=1):
    """The record cut by ``rows`` iteration rows at the end, with their gradient rows."""
    out = copy.deepcopy(record)
    out["iterations"] = out["iterations"][:-rows]
    last = out["iterations"][-1]["adjoint"]
    out["gradients"] = [g for g in out["gradients"] if g["adjoint"] <= last]
    return out


@pytest.mark.parametrize("name", ["G-L22", "R-I"])
def test_one_row_short_or_long_at_the_budget_is_accepted(name, tmp_path):
    # REVIEW-IMPL-5, answer 1: both stopped on the budget, one row more or fewer at the end.
    old = real(name)
    assert old["stop_reason"].startswith("work budget of")
    short = replay_of(shorter(old))
    assert cr.differences(old, short) == []
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(short))
    out = cr.merged(old, short, path, "1")
    assert out["iterations"][-1][cr.LATERAL] is None
    assert out["lateral_source"]["lateral_rows"] == len(old["iterations"]) - 1
    assert out["lateral_source"]["replay_rows"] == len(old["iterations"]) - 1
    long_old = shorter(old)
    assert cr.differences(long_old, replay_of(old)) == []


def test_two_rows_short_fail():
    old = real("G-L22")
    assert any("iteration rows" in line
               for line in cr.differences(old, replay_of(shorter(old, 2))))


def test_one_row_short_without_the_budget_stop_fails():
    old = real("G-L22")
    new = replay_of(shorter(old))
    new["stop_reason"] = "TAO converged reason -6"
    assert any("not both stopped on the budget" in line for line in cr.differences(old, new))


def test_one_row_short_with_a_changed_common_row_fails():
    old = real("G-L22")
    new = replay_of(shorter(old))
    new["iterations"][-1]["J"] = math.nextafter(new["iterations"][-1]["J"], 1.0)
    assert any("J" in line for line in cr.differences(old, new))


def test_a_count_differs():
    old = real("G-L22")
    new = replay_of(old)
    new["iterations"][4]["gn_hessian"] += 1
    assert any("gn_hessian" in line for line in cr.differences(old, new))


def test_rows_3_compares_only_the_first_rows():
    old = real("G-L22")
    new = replay_of(old)
    new["iterations"] = new["iterations"][:3]
    last = new["iterations"][-1]["adjoint"]
    new["gradients"] = [g for g in new["gradients"] if g["adjoint"] <= last]
    assert cr.differences(old, new, rows=3) == []
    new["iterations"][2]["J"] = math.nextafter(new["iterations"][2]["J"], 1.0)
    assert cr.differences(old, new, rows=3)


def test_main_exit_codes(tmp_path, capsys):
    old = real("G-L22")
    a, b = tmp_path / "old.json", tmp_path / "replay.json"
    a.write_text(json.dumps(old))
    b.write_text(json.dumps(replay_of(old)))
    out = tmp_path / "merged.json"
    assert cr.main([str(a), str(b), "--job", "1", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["lateral_source"]["md5"] == cr.file_md5(b)
    bad = replay_of(old)
    bad["iterations"][1]["J"] *= 1.0 + 1e-15
    b.write_text(json.dumps(bad))
    out.unlink()
    assert cr.main([str(a), str(b), "--job", "1", "--out", str(out)]) == 1
    assert not out.exists()
    assert cr.main([str(a), str(b), "--rows", "1"]) == 0
    assert "DIFFERENT" in capsys.readouterr().out
