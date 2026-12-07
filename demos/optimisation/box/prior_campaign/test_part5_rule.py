"""Tests of ``part5_rule.py`` (PLAN-5.md revision 3). Standard library and pytest only.

Every guard runs on real records: the path study and parts 3 and 4 (copies on reunion),
the W7 gate records of part 2 with the lateral field per row, and records of the new arms
built from them with the settings of the arm. The part-2 run records enter only after all
ten part-2 runs have PBS state F and the part-2 rule was applied (REVIEW-5 S9); until then
those tests skip with the reason.
"""

import copy
import json
import os
import subprocess
from pathlib import Path

import pytest

import part5_rule as rule
import path_rule as pr
import ideas_rule as ir
import stage_rule
import unregularised_rule as ur

HERE = Path(__file__).resolve().parent
RUNS = Path(os.path.expanduser("~/runs"))
PATH_STUDY = RUNS / "path-study"
NEXT = RUNS / "next-ideas"
GATES2 = NEXT / "part2" / "gates"
NOTES = HERE.parents[3] / "NOTES" / "team" / "next-ideas"
E_FLOOR = 6.801565905012254e-04
W7_MD5 = {"w7-R-C.json": "7c5a61f034a908bee02960bb874f232d",
          "w7-G-C.json": "9c3aaf3d03681d686663d6b26356e3dc"}
LAT = rule.LATERAL


def real(name):
    for base in (PATH_STUDY, NEXT / "part3", NEXT / "part4"):
        path = base / name / "record.json"
        if path.exists():
            return json.loads(path.read_text())
    pytest.skip(f"no record of {name} on this machine")


def w7(name):
    path = GATES2 / name
    if not path.exists():
        pytest.skip(f"{path} absent")
    return json.loads(path.read_text())


def part2_ready():
    """The part-2 run records may enter the tests: RESULT-2.md exists (the part-2 rule
    was applied after all ten runs had state F)."""
    return (NOTES / "RESULT-2.md").exists()


PART2_SKIP = ("part-2 run records enter only after all ten part-2 runs have PBS state F "
              "and the part-2 rule was applied (REVIEW-5 S9); RESULT-2.md does not exist")


def scaled(record, factor):
    """A copy whose work is scaled (a short gate record standing for a full run)."""
    out = copy.deepcopy(record)
    for row in out["iterations"]:
        row["work"] *= factor
    return out


def run_of(record, name="X"):
    return ur.Run(name, record["iterations"], record.get("stop_reason"))


def with_lateral(record, factor=30.0):
    """A copy with a lateral column ``factor x E`` (the ratio of J = misfit runs is 27 to
    37, REVIEW-5 revision 2)."""
    out = copy.deepcopy(record)
    for table in ("iterations", "gradients"):
        for row in out.get(table) or []:
            row[LAT] = factor * row["control_error"]
    return out


# ---------------------------------------------------------------------------------
# The flags of the Gadi scripts and the SPEC files
# ---------------------------------------------------------------------------------

FLAGS = HERE / "gadi" / "part5_flags.sh"


def flags(arm, env="BETA_JSON=/x/beta.json DEFLATE_NPZ=/x/deflate.npz"):
    text = subprocess.run(["bash", "-c", f"source {FLAGS} && {env} part5_args {arm}"],
                          capture_output=True, text=True, check=True).stdout
    return [a for a in text.split("\n") if a]


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


@pytest.mark.parametrize("arm", [a for a in rule.ARMS if rule.ARMS[a]["kind"] != "two-stage"])
def test_part5_flags_equal_the_arms(arm):
    spec = rule.ARMS[arm]
    args = flags(arm)
    assert value(args, "--optimiser") == spec["optimiser"]
    assert float(value(args, "--initial-radius")) == spec["initial_radius"]
    assert int(value(args, "--krylov-max-it")) == spec["krylov_max_it"]
    assert float(value(args, "--prior-sigma")) == spec["sigma"]
    assert value(args, "--riesz") == "regularisation"
    if spec.get("L_h") is not None:
        assert float(value(args, "--prior-L-h")) == spec["L_h"]
        assert float(value(args, "--prior-L-v")) == spec["L_v"]
    else:
        assert float(value(args, "--prior-L")) == spec["L"]
    if spec["family"] != "R":
        assert value(args, "--hessian") in (spec["hessian_choice"], None)
        if spec["family"] in ("N", "G"):
            assert value(args, "--hessian") == spec["hessian_choice"]
    options = {o.partition("=")[0]: o.partition("=")[2]
               for i, o in enumerate(args) if i and args[i - 1] == "--tao-opt"}
    planned = {k: v for k, v in (spec["tao_options"] or {}).items() if k != "tao_bnk_ksp_max_it"}
    assert options == planned
    for common in ("--wall-treatment", "--prior-wall-bc", "--save-control"):
        assert common in args
    budget = rule.B3_BUDGET if spec["kind"] == "aniso" else 800.0
    assert float(value(args, "--work-budget")) == budget and args.count("--work-budget") == 1
    if spec["kind"] == "length":
        assert value(args, "--length-schedule") == spec["length_schedule"]
        assert value(args, "--prior-mean") == "true-average"
        assert stage_rule.length_schedule(spec["length_schedule"])[0]["L"] == spec["L"]
    if spec["kind"] == "ideas":
        reg = spec["reg"]
        assert value(args, "--prior-mean") == reg["mean"] == "true-average"
        if reg["schedule"]:
            assert value(args, "--schedule") == reg["schedule"]
        else:
            assert float(value(args, "--reg-beta")) == reg["beta"]
    assert ("--j0-rescale" in args) == (spec["kind"] == "q")
    assert ("--deflate" in args) == (spec["kind"] == "deflate")


@pytest.mark.parametrize("arm", ["V-RG", "V-GG", "H-TU"])
def test_spec_files_equal_the_rule(arm):
    args = flags(arm)
    path = Path(value(args, "--two-stage"))
    assert path.name == f"two_stage_{arm}.json"
    assert json.loads((HERE / "gadi" / path.name).read_text()) == rule.spec_file(arm)
    for flag in ("--prior-L", "--optimiser", "--surface", "--alpha-u", "--initial-radius",
                 "--krylov-max-it", "--hessian", "--tao-opt"):
        assert flag not in args


@pytest.mark.parametrize("replay, script, arm", [("P-R-L2", "path", "R-L2"),
                                                 ("P-N-L10", "path", "N-L10"),
                                                 ("P-G-L22", "path", "G-L22"),
                                                 ("P-R-I", "ideas", "R-I"),
                                                 ("P-G-TU", "ideas", "G-TU")])
def test_replay_flags_are_the_old_flags(replay, script, arm):
    if script == "path":
        command = f"source {HERE / 'gadi' / 'path_flags.sh'} && arm_args {arm}"
    else:
        command = f"source {HERE / 'gadi' / 'ideas_flags.sh'} && ideas_args {arm}"
    old = subprocess.run(["bash", "-c", command], capture_output=True, text=True,
                         check=True).stdout.split("\n")
    new = flags(replay)
    # the old flags, then the replay budget of part5_flags.sh (the last value wins)
    assert new[:-2] == [a for a in old if a]
    assert new[-2] == "--work-budget"
    budget = subprocess.run(["bash", "-c", f"source {FLAGS} && replay_budget {replay}"],
                            capture_output=True, text=True, check=True).stdout.strip()
    # ROL replays keep the old budget; TAO replays run to 850 (DECISIONS item 40)
    assert new[-1] == budget == ("800" if replay in ("P-R-L2", "P-R-I") else "850")


def test_flag_lists():
    text = subprocess.run(["bash", "-c", f'source {FLAGS} && echo "${{PART5_RUNS[@]}} '
                                         f'${{PART5_CAUSES[@]}} ${{PART5_LATER[@]}}"'],
                          capture_output=True, text=True, check=True).stdout.split()
    assert sorted(text) == sorted(rule.ARMS)


# ---------------------------------------------------------------------------------
# The constant partners
# ---------------------------------------------------------------------------------

def test_constant_partners_are_the_best_fixed_l_arms_at_800():
    sweeps = {"R": ("R-L2", "R-A22"), "N": ("N-L0", "N-L10", "N-L22", "N-L50"),
              "G": ("G-L22", "G-L50")}
    records = {n: real(n) for names in sweeps.values() for n in names}
    p = ur.prices(list(records.values()))
    e800 = {n: ur.value_at(ur.priced_rows(r, p), 800.0, "control_error")[0]
            for n, r in records.items()}
    best = {fam: min(names, key=e800.get) for fam, names in sweeps.items()}
    assert best == {"R": "R-L2", "N": "N-L10", "G": "G-L22"}
    assert set(rule.PARTNERS.values()) == set(best.values())


def test_judge_of_g_l22_against_r_l2_is_faster():
    records = {n: real(n) for n in ("G-L22", "R-L2")}
    runs, _ = rule.priced_runs(records)
    assert pr.judge(runs["G-L22"], runs["R-L2"], E_FLOOR)["verdict"] == "faster"


# ---------------------------------------------------------------------------------
# The lateral measure and its floor guard (PLAN-5.md 1.3)
# ---------------------------------------------------------------------------------

def test_w7_records_are_the_fetched_gate_records():
    import hashlib
    for name, md5 in W7_MD5.items():
        path = GATES2 / name
        if not path.exists():
            pytest.skip(f"{path} absent")
        assert hashlib.md5(path.read_bytes()).hexdigest() == md5


def w7_pair():
    """W7 R-C and G-C with the work scaled to 800 (46 and 10 rows)."""
    rc, gc = w7("w7-R-C.json"), w7("w7-G-C.json")
    assert len(rc["iterations"]) == 46 and len(gc["iterations"]) == 10
    return scaled(rc, 800.0 / 81.0), scaled(gc, 800.0 / 89.37188845766732)


def test_existing_guard_would_drop_400_and_800_on_the_lateral_column():
    rc, gc = w7_pair()
    # E of the reference below 2 x 0.0216 while its lateral error is far above it.
    for row in rc["iterations"]:
        row["control_error"] = 0.02
    reference, challenger = run_of(rc, "R-C"), run_of(gc, "G-C")
    wrong = ur.compare(challenger, reference, LAT, 0.0216, pr.levels_to(800.0))
    assert wrong["level"] is None or wrong["level"] < 400.0
    right = rule.lateral_compare(challenger, reference, 800.0)
    assert right["level"] == 800.0
    assert not any("guard" in n for n in right["notes"])
    assert rule.lateral_compare(challenger, reference, 400.0)["level"] == 400.0


def test_lateral_guard_never_fires_on_the_w7_rows_and_fires_at_the_floor():
    rc, gc = w7_pair()
    assert min(r[LAT] for r in rc["iterations"]) > rule.LATERAL_GUARD
    for reading in pr.READINGS:
        out = rule.lateral_compare(run_of(gc, "G-C"), run_of(rc, "R-C"), reading)
        assert not any("guard" in n for n in out["notes"])
    low = copy.deepcopy(rc)
    for row in low["iterations"]:
        row[LAT] = rule.LATERAL_FLOOR
    out = rule.lateral_compare(run_of(gc, "G-C"), run_of(low, "R-C"), 800.0)
    assert out["class"] == ur.NOT_EVALUABLE
    assert any("lateral floor guard" in n for n in out["notes"])


def test_lateral_row_none_is_skipped():
    rc, gc = w7_pair()
    last = rc["iterations"][-1]["work"]
    rc["iterations"][-1][LAT] = None
    run = rule.lateral_run(run_of(rc, "R-C"))
    assert run.rows[-1]["work"] < last
    assert all(r[LAT] is not None for r in run.rows)


def test_level_without_a_row_in_the_window_is_not_evaluable():
    rc, gc = w7_pair()
    # no lateral value between 400 and 800 in the challenger
    for row in gc["iterations"]:
        if 400.0 <= row["work"] <= 800.0:
            row[LAT] = None
    challenger = rule.lateral_run(run_of(gc, "G-C"))
    value, row = rule.lateral_value(challenger, 800.0)
    assert value is None
    out = rule.lateral_compare(challenger, run_of(rc, "R-C"), 800.0)
    assert any("reading 800 is not evaluable" in n for n in out["notes"])
    assert out["class"] == ur.NOT_EVALUABLE and out["level"] is None


def synthetic_run(name, points, stop="work budget of 800 forward-equivalents spent"):
    rows = [{"iteration": i, "work": w, LAT: v, "control_error": v / 30.0}
            for i, (w, v) in enumerate(points)]
    return ur.Run(name, rows, stop)


def test_review_case_no_row_in_the_window_of_the_reading():
    # REVIEW-IMPL-5 finding 2: a challenger with rows at 190 and 410 must not get a class
    # for the reading at 400 from the row at 190.
    reference = synthetic_run("R", [(2.0 + 10 * k, 1.0 - 0.001 * k) for k in range(90)])
    challenger = synthetic_run("X", [(2.0, 1.0), (190.0, 0.2), (410.0, 0.1), (900.0, 0.05)])
    out = rule.lateral_compare(challenger, reference, 400.0)
    assert out["class"] == ur.NOT_EVALUABLE and out["level"] is None


def test_review_case_reference_column_one_row_short_keeps_level_800():
    points = [(2.0 + 10 * k, 1.0 - 0.005 * k) for k in range(81)]   # last row at 802
    reference = synthetic_run("R", points)
    reference.rows[-1][LAT] = None
    full_end = reference.end
    challenger = synthetic_run("X", [(2.0 + 10 * k, 0.5 - 0.002 * k) for k in range(81)])
    lateral = rule.lateral_run(reference)
    assert lateral.end == full_end == 802.0
    out = rule.lateral_compare(rule.lateral_run(challenger), lateral, 800.0)
    assert out["level"] == 800.0


def test_e_rule_keeps_no_window_a_5_025_reads_the_row_at_51():
    record = real("A-5-025")
    p = ur.prices([record])
    rows = ur.priced_rows(record, p)
    for level in (100.0, 200.0):
        _, row = ur.value_at(rows, level, "control_error")
        assert 45.0 < row["work"] < 60.0
    # the lateral window would have no row in [50, 100] and [100, 200]
    lateral = with_lateral(record)
    run = rule.lateral_run(ur.Run("A", ur.priced_rows(lateral, p), lateral["stop_reason"]))
    assert rule.lateral_value(run, 200.0) == (None, None)


def test_e_fallback_and_label_for_a_partner_without_the_column():
    records = {"G-L22": real("G-L22"), "R-L2": real("R-L2")}
    runs, _ = rule.priced_runs(records)
    result = rule.pair("G-L22", "R-L2", runs, records, E_FLOOR,
                       offline={"G-L22": 0.178, "R-L2": 0.927})
    assert result["measure"] == "E" and result["label"] == rule.NO_COLUMN
    assert result["verdict"] == "faster" and result["lateral"] is None
    assert result["final_lateral"] == {"G-L22": 0.178, "R-L2": 0.927}


def test_lateral_verdict_decides_when_both_hold_the_column():
    records = {"G-L22": with_lateral(real("G-L22")), "R-L2": with_lateral(real("R-L2"))}
    runs, _ = rule.priced_runs(records)
    result = rule.pair("G-L22", "R-L2", runs, records, E_FLOOR)
    assert result["measure"] == "lateral" and result["label"] is None
    # with lateral = 30 E the lateral verdict equals the E verdict
    assert result["lateral_verdict"] == result["E_verdict"] == "faster"


@pytest.mark.skipif(not part2_ready(), reason=PART2_SKIP)
def test_guard_on_a_part2_record():
    record = json.loads((NEXT / "part2" / "R-C-T" / "record.json").read_text())
    assert rule.has_column(record)
    run = rule.lateral_run(ur.Run("R-C-T", record["iterations"], record["stop_reason"]))
    low_e = copy.deepcopy(run)
    for row in low_e.rows:
        row["control_error"] = 0.02
    out = rule.lateral_compare(run, low_e, 800.0)
    assert not any("guard" in n for n in out["notes"])


# ---------------------------------------------------------------------------------
# Merged records of the replayed partners
# ---------------------------------------------------------------------------------

def test_merged_record_md5(tmp_path):
    replay = tmp_path / "replay.json"
    replay.write_text("{}")
    import check_replay
    merged = {"lateral_source": {"md5": check_replay.file_md5(replay)}, "iterations": []}
    assert rule.check_merged("R-L2", merged, replay) is merged
    replay.write_text("{ }")
    with pytest.raises(rule.RuleError, match="does not match"):
        rule.check_merged("R-L2", merged, replay)
    with pytest.raises(rule.RuleError, match="replay file"):
        rule.prepare({}, {"R-L2": merged})
    with pytest.raises(rule.RuleError, match="not one of"):
        rule.prepare({}, {"N-L22": merged}, {"N-L22": replay})


# ---------------------------------------------------------------------------------
# Item A
# ---------------------------------------------------------------------------------

def make_length(name, base):
    """An AL record built from the real rows of ``base`` (the stage-0 arm), cut into the
    stages of the arm's schedule at the first row at or above each end work."""
    spec = rule.ARMS[name]
    planned = stage_rule.length_schedule(spec["length_schedule"])
    record = with_lateral(real(base))
    record["provenance"] = dict(record.get("provenance") or {}, commit="c0ffee00")
    record["prior"] = dict(record["prior"], L=planned[0]["L"])
    record["initial_radius"] = spec["initial_radius"]
    record.update(length_schedule=spec["length_schedule"], schedule=planned,
                  stage_limits=stage_rule.limits_record(stage_rule.LENGTH_LIMITS),
                  stall_ratio=None, prior_mean="true-average", reg_beta=None, reg_L=None)
    stage, k_in_stage, stages = 0, 0, []
    rows = record["iterations"]
    for i, row in enumerate(rows):
        row.update(stage=stage, beta=0.0, prior_L=planned[stage]["L"],
                   stage_iteration=k_in_stage, prior_term=0.0)
        if k_in_stage == 0:
            counts = {"forward": row["forward"] - 1, "adjoint": row["adjoint"] - 1}
            stages.append({"stage": stage, "beta": 0.0, "L": planned[stage]["L"],
                           "start_counts": counts, "start_radius": spec["initial_radius"],
                           "end_work_planned": planned[stage]["end_work"],
                           "end_work": None, "reason": ""})
        k_in_stage += 1
        end = planned[stage]["end_work"]
        if end is not None and k_in_stage > 1 and row["work"] >= end:
            stage += 1
            k_in_stage = 0
    record["stages"] = stages
    return record


def al_records():
    out = {"N-AL": make_length("N-AL", "N-L50"), "N-L10": with_lateral(real("N-L10")),
           "R-L2": with_lateral(real("R-L2"))}
    return out


def test_built_al_record_is_valid():
    records = al_records()
    messages = rule.validity("N-AL", records["N-AL"], {"N-L50": real("N-L50")})
    assert messages == []


@pytest.mark.parametrize("damage, needle", [
    (lambda r: r["iterations"][3].update(beta=1.0), "beta"),
    (lambda r: r["iterations"][3].update(prior_term=1e-9), "prior_term"),
    (lambda r: r["iterations"][-1].update(prior_L=0.5), "prior_L"),
    (lambda r: r.update(stage_limits=stage_rule.default_limits("tao")), "stage limits"),
    (lambda r: r.update(prior_mean="observed-average"), "prior_mean"),
    (lambda r: r.update(stall_ratio=0.97), "stall_ratio"),
    (lambda r: r["stages"][1]["start_counts"].update(forward=0), "restart"),
    (lambda r: r.update(length_schedule="0.5:100,0.2:350,0.1"), "length_schedule"),
    (lambda r: [row.update(work=row["work"] * 0.5) for row in r["iterations"]
                if row["stage"] == 0 and row["stage_iteration"] > 0], "ended before"),
    (lambda r: r["iterations"][2].update(J=r["iterations"][2]["J"] * (1 + 1e-9)), "stage-0"),
    (lambda r: r.update(initial_radius=12.8), "initial_radius"),
])
def test_each_length_validity_item_fires(damage, needle):
    record = make_length("N-AL", "N-L50")
    damage(record)
    messages = rule.validity("N-AL", record, {"N-L50": real("N-L50")})
    assert any(needle in m for m in messages), messages


def test_row_0_e_and_commit():
    records = al_records()
    records["N-AL"]["iterations"][0]["control_error"] = 0.39
    out = rule.common_messages(records)
    assert any("row 0 E" in m for m in out["N-AL"])


def test_item_a_on_built_records():
    records = dict(al_records(), **{"N-L50": real("N-L50"), "N-L22": real("N-L22")})
    out = rule.apply_a(records, E_FLOOR, {"N-L50": real("N-L50")})
    assert out["valid"]["N-AL"], out["validity"]["N-AL"]
    main = out["main"]["N-AL"]
    assert main["measure"] == "lateral"
    # N-AL is N-L50 relabelled: against N-L10 the path study gives no difference
    assert out["answers"]["N-AL"] in ("no gain shown", "undecided")
    assert out["stages"]["N-AL"][0]["fixed_L"]["name"] == "N-L50"
    assert out["stages"]["N-AL"][1]["L"] == pr.L22
    text = rule.report(out)
    assert "N-AL against N-L10" in text


def test_answer_wording_of_item_a():
    assert rule._answer_a("faster late", "Newton") == "L continuation helps Newton"
    assert rule._answer_a("worse", "ROL") == "L continuation hurts ROL"
    assert rule._answer_a("undecided", "ROL") == "undecided"


# ---------------------------------------------------------------------------------
# Item T
# ---------------------------------------------------------------------------------

SCHEDULES = {"G-CL": [{"beta": b * 10.0 ** -k, "L": length} for k, (b, length) in
                      enumerate([(800.0, 0.5), (1000.0, pr.L22), (1500.0, 0.1),
                                 (1500.0, 0.1), (1500.0, 0.1)])],
             "G-C": [{"beta": 1000.0 * 10.0 ** -k, "L": pr.L22} for k in range(5)]}
BETA_JSON = {"beta_c": 37.5, "schedules": SCHEDULES, "bias": None}


def make_ideas(name, base):
    spec = rule.ARMS[name] if name in rule.ARMS else ir.ARMS[name]
    record = with_lateral(real(base))
    record["provenance"] = dict(record.get("provenance") or {}, commit="c0ffee00")
    record["prior"] = dict(record["prior"], sigma=spec["sigma"], L=spec["L"])
    if spec.get("L_h") is not None:
        record["prior"].update(L_h=spec["L_h"], L_v=spec["L_v"])
    record["initial_radius"] = spec["initial_radius"]
    reg = spec["reg"]
    if reg is not None:
        record.update(prior_mean=reg["mean"], reg_L=reg["reg_L"],
                      reg_beta=reg["beta"] if not reg["schedule"] else None)
        if reg["schedule"]:
            schedule = SCHEDULES[reg["schedule"]]
            record.update(schedule=schedule, schedule_name=reg["schedule"],
                          stage_limits=stage_rule.default_limits("tao"))
            betas = [s["beta"] for s in schedule] + [0.0]
            rows = record["iterations"]
            for i, row in enumerate(rows):
                stage = min(i * len(betas) // len(rows), len(betas) - 1)
                row.update(stage=stage, beta=betas[stage])
    return record


def t_records():
    return {"G-B-T": make_ideas("G-B-T", "G-L22"), "G-CL-T": make_ideas("G-CL-T", "G-L50"),
            "G-C-T": make_ideas("G-C-T", "G-L22"), "G-L22": with_lateral(real("G-L22")),
            "R-L2": with_lateral(real("R-L2"))}


def test_item_t_built_records_are_valid_and_judged():
    out = rule.apply_t(t_records(), E_FLOOR, BETA_JSON)
    assert all(out["valid"].values()), {n: m for n, m in out["validity"].items() if m}
    assert out["pairs"][("G-B-T", "G-L22")]["lateral_verdict"] == "no gain shown"
    assert out["readings"]["bias G-B-T"]["converged"] in (True, False)


@pytest.mark.parametrize("damage, needle", [
    (lambda r: r.update(prior_mean="observed-average"), "prior_mean"),
    (lambda r: r.update(reg_beta=2.0), "reg_beta"),
    (lambda r: r["iterations"][4].update(J=r["iterations"][4]["J"] * 1.001), "sum of its parts"),
])
def test_item_t_validity_fires(damage, needle):
    records = t_records()
    damage(records["G-B-T"])
    out = rule.apply_t(records, E_FLOOR, BETA_JSON)
    assert any(needle in m for m in out["validity"]["G-B-T"])
    assert out["pairs"][("G-B-T", "G-L22")]["verdict"].startswith("no verdict")


def test_item_t_refuses_another_beta_json():
    with pytest.raises(rule.RuleError, match="md5"):
        rule.apply_t(t_records(), E_FLOOR, BETA_JSON, beta_json_md5="0" * 32)


# ---------------------------------------------------------------------------------
# Item B2
# ---------------------------------------------------------------------------------

def test_b2_guard_q_l22_s_gives_no_fix():
    records = {"Q-L22-S": real("Q-L22-S"), "Q-L22": real("Q-L22")}
    runs, _ = rule.priced_runs(records)
    out = rule.b2_answer(runs["Q-L22-S"], runs["Q-L22"], records["Q-L22-S"], E_FLOOR)
    assert out["classes"][400.0] == "works"
    assert out["verdict"] == "faster early only" and not out["faster"]
    assert out["stall_present"] is True
    assert out["answer"] in (rule.B2_TABLE[(False, True)], rule.B2_TABLE[(True, True)])
    assert out["answer"] == rule.B2_TABLE[(False, True)]


def test_b2_refuses_a_record_short_of_800():
    records = {"Q-L22-S": real("Q-L22-S"), "Q-L22": real("Q-L22")}
    cut = copy.deepcopy(records["Q-L22-S"])
    cut["iterations"] = [r for r in cut["iterations"] if r["work"] <= 402]
    runs, _ = rule.priced_runs({"Q-L22-S": cut, "Q-L22": records["Q-L22"]})
    with pytest.raises(rule.RuleError, match="work 800"):
        rule.b2_answer(runs["Q-L22-S"], runs["Q-L22"], cut, E_FLOOR)


def test_b2_table_has_all_four_rows():
    assert set(rule.B2_TABLE) == {(True, False), (False, False), (True, True), (False, True)}


def make_qj():
    record = with_lateral(real("Q-L22"))
    record["provenance"] = {"commit": "c0ffee00"}
    record["j0_rescale"] = True
    for row in record["iterations"]:
        row["j0_scale"] = None if row["iteration"] == 0 else 300.0
    return record


def test_item_b2_on_a_built_q_j():
    records = {"Q-J": make_qj(), "Q-L22": real("Q-L22"), "R-L2": with_lateral(real("R-L2")),
               "R-A22": real("R-A22")}
    out = rule.apply_b2(records, E_FLOOR)
    assert out["valid"]["Q-J"], out["validity"]["Q-J"]
    assert out["table"]["answer"] == rule.B2_TABLE[(False, True)]
    assert out["cylinder candidate"] is False
    bad = make_qj()
    bad.pop("j0_rescale")
    assert any("j0_rescale" in m for m in rule.validity("Q-J", bad))


# ---------------------------------------------------------------------------------
# Item B3
# ---------------------------------------------------------------------------------

def b3_pool():
    return {n: real(n) for n in ("A-5-1", "A-5-025", "A-1-5", "G-L22", "G-L50")}


def test_b3_guards_on_the_records():
    records = b3_pool()
    runs, _ = rule.priced_runs(records)
    classes = {n: rule.b3_class(runs[n]) for n in records}
    assert classes["A-5-025"]["class"] == "fails"
    assert classes["A-5-025"]["E"] == pytest.approx(0.153, abs=0.005)
    for n in ("A-5-1", "G-L22", "G-L50", "A-1-5"):
        assert classes[n]["class"] == "works", (n, classes[n])


def test_b3_straddling_rows_are_undecided():
    rows = [{"work": 300.0, "control_error": 0.02}, {"work": 500.0, "control_error": 0.06}]
    assert rule.b3_class(ur.Run("X", rows, "work budget of 400"))["class"] == "undecided"


def test_b3_table():
    assert rule.B3_TABLE[("fails", "works")] == "the length ratio"
    assert rule.B3_TABLE[("works", "works")] == "only the two together"


def test_item_b3_on_built_records():
    records = b3_pool()
    a20 = make_ideas("A-20-1", "A-5-1")
    a20["work_budget_requested"] = 400.0
    a025 = make_ideas("A-025-025", "A-5-025")
    a025["work_budget_requested"] = 400.0
    records.update({"A-20-1": a20, "A-025-025": a025})
    out = rule.apply_b3(records)
    assert out["valid"]["A-20-1"] and out["valid"]["A-025-025"], out["validity"]
    assert out["cause"] == "the vertical length at the mesh scale"
    assert out["readings"]["A-5-025"]["interior_at_bound"]


# ---------------------------------------------------------------------------------
# Item B5
# ---------------------------------------------------------------------------------

def b5_records():
    d1 = with_lateral(real("R-L2"), 29.0)
    d1["provenance"] = {"commit": "c0ffee00"}
    d1["deflate"] = {"point": "truth", "L": 0.0, "gamma": 142.0}
    return {"R-D1": d1, "R-L2": with_lateral(real("R-L2")), "R-I": with_lateral(real("R-I"))}


def test_item_b5_answers():
    out = rule.apply_b5(b5_records(), E_FLOOR)
    assert out["valid"]["R-D1"], out["validity"]["R-D1"]
    # R-D1 equal to R-L2, R-I faster: the change of the forward model
    assert out["R-I against R-D1"] in ("faster", "faster late")
    assert out["answer"] == "the change of the forward model explains it"
    low = {"rayleigh_quotients": [0.05 * 4.6e7]}
    out = rule.apply_b5(b5_records(), E_FLOOR, low, 4.6e7)
    assert out["answer"].startswith("pre-check below the threshold")
    out = rule.apply_b5(b5_records(), E_FLOOR, low, 4.6e7, run_on_decision=True)
    assert out["answer"] == "not decided: w does not carry the dominant curvature on ROL's path"
    high = {"rayleigh_quotients": [0.5 * 4.6e7]}
    assert rule.apply_b5(b5_records(), E_FLOOR, high, 4.6e7)["precheck_quotient"] == 0.5


def test_item_b5_faster_rows(monkeypatch):
    verdicts = {}

    def fake_pair(first, second, runs, records, e_floor, offline=None):
        return {"verdict": verdicts[(first, second)], "E_verdict": "-",
                "lateral_verdict": None, "label": None}
    monkeypatch.setattr(rule, "pair", fake_pair)
    cases = [(("faster", "no gain shown", "no gain shown"), "the spectrum explains the gain of R-I"),
             (("faster late", "worse", "faster"), "partly the spectrum"),
             (("undecided", "no gain shown", "faster"), "not decided")]
    for (a, b, c), answer in cases:
        verdicts.update({("R-D1", "R-L2"): a, ("R-D1", "R-I"): b, ("R-I", "R-D1"): c})
        assert rule.apply_b5(b5_records(), E_FLOOR)["answer"] == answer


# ---------------------------------------------------------------------------------
# Items V and H-TU
# ---------------------------------------------------------------------------------

def block(arm):
    spec = ir.ARMS[arm]
    return {"optimiser": spec["optimiser"], "initial_radius": spec["initial_radius"],
            "krylov_max_it": spec["krylov_max_it"], "riesz": "regularisation",
            "prior": {"sigma": spec["sigma"], "L": spec["L"],
                      "wall_treatment": {"bounds": "pinned", "operator_bc": "dirichlet"}},
            "surface": spec["surface"], "alpha_u": spec["alpha_u"],
            "hessian_choice": spec["hessian_choice"] if spec["family"] != "R" else None,
            "tao_options": spec["tao_options"], "weights": {"alpha_d": 0.0, "alpha_s": 0.0}}


def make_two_stage(name):
    """A two-stage record from the rows of its stage-1 arm up to the first row at or above
    200, then the rows of G-TU shifted by those counts and one taping run."""
    first_arm, second_arm = rule.ARMS[name]["stages"]
    a, b = with_lateral(real(first_arm)), with_lateral(real(second_arm))
    one = []
    for k, row in enumerate(a["iterations"]):
        one.append(dict(row, stage=0, model=ir.model(first_arm),
                        optimiser=ir.ARMS[first_arm]["optimiser"], stage_iteration=k))
        if k and row["work"] >= rule.SWITCH_WORK:
            break
    last = one[-1]
    times = {key: list((a.get(key) or [])) for key in
             ("forward_times", "gradient_times", "hessian_times", "gn_hessian_times")}
    offsets = {"forward": last["forward"], "gradient": last["adjoint"],
               "hessian": last["hessian"], "gn_hessian": last["gn_hessian"]}
    for key, short in (("forward_times", "forward"), ("gradient_times", "gradient"),
                       ("hessian_times", "hessian"), ("gn_hessian_times", "gn_hessian")):
        times[key] = times[key][:offsets[short]] + list(b.get(key) or [])
    two = []
    for k, row in enumerate(b["iterations"]):
        counts = {"forward": row["forward"] + last["forward"] + 1,
                  "adjoint": row["adjoint"] + last["adjoint"],
                  "hessian": row["hessian"] + last["hessian"],
                  "gn_hessian": row["gn_hessian"] + last["gn_hessian"]}
        prefix = {"forward_times": times["forward_times"][:counts["forward"] - 1],
                  "gradient_times": times["gradient_times"][:counts["adjoint"]],
                  "hessian_times": times["hessian_times"][:counts["hessian"]],
                  "gn_hessian_times": times["gn_hessian_times"][:counts["gn_hessian"]]}
        two.append(dict(row, **counts, stage=1, model="TU", optimiser="tao-bnls-riesz",
                        stage_iteration=k, work=rule.in_run_work(counts, prefix)))
    if one[-1]["gn_hessian"]:
        prefix = {"forward_times": times["forward_times"][:last["forward"]],
                  "gradient_times": times["gradient_times"][:last["adjoint"]],
                  "hessian_times": [], "gn_hessian_times":
                      times["gn_hessian_times"][:last["gn_hessian"]]}
        one[-1]["work"] = rule.in_run_work({k: last[k] for k in offsets if k != "gradient"} |
                                           {"adjoint": last["adjoint"]}, prefix)
    common = {k: a[k] for k in ("window", "work_budget_requested", "max_it",
                                "gradient_rtol", "initial_guess", "checkpoint")}
    record = {**common, "optimiser": "two-stage", "two_stage": rule.spec_file(name),
              "stage_settings": [block(first_arm), block(second_arm)],
              "switch": {"taping_forward": 1}, "provenance": {"commit": "c0ffee00"},
              "stop_reason": b["stop_reason"], "iterations": one + two,
              "gradients": a["gradients"], "recording_errors": [],
              "stages": [{"stage": 0, "model": ir.model(first_arm),
                          "start_times": {"forward": 0, "gradient": 0, "hessian": 0,
                                          "gn_hessian": 0}},
                         {"stage": 1, "model": "TU",
                          "start_times": dict(offsets, forward=offsets["forward"])}],
              **times}
    return record


def v_records():
    out = {n: make_two_stage(n) for n in ("V-RG", "V-GG", "H-TU")}
    out.update({n: with_lateral(real(n)) for n in ("G-TU", "R-I", "G-I", "R-TU", "R-L2")})
    return out


def v_references():
    return {n: real(n) for n in ("R-I", "G-I", "R-TU")}


@pytest.mark.parametrize("name", ["V-RG", "V-GG", "H-TU"])
def test_built_two_stage_record_is_valid(name):
    record = make_two_stage(name)
    assert rule.validity(name, record, v_references()) == []


@pytest.mark.parametrize("damage, needle", [
    (lambda r: r["iterations"][0].update(model="TU"), "stage-1 row"),
    (lambda r: r["iterations"][-1].pop("velocity_misfit"), "stage-2 row"),
    (lambda r: r["switch"].update(taping_forward=0), "taping"),
    (lambda r: [row.update(forward=row["forward"] - 1) for row in r["iterations"]
                if row["stage"] == 1], "(2, 1)"),
    (lambda r: r["stage_settings"][1].update(initial_radius=0.2), "initial_radius"),
    (lambda r: r["stage_settings"][0].update(alpha_u=0.1), "model"),
    (lambda r: r["two_stage"].update(switch_work=300.0), "SPEC"),
    (lambda r: r["iterations"][3].update(J=r["iterations"][3]["J"] * (1 + 1e-9)), "stage-1 rows"),
    (lambda r: [row.update(work=row["work"] + 5.0) for row in r["iterations"]
                if row["stage"] == 1], "in-run work"),
])
def test_each_two_stage_validity_item_fires(damage, needle):
    record = make_two_stage("V-RG")
    damage(record)
    messages = rule.validity("V-RG", record, v_references())
    assert any(needle in m for m in messages), messages


def test_switch_row_must_be_the_first_at_or_above_w1():
    record = make_two_stage("V-RG")
    ones = [r for r in record["iterations"] if r["stage"] == 0]
    ones[-2]["work"] = 205.0
    assert any("switch row" in m for m in rule.validity("V-RG", record, v_references()))


def test_rule_work_of_a_synthetic_two_stage_record_is_a_hand_sum():
    record = {"optimiser": "two-stage", "iterations": [
        {"stage": 0, "model": "I", "forward": 1, "adjoint": 1, "hessian": 0, "gn_hessian": 0},
        {"stage": 0, "model": "I", "forward": 5, "adjoint": 4, "hessian": 0, "gn_hessian": 0},
        {"stage": 1, "model": "TU", "forward": 7, "adjoint": 5, "hessian": 0, "gn_hessian": 0},
        {"stage": 1, "model": "TU", "forward": 9, "adjoint": 6, "hessian": 0, "gn_hessian": 10}]}
    prices = {"I": {"p_G": 1.1, "p_H": None, "p_GN": None},
              "TU": {"p_G": 1.2, "p_H": None, "p_GN": 2.5}}
    rows = rule.two_stage_rows(record, prices)
    w1 = 5 + 1.1 * 4
    assert [r["work"] for r in rows] == pytest.approx(
        [1 + 1.1, w1, w1 + 2 + 1.2 * 1, w1 + 4 + 1.2 * 2 + 2.5 * 10])


def test_model_prices_split_the_stages():
    record = make_two_stage("V-GG")
    split = rule.stage_times(record)
    assert [m for m, _ in split] == ["I", "TU"]
    offsets = record["stages"][1]["start_times"]
    assert len(split[0][1]["gn_hessian_times"]) == offsets["gn_hessian"]
    prices = rule.model_prices({"V-GG": record, "G-TU": real("G-TU")})
    assert set(prices) == {"I", "TU"}


def test_in_run_work_does_not_jump_at_a_synthetic_switch():
    record = make_two_stage("V-GG")
    assert rule.switch_work_messages(record) == []
    rows = record["iterations"]
    first = next(i for i, r in enumerate(rows) if r["stage"] == 1)
    # The change at the switch: +3 (taping run and first evaluation) and the re-pricing of
    # the stage-1 Gauss-Newton products by the slow first replay; a reading, small.
    assert abs(rows[first]["work"] - rows[first - 1]["work"]) < 10.0
    jumped = copy.deepcopy(record)
    jumped["iterations"][first]["work"] += 3.0
    assert rule.switch_work_messages(jumped)
    reset = copy.deepcopy(record)
    reset["gn_hessian_times"] = []
    assert rule.switch_work_messages(reset)


def test_item_v_on_built_records():
    out = rule.apply_v(v_records(), E_FLOOR, v_references())
    assert all(out["valid"][n] for n in ("V-RG", "V-GG", "H-TU")), out["validity"]
    for name in ("V-RG", "V-GG", "H-TU"):
        assert name in out["answers"]
        assert out["readings"][f"{name} switch"]["switch_work"] >= rule.SWITCH_WORK
    assert ("V-RG", "H-TU") in out["pairs"]
    assert "VELOCITY-REASONING" in rule.report(out)


@pytest.mark.parametrize("verdict, answer", [("faster", "the two-stage order helps"),
                                             ("faster late", "the two-stage order helps"),
                                             ("faster early only",
                                              "the two-stage order helps early"),
                                             ("worse", "the two-stage order hurts"),
                                             ("undecided", "undecided")])
def test_v_answer_table(verdict, answer):
    assert rule._answer_v("V-RG", {"verdict": verdict}) == answer
    assert rule._answer_v("H-TU", {"verdict": "faster early only"}) == "the ROL start helps early"


def test_main_runs_item_b3(tmp_path, capsys):
    paths = []
    for n in ("A-5-1", "A-5-025", "G-L22"):
        for base in (PATH_STUDY, NEXT / "part3"):
            path = base / n / "record.json"
            if path.exists():
                paths.append(f"{n}={path}")
    if len(paths) < 3:
        pytest.skip("records absent")
    args = ["b3"] + [x for p in paths for x in ("--run", p)] + ["--json", str(tmp_path / "o.json")]
    assert rule.main(args) == 0
    assert json.loads((tmp_path / "o.json").read_text())["item"] == "b3"


@pytest.mark.parametrize("script", ["part5_env.sh", "part5_flags.sh", "gates_part5_tiny.pbs",
                                    "gates_part5.pbs", "inverse_part5.pbs", "probe.pbs",
                                    "spectrum_part5.pbs", "submit_part5.sh", "submit_ideas.sh"])
def test_gadi_scripts_parse(script):
    subprocess.run(["bash", "-n", str(HERE / "gadi" / script)], check=True)


@pytest.mark.parametrize("script", ["gates_part5_tiny.pbs", "gates_part5.pbs",
                                    "inverse_part5.pbs", "probe.pbs", "spectrum_part5.pbs"])
def test_part5_jobs_use_au88_12gb_and_the_guards(script):
    text = (HERE / "gadi" / script).read_text()
    assert "#PBS -P au88" in text and "mem=12GB" in text
    # the environment puts the pyop3, TSFC, XDG and pycache directories on PBS_JOBFS, so
    # every job needs jobfs (gate 186180924 died at the 100 MB default)
    assert "part5_env.sh" in text and "jobfs=16GB" in text
    env = (HERE / "gadi" / "part5_env.sh").read_text()
    assert 'gadi-cpu-clx-1114' in env and "exit 3" in env and "exit 4" in env
    assert env.index("NODE_GUARD") < env.index("ideas_env.sh")


# ---- round 2 of the code review (REVIEW-IMPL-5) ----

def test_missing_identity_reference_is_a_message_outside_tiny():
    record = make_length("N-AL", "N-L50")
    assert any("stage-0 identity not checked: N-L50 missing" in m
               for m in rule.validity("N-AL", record))
    assert not any("identity" in m for m in rule.validity("N-AL", record, tiny=True))
    two = make_two_stage("V-RG")
    assert any("stage-1 identity not checked: R-I missing" in m
               for m in rule.validity("V-RG", two))


def test_tiny_length_record_takes_its_own_schedule():
    record = make_length("G-AL", "G-L50")
    spec = f"0.5:10,{pr.L22!r}:25,0.1"
    record["length_schedule"] = spec
    record["schedule"] = stage_rule.length_schedule(spec)
    assert not any("length_schedule" in m or "stages of the record" in m
                   for m in rule.length_messages("G-AL", record, tiny=True))
    record["length_schedule"] = "0.5:10,0.3:25,0.1"
    assert any("other L" in m for m in rule.length_messages("G-AL", record, tiny=True))


@pytest.mark.parametrize("key, value", [("window", 5), ("work_budget_requested", 400.0),
                                        ("max_it", 40), ("gradient_rtol", 0.0),
                                        ("initial_guess", "average"), ("checkpoint", "x.h5")])
def test_two_stage_common_settings(key, value):
    record = make_two_stage("V-GG")
    record[key] = value
    assert any(key in m for m in rule.validity("V-GG", record, v_references()))
    assert not any(m.startswith(key) for m in rule.validity("V-GG", record, tiny=True))


def test_item_v_one_price_set_per_model():
    out = rule.apply_v(v_records(), E_FLOOR, v_references())
    assert set(out["prices"]) == {"per model"}
    assert set(out["prices"]["per model"]) == {"I", "TU", "T"}


def test_own_stop_of_a_length_stage_is_accepted_with_a_note():
    records = dict(al_records(), **{"N-L50": real("N-L50")})
    record = records["N-AL"]
    for row in record["iterations"]:
        if row["stage"] == 0 and row["stage_iteration"] > 0:
            row["work"] *= 0.5
    refs = {"N-L50": real("N-L50")}
    assert any("ended before" in m for m in rule.validity("N-AL", record, refs))
    record["stages"][0].update(reason="TAO converged reason -6", end_work=70.0)
    assert not any("ended before" in m for m in rule.validity("N-AL", record, refs))
    out = rule.apply_a(records, E_FLOOR, refs)
    assert out["answers"]["N-AL"].endswith("the schedule was shortened by the optimiser")
    assert any("own stop" in n for n in out["notes"]["N-AL"])


def test_own_stop_of_stage_1_of_a_two_stage_run():
    record = make_two_stage("V-RG")
    ones = [r for r in record["iterations"] if r["stage"] == 0]
    ones[-2]["work"] = 205.0
    assert any("switch row" in m for m in rule.validity("V-RG", record, v_references()))
    record["stages"][0]["reason"] = "ROL status test"
    record["stages"][0]["end_work"] = 205.0
    assert not any("switch row" in m for m in rule.validity("V-RG", record, v_references()))
    assert rule.own_stop_notes(record)
