"""Tests of ``path_rule.py`` on hand-made records and on the real box records.

Run with ``python -m pytest test_path_rule.py`` from this directory. Only the standard
library, bash and pytest are needed. The tests on real records read the September
box records (``~/runs/box-w80-noreg``) and the box records of the prior campaign
(``~/runs/prior-campaign``) when copies are on this machine, and are skipped
otherwise. Every guard of the rule is shown to fire and not to fire on real curves.

The hand-made records carry their work directly: every row holds ``forward`` equal
to its work and no adjoint sweep, so the priced work of a row is the number given.
"""

import json
import math
import subprocess
from pathlib import Path

import pytest

import path_rule as rule

ur = rule.ur
HERE = Path(__file__).resolve().parent
FLAGS = HERE / "gadi" / "path_flags.sh"
BUDGET = "work budget of 800 forward-equivalents spent"
E0 = 0.3938628339258157
E0_FREE = 0.39386619511758514
J0 = 0.1
SIGMA_RULE = 1.9104578613210486

SEPT = Path.home() / "runs/box-w80-noreg"
PRIOR = Path.home() / "runs/prior-campaign"
# The Q1 projection floor of the initial misfit of the 64-cell state with free walls
# (test_unregularised_rule.py) and the norm of the true initial temperature.
BOX_FLOOR = 9.870896601755222e-10
NORM_IC = 0.313842216562299
BOX_E_FLOOR = math.sqrt(BOX_FLOOR / NORM_IC)


# ---------------------------------------------------------------------------------
# Hand-made records
# ---------------------------------------------------------------------------------

def settings(name):
    """The record fields that ``inverse.py`` writes for arm ``name`` in the plan."""
    spec = rule.ARMS[name]
    sigma = SIGMA_RULE if spec["sigma"] == "rule" else spec["sigma"]
    pinned = spec["bounds"] == "pinned"
    out = {"optimiser": spec["optimiser"], "riesz": spec["riesz"],
           "krylov_max_it": spec["krylov_max_it"], "initial_radius": spec["initial_radius"],
           "prior": {"sigma": sigma, "L": spec["L"],
                     "wall_treatment": {"bounds": spec["bounds"],
                                        "operator_bc": spec["operator_bc"],
                                        "first_guess_walls": pinned,
                                        "wall_nodes_bottom": 65, "wall_nodes_top": 65}},
           "weights": {"alpha_d": 0.0, "alpha_s": 0.0}, "initial_guess": "observed",
           "gradient_rtol": 1e-6, "window": 80, "work_budget_requested": 800.0,
           "max_it": 5000, "checkpoint": rule.REFERENCE_STATE,
           "tao_options": None if spec["tao_options"] is None else dict(spec["tao_options"]),
           "recording_errors": [],
           "provenance": {"commit": None, "demo_files": {"inverse.py": "abc"}}}
    if spec["family"] != "R":
        out["hessian_choice"] = spec["hessian_choice"]
    return out


def make(name, points, stop_reason=BUDGET, **changes):
    """A record of arm ``name`` with rows at ``(work, E)`` after the common row 0.

    Row 0 sits at work 2 with the common first guess. J is E times 0.25.
    """
    start = E0_FREE if rule.ARMS[name]["bounds"] == "free" else E0
    rows = [{"iteration": 0, "forward": 2.0, "adjoint": 0, "J": J0, "control_error": start}]
    for k, (work, error) in enumerate(points, 1):
        rows.append({"iteration": k, "forward": float(work), "adjoint": 0,
                     "J": 0.25 * error, "control_error": error})
    record = settings(name)
    record.update(iterations=rows, stop_reason=stop_reason, forward_times=[50.0] * 3,
                  gradient_times=[35.0] * 3, hessian_times=[], gn_hessian_times=[])
    record.update(changes)
    return record


def curve(values):
    """Rows at work 100, 200, ..., 800 with the given E values."""
    return [(100.0 * (k + 1), e) for k, e in enumerate(values)]


ROL_CURVE = [0.20, 0.10, 0.08, 0.06, 0.05, 0.045, 0.04, 0.035]


def runs_of(records):
    p = ur.prices(list(records.values()))
    return {n: ur.Run(n, ur.priced_rows(r, p), r["stop_reason"]) for n, r in records.items()}


# ---------------------------------------------------------------------------------
# The arms and their command lines
# ---------------------------------------------------------------------------------

FLAG_KEYS = {"--optimiser": "optimiser", "--riesz": "riesz", "--prior-sigma": "sigma",
             "--prior-L": "L", "--wall-treatment": "bounds", "--prior-wall-bc": "operator_bc",
             "--initial-radius": "initial_radius", "--krylov-max-it": "krylov_max_it",
             "--hessian": "hessian_choice", "--window": "window", "--alpha-d": "alpha_d",
             "--alpha-s": "alpha_s", "--initial-guess": "initial_guess",
             "--work-budget": "work_budget", "--max-it": "max_it",
             "--gradient-rtol": "gradient_rtol"}
FLOATS = {"sigma", "L", "initial_radius", "alpha_d", "alpha_s", "work_budget",
          "gradient_rtol"}


def flags_of(arm, sigma_rule=SIGMA_RULE):
    """The flags of one arm from ``path_flags.sh``, as a dict (the last value wins)."""
    script = f'source "{FLAGS}"; SIGMA_RULE={sigma_rule!r} arm_args {arm}'
    text = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                          check=True).stdout
    items = text.splitlines()
    out = {"tao_options": {}, "save_control": False, "hessian_choice": "full",
           "sigma": None, "L": None, "bounds": "free", "operator_bc": "none"}
    k = 0
    while k < len(items):
        flag = items[k]
        if flag == "--save-control":
            out["save_control"] = True
            k += 1
            continue
        value = items[k + 1]
        if flag == "--tao-opt":
            key, _, option = value.partition("=")
            out["tao_options"][key] = option
        else:
            key = FLAG_KEYS[flag]
            out[key] = (float(value) if key in FLOATS
                        else int(value) if key in ("krylov_max_it", "window", "max_it")
                        else value)
        k += 2
    return out


@pytest.mark.parametrize("arm", list(rule.ARMS))
def test_path_flags_equal_the_arms(arm):
    spec = rule.ARMS[arm]
    flags = flags_of(arm)
    sigma = SIGMA_RULE if spec["sigma"] == "rule" else spec["sigma"]
    assert flags["optimiser"] == spec["optimiser"]
    assert flags["riesz"] == spec["riesz"]
    assert flags["sigma"] == sigma
    assert flags["L"] == spec["L"]
    assert flags["bounds"] == spec["bounds"]
    assert flags["operator_bc"] == spec["operator_bc"]
    assert flags["initial_radius"] == spec["initial_radius"]
    assert flags["krylov_max_it"] == spec["krylov_max_it"]
    if spec["family"] != "R":
        assert flags["hessian_choice"] == spec["hessian_choice"]
        expected = {k: v for k, v in spec["tao_options"].items() if k != "tao_bnk_ksp_max_it"}
        assert flags["tao_options"] == expected
    else:
        assert flags["tao_options"] == {}
    assert (flags["window"], flags["alpha_d"], flags["alpha_s"]) == (80, 0.0, 0.0)
    assert flags["initial_guess"] == "observed"
    assert (flags["work_budget"], flags["max_it"]) == (800.0, 5000)
    assert flags["gradient_rtol"] == 1e-6 and flags["save_control"]


def test_the_list_of_arms_in_the_flags():
    text = subprocess.run(["bash", "-c", f'source "{FLAGS}"; echo "${{PATH_ARMS[@]}}"'],
                          capture_output=True, text=True, check=True).stdout.split()
    assert sorted(text) == sorted(rule.ARMS)
    assert text[0] == "R-L2"


def test_q_sigma_arm_refuses_without_sigma():
    out = subprocess.run(["bash", "-c", f'source "{FLAGS}"; unset SIGMA_RULE; arm_args Q-L22-S'],
                         capture_output=True, text=True)
    assert out.returncode != 0 and "SIGMA_RULE" in out.stderr


def test_rol_reference_radius_is_one_in_l2():
    # ||v||_A^2 = 2 c_d ||v||^2 with c_d = 1/sigma^2 at L = 0.
    assert rule.R_L2_RADIUS * rule.SIGMA / math.sqrt(2.0) == pytest.approx(1.0, rel=1e-15)
    assert repr(rule.R_L2_RADIUS) == "0.04476205496665118"


def test_arm_counts():
    families = [spec["family"] for spec in rule.ARMS.values()]
    assert len(rule.ARMS) == 16
    assert {f: families.count(f) for f in "RQNG"} == {"R": 3, "Q": 5, "N": 6, "G": 2}
    for spec in rule.ARMS.values():
        if spec["family"] == "Q":
            assert spec["tao_options"]["tao_bnk_pmax"] == "0"
            assert spec["tao_options"]["tao_bqnk_mat_lmvm_scale_type"] == "none"


# ---------------------------------------------------------------------------------
# The verdict table
# ---------------------------------------------------------------------------------

NE = ur.NOT_EVALUABLE


@pytest.mark.parametrize("c400, c800, v400, v800, expected", [
    (NE, NE, NE, NE, "not evaluable"),
    ("works", "works", "no gain shown", "no gain shown", "faster"),
    ("works", "no gain shown", "no gain shown", "works", "faster early, worse late"),
    ("works", "undecided", "no gain shown", "works", "faster early, worse late"),
    ("undecided", "works", "no gain shown", "no gain shown", "faster late"),
    ("no gain shown", "works", "works", "no gain shown", "faster late"),
    ("works", "undecided", "no gain shown", "no gain shown", "faster early only"),
    ("works", NE, "no gain shown", NE, "faster early only"),
    ("no gain shown", "no gain shown", "no gain shown", "works", "worse"),
    ("undecided", "undecided", "no gain shown", "works", "worse"),
    ("no gain shown", "no gain shown", "works", "no gain shown", "worse"),
    ("no gain shown", "undecided", "works", "no gain shown", "undecided"),
    ("undecided", "no gain shown", "no gain shown", "undecided", "undecided"),
    ("no gain shown", "no gain shown", "undecided", "undecided", "no gain shown"),
])
def test_verdict_table(c400, c800, v400, v800, expected):
    assert rule.verdict(c400, c800, v400, v800) == expected


def test_faster_early_worse_late_end_to_end():
    # X halves ROL's E at 400 (ratio test works) and ends 3 times above ROL at 800.
    rol = make("R-L2", curve(ROL_CURVE))
    x = make("Q-L22", curve([0.10, 0.04, 0.03, 0.025, 0.06, 0.08, 0.09, 0.105]))
    out = rule.apply({"R-L2": rol, "Q-L22": x}, 1e-4)
    t = out["test1"]["Q-L22"]
    assert t["classes"][400.0] == "works"
    assert t["reverse_classes"][800.0] == "works"
    assert out["verdicts"]["Q-L22"] == "faster early, worse late"


def test_faster_and_no_gain():
    rol = make("R-L2", curve(ROL_CURVE))
    fast = make("N-L22", curve([0.05, 0.03, 0.02, 0.015, 0.012, 0.01, 0.008, 0.007]))
    same = make("N-L0", curve([v * 1.1 for v in ROL_CURVE]))
    out = rule.apply({"R-L2": rol, "N-L22": fast, "N-L0": same}, 1e-4)
    assert out["verdicts"]["N-L22"] == "faster"
    assert out["verdicts"]["N-L0"] == "no gain shown"
    assert out["pairs"][("N-L22", "N-L0")]["verdict"] == "faster"
    # A pair with no class above "no gain shown" in either direction is a tie.
    both = make("N-L10", curve([v * 1.05 for v in ROL_CURVE]))
    out = rule.apply({"R-L2": rol, "N-L10": both, "N-L0": same}, 1e-4)
    assert out["pairs"][("N-L10", "N-L0")]["verdict"] == "no difference shown"
    assert out["pairs"][("N-L22", "N-L0")]["verdict"] == "absent"


def classes_of(c400, c800, v400, v800):
    c = {200.0: "no gain shown", 400.0: c400, 800.0: c800}
    v = {200.0: "no gain shown", 400.0: v400, 800.0: v800}
    return {"classes": c, "reverse_classes": v, "verdict": rule.verdict(c400, c800, v400, v800)}


@pytest.mark.parametrize("c400, c800, v400, v800, expected", [
    ("no gain shown", "no gain shown", "no gain shown", "no gain shown",
     "no difference shown"),
    # REVIEW-RESULT-2 finding 2: the forward verdict alone does not make a tie.
    ("no gain shown", "no gain shown", "undecided", "no gain shown",
     "no gain shown; reverse verdict undecided"),
    ("no gain shown", "no gain shown", "undecided", "undecided",
     "no gain shown; reverse verdict undecided"),
    ("no gain shown", NE, NE, NE, "no gain shown; reverse verdict not evaluable"),
    ("works", "works", "no gain shown", "no gain shown", "faster"),
    ("undecided", "no gain shown", "no gain shown", "no gain shown", "undecided"),
    ("no gain shown", "no gain shown", "works", "no gain shown", "worse"),
])
def test_pair_label(c400, c800, v400, v800, expected):
    assert rule.pair_label(classes_of(c400, c800, v400, v800)) == expected


def one_sided_records():
    """N-L10 and N-L0 on one curve, except that N-L0 is 1.7 times lower at 400."""
    first = [v * 1.05 for v in ROL_CURVE]
    second = list(first)
    second[3] /= 1.7
    return {"R-L2": make("R-L2", curve(ROL_CURVE)), "N-L10": make("N-L10", curve(first)),
            "N-L0": make("N-L0", curve(second))}


def test_reverse_verdict_is_the_judge_with_the_pair_swapped():
    runs = runs_of(one_sided_records())
    for a, b in (("N-L10", "N-L0"), ("N-L0", "N-L10"), ("N-L10", "R-L2"), ("R-L2", "N-L0")):
        assert (rule.reverse_verdict(rule.judge(runs[a], runs[b], 1e-4))
                == rule.judge(runs[b], runs[a], 1e-4)["verdict"])


def test_one_sided_no_gain_is_not_a_tie():
    out = rule.apply(one_sided_records(), 1e-4)
    pair = out["pairs"][("N-L10", "N-L0")]
    assert pair["classes"][400.0] == pair["classes"][800.0] == "no gain shown"
    assert pair["reverse_classes"][400.0] == "undecided"
    assert pair["reverse_verdict"] == "undecided"
    assert pair["verdict"] == "no gain shown; reverse verdict undecided"
    text = "\n".join(rule.report(out))
    assert "N-L10 against N-L0: no gain shown; reverse verdict undecided" in text
    assert "no difference shown" not in text


# ---------------------------------------------------------------------------------
# The ranking
# ---------------------------------------------------------------------------------

def ranked(curves, e_floor=1e-4):
    records = {name: make(name, points) for name, points in curves.items()}
    return rule.ranking(runs_of(records), e_floor)


def test_ranking_order_ties_and_e_rank():
    # E_rank: 0.01 is reached by 3 of 5 runs (at least half); 0.0075 by 2 only.
    rank = ranked({
        "N-L22": [(100.0, 0.05), (150.0, 0.009)],
        "N-L0": [(100.0, 0.05), (200.0, 0.009), (300.0, 0.007)],
        "Q-L0": [(100.0, 0.05), (400.0, 0.0095), (500.0, 0.0072)],
        "R-L2": [(200.0, 0.05), (800.0, 0.02)],
        "G-L22": [(200.0, 0.05), (800.0, 0.015)],
    })
    assert rank["E_rank"] == 0.01
    assert rank["order"] == ["N-L22", "N-L0", "Q-L0", "G-L22", "R-L2"]
    # 150 -> 200 is within 1.5, 200 -> 400 is not.
    assert rank["groups"] == [["N-L22", "N-L0"], ["Q-L0"]]
    assert rank["not_reached"] == ["G-L22", "R-L2"]


def test_a_crossing_after_the_budget_does_not_count():
    """REVIEW-IMPL finding 1: a Newton run that reaches a level only at work 1007,
    after the budget, ranks behind a run that reaches it by 800."""
    rol_points = [(100.0 * k, 0.1 / k) for k in range(1, 8)]
    rol_points += [(800.0, 0.0080), (820.0, 0.0079)]
    rank = ranked({"R-L2": rol_points, "N-L22": [(400.0, 0.03), (795.0, 0.012),
                                                 (1007.0, 0.0070)]})
    assert rank["W_hi"]["N-L22"][0.01] is None and rank["W_hi"]["N-L22"][0.0075] is None
    assert rank["late"]["N-L22"] == {0.01: 1007.0, 0.0075: 1007.0}
    assert rank["W_hi"]["R-L2"][0.0075] is None and rank["late"]["R-L2"] == {}
    assert rank["E_rank"] == 0.01
    assert rank["order"] == ["R-L2", "N-L22"] and rank["not_reached"] == ["N-L22"]
    assert rank["work_at"]["N-L22"][800.0] == 795.0


def test_tie_chain():
    rank = ranked({"N-L0": [(100.0, 0.009)], "N-L10": [(140.0, 0.009)],
                   "N-L22": [(196.0, 0.009)], "N-L50": [(300.0, 0.009)]})
    # 100 -> 140 -> 196 are each within 1.5 of the one before; 196 -> 300 is not.
    assert rank["groups"] == [["N-L0", "N-L10", "N-L22"], ["N-L50"]]


def test_ladder_drops_levels_below_twice_the_floor():
    rank = ranked({"N-L0": [(100.0, 0.009)], "N-L10": [(140.0, 0.008)]}, e_floor=0.0045)
    assert rank["dropped"] == [0.0075]
    assert rank["E_rank"] == 0.01


def test_ranking_with_no_level_reached():
    rank = ranked({"N-L0": [(800.0, 0.2)], "N-L10": [(800.0, 0.15)], "N-L22": [(800.0, 0.3)]})
    assert rank["E_rank"] is None
    assert rank["order"] == ["N-L10", "N-L0", "N-L22"]


# ---------------------------------------------------------------------------------
# Early stops and the floor guard on hand-made records
# ---------------------------------------------------------------------------------

def test_cut_challenger_is_not_evaluable():
    rol = make("R-L2", curve(ROL_CURVE))
    cut = make("N-L22", [(100.0, 0.05), (300.0, 0.01)], stop_reason="")
    out = rule.apply({"R-L2": rol, "N-L22": cut}, 1e-4)
    t = out["test1"]["N-L22"]
    assert t["classes"][200.0] == "works"
    assert t["classes"][400.0] == NE and t["classes"][800.0] == NE
    assert any("restart" in n for n in t["forward"][800.0]["notes"])


def test_converged_challenger_covers_800():
    rol = make("R-L2", curve(ROL_CURVE))
    done = make("N-L22", [(100.0, 0.05), (300.0, 0.01)], stop_reason="TAO converged reason 3")
    out = rule.apply({"R-L2": rol, "N-L22": done}, 1e-4)
    assert out["test1"]["N-L22"]["forward"][800.0]["level"] == 800.0
    assert out["verdicts"]["N-L22"] == "faster"


def test_reference_other_stop_lowers_w_star():
    rol = make("R-L2", curve(ROL_CURVE[:6]), stop_reason="ROL status test")
    x = make("N-L22", curve(ROL_CURVE))
    out = rule.apply({"R-L2": rol, "N-L22": x}, 1e-4)
    assert out["test1"]["N-L22"]["forward"][800.0]["W_star"] == 600.0


def test_floor_guard_without_a_valid_level():
    rol = make("R-L2", curve(ROL_CURVE))
    x = make("N-L22", curve(ROL_CURVE))
    out = rule.apply({"R-L2": rol, "N-L22": x}, 0.2)
    assert out["verdicts"]["N-L22"] == "not evaluable"


# ---------------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------------

def good_set():
    rol = make("R-L2", curve(ROL_CURVE))
    return {"R-L2": rol, "Q-L22-S": make("Q-L22-S", curve(ROL_CURVE)),
            "N-L22": make("N-L22", curve(ROL_CURVE)),
            "R-L2-free": make("R-L2-free", curve(ROL_CURVE))}


def test_good_set_is_valid():
    out = rule.apply(good_set(), 1e-4, sigma_rule=SIGMA_RULE)
    assert all(out["valid"].values()), out["validity"]


@pytest.mark.parametrize("arm, damage, needle", [
    ("N-L22", lambda r: r.update(optimiser="tao-bntr"), "optimiser"),
    ("N-L22", lambda r: r.update(riesz="L2"), "riesz"),
    ("N-L22", lambda r: r.update(krylov_max_it=20), "krylov_max_it"),
    ("N-L22", lambda r: r.update(hessian_choice="gn"), "hessian_choice"),
    ("N-L22", lambda r: r.update(initial_radius=0.2000001), "initial_radius"),
    ("N-L22", lambda r: r["prior"].update(L=0.2207), "prior sigma"),
    ("Q-L22-S", lambda r: r["prior"].update(sigma=rule.SIGMA), "prior sigma"),
    ("N-L22", lambda r: r["prior"]["wall_treatment"].update(operator_bc="none"), "operator_bc"),
    ("N-L22", lambda r: r["prior"]["wall_treatment"].update(first_guess_walls=False),
     "first_guess_walls"),
    ("N-L22", lambda r: r["prior"]["wall_treatment"].update(wall_nodes_top=64), "wall_nodes"),
    ("R-L2-free", lambda r: r["prior"]["wall_treatment"].update(bounds="pinned"), "bounds"),
    ("N-L22", lambda r: r["weights"].update(alpha_d=1e-3), "objective weights"),
    ("N-L22", lambda r: r.update(initial_guess="average"), "initial_guess"),
    ("N-L22", lambda r: r.update(window=10), "window"),
    ("N-L22", lambda r: r.update(work_budget_requested=600.0), "work_budget_requested"),
    ("N-L22", lambda r: r.update(max_it=500), "max_it"),
    ("N-L22", lambda r: r.update(gradient_rtol=0.0), "gradient_rtol"),
    ("N-L22", lambda r: r.update(checkpoint="/x/reference-state.h5"), "checkpoint"),
    ("N-L22", lambda r: r["tao_options"].pop("tao_bnk_imax"), "tao_bnk_imax"),
    ("Q-L22-S", lambda r: r["tao_options"].update(tao_bnk_pmax=None), "tao_bnk_pmax"),
    ("Q-L22-S", lambda r: r["tao_options"].update(tao_bqnk_mat_lmvm_hist_size="5"),
     "hist_size"),
    ("Q-L22-S", lambda r: r["tao_options"].update(tao_bqnk_mat_type="lmvmsr1"),
     "tao_bqnk_mat_type"),
    ("N-L22", lambda r: r["tao_options"].update(tao_bnk_ksp_rtol="0.1"), "outside the arm"),
    ("R-L2", lambda r: r.update(tao_options={"tao_bnk_imax": "0"}), "ROL arm"),
    ("N-L22", lambda r: r.update(recording_errors=["tao_view: boom"]), "recording error"),
    ("N-L22", lambda r: r["iterations"][0].update(control_error=E0 * (1 + 1e-9)), "row 0"),
    ("N-L22", lambda r: r["iterations"][0].update(J=J0 * (1 + 1e-8)), "row 0"),
    ("N-L22", lambda r: r.update(provenance={"commit": None, "demo_files": {"x": "1"}}),
     "provenance"),
])
def test_each_validity_item_fails_when_broken(arm, damage, needle):
    records = good_set()
    damage(records[arm])
    out = rule.apply(records, 1e-4, sigma_rule=SIGMA_RULE)
    assert not out["valid"][arm]
    assert any(needle in m for m in out["validity"][arm]), out["validity"][arm]
    assert out["verdicts"].get(arm, "no verdict").startswith("no verdict") or arm == "R-L2"


def test_q_sigma_arm_needs_the_rule_sigma():
    with pytest.raises(rule.RuleError):
        rule.apply(good_set(), 1e-4, sigma_rule=None)


def test_a_failed_check_makes_the_arm_invalid():
    out = rule.apply(good_set(), 1e-4, sigma_rule=SIGMA_RULE,
                     checks={"N-L22": ["KSP maximum iterations 20, planned 100"]})
    assert not out["valid"]["N-L22"]
    assert out["verdicts"]["N-L22"].startswith("no verdict")


def test_an_invalid_reference_gives_no_verdict():
    records = good_set()
    records["R-L2"]["window"] = 10
    out = rule.apply(records, 1e-4, sigma_rule=SIGMA_RULE)
    assert out["verdicts"]["N-L22"].startswith("no verdict")


def test_dry_run_skips_validity():
    records = good_set()
    records["N-L22"]["window"] = 10
    out = rule.apply(records, 1e-4, sigma_rule=SIGMA_RULE, dry_run=True)
    assert all(out["valid"].values())


def test_unknown_or_missing_arms_are_refused():
    with pytest.raises(rule.RuleError):
        rule.apply({"N-L22": make("N-L22", curve(ROL_CURVE))}, 1e-4)
    with pytest.raises(rule.RuleError):
        rule.apply({"R-L2": make("R-L2", curve(ROL_CURVE)),
                    "T-N": make("N-L22", curve(ROL_CURVE))}, 1e-4)


# ---------------------------------------------------------------------------------
# The cylinder set
# ---------------------------------------------------------------------------------

def test_cylinder_set_families():
    rol = make("R-L2", curve(ROL_CURVE))
    records = {
        "R-L2": rol,
        # N: N-L22 reaches 0.01 first; N-L0 is faster than ROL as well.
        "N-L22": make("N-L22", curve([0.03, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004, 0.003])),
        "N-L0": make("N-L0", curve([0.04, 0.02, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004])),
        # Q: faster early only, so the family does not go.
        "Q-L22": make("Q-L22", curve([0.04, 0.009, 0.03, 0.03, 0.04, 0.04, 0.04, 0.04])),
        # G: faster late.
        "G-L22": make("G-L22", curve([0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.009, 0.008])),
        "R-A22": make("R-A22", curve([0.03, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004, 0.002])),
    }
    out = rule.apply(records, 1e-4)
    families = out["cylinder"]["families"]
    assert families["N"]["best"] == "N-L22" and families["N"]["goes"]
    assert families["Q"]["verdict"] == "faster early only" and not families["Q"]["goes"]
    assert families["G"]["verdict"] == "faster late" and families["G"]["goes"]
    # R-A22 is the fastest run but never goes to the cylinder.
    assert out["cylinder"]["runs"] == ["R-L2", "N-L22", "G-L22"]


def test_family_tie_break_by_e_at_800():
    rol = make("R-L2", curve(ROL_CURVE))
    a = make("N-L22", curve([0.03, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004, 0.004]))
    b = make("N-L0", curve([0.03, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004, 0.003]))
    out = rule.apply({"R-L2": rol, "N-L22": a, "N-L0": b}, 1e-4)
    assert out["ranking"]["W_hi"]["N-L22"][0.01] == out["ranking"]["W_hi"]["N-L0"][0.01]
    assert out["cylinder"]["families"]["N"]["best"] == "N-L0"


def test_no_family_qualifies():
    rol = make("R-L2", curve(ROL_CURVE))
    out = rule.apply({"R-L2": rol, "N-L22": make("N-L22", curve(ROL_CURVE))}, 1e-4)
    assert out["cylinder"]["runs"] == ["R-L2"]
    assert "report to Sia" in rule.report(out)[-1]


@pytest.mark.parametrize("k20, cap", [
    ([0.2, 0.1, 0.08, 0.06, 0.05, 0.045, 0.04, 0.035], 20),   # tie
    ([0.05, 0.03, 0.02, 0.015, 0.012, 0.01, 0.008, 0.007], 20),  # cap 20 faster
    ([0.4, 0.4, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3], 100),  # cap 20 worse
])
def test_cylinder_krylov_cap(k20, cap):
    rol = make("R-L2", curve(ROL_CURVE))
    out = rule.apply({"R-L2": rol, "N-L22": make("N-L22", curve(ROL_CURVE)),
                      "N-L22-K20": make("N-L22-K20", curve(k20))}, 1e-4)
    assert out["cylinder"]["krylov_cap"]["cap"] == cap


# ---------------------------------------------------------------------------------
# Prices, the command line
# ---------------------------------------------------------------------------------

def test_pooled_and_own_prices():
    records = good_set()
    records["N-L22"]["forward_times"] = [100.0] * 3
    out = rule.apply(records, 1e-4, sigma_rule=SIGMA_RULE)
    assert out["prices"]["forward"] == 50.0
    assert out["own_prices"]["N-L22"]["forward"] == 100.0
    assert out["own_prices"]["N-L22"]["p_G"] == pytest.approx(0.35)


def test_main_writes_the_verdict(tmp_path, capsys):
    paths = []
    for name, record in good_set().items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(record))
        paths += ["--run", f"{name}={path}"]
    floor = tmp_path / "floor.json"
    floor.write_text(json.dumps({"floor_pinned": 2e-9, "floor_free": BOX_FLOOR,
                                 "norm_ic": NORM_IC}))
    sigma = tmp_path / "sigma.json"
    sigma.write_text(json.dumps({"sigma": SIGMA_RULE}))
    checks = tmp_path / "checks.json"
    checks.write_text(json.dumps({"N-L22": {"failures": []}}))
    out = tmp_path / "verdict.json"
    assert rule.main([*paths, "--floor-json", str(floor), "--sigma-json", str(sigma),
                      "--checks", str(checks), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "CYLINDER SET: R-L2" in text
    result = json.loads(out.read_text())
    assert result["E_floor"] == pytest.approx(math.sqrt(2e-9 / NORM_IC))
    assert result["verdicts"]["N-L22"] == "no gain shown"


def test_floor_json_refuses_a_pinned_floor_below_the_free_one(tmp_path):
    floor = tmp_path / "floor.json"
    floor.write_text(json.dumps({"floor_pinned": 1e-10, "floor_free": BOX_FLOOR,
                                 "norm_ic": NORM_IC}))
    with pytest.raises(rule.RuleError):
        rule.read_floor(floor)


# ---------------------------------------------------------------------------------
# Real records: every guard fires and does not fire on real curves
# ---------------------------------------------------------------------------------

def sept(name):
    return json.loads((SEPT / name / f"{name}.json").read_text())


def prior(path):
    return json.loads((PRIOR / path).read_text())


REAL_PRIOR = {"T-ROL": "GN/T-ROL/record.json", "T-N": "GN/T-N/record.json",
              "T-N-R": "GN/T-N-R/record.json", "T-GN-R": "GN/T-GN-R/record.json",
              "Zc18": "V2/Z-c-0.18/tao-bnls-riesz_regularisation.json",
              "Zc22": "V2/Z-c-0.22/tao-bnls-riesz_regularisation.json",
              "S2c": "S2/c/tao-bnls-riesz_regularisation.json"}


def need(path):
    if not path.exists():
        pytest.skip(f"no copy of the box records in {path}")


def all_real():
    need(SEPT)
    need(PRIOR)
    out = {f"S-{d.name}": sept(d.name) for d in sorted(SEPT.iterdir())
           if d.is_dir() and (d / f"{d.name}.json").exists()}
    out.update({name: prior(path) for name, path in REAL_PRIOR.items()})
    return out


def pair_runs(a, b, records):
    """Two real runs priced with the medians of the pair."""
    p = ur.prices([records[a], records[b]])
    return (ur.Run(a, ur.priced_rows(records[a], p), records[a]["stop_reason"]),
            ur.Run(b, ur.priced_rows(records[b], p), records[b]["stop_reason"]))


def test_floor_guard_fires_on_a_real_curve():
    """T-N as reference (E 0.0017 at 600, 9.7e-4 at 800; its J is regularised, which
    does not matter for a test of the mechanism) with E_floor = E(600)/2.5."""
    records = all_real()
    challenger, reference = pair_runs("T-N-R", "T-N", records)
    e600 = ur.value_at(reference.rows, 600.0, "control_error")[0]
    e800 = ur.value_at(reference.rows, 800.0, "control_error")[0]
    e_floor = e600 / 2.5
    assert e800 < ur.FLOOR_GUARD * e_floor <= e600
    out = rule.classes(challenger, reference, e_floor=e_floor)[800.0]
    assert out["W_star"] == 800.0 and out["level"] == 600.0
    assert any("floor guard" in n for n in out["notes"])
    # The same pair with the box floor: no level is replaced.
    out = rule.classes(challenger, reference, e_floor=BOX_E_FLOOR)[800.0]
    assert out["level"] == 800.0


def test_floor_guard_never_fires_on_the_box_records_with_the_box_floor():
    records = all_real()
    assert len(records) == 26
    p = ur.prices(list(records.values()))
    for name, record in records.items():
        run = ur.Run(name, ur.priced_rows(record, p), record["stop_reason"])
        for level in rule.LEVELS:
            if run.end >= level:
                assert ur.guard_valid(run, level, BOX_E_FLOOR), (name, level)


def real_ranking(e_floor):
    records = all_real()
    chosen = {"R-L2": records["S-rol-lbfgs_L2"], "N-L22": records["Zc22"],
              "N-L22-K20": records["Zc18"], "N-L22-R": records["S2c"]}
    return rule.ranking(runs_of(chosen), e_floor), chosen


def test_ladder_guard_on_real_curves():
    rank, _ = real_ranking(0.006)
    assert rank["dropped"] == [0.01, 0.0075]
    rank, _ = real_ranking(BOX_E_FLOOR)
    assert rank["dropped"] == []


def test_ranking_on_real_curves():
    """V2 Z-c at radius 0.18 and 0.22 and S2 (c) at 0.2 (three N-L22 radius variants)
    and the September ROL L2. E_rank is found, and the three Newton runs fall in one
    tie group at every ladder level where the work of the three differs by less than
    1.5 and ROL is not among them."""
    rank, _ = real_ranking(BOX_E_FLOOR)
    # By work 800 two of the four runs reach 0.015, which is half. V2 Z-c 0.18 reaches
    # it only at 842.8, after the budget, and does not count (REVIEW-IMPL finding 1).
    assert rank["E_rank"] == 0.015
    assert rank["order"] == ["N-L22-R", "N-L22", "N-L22-K20", "R-L2"]
    assert rank["late"]["N-L22-K20"][0.015] == pytest.approx(842.82, abs=0.01)
    newton = ("N-L22", "N-L22-K20", "N-L22-R")
    checked = 0
    for level in rank["ladder"]:
        works = [rank["W_hi"][n][level] for n in newton]
        if None in works or max(works) >= rule.TIE * min(works):
            continue
        rol = rank["W_hi"]["R-L2"][level]
        if rol is not None and min(works) <= rol <= max(works):
            continue
        groups = rule.tie_groups_at(rank, level)
        assert any(set(newton) <= set(g) for g in groups), (level, groups)
        checked += 1
    assert checked >= 3


def test_moved_guard_on_real_curves():
    """The work test counts only when the reference moved to 0.95 E_0. September ROL
    Newton without preconditioner under A stays at E_0 up to work 400."""
    records = all_real()
    challenger, reference = pair_runs("S-tao-bnls-riesz_L2", "S-rol-newton-noprec_regularisation",
                                      records)
    out = rule.classes(challenger, reference, e_floor=BOX_E_FLOOR)[400.0]
    assert out["work_test"]["applicable"] is False
    assert any("did not move" in n for n in out["notes"])
    challenger, reference = pair_runs("S-tao-bnls-riesz_L2", "S-rol-lbfgs_L2", records)
    out = rule.classes(challenger, reference, e_floor=BOX_E_FLOOR)[400.0]
    assert out["work_test"]["applicable"] is True


def test_cut_guard_on_a_real_curve():
    records = all_real()
    record = dict(records["S-tao-bnls-riesz_regularisation"])
    full = dict(record)
    p = ur.prices([records["S-rol-lbfgs_L2"], full])
    rows = ur.priced_rows(full, p)
    record["iterations"] = [r for r, priced in zip(record["iterations"], rows)
                            if priced["work"] < 350.0]
    record["stop_reason"] = ""
    for candidate, evaluable in ((record, False), (full, True)):
        challenger = ur.Run("X", ur.priced_rows(candidate, p), candidate["stop_reason"])
        reference = ur.Run("R", ur.priced_rows(records["S-rol-lbfgs_L2"], p),
                           records["S-rol-lbfgs_L2"]["stop_reason"])
        out = rule.classes(challenger, reference, e_floor=BOX_E_FLOOR)[400.0]
        assert (out["class"] != NE) == evaluable
        assert any("restart" in n for n in out["notes"]) != evaluable


def test_reference_stop_guard_on_a_real_curve():
    records = all_real()
    full = records["S-rol-lbfgs_L2"]
    # A challenger that runs past 800, so that the reference alone limits W*.
    challenger = records["T-N-R"]
    p = ur.prices([full, challenger])
    rows = ur.priced_rows(full, p)
    x = ur.Run("X", ur.priced_rows(challenger, p), challenger["stop_reason"])
    ref = ur.Run("R", rows, full["stop_reason"])
    # The budget stop of the full record: W* is the largest level below its end.
    w_full = rule.classes(x, ref, e_floor=BOX_E_FLOOR)[800.0]["W_star"]
    assert w_full == 100.0 * math.floor(ref.end / 100.0)
    stopped = dict(full, stop_reason="ROL status test",
                   iterations=[r for r, priced in zip(full["iterations"], rows)
                               if priced["work"] <= w_full - 80.0])
    ref = ur.Run("R", ur.priced_rows(stopped, p), stopped["stop_reason"])
    assert rule.classes(x, ref, e_floor=BOX_E_FLOOR)[800.0]["W_star"] == w_full - 100.0


def test_rol_spread_flag_on_real_curves():
    records = all_real()
    for second, flag in (("S-rol-lbfgs_regularisation", True), ("S-tao-bqnktr_L2", False)):
        runs = dict(zip((rule.REFERENCE, rule.SECOND_ROL),
                        pair_runs("S-rol-lbfgs_L2", second, records)))
        spread = rule.rol_spread(runs)
        assert spread["flag"] is flag, spread
    out = rule.report(rule.apply({"R-L2": records["S-rol-lbfgs_L2"],
                                  "R-L2-free": records["S-rol-lbfgs_regularisation"]},
                                 BOX_E_FLOOR, dry_run=True))
    assert out[0].startswith("FLAG: the two ROL runs differ")


def test_row_zero_guard_on_real_curves():
    """The pinned misfit-only records of V2 and S2 share one first guess (E equal to
    1e-15, J to 1e-14). T-ROL has free walls, so its first guess keeps the projected
    wall values (E differs); T-N has the same E but a regularised J."""
    records = all_real()
    same = {"R-L2": records["Zc18"], "N-L22": records["Zc22"], "N-L0": records["S2c"]}
    messages = rule.common_messages(same)
    assert not any("row 0" in m for ms in messages.values() for m in ms)
    same.update({"N-L50": records["T-ROL"], "N-L10": records["T-N"]})
    messages = rule.common_messages(same)
    assert any("row 0" in m and "E 0.3938661" in m for m in messages["N-L50"])
    assert any("row 0" in m for m in messages["N-L10"])


REAL_VERDICTS = {
    "faster": ("S-rol-lbfgs_L2", "S-rol-lbfgs_regularisation"),
    "worse": ("S-rol-lbfgs_L2", "S-tao-bnls-riesz_regularisation"),
    "no gain shown": ("S-rol-lbfgs_L2", "S-tao-bqnkls_L2"),
    "faster late": ("S-tao-bntr-riesz_L2", "S-rol-lbfgs_L2"),
    "undecided": ("S-rol-newton_L2", "S-rol-newton-noprec_L2"),
    "faster early only": ("S-tao-bnls-riesz_L2", "S-tao-bntr-riesz_L2"),
    "faster early, worse late": ("S2c", "T-GN-R"),
}


@pytest.mark.parametrize("expected", sorted(REAL_VERDICTS))
def test_verdict_rows_on_real_curves(expected):
    records = all_real()
    a, b = REAL_VERDICTS[expected]
    challenger, reference = pair_runs(a, b, records)
    assert rule.judge(challenger, reference, BOX_E_FLOOR)["verdict"] == expected


def test_september_classes_at_200_match_the_unregularised_rule():
    """The September runs against September ROL L2 at reading level 200: the same
    classes as ``test_unregularised_rule.BOX_CLASSES``."""
    records = all_real()
    import test_unregularised_rule as tu
    for challenger, expected in tu.BOX_CLASSES.items():
        x, ref = pair_runs(f"S-{challenger}", "S-rol-lbfgs_L2", records)
        out = rule.classes(x, ref, e_floor=BOX_E_FLOOR)[200.0]
        assert out["level"] == 200.0
        assert out["work_test"]["class"] == expected[0]
        assert out["ratio_test"]["R"] == pytest.approx(expected[1], abs=0.006)
        assert out["class"] == expected[2]


def test_dry_run_on_the_september_records():
    """Every reading level is evaluable on the September records (budget 600, so the
    reading 800 uses W* = 600)."""
    records = all_real()
    names = {"R-L2": "S-rol-lbfgs_L2", "R-A22": "S-rol-lbfgs_regularisation",
             "Q-L0": "S-tao-bqnkls_L2", "Q-L22": "S-tao-bqnkls_regularisation",
             "N-L0": "S-tao-bnls-riesz_L2", "N-L22": "S-tao-bnls-riesz_regularisation"}
    out = rule.apply({arm: records[n] for arm, n in names.items()}, BOX_E_FLOOR,
                     dry_run=True)
    for arm, t in out["test1"].items():
        for w in rule.READINGS:
            assert t["classes"][w] != NE, (arm, w)
        assert t["forward"][800.0]["W_star"] == 600.0
    assert out["ranking"]["E_rank"] is not None
    assert rule.report(out)
