"""Tests of the rule in ``unregularised_rule.py``, on hand-made and on real records.

Run with ``python -m pytest test_unregularised_rule.py`` from this directory. Only the
standard library and pytest are needed. The tests on real records read the P-ROL-L2
record and the unregularised box records of 2026-09 when copies are on this machine,
and are skipped otherwise.

The hand-made records use one forward time, one gradient time and one time for each
product, so the pooled prices and the own prices are the same, and the work of every
row is known by hand: a gradient costs 0.7 forward runs, a full product 1.4 and a
Gauss-Newton product 1.2.
"""

import json
import math
from pathlib import Path

import pytest

import unregularised_rule as rule

FORWARD = 800.0
P_G, P_H, P_GN = 0.7, 1.4, 1.2
BUDGET = "work budget of 300 forward-equivalents spent"

# The work of one ROL row (one forward run and one gradient), of row 0 of every run,
# and of one TAO iteration with 20 products and one line-search evaluation.
ROL_ROW = 1.0 + P_G
NEWTON_IT = 2.0 + 2.0 * P_G + 20 * P_H
GN_IT = 2.0 + 2.0 * P_G + 20 * P_GN

# The control error floor of the 125-step problem (P-ROL-L2 record).
FLOOR = 2.3105805212957925e-05
NORM_IC = 1.625553839868673
E_FLOOR = math.sqrt(FLOOR / NORM_IC)

REAL_ROL = Path.home() / "runs/cylindrical-newton/runs-P-b400-n16/rol-lbfgs-L2.json"
BOX = Path.home() / "runs/box-w80-noreg"
# The Q1 projection floor of the initial misfit of that box state (64 cells, window
# 80), computed on reunion on 2026-11-30 (NOTES/team/unregularised/PLAN.md).
BOX_FLOOR = 9.870896601755222e-10


def settings(name):
    """The record fields of arm ``name`` as compare.py writes them for the plan."""
    out = dict(rule.ARMS[name])
    out.update(rule.TRAJECTORY)
    out["weights"] = dict(rule.WEIGHTS, **rule.METRIC, c_d=0.0, c_s=0.0)
    out["initial_misfit_floor"] = FLOOR
    out["norm_ic"] = NORM_IC
    out["initial_control"] = {"path": "/x/runs-P-b400-n16/rol-lbfgs-L2.control.h5",
                              "iteration": 208, "match_distance": 0.0}
    out["recording_errors"] = []
    if name in rule.TAO_ARMS:
        out.update(initial_radius=50.6, krylov_max_it=20,
                   wall_treatment={"bounds": "free", "riesz_pc": "inactive"})
    return out


def make(name, errors, js=None, stop_reason=BUDGET, **changes):
    """A record of arm ``name`` whose row k has the control error ``errors[k]``.

    Row 0 is the common start (J and E of the plan). ROL rows add one forward run
    and one gradient; TAO rows add two forward runs, two gradients and 20 products
    of the arm's kind. J falls with E unless ``js`` gives it.
    """
    rows = []
    counts = {"forward": 1, "adjoint": 1, "hessian": 0, "gn_hessian": 0}
    for k, error in enumerate(errors):
        if k > 0:
            if name == "U-ROL":
                counts["forward"] += 1
                counts["adjoint"] += 1
            else:
                counts["forward"] += 2
                counts["adjoint"] += 2
                counts["hessian" if name == "U-Newton" else "gn_hessian"] += 20
        J = rule.START_J * error / errors[0] if js is None else js[k]
        rows.append(dict(counts, iteration=k, J=J, control_error=error,
                         time=3600.0 * k))
    rows[0]["J"] = rule.START_J
    rows[0]["control_error"] = rule.START_CONTROL_ERROR
    record = settings(name)
    record.update(iterations=rows, stop_reason=stop_reason,
                  forward_times=[FORWARD] * 5, gradient_times=[P_G * FORWARD] * 5,
                  hessian_times=[P_H * FORWARD] * 5 if name == "U-Newton" else [],
                  gn_hessian_times=[P_GN * FORWARD] * 5 if name == "U-GN" else [])
    record.update(changes)
    return record


def rol_errors(rows=180, rate=8e-5):
    """U-ROL: E falls by ``rate`` per work unit from the start, ``rows`` rows.

    At the default rate U-ROL has moved more than 5 percent by work 150, so the work
    test counts from that level on (review C2).
    """
    return [rule.START_CONTROL_ERROR - rate * ROL_ROW * k for k in range(rows)]


def rol_error_at(level, rows=180, rate=8e-5):
    """E of ``make("U-ROL", rol_errors(rows, rate))`` at its last row at or below ``level``."""
    k = min(int(math.floor(level / ROL_ROW + 1e-12)) - 1, rows - 1)
    return rule.START_CONTROL_ERROR - rate * ROL_ROW * k


def tao_errors(name, crossing, target, rows=12, after=None):
    """A TAO arm whose E falls to just below ``target`` at row ``crossing``.

    Before that row E stays above the target; after it E keeps falling, or follows
    ``after(k)`` when given.
    """
    out = [rule.START_CONTROL_ERROR]
    for k in range(1, rows):
        if k < crossing:
            out.append(target + (crossing - k) * 1e-4)
        elif after is None:
            out.append(target - 1e-5 * (k - crossing + 1))
        else:
            out.append(after(k))
    return out


def run_rule(rol, newton=None, gn=None, chains=None):
    records = {"U-ROL": rol}
    if newton is not None:
        records["U-Newton"] = newton
    if gn is not None:
        records["U-GN"] = gn
    return rule.verdict(records, validity_messages=chains)


# ---------------------------------------------------------------------------------
# Small functions
# ---------------------------------------------------------------------------------

@pytest.mark.parametrize("s_lo, holds, expected", [
    (3.0, True, "works"), (12.0, True, "works"), (3.0, False, "undecided"),
    (2.9999999, True, "undecided"), (1.5, True, "undecided"),
    (1.4999999, True, "no gain shown"), (0.0, False, "no gain shown")])
def test_classify(s_lo, holds, expected):
    assert rule.classify(s_lo, holds) == expected


@pytest.mark.parametrize("reason, kind", [
    (None, "cut"), ("", "cut"), (BUDGET, "budget"), ("TAO converged reason 3", "converged"),
    ("TAO converged reason -6", "other"), ("TAO converged reason -2", "other"),
    ("gradient fell to 1e-06 of its starting value", "converged"),
    ("ROL status test", "other")])
def test_end_kind(reason, kind):
    assert rule.end_kind(reason) == kind


@pytest.mark.parametrize("text, parsed", [
    ("u.json", ("u.json", None)), ("u.json@5400", ("u.json", 5400.0)),
    ("/a/b@c/u.json", ("/a/b@c/u.json", None)), ("u.json@0", ("u.json", 0.0))])
def test_parse_segment(text, parsed):
    assert rule.parse_segment(text) == parsed


def test_parse_segment_refuses_negative_seconds():
    with pytest.raises(rule.RuleError):
        rule.parse_segment("u.json@-1")


def test_prices_pooled_over_the_records():
    p = rule.prices([make("U-ROL", rol_errors(3)), make("U-Newton", [0.2] * 3),
                     make("U-GN", [0.2] * 3)])
    assert p["p_G"] == pytest.approx(P_G)
    assert p["p_H"] == pytest.approx(P_H)
    assert p["p_GN"] == pytest.approx(P_GN)


def test_row_work_by_hand():
    p = rule.prices([make("U-Newton", [0.2] * 3)])
    rows = rule.priced_rows(make("U-Newton", [0.2] * 3), p)
    assert rows[0]["work"] == pytest.approx(ROL_ROW)
    assert rows[2]["work"] == pytest.approx(ROL_ROW + 2 * NEWTON_IT)


# ---------------------------------------------------------------------------------
# The rule on hand-made records
# ---------------------------------------------------------------------------------

def test_valid_records_are_valid():
    target = rol_error_at(300)
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", tao_errors("U-Newton", 3, target)),
                      make("U-GN", tao_errors("U-GN", 3, target)))
    assert all(result["valid"].values()), result["validity"]


def test_works_at_300():
    # Iteration 3 of U-Newton ends at 1.7 + 3 x 31.4 = 95.9: S_lo = 300 / 95.9 = 3.13.
    target = rol_error_at(300)
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", tao_errors("U-Newton", 3, target)))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["W_star"] == 300.0 and r["level"] == 300.0
    assert r["target"] == pytest.approx(target)
    assert r["crossing"][1] == pytest.approx(ROL_ROW + 3 * NEWTON_IT)
    assert r["S"][0] == pytest.approx(300.0 / (ROL_ROW + 3 * NEWTON_IT))
    assert r["hold"] is True
    assert r["class"] == "works"
    assert result["classes"]["U-Newton"] == "works"
    assert result["verdict"].startswith("U-Newton works")


def test_undecided_when_reached_later():
    # Iteration 5 ends at 158.7: S_lo = 1.89.
    target = rol_error_at(300)
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", tao_errors("U-Newton", 5, target)))
    assert result["pooled"]["U-Newton"]["rule"]["class"] == "undecided"
    assert result["verdict"].startswith("no arm works")


def test_no_gain_when_reached_late():
    # Iteration 8 ends at 252.9: S_lo = 1.19.
    target = rol_error_at(300)
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", tao_errors("U-Newton", 8, target, rows=11)))
    assert result["pooled"]["U-Newton"]["rule"]["class"] == "no gain shown"


def test_never_reached():
    result = run_rule(make("U-ROL", rol_errors()), make("U-Newton", [0.2219] * 11))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["S"] == [0.0, 0.0]
    assert r["class"] == "no gain shown" and r["works"] is False


def test_gain_that_does_not_hold():
    # Reached at iteration 2, then E rises above the target by the level.
    target = rol_error_at(300)
    errors = tao_errors("U-Newton", 2, target, after=lambda k: target - 1e-5
                        if k == 2 else target + 1e-3)
    result = run_rule(make("U-ROL", rol_errors()), make("U-Newton", errors))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["S"][0] >= 3.0
    assert r["hold"] is False
    assert r["class"] == "undecided"
    assert any("does not hold" in n for n in r["notes"])


def test_w_star_250_when_rol_ends_below_300():
    # 150 ROL rows end at work 255: W* = 250 with the levels of review C4.
    target = rol_error_at(250, rows=150)
    result = run_rule(make("U-ROL", rol_errors(150)),
                      make("U-Newton", tao_errors("U-Newton", 2, target)))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["W_star"] == 250.0
    assert r["target"] == pytest.approx(target)
    assert r["work_test"]["class"] == "works"     # 250 / 64.5 = 3.88
    assert r["class"] == "works"


def test_levels_of_50():
    assert rule.LEVELS == (100.0, 150.0, 200.0, 250.0, 300.0)
    # 100 ROL rows end at work 170: W* = 150.
    result = run_rule(make("U-ROL", rol_errors(100)),
                      make("U-Newton", tao_errors("U-Newton", 2, rol_error_at(150, 100))))
    assert result["pooled"]["U-Newton"]["rule"]["W_star"] == 150.0


def test_w_star_limited_by_a_budget_stop_of_the_challenger():
    # U-Newton stops on its budget after 7 iterations at 221.5: W* = 200.
    target = rol_error_at(200)
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", tao_errors("U-Newton", 2, target, rows=8)))
    assert result["pooled"]["U-Newton"]["rule"]["W_star"] == 200.0


def test_converged_challenger_covers_the_level():
    # TAO converged after 4 iterations without reaching ROL: S = 0 at W* = 300.
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", [0.2219] * 5, stop_reason="TAO converged reason 3"))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["W_star"] == 300.0
    assert r["class"] == "no gain shown"


def test_converged_reference_keeps_its_last_value():
    # ROL converges at work 153 and covers 300 with its last E.
    target = rol_error_at(300, rows=90)
    result = run_rule(make("U-ROL", rol_errors(90),
                           stop_reason="gradient fell to 1e-06 of its starting value"),
                      make("U-Newton", tao_errors("U-Newton", 3, target)))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["W_star"] == 300.0
    assert r["target"] == pytest.approx(target)


def test_reference_that_stopped_without_converging_lowers_w_star():
    # ROL's own status test after 150 rows (work 255): its value at 300 is unknown.
    target = rol_error_at(250, rows=150)
    result = run_rule(make("U-ROL", rol_errors(150), stop_reason="ROL status test"),
                      make("U-Newton", tao_errors("U-Newton", 2, target)))
    assert result["pooled"]["U-Newton"]["rule"]["W_star"] == 250.0


def test_challenger_that_failed_covers_the_level():
    # TAO stopped on a failure (negative reason) after 4 iterations: S = 0 at 300.
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", [0.2219] * 5, stop_reason="TAO converged reason -6"))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["W_star"] == 300.0 and r["class"] == "no gain shown"


def test_cut_reference_lowers_w_star():
    target = rol_error_at(250, rows=150)
    result = run_rule(make("U-ROL", rol_errors(150), stop_reason=None),
                      make("U-Newton", tao_errors("U-Newton", 2, target)))
    assert result["pooled"]["U-Newton"]["rule"]["W_star"] == 250.0


def test_cut_challenger_that_reached_the_target_is_not_evaluable():
    # Cut after iteration 4 (127.3), reached at iteration 2 (64.5) and far below ROL:
    # not "works" before the restart (review C3).
    target = rol_error_at(300)
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", tao_errors("U-Newton", 2, target, rows=5,
                                                  after=lambda k: target / 3),
                           stop_reason=None))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["W_star"] == 300.0
    assert r["class"] == rule.NOT_EVALUABLE and r["works"] is None
    assert r["work_test"]["class"] == r["ratio_test"]["class"] == rule.NOT_EVALUABLE
    assert any("restart the arm" in n for n in r["notes"])
    assert result["verdict"].startswith("no arm works")


@pytest.mark.parametrize("rows", [3, 6, 8])
def test_cut_challenger_that_did_not_reach(rows):
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", [0.2219] * rows, stop_reason=None))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["S_bound"] == pytest.approx(300.0 / (ROL_ROW + (rows - 1) * NEWTON_IT))
    assert r["class"] == rule.NOT_EVALUABLE and r["works"] is None


def test_cut_challenger_past_the_level_is_evaluated():
    # Cut after iteration 11 (347.1), beyond W* = 300: the rule reads it as usual.
    target = rol_error_at(300)
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", tao_errors("U-Newton", 3, target), stop_reason=None))
    assert result["pooled"]["U-Newton"]["rule"]["class"] == "works"


# ---------------------------------------------------------------------------------
# The ratio test (review C1) and the moved reference (review C2)
# ---------------------------------------------------------------------------------

@pytest.mark.parametrize("ratio, expected", [
    (None, rule.NOT_EVALUABLE), (0.4, "no gain shown"), (1.4999999, "no gain shown"),
    (1.5, "undecided"), (1.9999999, "undecided"), (2.0, "works"), (4.0, "works")])
def test_classify_ratio(ratio, expected):
    assert rule.classify_ratio(ratio) == expected


@pytest.mark.parametrize("a, b, expected", [
    ("works", "no gain shown", "works"), ("undecided", "no gain shown", "undecided"),
    (rule.NOT_EVALUABLE, "undecided", "undecided"),
    ("no gain shown", rule.NOT_EVALUABLE, "no gain shown"),
    (rule.NOT_EVALUABLE, rule.NOT_EVALUABLE, rule.NOT_EVALUABLE)])
def test_higher_class(a, b, expected):
    assert rule.higher_class(a, b) == expected


def test_better_works_when_the_work_test_does_not():
    # Reached late (iteration 5, S_lo 1.89: undecided by work), but at 300 U-Newton
    # has 2.5 times less error than U-ROL: works by the ratio test.
    target = rol_error_at(300)
    errors = tao_errors("U-Newton", 5, target, after=lambda k: target / 2.5)
    rol = make("U-ROL", rol_errors())
    newton = make("U-Newton", errors)
    result = run_rule(rol, newton)
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["work_test"]["class"] == "undecided"
    assert r["ratio_test"]["R"] == pytest.approx(2.5)
    assert r["ratio_test"]["class"] == "works"
    assert r["class"] == "works"
    lines = rule.report({"U-ROL": rol, "U-Newton": newton}, result)
    assert any("work test:" in line for line in lines)
    assert any("ratio test:" in line for line in lines)
    assert any("the two tests differ" in line for line in lines)


def test_ratio_test_undecided():
    target = rol_error_at(300)
    errors = tao_errors("U-Newton", 8, target, rows=11, after=lambda k: target / 1.7)
    result = run_rule(make("U-ROL", rol_errors()), make("U-Newton", errors))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["work_test"]["class"] == "no gain shown"
    assert r["ratio_test"]["class"] == "undecided"
    assert r["class"] == "undecided"


def adversarial(rol_errors_list, newton_errors_list):
    """The rule on the review's synthetic cases (REVIEW.md, change C2)."""
    return run_rule(make("U-ROL", rol_errors_list), make("U-Newton", newton_errors_list))


def test_review_case_rol_rises():
    # U-ROL's E rises 0.3 % by 300, U-Newton's rises 0.1 %: no win.
    e0 = rule.START_CONTROL_ERROR
    rol = [e0 * (1 + 0.003 * k / 179) for k in range(180)]
    newton = [e0 * (1 + 0.001 * k / 11) for k in range(12)]
    r = adversarial(rol, newton)["pooled"]["U-Newton"]["rule"]
    assert r["work_test"]["applicable"] is False
    assert r["work_test"]["class"] == rule.NOT_EVALUABLE
    assert r["ratio_test"]["R"] == pytest.approx(1.002, abs=1e-3)
    assert r["class"] == "no gain shown" and r["works"] is False


def test_review_case_rol_barely_falls():
    # U-ROL falls 0.008 %, U-Newton 0.03 %: no win.
    e0 = rule.START_CONTROL_ERROR
    rol = [e0 * (1 - 0.00008 * k / 179) for k in range(180)]
    newton = [e0 * (1 - 0.0003 * k / 11) for k in range(12)]
    r = adversarial(rol, newton)["pooled"]["U-Newton"]["rule"]
    assert r["work_test"]["applicable"] is False
    assert r["class"] == "no gain shown"


def test_review_case_rol_falls_then_rises_above_the_start():
    e0 = rule.START_CONTROL_ERROR
    rol = [e0 * (1 - 0.01 * k / 90) if k <= 90 else e0 * (0.99 + 0.0204 * (k - 90) / 89)
           for k in range(180)]
    assert rol[-1] > e0
    newton = [e0 * (1 - 0.003 * k / 11) for k in range(12)]
    r = adversarial(rol, newton)["pooled"]["U-Newton"]["rule"]
    assert r["work_test"]["applicable"] is False
    assert r["class"] == "no gain shown"


def test_work_test_applies_at_exactly_95_percent():
    e0 = rule.START_CONTROL_ERROR
    rol = [e0] + [0.95 * e0] * 179
    newton = tao_errors("U-Newton", 3, 0.95 * e0)
    r = adversarial(rol, newton)["pooled"]["U-Newton"]["rule"]
    assert r["work_test"]["applicable"] is True
    assert r["work_test"]["class"] == "works"


def test_floor_guard_replaces_the_level():
    # U-ROL comes down to 1.5 E_floor before work 300 and is at 2.5 E_floor at 200.
    errors = [rule.START_CONTROL_ERROR] + [
        2.5 * E_FLOOR if ROL_ROW * (k + 1) <= 200 else 1.5 * E_FLOOR for k in range(1, 180)]
    target = 2.5 * E_FLOOR
    result = run_rule(make("U-ROL", errors),
                      make("U-Newton", tao_errors("U-Newton", 2, target)))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["W_star"] == 300.0 and r["level"] == 200.0
    assert any("floor guard" in n for n in r["notes"])
    # The J reading has no guard.
    assert result["pooled"]["U-Newton"]["J"]["level"] == 300.0


def test_floor_guard_with_no_valid_level():
    errors = [rule.START_CONTROL_ERROR] + [1.9 * E_FLOOR] * 179
    result = run_rule(make("U-ROL", errors), make("U-Newton", [0.2219] * 11))
    r = result["pooled"]["U-Newton"]["rule"]
    assert r["level"] is None and r["class"] == rule.NOT_EVALUABLE


def test_j_reading_can_differ_and_is_reported():
    # U-Newton wins on E but never reaches ROL's J.
    target = rol_error_at(300)
    errors = tao_errors("U-Newton", 3, target)
    newton = make("U-Newton", errors, js=[rule.START_J] * len(errors))
    rol = make("U-ROL", rol_errors())
    result = run_rule(rol, newton)
    assert result["pooled"]["U-Newton"]["rule"]["class"] == "works"
    assert result["pooled"]["U-Newton"]["J"]["class"] == "no gain shown"
    lines = rule.report({"U-ROL": rol, "U-Newton": newton}, result)
    assert any(line.startswith("NOTE: the J reading") for line in lines)


def test_own_prices_reading_can_differ():
    # The Newton node runs its forward runs and gradients twice as fast as the other
    # nodes and its products at the same speed, so its own product price is 2.8. The
    # pooled forward median stays 800 s (ten of the fifteen times), so the pooled
    # product price stays 1.4.
    target = rol_error_at(300)
    newton = make("U-Newton", tao_errors("U-Newton", 3, target),
                  forward_times=[FORWARD / 2] * 5, gradient_times=[P_G * FORWARD / 2] * 5)
    rol = make("U-ROL", rol_errors())
    gn = make("U-GN", [0.2219] * 11)
    result = run_rule(rol, newton, gn)
    assert result["own_prices"]["U-Newton"]["p_H"] == pytest.approx(2 * P_H)
    assert result["own"]["U-Newton"]["rule"]["class"] != \
        result["pooled"]["U-Newton"]["rule"]["class"]
    lines = rule.report({"U-ROL": rol, "U-Newton": newton, "U-GN": gn}, result)
    assert any(line.startswith("NOTE: the own prices") for line in lines)


def test_gn_against_newton_reading():
    target = rol_error_at(300)
    result = run_rule(make("U-ROL", rol_errors()),
                      make("U-Newton", tao_errors("U-Newton", 5, target)),
                      make("U-GN", tao_errors("U-GN", 2, target)))
    assert result["classes"] == {"U-Newton": "undecided", "U-GN": "works"}
    assert result["pooled"]["U-GN against U-Newton"]["rule"]["crossing"] is not None
    assert result["verdict"].startswith("U-GN works")


# ---------------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------------

def good():
    target = rol_error_at(300)
    return (make("U-ROL", rol_errors()), make("U-Newton", tao_errors("U-Newton", 3, target)),
            make("U-GN", tao_errors("U-GN", 3, target)))


@pytest.mark.parametrize("arm, change, needle", [
    ("U-Newton", lambda r: r["iterations"][0].update(J=rule.START_J * (1 + 1e-7)), "J of row 0"),
    ("U-ROL", lambda r: r["iterations"][0].update(control_error=0.2219), "control error of row 0"),
    ("U-GN", lambda r: r["weights"].update(alpha_d=0.01), "weight alpha_d"),
    ("U-GN", lambda r: r["weights"].update(metric_c_d=0.0019942932282518036), "metric_c_d"),
    ("U-ROL", lambda r: r.update(riesz="regularisation"), "riesz"),
    ("U-ROL", lambda r: r.update(initial_radius=1e-2), "initial_radius"),
    ("U-Newton", lambda r: r.update(hessian_choice="gn"), "hessian_choice"),
    ("U-Newton", lambda r: r.update(bnk_shift="metric"), "bnk_shift"),
    ("U-Newton", lambda r: r.update(wall_treatment={"bounds": "free", "riesz_pc": "schur"}),
     "rings and preconditioner"),
    ("U-GN", lambda r: r.update(initial_control={"path": "/x/tao-zero.control.h5",
                                                 "iteration": 50, "match_distance": 0.0}),
     "first guess"),
    ("U-GN", lambda r: r["initial_control"].update(match_distance=1e-3), "match distance"),
    ("U-ROL", lambda r: r.update(timesteps=5), "timesteps"),
    ("U-Newton", lambda r: r.update(recording_errors=["boom"]), "recording error"),
    ("U-GN", lambda r: r.update(krylov_max_it=40), "same value")])
def test_invalid_records(arm, change, needle):
    records = dict(zip(("U-ROL", "U-Newton", "U-GN"), good()))
    change(records[arm])
    result = rule.verdict(records)
    assert not result["valid"][arm]
    assert any(needle in m for m in result["validity"][arm]), result["validity"][arm]
    assert result["verdict"] == "no verdict: a record is not valid"
    assert result["classes"].get(arm, "no class: a record is not valid").startswith(
        "no class") or arm == "U-ROL"


def test_start_tolerance_accepts_round_off():
    records = dict(zip(("U-ROL", "U-Newton", "U-GN"), good()))
    records["U-Newton"]["iterations"][0]["J"] = rule.START_J * (1 + 5e-9)
    records["U-GN"]["iterations"][0]["control_error"] = rule.START_CONTROL_ERROR * (1 + 1e-14)
    assert all(rule.verdict(records)["valid"].values())


# ---------------------------------------------------------------------------------
# Restarts
# ---------------------------------------------------------------------------------

def split(record, at, lost_seconds):
    """Two segments of a TAO record: cut after row ``at``, restarted from its control."""
    first = dict(record, iterations=record["iterations"][:at + 1], stop_reason=None)
    tail = record["iterations"][at]
    rows = [dict(r) for r in record["iterations"][at:]]
    base = {k: tail[k] for k in ("forward", "adjoint", "hessian", "gn_hessian")}
    for k, row in enumerate(rows):
        for key in base:
            # The restart re-evaluates the control: one forward run and one gradient.
            row[key] = row[key] - base[key] + (1 if key in ("forward", "adjoint") else 0)
        row["iteration"] = k
    second = dict(record, iterations=rows,
                  initial_control={"path": "/s/u-newton.control.h5", "iteration": at,
                                   "match_distance": 0.0})
    return [("/s/u-newton.json", first, lost_seconds), ("/s/u-newton-part2.json", second, None)]


def test_restart_chain_counts_the_lost_time_and_the_new_start():
    target = rol_error_at(300)
    whole = make("U-Newton", tao_errors("U-Newton", 6, target))
    chained, messages = rule.chain(split(whole, 4, 2 * FORWARD))
    assert messages == []
    p = rule.prices([chained])
    rows = rule.priced_rows(chained, p)
    # Row 4 of the first segment, then the restart row: one forward run, one
    # gradient and 2 forward runs of lost time.
    assert rows[4]["work"] == pytest.approx(ROL_ROW + 4 * NEWTON_IT)
    assert rows[5]["work"] == pytest.approx(ROL_ROW + 4 * NEWTON_IT + ROL_ROW + 2.0)
    assert rows[-1]["work"] == pytest.approx(rows[5]["work"] + (len(rows) - 6) * NEWTON_IT)
    assert chained["segments"] == ["/s/u-newton.json", "/s/u-newton-part2.json"]
    records = dict(zip(("U-ROL", "U-Newton", "U-GN"), good()))
    records["U-Newton"] = chained
    result = rule.verdict(records, validity_messages={"U-Newton": messages})
    assert result["valid"]["U-Newton"], result["validity"]["U-Newton"]


@pytest.mark.parametrize("damage, needle", [
    (lambda s: s[0][1].update(stop_reason=BUDGET), "only a cut segment"),
    (lambda s: s.__setitem__(0, (s[0][0], s[0][1], None)), "lost seconds"),
    (lambda s: s[1][1]["initial_control"].update(path="/s/other.control.h5"), "starts from"),
    (lambda s: s[1][1]["initial_control"].update(iteration=3), "iteration"),
    (lambda s: s[1][1]["iterations"][0].update(J=1.0), "starts at J"),
    (lambda s: s[1][1].update(krylov_max_it=40), "krylov_max_it")])
def test_bad_restart_chains(damage, needle):
    whole = make("U-Newton", tao_errors("U-Newton", 6, rol_error_at(300)))
    segments = split(whole, 4, 1600.0)
    segments[1] = (segments[1][0], dict(segments[1][1],
                                        initial_control=dict(segments[1][1]["initial_control"]),
                                        iterations=[dict(r) for r in segments[1][1]["iterations"]]),
                   None)
    damage(segments)
    _, messages = rule.chain(segments)
    assert any(needle in m for m in messages), messages


# ---------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------

def test_main_writes_the_verdict(tmp_path, capsys):
    rol, newton, gn = good()
    paths = {}
    for name, record in (("u-rol", rol), ("u-newton", newton), ("u-gn", gn)):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(record))
    out = tmp_path / "verdict.json"
    assert rule.main(["--rol", str(paths["u-rol"]), "--newton", str(paths["u-newton"]),
                      "--gn", str(paths["u-gn"]), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "VERDICT: U-Newton and U-GN works" in text
    assert json.loads(out.read_text())["classes"] == {"U-Newton": "works", "U-GN": "works"}


# ---------------------------------------------------------------------------------
# Real records: the floor guard and the rule on realistic decay curves
# ---------------------------------------------------------------------------------

def test_floor_guard_on_the_real_rol_curve():
    """P-ROL-L2 never comes near the guard: E / E_floor is 59 at its end."""
    if not REAL_ROL.exists():
        pytest.skip(f"no copy of the P-ROL-L2 record at {REAL_ROL}")
    record = json.loads(REAL_ROL.read_text())
    e_floor = math.sqrt(record["initial_misfit_floor"] / record["norm_ic"])
    assert e_floor == pytest.approx(3.7701608e-3, rel=1e-7)
    run = rule.Run("P-ROL-L2", rule.priced_rows(record, rule.prices([record])),
                   record["stop_reason"])
    for level in rule.LEVELS:
        assert rule.guard_valid(run, level, e_floor)
    assert record["iterations"][-1]["control_error"] / e_floor == pytest.approx(58.86, abs=0.01)
    # ROL's late rate (iterations 180 to 208): 1.3e-5 per work unit. At that rate the
    # guard value 2 E_floor = 7.5e-3 is more than 15000 work units away.
    rows = run.rows
    rate = ((rows[180]["control_error"] - rows[208]["control_error"])
            / (rows[208]["work"] - rows[180]["work"]))
    assert (rows[208]["control_error"] - 2 * e_floor) / rate > 15000


def box_run(name):
    record = json.loads((BOX / name / f"{name}.json").read_text())
    return record


def test_floor_guard_on_the_box_curves():
    """The lowest control errors of the unregularised box runs are 190 to 710 times
    the box floor, so the guard never fires on them."""
    if not BOX.exists():
        pytest.skip(f"no box records in {BOX}")
    e_floor = math.sqrt(BOX_FLOOR / 0.313842216562299)
    records = [box_run(n) for n in ("rol-lbfgs_L2", "tao-bnls-riesz_regularisation",
                                    "tao-bnls-riesz_L2")]
    p = rule.prices(records)
    for record in records:
        run = rule.Run("box", rule.priced_rows(record, p), record["stop_reason"])
        for level in rule.LEVELS:
            assert rule.guard_valid(run, level, e_floor)
        lowest = min(r["control_error"] for r in record["iterations"])
        assert lowest / e_floor > 100


BOX_CLASSES = {
    # challenger: (class by work at 200, R at 200, class at 200, class by work at 300,
    #              R at 300, class at 300); REVIEW.md, change C1, column "class with C1"
    "tao-bnls-riesz_regularisation": ("undecided", 3.17, "works", "undecided", 4.00, "works"),
    "tao-bqnkls_regularisation": ("undecided", 2.40, "works", "works", 2.79, "works"),
    "tao-bqnktr_regularisation": ("undecided", 2.49, "works", "works", 2.82, "works"),
    "tao-bnls-riesz_L2": ("undecided", 1.64, "undecided", "undecided", 1.86, "undecided"),
    "tao-bnls_L2": ("no gain shown", 0.88, "no gain shown", "no gain shown", 1.19,
                    "no gain shown"),
    "tao-bntr-riesz_regularisation": ("no gain shown", 0.73, "no gain shown",
                                      "no gain shown", 1.18, "no gain shown"),
    "rol-lbfgs_regularisation": ("no gain shown", 0.44, "no gain shown", "no gain shown",
                                 0.43, "no gain shown"),
}


@pytest.mark.parametrize("challenger", sorted(BOX_CLASSES))
def test_rule_on_the_box_records(challenger):
    """The rule on real curves: each box run against box ROL (L2), read at 200 and 300.

    The box records start from another first guess and carry no setting of this
    plan, so only the measure part of the rule runs here, with the box floor. The
    three runs that the campaign counted as wins work, at both levels, through the
    ratio test; the work test alone would give "undecided" for box Newton.
    """
    if not BOX.exists():
        pytest.skip(f"no box records in {BOX}")
    e_floor = math.sqrt(BOX_FLOOR / 0.313842216562299)
    records = {"U-ROL": box_run("rol-lbfgs_L2"), "U-Newton": box_run(challenger)}
    p = rule.prices(list(records.values()))
    expected = BOX_CLASSES[challenger]
    for top, (work_class, ratio, cls) in ((200.0, expected[:3]), (300.0, expected[3:])):
        levels = tuple(w for w in rule.LEVELS if w <= top)
        out, _ = rule.apply(records, p, e_floor, levels)
        r = out["U-Newton"]["rule"]
        assert r["level"] == top
        assert r["work_test"]["applicable"] is True
        assert r["work_test"]["class"] == work_class
        assert r["ratio_test"]["R"] == pytest.approx(ratio, abs=0.006)
        assert r["class"] == cls


def test_box_newton_numbers():
    """Box Newton (metric A) at 300: the numbers of PLAN.md section 4.4."""
    if not BOX.exists():
        pytest.skip(f"no box records in {BOX}")
    e_floor = math.sqrt(BOX_FLOOR / 0.313842216562299)
    records = {"U-ROL": box_run("rol-lbfgs_L2"),
               "U-Newton": box_run("tao-bnls-riesz_regularisation")}
    out, _ = rule.apply(records, rule.prices(list(records.values())), e_floor)
    r = out["U-Newton"]["rule"]
    assert r["W_star"] == 300.0
    assert r["target"] == pytest.approx(0.052711633553904354, rel=1e-12)
    assert r["crossing"] == pytest.approx([116.84108093700004, 138.32028083307807], rel=1e-9)
    assert r["S"][0] == pytest.approx(2.168879344324304, rel=1e-9)
    assert r["ratio_at_level"] == pytest.approx(0.052711633553904354 / 0.01316933774700066,
                                                rel=1e-9)
    assert r["class"] == "works"
