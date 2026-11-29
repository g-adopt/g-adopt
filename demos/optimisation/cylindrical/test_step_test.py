"""Tests of the wall-test criterion in ``step_test.py``, on hand-made records.

Run with ``python -m pytest test_step_test.py`` from this directory. Only the
standard library and pytest are needed.
"""

import pytest

import step_test as st


def rol_record():
    """A ROL record: one forward and one gradient per iteration, J falling."""
    js = [0.42, 0.41, 0.39, 0.38, 0.36, 0.345, 0.32, 0.30]
    return {"iterations": [{"iteration": k, "J": j, "forward": k + 1, "adjoint": k + 1,
                            "hessian": 0} for k, j in enumerate(js)]}


def solve(**extra):
    """A Krylov solve record with consistent C7 values (q = 2, Ritz in [1, 5])."""
    base = {"solve": 0, "reason_name": "DIVERGED_MAX_IT", "at_cap": True,
            "iterations": 20, "ritz_values": [1.0, 2.5, 5.0],
            # q = 2 (cg_objective + b.d) / norm^2 = 2 (-0.5 + 1.5) / 1 = 2.
            "cg_objective": -0.5, "rhs_dot_sol": 1.5, "step_norm_metric": 1.0,
            "hessian_product": "gn", "active_fixed": 1024,
            "rhs_dot_iterates": [0.0] + [1.0 + 0.01 * k for k in range(1, 21)]}
    base.update(extra)
    return base


def gn_arm(J1=0.33, step_length=1.0, solve_extra=None, pinned=True, dev=0.0):
    """A one-iteration Gauss-Newton arm with 20 products of 806.2 s (price 1)."""
    record = {
        "gn_hessian_times": [806.2] * 20,
        "iterations": [
            {"iteration": 0, "J": 0.4196, "forward": 1, "adjoint": 1, "hessian": 0,
             "gn_hessian": 0},
            {"iteration": 1, "J": J1, "forward": 3, "adjoint": 2, "hessian": 0,
             "gn_hessian": 20, "step_length": step_length,
             "krylov_solves": [solve(**(solve_extra or {}))]},
        ],
        "gradients": [{"wall_max_dev_bottom": dev, "wall_max_dev_top": 0.0}] * 2,
        "recording_errors": [],
    }
    if pinned:
        record["prior"] = {"wall_treatment": {"bounds": "pinned", "operator_bc": "dirichlet",
                                              "wall_nodes_bottom": 512,
                                              "wall_nodes_top": 512}}
    return record


def test_row_work_prices():
    """forward + 0.706 adjoint + 1.373 hessian + p_GN gn_hessian."""
    row = {"forward": 3, "adjoint": 2, "hessian": 1, "gn_hessian": 20}
    assert st.row_work(row, 1.0) == pytest.approx(3 + 1.412 + 1.373 + 20)


def test_row_work_needs_gn_price():
    with pytest.raises(ValueError):
        st.row_work({"forward": 1, "adjoint": 1, "gn_hessian": 2}, None)


def test_gn_price_is_own_median_over_pooled_forward():
    assert st.gn_price({"gn_hessian_times": [806.2, 1612.4, 806.2]}) == pytest.approx(1.0)
    assert st.gn_price({}) is None


def test_step_measure_interval_and_class_c():
    """W_X = 3 + 1.412 + 20 = 24.412; ROL first at or below 0.33 at iteration 6."""
    m = st.step_measure(gn_arm(J1=0.33), rol_record())
    assert m["W_X"] == pytest.approx(24.412)
    assert m["reference_iteration"] == 6
    assert m["W_R_lo"] == pytest.approx(6 + 0.706 * 6)
    assert m["W_R_hi"] == pytest.approx(7 + 0.706 * 7)
    assert m["S_lo"] == pytest.approx((6 + 0.706 * 6) / 24.412)
    assert m["outcome"] == "C"


def test_step_measure_classes_at_the_boundaries():
    """S_lo exactly 1.0 is A and exactly 0.6 is B (the boundaries belong upward)."""
    ref = {"iterations": [{"iteration": 0, "J": 0.5, "forward": 10, "adjoint": 0},
                          {"iteration": 1, "J": 0.1, "forward": 20, "adjoint": 0}]}
    arm = {"iterations": [{"iteration": 0, "J": 0.4, "forward": 10, "adjoint": 0}]}
    assert st.step_measure(arm, ref)["outcome"] == "A"
    arm6 = {"iterations": [{"iteration": 0, "J": 0.4, "forward": 10 / 0.6, "adjoint": 0}]}
    assert st.step_measure(arm6, ref)["outcome"] == "B"
    arm5 = {"iterations": [{"iteration": 0, "J": 0.4, "forward": 10 / 0.59,
                            "adjoint": 0}]}
    assert st.step_measure(arm5, ref)["outcome"] == "C"


def test_step_measure_reference_never_reaches():
    arm = gn_arm(J1=0.01)
    m = st.step_measure(arm, rol_record())
    assert m["S_lo"] is None and "never" in m["outcome"]


def test_step_measure_at_a_given_iteration():
    """The baseline reading of P-Newton at iteration 4 uses that row, not the last."""
    m = st.step_measure(rol_record(), rol_record(), iteration=4)
    assert m["iteration"] == 4 and m["J_X"] == 0.36


def test_valid_arm():
    valid, messages = st.validity(gn_arm())
    assert valid, messages


def test_c7_violation_below_the_ritz_range():
    """The free GN step had q = 4.49 below the smallest Ritz value 16.26."""
    arm = gn_arm(solve_extra={"ritz_values": [16.26, 54661.0], "cg_objective": -0.0679,
                              "rhs_dot_sol": 0.1358, "step_norm_metric": 0.1739})
    valid, messages = st.validity(arm)
    assert not valid and any("outside the Ritz range" in m for m in messages)


def test_c7_skips_a_solve_on_the_radius():
    arm = gn_arm(solve_extra={"reason_name": "CONVERGED_STEP_LENGTH",
                              "ritz_values": [16.0, 50.0]})
    checked, violations = st.c7_violations(arm)
    assert checked == 0 and not violations


def test_c7_gn_ritz_below_one():
    arm = gn_arm(solve_extra={"ritz_values": [0.99, 2.0, 5.0]})
    _, violations = st.c7_violations(arm)
    assert any("below 1" in v for v in violations)


def test_fall_ratio_below_floor_invalidates():
    """Predicted fall with lambda 1: 1.5 - 0.5 * 2 = 0.5; actual 0.4196 - 0.41 = 0.0096."""
    arm = gn_arm(J1=0.41)
    (it, actual, predicted, ratio), = st.fall_ratios(arm)
    assert predicted == pytest.approx(0.5)
    assert ratio == pytest.approx(0.0096 / 0.5)
    valid, messages = st.validity(arm)
    assert not valid and any("predicted" in m for m in messages)


def test_pinned_violations():
    arm = gn_arm(solve_extra={"active_fixed": 1000}, dev=1e-17)
    messages = st.pinned_violations(arm)
    assert any("active_fixed" in m for m in messages)
    assert any("ring deviation" in m for m in messages)
    assert st.pinned_violations(gn_arm(pinned=False, dev=0.5)) == []


def test_recording_error_invalidates():
    arm = gn_arm()
    arm["recording_errors"] = ["post_solve: boom"]
    assert not st.validity(arm)[0]


def test_cap_rule_keeps_20_when_late_fall_small():
    """Fall at 20 is 0.5 * 1.2 = 0.6, from 15 to 20 is 0.5 * 0.05 = 0.025: 4 percent."""
    cap, budget, _ = st.cap_rule(gn_arm())
    assert (cap, budget) == (20, 350)


def test_cap_rule_raises_to_40_when_late_fall_large():
    iterates = [0.0] + [0.1 * k for k in range(1, 21)]
    cap, budget, reason = st.cap_rule(gn_arm(solve_extra={"rhs_dot_iterates": iterates}))
    assert (cap, budget) == (40, 330), reason


def test_cap_rule_not_at_cap():
    cap, budget, _ = st.cap_rule(gn_arm(solve_extra={"at_cap": False,
                                                     "reason_name": "CONVERGED_RTOL"}))
    assert (cap, budget) == (20, 350)


def test_cap_rule_needs_the_model_values():
    with pytest.raises(ValueError):
        st.cap_rule(gn_arm(solve_extra={"rhs_dot_iterates": []}))
