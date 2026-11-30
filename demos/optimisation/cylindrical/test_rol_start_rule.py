"""Tests of the rule in ``rol_start_rule.py``, on hand-made records.

Run with ``python -m pytest test_rol_start_rule.py`` from this directory. Only the
standard library and pytest are needed. One test also reads the real P-ROL-L2 record
when a copy is on this machine, and is skipped otherwise.
"""

import json
from pathlib import Path

import pytest

import rol_start_rule as rule

# The forward time of the hand-made records. Any value works; the own prices are
# ratios of times.
FORWARD = 800.0

# A copy of the P-ROL-L2 record on reunion (cylindrical-walls/CHECKS.md section 1).
REAL_REFERENCE = Path.home() / "runs/cylindrical-newton/runs-P-b400-n16/rol-lbfgs-L2.json"


def rol_record():
    """A ROL record of 209 rows whose rows 180 and 208 carry the constants of the rule.

    One forward run and one gradient per iteration, one hour per iteration, and a
    control error that falls by 1e-4 per iteration. The times make the own prices
    equal to the pooled prices.
    """
    rows = []
    for k in range(209):
        J = 0.1 - 1e-4 * k
        if k == rule.REFERENCE_FIRST_ITERATION:
            J = rule.REFERENCE_J_FIRST
        if k == rule.REFERENCE_LAST_ITERATION:
            J = rule.REFERENCE_J_LAST
        rows.append({"iteration": k, "J": J, "forward": k + 1, "adjoint": k + 1,
                     "hessian": 0, "control_error": 0.3 - 1e-4 * k, "time": 3600.0 * k})
    return {"iterations": rows, "forward_times": [FORWARD] * 209,
            "gradient_times": [rule.GRADIENT_PRICE * FORWARD] * 208, "hessian_times": []}


def reference_rate_pooled():
    """r_ROL of ``rol_record`` at the pooled prices, by hand."""
    p = rule.GRADIENT_PRICE
    w180 = 181 + p * 181
    w208 = 209 + p * 209
    return (rule.REFERENCE_J_FIRST - rule.REFERENCE_J_LAST) / (w208 - w180)


def newton_work(k):
    """Pooled work of row k of ``newton_record``: one forward run and gradient per
    row, 50 products per Newton iteration."""
    return (1 + k) + rule.GRADIENT_PRICE * (1 + k) + rule.HESSIAN_PRICE * 50 * k


def newton_record(ratios=(3.5, 3.5), product_seconds=None, **changes):
    """A Newton record whose iteration k has the ratio ``ratios[k-1]`` at pooled prices.

    Row 0 is the start at J_208; each Newton iteration adds one forward run, one
    gradient and 50 products. ``product_seconds`` sets the measured product time
    (default: the pooled price times FORWARD, so the own prices equal the pooled).
    """
    r_rol = reference_rate_pooled()
    rows = [{"iteration": 0, "J": rule.REFERENCE_J_LAST, "forward": 1, "adjoint": 1,
             "hessian": 0, "control_error": 0.22191, "time": 1800.0}]
    for k, ratio in enumerate(ratios, start=1):
        w = newton_work(k)
        rows.append({"iteration": k, "J": rule.REFERENCE_J_LAST - ratio * r_rol * w,
                     "forward": 1 + k, "adjoint": 1 + k, "hessian": 50 * k,
                     "control_error": 0.22191 - 1e-3 * k, "time": 1800.0 + 14 * 3600.0 * k,
                     "step_length": 1.0, "trust_radius": 50.6, "krylov_solves": []})
    product = rule.HESSIAN_PRICE * FORWARD if product_seconds is None else product_seconds
    record = {
        "optimiser": "tao-bnls-riesz", "riesz": "regularisation", "bnk_shift": "zero",
        "hessian_choice": "full",
        "wall_treatment": {"bounds": "free", "riesz_pc": "inactive"},
        "initial_control": {"path": "/x/runs-P-b400-n16/rol-lbfgs-L2.control.h5",
                            "iteration": 208, "match_distance": 0.0},
        "recording_errors": [],
        "forward_times": [FORWARD] * 3,
        "gradient_times": [rule.GRADIENT_PRICE * FORWARD] * 3,
        "hessian_times": [product] * 100,
        "iterations": rows,
    }
    record.update(changes)
    return record


def test_reference_rate_by_hand():
    ref = rule.reference_rate(rol_record(), rule.pooled_prices())
    assert ref["rate"] == pytest.approx(reference_rate_pooled(), rel=1e-14)
    assert ref["delta_J"] == pytest.approx(1.3064725295582e-3, rel=1e-12)
    # 28 iterations of -1e-4 control error over the same work.
    assert ref["control_error_rate"] == pytest.approx(
        -28e-4 / (28 * (1 + rule.GRADIENT_PRICE)), rel=1e-10)
    assert ref["hours"] == pytest.approx(28.0)


def test_reference_rate_refuses_another_record():
    record = rol_record()
    record["iterations"][208]["J"] *= 1 + 1e-9
    with pytest.raises(ValueError, match="not the P-ROL-L2 record"):
        rule.reference_rate(record, rule.pooled_prices())


def test_reference_rate_refuses_when_208_is_not_last():
    record = rol_record()
    record["iterations"].append(dict(record["iterations"][-1], iteration=209))
    with pytest.raises(ValueError, match="not the last row"):
        rule.reference_rate(record, rule.pooled_prices())


def test_real_reference_rate():
    """The numbers of PLAN.md section 3, from the real P-ROL-L2 record."""
    if not REAL_REFERENCE.exists():
        pytest.skip(f"no copy of the P-ROL-L2 record at {REAL_REFERENCE}")
    reference = json.loads(REAL_REFERENCE.read_text())
    ref = rule.reference_rate(reference, rule.pooled_prices())
    assert ref["W_first"] == pytest.approx(298.902, abs=1e-9)
    assert ref["W_last"] == pytest.approx(344.552, abs=1e-9)
    assert ref["rate"] == pytest.approx(2.861933252e-5, rel=1e-9)
    assert ref["control_error_rate"] == pytest.approx(-1.29744183e-5, rel=1e-8)
    budget = rule.reference_rate(reference, (1.0, None))
    assert budget["delta_W"] == pytest.approx(53.0)
    assert budget["rate"] == pytest.approx(2.4650425e-5, rel=1e-7)


@pytest.mark.parametrize("ratio, expected", [
    (None, "not faster"), (-0.5, "not faster"), (0.0, "not faster"),
    (1.4999999, "not faster"), (1.5, "undecided"), (2.9999999, "undecided"),
    (3.0, "clearly faster"), (12.0, "clearly faster")])
def test_classify(ratio, expected):
    assert rule.classify(ratio) == expected


def test_lower_class():
    assert rule.lower_class("clearly faster", "undecided") == "undecided"
    assert rule.lower_class("undecided", "not faster") == "not faster"
    assert rule.lower_class("clearly faster", "clearly faster") == "clearly faster"


def test_newton_work_counts_from_the_start():
    rate = rule.newton_rate(newton_record(), 1, rule.pooled_prices())
    assert rate["W"] == pytest.approx(newton_work(1))
    # Without row 0 (one forward run and one gradient) the same fall over less work.
    start = 1 + rule.GRADIENT_PRICE
    assert rate["rate_after_start"] == pytest.approx(rate["fall"] / (newton_work(1) - start))
    assert rate["control_error_rate"] == pytest.approx(-1e-3 / newton_work(1))


def test_clearly_faster_reads_iteration_2():
    result = rule.verdict(rol_record(), newton_record(ratios=(3.5, 3.5)))
    assert result["valid"], result["validity_messages"]
    assert result["rule_iteration"] == 2
    for name in ("pooled", "own"):
        for k in (1, 2):
            assert result["pricings"][name]["newton"][k]["ratio"] == pytest.approx(3.5)
    assert result["verdict"] == "clearly faster"


def test_iteration_2_decides_over_iteration_1():
    result = rule.verdict(rol_record(), newton_record(ratios=(4.0, 2.0)))
    assert result["pricings"]["pooled"]["newton"][1]["class"] == "clearly faster"
    assert result["verdict"] == "undecided"


def test_one_iteration_only():
    result = rule.verdict(rol_record(), newton_record(ratios=(1.0,)))
    assert result["rule_iteration"] == 1
    assert 2 not in result["pricings"]["pooled"]["newton"]
    assert result["verdict"] == "not faster"


def test_rows_after_iteration_2_are_not_read():
    record = newton_record(ratios=(3.5, 3.5, 0.1))
    result = rule.verdict(rol_record(), record)
    assert result["rule_iteration"] == 2
    assert result["verdict"] == "clearly faster"


def test_own_prices_can_lower_the_class():
    # Products that cost 2 forward runs on the Newton node: R = 3.2 at the pooled
    # prices, about 2.2 at its own prices.
    record = newton_record(ratios=(3.2,), product_seconds=2.0 * FORWARD)
    result = rule.verdict(rol_record(), record)
    assert result["pricings"]["pooled"]["class"] == "clearly faster"
    own = result["pricings"]["own"]["newton"][1]
    work_own = 2 + 2 * rule.GRADIENT_PRICE + 2.0 * 50
    assert own["ratio"] == pytest.approx(3.2 * newton_work(1) / work_own, rel=1e-9)
    assert result["pricings"]["own"]["class"] == "undecided"
    assert result["verdict"] == "undecided"


def test_rise_of_J_is_not_faster():
    result = rule.verdict(rol_record(), newton_record(ratios=(-0.2,)))
    assert result["pricings"]["pooled"]["newton"][1]["fall"] < 0
    assert result["verdict"] == "not faster"


def test_no_newton_iteration_gives_no_verdict():
    record = newton_record(ratios=())
    result = rule.verdict(rol_record(), record)
    assert result["rule_iteration"] is None
    assert result["verdict"].startswith("no verdict: the record holds no Newton iteration")


@pytest.mark.parametrize("changes, message", [
    ({"riesz": "L2"}, "riesz"),
    ({"bnk_shift": "metric"}, "bnk_shift"),
    ({"hessian_choice": "gn"}, "hessian_choice"),
    ({"wall_treatment": {"bounds": "free", "riesz_pc": "schur"}}, "preconditioner"),
    ({"initial_control": {}}, "first guess"),
    ({"initial_control": {"path": "/x/rol-lbfgs-L2.control.h5", "iteration": 207,
                          "match_distance": 0.0}}, "iteration 207"),
    ({"initial_control": {"path": "/x/rol-lbfgs-L2.control.h5", "iteration": 208,
                          "match_distance": 1e-3}}, "match distance"),
    ({"recording_errors": ["solve 0: x"]}, "recording error"),
])
def test_invalid_records_give_no_verdict(changes, message):
    result = rule.verdict(rol_record(), newton_record(**changes))
    assert not result["valid"]
    assert any(message in m for m in result["validity_messages"]), result
    assert result["verdict"].startswith("no verdict")


def test_start_J_must_be_J_208():
    record = newton_record()
    record["iterations"][0]["J"] = rule.REFERENCE_J_LAST * (1 + 2e-8)
    valid, messages = rule.validity(record)
    assert not valid and "J of iteration 0" in messages[0]
    record["iterations"][0]["J"] = rule.REFERENCE_J_LAST * (1 + 5e-9)
    assert rule.validity(record)[0]


def test_main_writes_the_verdict(tmp_path, capsys):
    ref, newton = tmp_path / "rol.json", tmp_path / "newton.json"
    ref.write_text(json.dumps(rol_record()))
    newton.write_text(json.dumps(newton_record(ratios=(3.5, 3.5))))
    out = tmp_path / "verdict.json"
    assert rule.main(["--reference", str(ref), "--newton", str(newton),
                      "--json", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "clearly faster"
    assert "VERDICT: clearly faster" in capsys.readouterr().out
