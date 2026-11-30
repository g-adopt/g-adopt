"""The rule of the Newton run from ROL's final control, fixed before the run.

Usage:
    python rol_start_rule.py --reference rol-lbfgs-L2.json --newton newton-rol-start.json \
        [--json verdict.json]

The question (DECISIONS.md item 25, approved by Sia on 2026-11-30): near the solution,
is full Newton clearly faster than ROL? The run starts TAO BNLS (zero shift, inner
product A, preconditioner F2) from the final control of P-ROL-L2, iteration 208, and
compares its fall of J per unit of work with the rate at which ROL itself was still
falling at the end of its run. The plan is NOTES/team/rol-start/PLAN.md.

Work. Work is counted in forward runs at the pooled prices of the P runs, the prices
of every rule of the cylindrical campaign (``step_test.py``, cylindrical-newton/
RESULT.md): a gradient costs 0.706 forward runs and a full Hessian product 1.373.
The work of an iteration row is ``forward + 0.706 adjoint + 1.373 hessian``.

ROL's late rate. Between iteration 180 (J 0.06325) and iteration 208 (J 0.06195, the
end of the run) of the P-ROL-L2 record,

    r_ROL = (J_180 - J_208) / (W_208 - W_180),

which is 1.3065e-3 over 45.65 work units, 2.862e-5 per work unit. These are the two
points that Sia named (0.0633 at budget work 348, 0.0619 at budget work 401). The
budget axis of the record counts a gradient as one forward run; on it, the same two
points give 2.465e-5.

Newton's rate after its iteration k:

    r_N(k) = (J_208 - J_k) / W_k,

with ``W_k`` the work of row k of the Newton record, counted from the start of the
run. It holds the forward run and the gradient of iteration 0, which ROL had already
paid at its control, and every line-search evaluation.

The ratio ``R(k) = r_N(k) / r_ROL`` is reported for k = 1 and k = 2. The verdict uses
the last Newton iteration of the record with k <= 2 (the run stops after two):

- ``R >= 3``: clearly faster (the factor 3 of the cylindrical rule);
- ``1.5 <= R < 3``: undecided;
- ``R < 1.5``, and a rise of J: not faster.

The same classes are computed again with each record priced at its own measured
cost ratios (median gradient time and median product time over the median forward
time of that record), and the verdict is the lower of the two classes. The call
times at ROL's control differ from those of the first guess (job D: forward 529 s,
gradient 354 s, product 793 s), so a factor 3 that holds only at the pooled prices is
not a clear result.

Also reported, beside the rule: the change of the control error per work unit for
both runs, Newton's rate without its own first forward run and gradient, both rates
in J per hour of wall time, and per Newton iteration J, work, the Krylov record
(products, stop reason, Ritz values), the step, the line search and the actual over
predicted fall of J.

Validity. The Newton record counts only if its first J equals J_208 of P-ROL-L2 to
1e-8 relative (the replay of job D gave 0.06194587200974 against
0.06194587200974127), it names ``rol-lbfgs-L2.control.h5`` of iteration 208 as its
first guess with a node match distance of 0, it ran the settings of the plan (TAO
BNLS with the Riesz preconditioner, full Hessian, zero shift, inner product A, free
rings, preconditioner ``inactive``), and it holds no recording error. A record that
fails gives no verdict.

Caveats, which the plan discusses: ROL's rate comes from a warm run with ten secant
pairs and an adapted trust radius, and it was still falling; Newton pays its own
first gradient; the pooled prices come from runs that spent most of their time far
from ROL's control.

Only the standard library is used, so the script runs anywhere.
"""

import argparse
import json
from statistics import median

from step_test import FORWARD_SECONDS, GRADIENT_PRICE, HESSIAN_PRICE, fall_ratios

# The two rows of P-ROL-L2 that define ROL's late rate, and their J. The record is the
# one of cylindrical-newton/RESULT.md (md5 7ab81e268d8bc0e3b0dce7305991fbbe).
REFERENCE_FIRST_ITERATION = 180
REFERENCE_LAST_ITERATION = 208
REFERENCE_J_FIRST = 0.06325234453929947
REFERENCE_J_LAST = 0.06194587200974127

# The class boundaries of the ratio R = r_N / r_ROL.
CLEARLY_FASTER = 3.0
NOT_FASTER_BELOW = 1.5

# The largest relative difference of J allowed between the first row of the Newton
# record and the last row of P-ROL-L2, and between a reference row and its constant.
START_J_TOLERANCE = 1e-8
REFERENCE_J_TOLERANCE = 1e-12

# The largest node match distance of the saved first guess; 0 for one mesh.
MATCH_TOLERANCE = 1e-10

# The latest Newton iteration that the rule reads.
LAST_RULE_ITERATION = 2

# The classes in order, lowest first.
CLASSES = ("not faster", "undecided", "clearly faster")

# The settings of the plan, as the record of compare.py writes them.
PLAN_SETTINGS = {
    "optimiser": "tao-bnls-riesz",
    "riesz": "regularisation",
    "bnk_shift": "zero",
    "hessian_choice": "full",
}
PLAN_INITIAL_CONTROL = "rol-lbfgs-L2.control.h5"


def load(path):
    """The JSON record of one run."""
    with open(path) as f:
        return json.load(f)


def pooled_prices():
    """``(gradient, product)`` prices in forward runs, the pooled prices of the P runs."""
    return GRADIENT_PRICE, HESSIAN_PRICE


def own_prices(record):
    """``(gradient, product)`` prices of a record from its own measured times.

    Median gradient time and median product time over the median forward time of
    the same record. The product price is None for a record without products.
    """
    f = median(record["forward_times"])
    g = median(record["gradient_times"]) / f
    times = record.get("hessian_times") or []
    return g, (median(times) / f if times else None)


def row_work(row, prices):
    """Work of an iteration row: ``forward + p_G adjoint + p_H hessian``."""
    gradient_price, hessian_price = prices
    work = row["forward"] + gradient_price * row["adjoint"]
    if row.get("hessian"):
        if hessian_price is None:
            raise ValueError("a row with products needs a product price")
        work += hessian_price * row["hessian"]
    return work


def iteration_row(record, k):
    """The row of iteration ``k``, or None."""
    return next((r for r in record["iterations"] if r["iteration"] == k), None)


def relative_difference(a, b):
    """``|a - b| / |b|``."""
    return abs(a - b) / abs(b)


def reference_rate(reference, prices):
    """ROL's late rate between iterations 180 and 208 of P-ROL-L2.

    Args:
        reference: the P-ROL-L2 record.
        prices: ``(gradient, product)`` prices.

    Returns:
        dict with the two J, the two works, ``delta_J``, ``delta_W``, ``rate`` (J
        per work unit), ``control_error_rate`` (change of the control error per
        work unit, negative when it falls) and ``hours`` and ``rate_per_hour`` on
        the record's own clock.

    Raises:
        ValueError: when a row is missing, when iteration 208 is not the last row,
            or when a J differs from its constant (another record).
    """
    first = iteration_row(reference, REFERENCE_FIRST_ITERATION)
    last = iteration_row(reference, REFERENCE_LAST_ITERATION)
    if first is None or last is None:
        raise ValueError("the reference record has no iteration "
                         f"{REFERENCE_FIRST_ITERATION} or {REFERENCE_LAST_ITERATION}")
    if reference["iterations"][-1]["iteration"] != REFERENCE_LAST_ITERATION:
        raise ValueError(f"iteration {REFERENCE_LAST_ITERATION} is not the last row of "
                         "the reference record")
    for row, constant in ((first, REFERENCE_J_FIRST), (last, REFERENCE_J_LAST)):
        if relative_difference(row["J"], constant) > REFERENCE_J_TOLERANCE:
            raise ValueError(f"J of reference iteration {row['iteration']} is "
                             f"{row['J']!r}, not {constant!r}: not the P-ROL-L2 record")
    w_first, w_last = row_work(first, prices), row_work(last, prices)
    delta_j = first["J"] - last["J"]
    delta_w = w_last - w_first
    hours = (last["time"] - first["time"]) / 3600.0
    return {"J_first": first["J"], "J_last": last["J"], "W_first": w_first,
            "W_last": w_last, "delta_J": delta_j, "delta_W": delta_w,
            "rate": delta_j / delta_w,
            "control_error_rate": (last["control_error"] - first["control_error"]) / delta_w,
            "hours": hours, "rate_per_hour": delta_j / hours if hours > 0 else None}


def newton_rate(newton, k, prices):
    """Newton's rate after iteration ``k``, counted from the start of its run.

    Args:
        newton: the Newton record.
        k: the iteration.
        prices: ``(gradient, product)`` prices.

    Returns:
        dict with ``J``, ``W`` (work from the start), ``fall`` (``J_208 - J``),
        ``rate``, ``control_error_rate``, ``rate_after_start`` (the same fall over
        the work after iteration 0, for the caveat) and ``rate_per_hour``; None when
        the record has no row ``k``.
    """
    row, start = iteration_row(newton, k), iteration_row(newton, 0)
    if row is None or start is None:
        return None
    work = row_work(row, prices)
    after_start = work - row_work(start, prices)
    fall = REFERENCE_J_LAST - row["J"]
    hours = row["time"] / 3600.0
    return {"iteration": k, "J": row["J"], "W": work, "fall": fall,
            "rate": fall / work,
            "control_error_rate": (row["control_error"] - start["control_error"]) / work,
            "rate_after_start": fall / after_start if after_start > 0 else None,
            "rate_per_hour": fall / hours if hours > 0 else None}


def classify(ratio):
    """The class of the ratio ``R = r_N / r_ROL``."""
    if ratio is None or ratio < NOT_FASTER_BELOW:
        return "not faster"
    if ratio < CLEARLY_FASTER:
        return "undecided"
    return "clearly faster"


def lower_class(a, b):
    """The lower of two classes."""
    return CLASSES[min(CLASSES.index(a), CLASSES.index(b))]


def validity(newton):
    """Whether the Newton record counts, with the reasons when it does not.

    Returns:
        ``(valid, messages)``.
    """
    messages = []
    start = iteration_row(newton, 0)
    if start is None:
        messages.append("the record has no iteration 0")
    elif relative_difference(start["J"], REFERENCE_J_LAST) > START_J_TOLERANCE:
        messages.append(f"J of iteration 0 is {start['J']!r}, not J_208 = "
                        f"{REFERENCE_J_LAST!r} of P-ROL-L2 (relative difference "
                        f"{relative_difference(start['J'], REFERENCE_J_LAST):.3e})")
    for key, value in PLAN_SETTINGS.items():
        if newton.get(key) != value:
            messages.append(f"{key} is {newton.get(key)!r}, the plan has {value!r}")
    walls = newton.get("wall_treatment") or {}
    if walls.get("bounds") != "free" or walls.get("riesz_pc") != "inactive":
        messages.append(f"rings and preconditioner {walls!r}: the plan has free rings and "
                        "the preconditioner 'inactive' (F2)")
    first_guess = newton.get("initial_control") or {}
    if not str(first_guess.get("path", "")).endswith(PLAN_INITIAL_CONTROL):
        messages.append(f"first guess {first_guess.get('path')!r}, the plan has "
                        f"{PLAN_INITIAL_CONTROL}")
    if first_guess.get("iteration") != REFERENCE_LAST_ITERATION:
        messages.append(f"first guess of iteration {first_guess.get('iteration')!r}, the "
                        f"plan has {REFERENCE_LAST_ITERATION}")
    distance = first_guess.get("match_distance")
    if distance is None or distance > MATCH_TOLERANCE:
        messages.append(f"node match distance of the first guess {distance!r}")
    messages += [f"recording error: {e}" for e in newton.get("recording_errors") or []]
    return not messages, messages


def verdict(reference, newton):
    """The rule: the ratios after iterations 1 and 2 and the class of the last one.

    Returns:
        dict with ``valid`` and ``validity_messages``, the reference rate and the
        Newton rates at both prices, the ratios per iteration, ``rule_iteration``
        (the iteration that the verdict reads, or None), the class at each pricing
        and the final ``verdict``.
    """
    valid, messages = validity(newton)
    out = {"valid": valid, "validity_messages": messages, "pricings": {}}
    k_rule = max((r["iteration"] for r in newton["iterations"]
                  if 1 <= r["iteration"] <= LAST_RULE_ITERATION), default=None)
    out["rule_iteration"] = k_rule
    pricings = {"pooled": (pooled_prices(), pooled_prices())}
    try:
        pricings["own"] = (own_prices(reference), own_prices(newton))
    except (KeyError, ValueError) as error:
        # A Newton record without a forward or gradient time cannot be priced on its
        # own; the verdict then has no second class and the record is not valid.
        out["validity_messages"].append(f"own prices: {type(error).__name__}: {error}")
        out["valid"] = False
    for name, (ref_prices, newton_prices) in pricings.items():
        ref = reference_rate(reference, ref_prices)
        rows = {}
        for k in range(1, LAST_RULE_ITERATION + 1):
            rate = newton_rate(newton, k, newton_prices)
            if rate is None:
                continue
            rate["ratio"] = rate["rate"] / ref["rate"]
            rate["control_error_ratio"] = (rate["control_error_rate"]
                                           / ref["control_error_rate"]
                                           if ref["control_error_rate"] else None)
            rate["class"] = classify(rate["ratio"])
            rows[k] = rate
        out["pricings"][name] = {"reference_prices": ref_prices,
                                 "newton_prices": newton_prices, "reference": ref,
                                 "newton": rows,
                                 "class": rows[k_rule]["class"] if k_rule else None}
    if not out["valid"]:
        out["verdict"] = "no verdict: the Newton record is not valid"
    elif k_rule is None:
        out["verdict"] = ("no verdict: the record holds no Newton iteration; read the "
                          "Slurm state (wall limit or crash)")
    else:
        out["verdict"] = lower_class(out["pricings"]["pooled"]["class"],
                                     out["pricings"]["own"]["class"])
    return out


def iteration_lines(newton):
    """One block per Newton iteration: J, work, measures, Krylov record, step, fall."""
    prices = pooled_prices()
    falls = {k: (actual, predicted, ratio) for k, actual, predicted, ratio
             in fall_ratios(newton)}
    lines = []
    for row in newton["iterations"]:
        k = row["iteration"]
        lines.append(f"iteration {k}: J {row['J']:.10e}, work {row_work(row, prices):.2f} "
                     f"(budget axis {row.get('work', float('nan')):.2f}), forward "
                     f"{row['forward']}, adjoint {row['adjoint']}, products "
                     f"{row.get('hessian', 0)}, control error "
                     f"{row.get('control_error', float('nan')):.6e}, time "
                     f"{row.get('time', float('nan')) / 3600:.2f} h")
        if k == 0:
            continue
        lines.append(f"  line search step {row.get('step_length')}, trust radius after "
                     f"the step {row.get('trust_radius')}")
        for s in row.get("krylov_solves") or []:
            ritz = s.get("ritz_values") or []
            lines.append(
                f"  solve {s.get('solve')}: {s.get('iterations')} products, "
                f"{s.get('reason_name')}, at cap {s.get('at_cap')}, radius "
                f"{s.get('trust_radius')}, step nodal {s.get('step_norm')} metric "
                f"{s.get('step_norm_metric')}, Ritz [{min(ritz) if ritz else float('nan'):.4g}, "
                f"{max(ritz) if ritz else float('nan'):.4g}] ({len(ritz)} values), "
                f"active {s.get('active')}")
            if ritz:
                lines.append("    Ritz values: " + ", ".join(f"{v:.4g}" for v in ritz))
            curvature = s.get("negative_curvature")
            if curvature:
                lines.append(f"    negative curvature: {curvature}")
        if k in falls:
            actual, predicted, ratio = falls[k]
            ratio_text = "n/a" if ratio is None else f"{ratio:.4g}"
            lines.append(f"  fall of J: actual {actual:.4e}, predicted by the model "
                         f"{predicted:.4e}, actual over predicted {ratio_text}")
    return lines


def report(result):
    """The lines of the rule's output."""
    lines = []
    for name, p in result["pricings"].items():
        ref = p["reference"]
        g, h = p["reference_prices"]
        gn, hn = p["newton_prices"]
        lines.append(f"[{name} prices] reference gradient {g:.4f}; Newton gradient "
                     f"{gn:.4f}, product {hn if hn is None else round(hn, 4)}")
        lines.append(f"  r_ROL: J {ref['J_first']:.10e} (iteration "
                     f"{REFERENCE_FIRST_ITERATION}, W {ref['W_first']:.3f}) to "
                     f"{ref['J_last']:.10e} (iteration {REFERENCE_LAST_ITERATION}, W "
                     f"{ref['W_last']:.3f}): {ref['delta_J']:.6e} over {ref['delta_W']:.3f} "
                     f"= {ref['rate']:.6e} per work unit; control error "
                     f"{ref['control_error_rate']:+.6e} per work unit")
        for k, rate in p["newton"].items():
            after = rate["rate_after_start"]
            after_text = "n/a" if after is None else f"{after / ref['rate']:+.4f}"
            ce_ratio = rate["control_error_ratio"]
            ce_text = "n/a" if ce_ratio is None else f"{ce_ratio:+.3f}"
            lines.append(
                f"  Newton iteration {k}: J {rate['J']:.10e}, W {rate['W']:.3f}, fall "
                f"{rate['fall']:+.6e}, r_N {rate['rate']:+.6e}, R = r_N / r_ROL = "
                f"{rate['ratio']:+.4f} ({rate['class']}); control error "
                f"{rate['control_error_rate']:+.6e} per work unit ({ce_text} times "
                f"ROL's); without its first forward run and gradient R = {after_text}")
        lines.append(f"  class at iteration {result['rule_iteration']}: {p['class']}")
    pooled = result["pricings"]["pooled"]
    ref = pooled["reference"]
    if ref["rate_per_hour"]:
        lines.append(f"wall clock (beside the rule): ROL {ref['rate_per_hour']:.6e} J per "
                     f"hour over {ref['hours']:.2f} h")
        for k, rate in pooled["newton"].items():
            if rate["rate_per_hour"]:
                lines.append(f"  Newton iteration {k}: {rate['rate_per_hour']:+.6e} J per "
                             f"hour, {rate['rate_per_hour'] / ref['rate_per_hour']:+.3f} "
                             "times ROL's")
    lines.append(f"valid: {result['valid']}")
    lines += [f"  {m}" for m in result["validity_messages"]]
    lines.append(f"VERDICT: {result['verdict']}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", required=True, help="the P-ROL-L2 record")
    parser.add_argument("--newton", required=True, help="the Newton record of the run")
    parser.add_argument("--json", default=None, help="write the result to this file")
    args = parser.parse_args(argv)
    reference, newton = load(args.reference), load(args.newton)
    print(f"prices: forward {FORWARD_SECONDS} s, gradient {GRADIENT_PRICE}, full product "
          f"{HESSIAN_PRICE} (pooled); classes: R >= {CLEARLY_FASTER} clearly faster, "
          f"R < {NOT_FASTER_BELOW} not faster, between undecided; verdict = lower class "
          "of the pooled and the own prices")
    print("\n".join(iteration_lines(newton)))
    result = verdict(reference, newton)
    print("\n".join(report(result)))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
