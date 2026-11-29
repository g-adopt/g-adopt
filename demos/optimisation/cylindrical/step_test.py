"""The criterion of the wall test, fixed before any test record exists.

Usage:
    python step_test.py --reference rol-lbfgs-L2.json --arm newton-c.json \
        [--arm gn-c.json ...] [--baseline gn-solve-s125.json ...] [--cap-rule gn-c.json]

The wall test (NOTES/team/cylindrical-walls/PLAN.md section 5.5) runs short arms at
125 steps with the rings pinned, treatment (c), or with the exact preconditioner on
the inactive set, arm F2, and compares each with P-ROL-L2, the finished ROL run with
free rings and the L2 inner product, over the first work units. This script is that
comparison in code.

Prices. Work is priced in forward runs with the pooled prices of the P runs
(cylindrical-newton/RESULT.md): a gradient costs 0.706 forward runs and a full
Hessian product 1.373. A Gauss-Newton product costs the median of the Gauss-Newton
product times of the arm's own record over the pooled forward median, 806.2 s. The
work of an iteration row is

    W = forward + 0.706 adjoint + 1.373 hessian + p_GN gn_hessian.

The step measure. For an arm X, ``W_X`` is the work of its last iteration and ``J_X``
its J there. In the P-ROL-L2 record, ``W_R,hi`` is the work of the first iteration
with J at or below ``J_X`` and ``W_R,lo`` the work of the iteration before it.
``S_step = W_R / W_X`` is the interval ``[W_R,lo / W_X, W_R,hi / W_X]``, and the class
uses the lower end ``S_lo``:

- ``S_lo >= 1.0``: outcome A, the step keeps pace with ROL from the start;
- ``0.6 <= S_lo < 1.0``: outcome B, better than the free-ring baseline (about 0.4);
- ``S_lo < 0.6``: outcome C, no material change.

An arm that never reaches its J in the ROL record would have ``S_lo`` of the whole
ROL record over ``W_X`` and more; this cannot happen in practice, because ROL ends at
J = 0.062 and the arms stop near work 28. It is reported as such if it happens.

Validity. An arm counts only if every condition of ``validity`` holds: the rings are
pinned in every solve and in every gradient row (treatment (c); the conditions of
``box/prior_campaign/check_pinned.py``), C7 holds on every solve that ends on
``CONVERGED_RTOL`` or at the cap, every step has an actual fall of J of at least 0.1
of the fall that its quadratic model predicts, and the record holds no recording
error. The check of ``taped_objective`` against the P-ROL-L2 record (PLAN.md section
3) is made by a person, because it depends on the image.

The cap rule of the rerun (PLAN.md section 6.2). P-GN-c runs at Krylov cap 20 and
budget 350, unless the Gauss-Newton test solve ends at the cap and its model fall
from product 15 to product 20 is more than 10 percent of its model fall at product
20; then cap 40 and budget 330. The model fall after k products of a CG solve is
``0.5 b . d_k`` (``recording.KrylovRecorder``, ``rhs_dot_iterates``).

Only the standard library is used, so the script runs anywhere.
"""

import argparse
import json
from statistics import median

# The pooled prices of the P runs (cylindrical-newton/RESULT.md): forward median
# 806.2 s, gradient 0.706 forward runs, full product 1.373 forward runs.
FORWARD_SECONDS = 806.2
GRADIENT_PRICE = 0.706
HESSIAN_PRICE = 1.373

# The class boundaries of S_lo, fixed in PLAN.md section 5.5.
CLASS_A = 1.0
CLASS_B = 0.6

# The relative tolerance of C7 and the lower bound of a Gauss-Newton Ritz value.
C7_TOLERANCE = 1e-6
GN_RITZ_FLOOR = 1.0 - 1e-8

# Actual over predicted fall below this makes an arm invalid (gauss-newton/PLAN.md 5.2).
FALL_RATIO_FLOOR = 0.1

# The cap rule: a model fall from product 15 to 20 above this share of the fall at 20.
CAP_RULE_SHARE = 0.1

# Krylov stop reasons of a solve whose last iterate is a CG iterate inside the radius.
CG_ITERATE_REASONS = ("CONVERGED_RTOL", "CONVERGED_ATOL", "DIVERGED_MAX_IT")


def load(path):
    """The JSON record of one run."""
    with open(path) as f:
        return json.load(f)


def gn_price(record):
    """The forward-run price of a Gauss-Newton product of this record, or None.

    The median of its Gauss-Newton product times over the pooled forward median.
    """
    times = record.get("gn_hessian_times") or []
    return median(times) / FORWARD_SECONDS if times else None


def row_work(row, p_gn):
    """The rule work of an iteration row at the pooled prices."""
    work = row["forward"] + GRADIENT_PRICE * row["adjoint"]
    work += HESSIAN_PRICE * (row.get("hessian") or 0)
    if row.get("gn_hessian"):
        if p_gn is None:
            raise ValueError("a row with Gauss-Newton products needs a Gauss-Newton price")
        work += p_gn * row["gn_hessian"]
    return work


def reference_crossing(reference, target):
    """``(W_lo, W_hi, iteration)`` around the first ROL row with J at or below ``target``.

    ``W_lo`` is the work of the row before (0 for the first row). None when no row
    reaches ``target``.
    """
    previous = 0.0
    for row in reference["iterations"]:
        work = row_work(row, None)
        if row["J"] <= target:
            return previous, work, row["iteration"]
        previous = work
    return None


def step_measure(arm, reference, iteration=None):
    """``S_step`` of an arm against the reference at its last (or a given) iteration.

    Returns:
        dict with ``W_X``, ``J_X``, the iteration, ``W_R_lo``, ``W_R_hi``, ``S_lo``,
        ``S_hi``, the class (``A``, ``B`` or ``C``) and the Gauss-Newton price.
    """
    p_gn = gn_price(arm)
    rows = arm["iterations"]
    if iteration is None:
        row = rows[-1]
    else:
        row = next(r for r in rows if r["iteration"] == iteration)
    w_x, j_x = row_work(row, p_gn), row["J"]
    out = {"iteration": row["iteration"], "W_X": w_x, "J_X": j_x, "gn_price": p_gn}
    crossing = reference_crossing(reference, j_x)
    if crossing is None:
        out.update(W_R_lo=None, W_R_hi=None, S_lo=None, S_hi=None,
                   outcome="reference never reaches J_X")
        return out
    w_lo, w_hi, k = crossing
    s_lo, s_hi = w_lo / w_x, w_hi / w_x
    outcome = "A" if s_lo >= CLASS_A else ("B" if s_lo >= CLASS_B else "C")
    out.update(W_R_lo=w_lo, W_R_hi=w_hi, reference_iteration=k, S_lo=s_lo, S_hi=s_hi,
               outcome=outcome)
    return out


def solves_of(record):
    """Every Krylov solve record of a run with the iteration row it belongs to."""
    out = []
    for row in record["iterations"]:
        for solve in row.get("krylov_solves", []) or []:
            out.append((row, solve))
    for solve in record.get("krylov_solves_unassigned", []) or []:
        out.append((None, solve))
    return out


def c7_violations(record):
    """C7: the Rayleigh quotient of each step against the Ritz range of its solve.

    For a solve whose last iterate ``d`` is a CG iterate, ``d^T Q d / d^T A_II d`` lies
    between the smallest and the largest Ritz value of the solve, because CG with
    preconditioner ``P = A_II^-1`` is Lanczos on the pencil ``(Q, A_II)``. The
    quotient is ``q = 2 (cg_objective + rhs_dot_sol) / step_norm_metric^2``: STCG's
    model value is ``0.5 d^T Q d - b . d``. A solve that ends on the radius or on
    negative curvature has a last iterate that is not a CG iterate and is skipped.
    For a Gauss-Newton solve every Ritz value must be at least 1, because the
    product is the metric plus a positive semi-definite part.

    Returns:
        ``(checked, violations)``: the number of solves checked, and a list of
        messages.
    """
    checked, violations = 0, []
    for _, solve in solves_of(record):
        if solve.get("reason_name") not in CG_ITERATE_REASONS:
            continue
        ritz = solve.get("ritz_values") or []
        norm = solve.get("step_norm_metric")
        if not ritz or not norm or solve.get("cg_objective") is None:
            violations.append(f"solve {solve.get('solve')}: values missing for C7")
            continue
        checked += 1
        q = 2.0 * (solve["cg_objective"] + solve["rhs_dot_sol"]) / norm ** 2
        low, high = min(ritz), max(ritz)
        if not (low * (1 - C7_TOLERANCE) <= q <= high * (1 + C7_TOLERANCE)):
            violations.append(f"solve {solve['solve']}: q = {q:.6g} outside the Ritz "
                              f"range [{low:.6g}, {high:.6g}]")
        if solve.get("hessian_product") == "gn" and low < GN_RITZ_FLOOR:
            violations.append(f"solve {solve['solve']}: Gauss-Newton Ritz value "
                              f"{low:.10g} below 1")
    return checked, violations


def fall_ratios(record):
    """Actual over predicted fall of J for every step that has a solve.

    The solves of iteration row k produced the step from iterate k-1 to iterate k,
    and ``step_length`` of row k is the line-search step ``lambda`` along it. With
    ``d`` the solution of the last solve of the row (``b . d = rhs_dot_sol`` and
    ``d^T Q d = 2 (cg_objective + b . d)``), the quadratic model predicts the fall
    ``lambda b . d - 0.5 lambda^2 d^T Q d``.

    Returns:
        list of ``(iteration, actual, predicted, ratio)``.
    """
    rows = record["iterations"]
    out = []
    for previous, row in zip(rows, rows[1:]):
        solves = row.get("krylov_solves") or []
        if not solves or row.get("step_length") is None:
            continue
        s = solves[-1]
        if s.get("cg_objective") is None:
            continue
        lam = row["step_length"]
        dQd = 2.0 * (s["cg_objective"] + s["rhs_dot_sol"])
        predicted = lam * s["rhs_dot_sol"] - 0.5 * lam ** 2 * dQd
        actual = previous["J"] - row["J"]
        out.append((row["iteration"], actual, predicted,
                    actual / predicted if predicted else None))
    return out


def pinned_violations(record):
    """The conditions of ``check_pinned.py`` for an arm with pinned rings.

    Every solve has ``active_fixed`` equal to the ring nodes that the record states,
    and every gradient row has both ring deviations exactly 0.0. An arm with free
    rings returns no violation.
    """
    walls = (record.get("prior") or {}).get("wall_treatment")
    if not walls or walls.get("bounds") != "pinned":
        return []
    expected = walls["wall_nodes_bottom"] + walls["wall_nodes_top"]
    out = []
    for _, s in solves_of(record):
        if s.get("active_fixed") != expected:
            out.append(f"solve {s.get('solve')}: active_fixed {s.get('active_fixed')}, "
                       f"expected {expected}")
    for k, row in enumerate(record["gradients"]):
        dev = max(row.get("wall_max_dev_bottom", 1.0), row.get("wall_max_dev_top", 1.0))
        if dev != 0.0:
            out.append(f"gradient row {k}: ring deviation {dev!r}")
    return out


def validity(record):
    """Whether an arm counts, with the reasons when it does not.

    Returns:
        ``(valid, messages)``.
    """
    messages = []
    messages += pinned_violations(record)
    checked, c7 = c7_violations(record)
    messages += c7
    for iteration, actual, predicted, ratio in fall_ratios(record):
        if ratio is None or ratio < FALL_RATIO_FLOOR:
            messages.append(f"iteration {iteration}: actual fall {actual:.4e} over "
                            f"predicted {predicted:.4e} below {FALL_RATIO_FLOOR}")
    errors = record.get("recording_errors") or []
    messages += [f"recording error: {e}" for e in errors]
    return not messages, messages


def validity_of_smoke(record):
    """The validity conditions that a short smoke can meet: pinning, C7, no error.

    A smoke of two iterations at a Krylov cap of 5 on 2 steps is not a step of the
    test, so the condition on the actual over predicted fall is left out.
    """
    messages = pinned_violations(record) + c7_violations(record)[1]
    messages += [f"recording error: {e}" for e in record.get("recording_errors") or []]
    return not messages, messages


def model_falls(solve):
    """The model fall ``0.5 b . d_k`` after each product k of a solve."""
    return [0.5 * v for v in solve.get("rhs_dot_iterates") or []]


def cap_rule(gn_record):
    """The Krylov cap and budget of P-GN-c from the Gauss-Newton test solve.

    Returns:
        ``(cap, budget, reason)``.
    """
    solves = [s for _, s in solves_of(gn_record) if s.get("hessian_product") == "gn"]
    if not solves:
        raise ValueError("the record holds no Gauss-Newton solve")
    s = solves[0]
    falls = model_falls(s)
    if not s.get("at_cap"):
        return 20, 350, "the solve did not end at the cap"
    if len(falls) <= 20:
        raise ValueError(f"the solve holds {len(falls)} model values, 21 needed")
    late = falls[20] - falls[15]
    share = late / falls[20] if falls[20] else float("inf")
    if share > CAP_RULE_SHARE:
        return 40, 330, (f"model fall from product 15 to 20 is {100 * share:.1f} percent "
                         f"of the fall at 20, above {100 * CAP_RULE_SHARE:.0f}")
    return 20, 350, (f"model fall from product 15 to 20 is {100 * share:.1f} percent of "
                     f"the fall at 20, not above {100 * CAP_RULE_SHARE:.0f}")


def describe_arm(name, record, reference, iteration=None):
    """The lines of the report for one arm."""
    m = step_measure(record, reference, iteration)
    walls = (record.get("prior") or {}).get("wall_treatment") or {"bounds": "free"}
    lines = [f"{name}: rings {walls.get('bounds')}, operator "
             f"{walls.get('operator_bc', 'none')}, preconditioner "
             f"{walls.get('riesz_pc', 'schur')}, first guess with ring values "
             f"{walls.get('first_guess_walls', False)}"]
    price = f", GN price {m['gn_price']:.4f}" if m["gn_price"] else ""
    if m["S_lo"] is None:
        lines.append(f"  iteration {m['iteration']}: W_X {m['W_X']:.2f}, J_X "
                     f"{m['J_X']:.6g}{price}; {m['outcome']}")
    else:
        lines.append(f"  iteration {m['iteration']}: W_X {m['W_X']:.2f}, J_X "
                     f"{m['J_X']:.6g}{price}; ROL at or below it from iteration "
                     f"{m['reference_iteration']}: W_R in [{m['W_R_lo']:.2f}, "
                     f"{m['W_R_hi']:.2f}]; S_step in [{m['S_lo']:.3f}, {m['S_hi']:.3f}]; "
                     f"outcome {m['outcome']}")
    return lines, m


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", default=None, help="the P-ROL-L2 record")
    parser.add_argument("--arm", action="append", default=[], help="a test arm record")
    parser.add_argument("--baseline", action="append", default=[], metavar="RECORD[:IT]",
                        help="a free-ring record for the baseline, optionally at an "
                             "iteration (for example tao-zero.json:4)")
    parser.add_argument("--cap-rule", default=None,
                        help="the Gauss-Newton test record for the cap rule of P-GN-c")
    parser.add_argument("--validity-only", action="store_true",
                        help="check only the validity of each --arm (no reference "
                             "needed); exit status 1 when an arm is not valid. The "
                             "smokes of the gate job use it for C7 and the pinning")
    args = parser.parse_args(argv)
    if args.validity_only:
        all_valid = True
        for path in args.arm:
            record = load(path)
            valid, messages = validity_of_smoke(record)
            checked, _ = c7_violations(record)
            print(f"{path}: valid {valid} (C7 checked on {checked} solves)")
            for msg in messages:
                print(f"    {msg}")
            all_valid &= valid
        return 0 if all_valid else 1
    if args.reference is None:
        parser.error("--reference is needed unless --validity-only is given")
    reference = load(args.reference)
    print(f"prices: forward {FORWARD_SECONDS} s, gradient {GRADIENT_PRICE}, full product "
          f"{HESSIAN_PRICE}; Gauss-Newton product: own median over {FORWARD_SECONDS} s")
    for item in args.baseline:
        path, _, it = item.partition(":")
        lines, _ = describe_arm(f"baseline {path}", load(path), reference,
                                int(it) if it else None)
        print("\n".join(lines))
    for path in args.arm:
        record = load(path)
        lines, _ = describe_arm(f"arm {path}", record, reference)
        print("\n".join(lines))
        valid, messages = validity(record)
        checked, _ = c7_violations(record)
        print(f"  valid: {valid} (C7 checked on {checked} solves)")
        for msg in messages:
            print(f"    {msg}")
        for s in (s for _, s in solves_of(record)):
            falls = model_falls(s)
            at = {k: falls[k] for k in (5, 10, 20) if k < len(falls)}
            ritz = s.get("ritz_values") or []
            print(f"  solve {s.get('solve')}: {s.get('iterations')} products, "
                  f"{s.get('reason_name')}, Ritz [{min(ritz) if ritz else float('nan'):.4g}, "
                  f"{max(ritz) if ritz else float('nan'):.4g}], below 2: "
                  f"{sum(1 for r in ritz if r < 2)}, above 100: "
                  f"{sum(1 for r in ritz if r > 100)}, model fall after 5/10/20: "
                  + ", ".join(f"{k}: {v:.4e}" for k, v in at.items()))
    if args.cap_rule:
        cap, budget, reason = cap_rule(load(args.cap_rule))
        print(f"cap rule of P-GN-c: cap {cap}, budget {budget} ({reason})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
