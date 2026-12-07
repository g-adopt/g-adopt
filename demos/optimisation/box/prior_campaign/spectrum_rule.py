"""The rule of part 1 of the second box study: from the spectra to the inputs of part 2.

Usage:
    python spectrum_rule.py --spectrum 0=second-L0.json --spectrum 0.1=second-L10.json \
        --spectrum 0.22071129807892717=second-L22.json --spectrum 0.5=second-L50.json \
        [--truth second-T.json] [--full combined-L22.json] [--tol-json gates/tol.json] \
        [--ritz-record G-L22/record.json] [--json beta.json]

The plan is NOTES/team/next-ideas/PLAN.md (revision 2), section 3.5; the review is
REVIEW.md in the same folder (findings 1 to 3) and DECISIONS item 33.

Inputs are the JSON files of ``spectrum.py second``: the Ritz values ``lambda_i`` of
``H_GN v = lambda A_L v`` at the first guess (one file per L), their residuals
``rho_i``, and with ``--truth`` the same at the pinned truth with the bias table.

Rules, in order:

1. ``k_res(L)``: the largest k with ``rho_i <= tol`` for every ``i <= k``. ``tol``
   comes from the gate (``tol.json``, check S1), 0.1 without it (flagged). Only
   ``lambda_1`` to ``lambda_k_res`` count as measured.
2. Readings per L: ``r(tau)``, the number of measured eigenvalues above each tau of
   ``TAUS``, marked as a lower bound when ``lambda_k_res > tau``; the slope of
   ``log10 lambda_i`` against i over the measured ones; ``r_rel``, the number above
   ``lambda_1 / 1e3``, which does not depend on the scale of A.
3. Fixed beta (item 33): ``BETA_FIXED = 1`` for R-B, N-B, G-B and R-L2-B, the weight of
   the T runs; ``beta_c = lambda_20(L22)`` for G-Bc. With ``k_res(L22) < 20``, the last
   measured value, flagged; with no measured value, ``FALLBACK_BETA_C``.
4. Continuation (item 33): ``REGULARISED_STAGES`` stages with
   ``beta_k = lambda_5(L_k) 10^-k``, k = 0..4, then the stage with beta = 0. R-C and G-C
   keep L 0.2207; G-CL has ``CL_LENGTHS``. ``lambda_5`` falls back to
   ``FALLBACK_BETA_0`` (flagged) when fewer than five values are measured.
5. Readings that decide nothing: the bias table ``E_pred(beta)`` of the truth
   spectrum for each prior mean, with ``E_pred(1)`` of the true raw mean against the
   0.00098 of the T runs; the full over Gauss-Newton curvature of curvature of the full Hessian; the Ritz
   values of the first long Gauss-Newton solve of G-L22 beside ``lambda_i(L22)``.

Part 5, item B4a (NOTES/team/next-ideas/PLAN-5.md section 10.2):

    python spectrum_rule.py probe --i-truth probe-I-truth.json \
        [--i-first probe-I-first.json] [--tu-truth probe-TU-truth.json] [--json b4a.json]

``r_1 = RQ_I(v_1) / lambda_1(T)`` at the truth, with ``v_1`` the first Ritz vector of the
free-slip spectrum S-T and ``RQ_I`` the Rayleigh quotient of the imposed model's
Gauss-Newton Hessian (``spectrum.py probe``): "removed" for ``r_1 <= 0.1``, "not
removed" for ``r_1 >= 0.5``, "partly" between. ``r_1`` does not depend on the metric. The
readings: ``RQ_TU(v_i) / lambda_i`` at the truth (the velocity term adds curvature, so
at least 1), i = 1 against i = 2..10, and ``RQ_I(v_i) / lambda_i`` at the first guess.

Only the standard library is used.
"""

import argparse
import json
import math
import sys

L22 = 0.22071129807892717
DEFAULT_TOL = 0.1
TAUS = (1e5, 1e4, 1e3, 1e2, 10.0, 1.0, 0.1)
R_REL_FACTOR = 1e3
BETA_FIXED = 1.0
BETA_C_INDEX = 20
BETA_0_INDEX = 5
REGULARISED_STAGES = 5
STAGE_RATIO = 10.0
CL_LENGTHS = (0.5, L22, 0.1, 0.1, 0.1)
FALLBACK_BETA_C = 10.0
FALLBACK_BETA_0 = 1e3
# E of T-N, T-N-R and T-GN-R at their end (beta = 1, true raw layer average).
T_RUN_E = 0.00098
GUARD_FACTOR = 2.0
# Repeated Ritz values of a CG solve that differ by less than this are one value:
# CG loses orthogonality and repeats converged values.
RITZ_MERGE_RTOL = 1e-9


class RuleError(Exception):
    """An input that the rule must refuse."""


def load(path):
    with open(path) as f:
        return json.load(f)


def resolved_count(rho, tol):
    """The largest k such that ``rho_i <= tol`` for every ``i <= k``."""
    k = 0
    for value in rho:
        if value is None or not value <= tol:
            break
        k += 1
    return k


def measured(spectrum, tol):
    """The measured eigenvalues of one ``spectrum.py second`` output, decreasing."""
    lam = spectrum["eigenvalues"]
    if any(a < b for a, b in zip(lam, lam[1:])):
        raise RuleError("the eigenvalues must be in decreasing order")
    return lam[:resolved_count(spectrum["rho"], tol)]


def counts_above(values, taus=TAUS):
    """``{tau: (count, lower_bound)}`` for the measured values (decreasing)."""
    out = {}
    for tau in taus:
        count = sum(1 for v in values if v > tau)
        out[tau] = (count, bool(values) and values[-1] > tau)
    return out


def decay_slope(values):
    """Least-squares slope of ``log10 lambda_i`` against i; None for fewer than 2."""
    points = [(i + 1, math.log10(v)) for i, v in enumerate(values) if v > 0]
    if len(points) < 2:
        return None
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    return sum((p[0] - mx) * (p[1] - my) for p in points) / sxx


def r_rel(values, factor=R_REL_FACTOR):
    """The number of measured values above ``lambda_1 / factor``."""
    if not values:
        return None
    return sum(1 for v in values if v > values[0] / factor)


def indexed(values, index, fallback):
    """``(value, flag)``: ``lambda_index`` (1-based), or the last value, or the fallback."""
    if len(values) >= index:
        return values[index - 1], None
    if values:
        return values[-1], (f"only {len(values)} measured values; lambda_{len(values)} "
                            f"used in place of lambda_{index}")
    return fallback, f"no measured value; fallback {fallback!r}"


def schedule(beta_0, lengths, stages=REGULARISED_STAGES, ratio=STAGE_RATIO):
    """The regularised stages ``[{beta, L}]``; ``beta_0`` per stage (a list) or one value.

    The stage with beta = 0 follows in the driver; it is not listed here.
    """
    out = []
    for k in range(stages):
        b0 = beta_0[k] if isinstance(beta_0, (list, tuple)) else beta_0
        out.append({"beta": b0 * ratio ** -k, "L": lengths[k]})
    return out


def distinct(values, rtol=RITZ_MERGE_RTOL):
    """Sorted decreasing values with repeats (relative difference below rtol) merged."""
    out = []
    for v in sorted(values, reverse=True):
        if out and abs(out[-1] - v) <= rtol * abs(out[-1]):
            continue
        out.append(v)
    return out


def first_long_solve_ritz(record, minimum=10):
    """The distinct Ritz values of the first Krylov solve with ``minimum`` iterations."""
    for row in record.get("iterations") or []:
        for solve in row.get("krylov_solves") or []:
            if (solve.get("iterations") or 0) >= minimum and solve.get("ritz_values"):
                return {"solve": solve.get("solve"), "iterations": solve["iterations"],
                        "ritz": distinct(solve["ritz_values"])}
    return None


def summarise(spectrum, tol):
    """The readings of rule 2 for one spectrum."""
    values = measured(spectrum, tol)
    counts = counts_above(values)
    return {"k_res": len(values), "measured": values,
            "counts": {repr(t): {"count": c, "lower_bound": b} for t, (c, b) in counts.items()},
            "slope": decay_slope(values), "r_rel": r_rel(values),
            "anisotropy": spectrum.get("anisotropy")}


def bias_reading(truth, tol):
    """Rule 5: the bias table and the guard against the T runs (a reading)."""
    bias = truth.get("bias")
    if not bias:
        return None
    values = measured(truth, tol)
    betas = bias["beta"]
    one = min(range(len(betas)), key=lambda j: abs(betas[j] - 1.0))
    predicted = bias["E_pred"]["true-average-raw"][one]
    inside = bool(values) and values[-1] <= 1.0
    if not inside:
        guard = ("not evaluable: beta = 1 lies below the smallest measured eigenvalue "
                 f"({values[-1] if values else None!r}), so E_pred(1) is an upper estimate")
    elif predicted > GUARD_FACTOR * T_RUN_E or predicted < T_RUN_E / GUARD_FACTOR:
        guard = (f"fires: E_pred(1) of the true raw mean is {predicted:.3g}, the T runs "
                 f"reached {T_RUN_E}")
    else:
        guard = f"holds: E_pred(1) {predicted:.3g} against {T_RUN_E}"
    return {"beta": betas, "E_pred": bias["E_pred"], "E_m0": bias.get("E_m0"),
            "E_pred_at_1": {k: v[one] for k, v in bias["E_pred"].items()},
            "guard": guard}


def apply(spectra, tol=None, truth=None, full=None, ritz_record=None):
    """The whole rule.

    Args:
        spectra: dict by L (float) of ``spectrum.py second`` outputs at the first guess.
        tol: the residual tolerance of the gate, or None for ``DEFAULT_TOL``.
        truth: the output at the truth (L 0.2207), or None.
        full: the ``spectrum.py combine`` output at L 0.2207, or None.
        ritz_record: the G-L22 record of the path study, or None.

    Returns:
        dict, the content of ``beta.json``.
    """
    flags = []
    if tol is None:
        tol = DEFAULT_TOL
        flags.append(f"no tol.json: residual tolerance {DEFAULT_TOL} used")
    for length, spectrum in spectra.items():
        if spectrum.get("point") != "first-guess" or spectrum.get("hessian") != "gn":
            raise RuleError(f"the spectrum at L {length} is not the Gauss-Newton spectrum "
                            "at the first guess")
    summary = {repr(L): summarise(s, tol) for L, s in sorted(spectra.items())}

    def values_at(length):
        spectrum = spectra.get(length)
        return measured(spectrum, tol) if spectrum is not None else []

    beta_c, flag = indexed(values_at(L22), BETA_C_INDEX, FALLBACK_BETA_C)
    if flag:
        flags.append(f"beta_c: {flag}")
    beta_0 = {}
    for length in sorted(set(CL_LENGTHS) | {L22}):
        value, flag = indexed(values_at(length), BETA_0_INDEX, FALLBACK_BETA_0)
        beta_0[repr(length)] = value
        if flag:
            flags.append(f"beta_0 at L {length}: {flag}")
    fixed_l = [L22] * REGULARISED_STAGES
    schedules = {
        "R-C": schedule(beta_0[repr(L22)], fixed_l),
        "G-C": schedule(beta_0[repr(L22)], fixed_l),
        "G-CL": schedule([beta_0[repr(length)] for length in CL_LENGTHS], CL_LENGTHS),
    }
    out = {"tol": tol, "beta_fixed": BETA_FIXED, "beta_c": beta_c,
           "beta_0": beta_0, "schedules": schedules, "flags": flags,
           "spectra": summary, "bias": None, "full": None, "ritz": None}
    if truth is not None:
        if truth.get("point") != "truth":
            raise RuleError("--truth is not a spectrum at the truth")
        out["truth"] = summarise(truth, tol)
        out["bias"] = bias_reading(truth, tol)
    if full is not None:
        k = summary.get(repr(L22), {}).get("k_res", 0)
        out["full"] = {"full_over_gn": full["full_over_gn"][:k],
                       "negative_full_ritz": full["negative_full_ritz"],
                       "full_ritz_top": full["full_ritz"][:10]}
    if ritz_record is not None:
        out["ritz"] = first_long_solve_ritz(ritz_record)
    return out


def report(out):
    lines = [f"residual tolerance {out['tol']}"]
    for flag in out["flags"]:
        lines.append(f"FLAG: {flag}")
    for length, s in out["spectra"].items():
        top = ", ".join(f"{v:.4g}" for v in s["measured"][:8])
        lines.append(f"L {length}: k_res {s['k_res']}, slope {s['slope']}, r_rel {s['r_rel']}; "
                     f"lambda {top}")
        lines.append("   r(tau): " + ", ".join(
            f"{t}: {c['count']}{'+' if c['lower_bound'] else ''}"
            for t, c in s["counts"].items()))
    lines.append(f"beta fixed {out['beta_fixed']} (R-B, N-B, G-B, R-L2-B); beta_c "
                 f"{out['beta_c']:.6g} (G-Bc)")
    for name, stages in out["schedules"].items():
        lines.append(f"{name}: " + ", ".join(f"beta {s['beta']:.4g} L {s['L']:.4g}"
                                             for s in stages) + ", then beta 0")
    if out["bias"]:
        lines.append(f"bias reading: E_pred(1) {out['bias']['E_pred_at_1']}; guard "
                     f"{out['bias']['guard']}")
    if out["full"]:
        lines.append(f"full Hessian: {out['full']['negative_full_ritz']} negative Ritz "
                     f"values; full over Gauss-Newton curvature {out['full']['full_over_gn'][:10]}")
    if out["ritz"]:
        lines.append(f"G-L22 solve {out['ritz']['solve']} Ritz values "
                     f"{[round(v, 4) for v in out['ritz']['ritz'][:10]]}")
    return "\n".join(lines)


PROBE_REMOVED = 0.1
PROBE_NOT_REMOVED = 0.5


def probe_ratios(probe):
    """``RQ(v_i) / lambda_i`` of a probe output against the eigenvalues of its vectors."""
    return [q / lam for q, lam in zip(probe["rayleigh_quotients"],
                                      probe["vectors_eigenvalues"])]


def probe_class(r_1):
    if r_1 <= PROBE_REMOVED:
        return "removed"
    if r_1 >= PROBE_NOT_REMOVED:
        return "not removed"
    return "partly"


def probe_rule(i_truth, i_first=None, tu_truth=None):
    """The B4a rule and readings.

    Raises:
        RuleError: when the I-truth probe is not of model I at the truth with vectors of
        model T at the truth.
    """
    if (i_truth.get("model") != "I" or i_truth.get("point") != "truth"
            or i_truth.get("vectors_model") != "T" or i_truth.get("vectors_point") != "truth"):
        raise RuleError("the I-truth probe must apply model I at the truth to the vectors "
                        "of model T at the truth")
    r = probe_ratios(i_truth)
    out = {"r_1": r[0], "class": probe_class(r[0]), "I_truth_ratios": r,
           "lambda_1_T": i_truth["vectors_eigenvalues"][0]}
    if tu_truth is not None:
        tu = probe_ratios(tu_truth)
        out["TU_truth_ratios"] = tu
        out["TU_first_against_rest"] = (tu[0], min(tu[1:]) if len(tu) > 1 else None,
                                        max(tu[1:]) if len(tu) > 1 else None)
        out["TU_at_least_one"] = all(v >= 1.0 for v in tu)
    if i_first is not None:
        out["I_first_ratios"] = probe_ratios(i_first)
    return out


def probe_report(out):
    lines = [f"B4a: r_1 = RQ_I(v_1) / lambda_1(T) = {out['r_1']:.4g} "
             f"(lambda_1(T) {out['lambda_1_T']:.4g}): {out['class']}"]
    if "TU_truth_ratios" in out:
        first, lo, hi = out["TU_first_against_rest"]
        lines.append(f"TU at the truth: RQ_TU(v_1)/lambda_1 {first:.4g}; i = 2..10 from "
                     f"{lo:.4g} to {hi:.4g}; all at least 1: {out['TU_at_least_one']}")
    if "I_first_ratios" in out:
        lines.append("I at the first guess: RQ_I(v_i)/lambda_i "
                     + ", ".join(f"{v:.3g}" for v in out["I_first_ratios"]))
    return "\n".join(lines)


def probe_main(argv):
    p = argparse.ArgumentParser(description="B4a: the probe rule of part 5")
    p.add_argument("--i-truth", required=True)
    p.add_argument("--i-first", default=None)
    p.add_argument("--tu-truth", default=None)
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    out = probe_rule(load(args.i_truth), load(args.i_first) if args.i_first else None,
                     load(args.tu_truth) if args.tu_truth else None)
    print(probe_report(out))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


def parse_spectrum(text):
    length, sep, path = text.partition("=")
    if not sep:
        raise RuleError(f"--spectrum needs L=PATH, got {text!r}")
    return float(length), path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "probe":
        return probe_main(argv[1:])
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--spectrum", action="append", default=[], metavar="L=PATH")
    p.add_argument("--truth", default=None)
    p.add_argument("--full", default=None)
    p.add_argument("--tol-json", default=None)
    p.add_argument("--ritz-record", default=None)
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    spectra = {}
    for text in args.spectrum:
        length, path = parse_spectrum(text)
        spectra[length] = load(path)
    tol = load(args.tol_json)["tol"] if args.tol_json else None
    out = apply(spectra, tol=tol, truth=load(args.truth) if args.truth else None,
                full=load(args.full) if args.full else None,
                ritz_record=load(args.ritz_record) if args.ritz_record else None)
    print(report(out))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
