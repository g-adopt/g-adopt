"""The cause analyses of part 5 that read finished records (PLAN-5.md sections 5, 8, 11).

Usage (standard library):
    python cause_analysis.py b1 --run N-L10=<path-study>/N-L10/record.json ... \
        --reference R-L2=<path-study>/R-L2/record.json [--json b1.json]
    python cause_analysis.py b2 --run Q-L22=... --run Q-L22-S=... [--json b2.json]
    python cause_analysis.py b5 --run G-I=... --run G-L22=... --run R-I=... --run R-L2=... \
        --run N-L10=... [--probe probe-I-truth.json --spectrum S-I-T/second.json]
        [--json b5.json]

The plan is NOTES/team/next-ideas/PLAN-5.md (revision 3); every rule here was fixed there
before this code was applied. All works are the record's own work (the ``work`` field of
each row, the in-run prices): the window bounds of B1 are on row work, and row 0 is at
work 2.

B1, why ROL leads Newton and Gauss-Newton up to work about 200 (section 5.3). For each
iteration k with work in [2, 200]:

- ``rho_full = (J_{k-1} - J_trial) / (-cg)`` at the first trial point of the line search
  (step length 1, the full step to the radius), from ``record["gradients"]`` (the trial
  points of iteration k are the gradient rows with an adjoint count in
  ``(a_{k-1}, a_k]``); the re-evaluation at the old point (J equal to ``J_{k-1}``) that the
  full-Hessian arms record first is skipped; ``cg`` is the ``cg_objective`` of the last
  Krylov solve of the iteration (the model change at the full step);
- the cut fraction: iterations whose accepted step length is below 1;
- the work shares ``W_r`` (the solve ended on the trust radius or on negative curvature)
  and ``W_t`` (on the tolerance or the cap) of the work W of the iterations;
- ``e / e_ROL`` per window [2, 50], (50, 100], (100, 200] with
  ``e = -Delta log J / Delta work`` from the J of the last row at or below each bound.

Causes: (a) "trust region bounds the steps": median ``rho_full >= 0.5``, cut fraction below
1/3 and ``W_r / W >= 2/3``; (m) "the model fails at the radius": the share of iterations
with ``rho_full < 0.5`` is 1/3 or more; (b) "long Krylov solves": ``W_t / W >= 2/3``, not
(m), and e of those iterations below ``e_ROL / 2``; (d) "two sources": none of these.

B2, why BQNKLS stalled (section 8). For every solve with one Krylov iteration the
truncation fraction of the first CG step ``t = 2 (1 + cg / bs)`` (``bs`` the
``rhs_dot_sol`` of the solve); per window [2, 50], (50, 150], (150, 400], (400, 800] the
median t, the median accepted step (step norm times step length), the cut fraction and
the median trust radius. "Stall present" when the median t over the one-iteration solves
with work in [150, end] is below 0.01.

B5, why the imposed velocity helps ROL more than Gauss-Newton (section 11.2). P1:
``r_1 <= 0.1`` (the probe of B4a) and ``lambda_1 / lambda_2`` of S-I-T at most 14.3; P2:
G-I against G-L22, the median Krylov iterations per solve and the Gauss-Newton products
to work 800 both in the ratio [0.75, 1.33]; P3: ``E_R-L2 / E_R-I`` at most 1.25 at work 25
and at least 1.5 at work 100, and the largest Ritz value of N-L10 above 1e6 before work
100. All three: "consistent with (S)"; P1 fails: "(S) not supported"; P1 holds and P2 or
P3 fails: "not decided". The three do not separate (S) from (F); R-D1 does.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cylindrical"))
import unregularised_rule as ur  # noqa: E402

B1_WINDOW = (2.0, 200.0)
B1_E_WINDOWS = ((2.0, 50.0), (50.0, 100.0), (100.0, 200.0))
RHO_GOOD = 0.5
CUT_LIMIT = 1.0 / 3.0
SHARE = 2.0 / 3.0
FAIL_SHARE = 1.0 / 3.0
E_FACTOR = 0.5
# PETSc KSP reasons: on the trust radius, negative curvature (at the boundary); the
# tolerance, the cap.
RADIUS_REASONS = {"CONVERGED_STEP_LENGTH", "CONVERGED_NEG_CURVE"}
TOLERANCE_REASONS = {"CONVERGED_RTOL", "CONVERGED_ATOL", "DIVERGED_MAX_IT", "DIVERGED_ITS"}

B2_WINDOWS = ((2.0, 50.0), (50.0, 150.0), (150.0, 400.0), (400.0, 800.0))
B2_STALL_FROM = 150.0
B2_STALL_T = 0.01

B5_R1 = 0.1
B5_DOMINANCE = 14.3
B5_RATIO = (0.75, 1.33)
B5_P3 = {"early_level": 25.0, "early_max": 1.25, "late_level": 100.0, "late_min": 1.5,
         "ritz": 1e6, "ritz_before": 100.0}

CAUSES = {"a": "trust region bounds the steps", "m": "the model fails at the radius",
          "b": "long Krylov solves", "d": "two sources"}


def load(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------
# B1
# ---------------------------------------------------------------------------------

def iterations(record):
    """One dict per iteration k >= 1: work, first trial J, rho_full, step length, the
    stop reasons of its solves, and the change of J."""
    rows = record["iterations"]
    gradients = record.get("gradients") or []
    out = []
    for k in range(1, len(rows)):
        before, row = rows[k - 1], rows[k]
        trials = [g for g in gradients
                  if before["adjoint"] < g["adjoint"] <= row["adjoint"]
                  and g["J"] != before["J"]]
        solves = row.get("krylov_solves") or []
        cg = solves[-1].get("cg_objective") if solves else None
        trial = trials[0]["J"] if trials else None
        rho = ((before["J"] - trial) / (-cg)) if trial is not None and cg else None
        out.append({"k": k, "work": row["work"], "start_work": before["work"],
                    "J_before": before["J"], "J": row["J"], "J_trial": trial, "cg": cg,
                    "rho_full": rho, "step_length": row.get("step_length"),
                    "reasons": [s.get("reason_name") for s in solves]})
    return out


def j_efficiency(rows, a, b):
    """``e = -(log J(b) - log J(a)) / (b - a)`` with J of the last row at or below each
    bound; None when a bound has no row."""
    ja = ur.value_at(rows, a, "J")[0]
    jb = ur.value_at(rows, b, "J")[0]
    if ja is None or jb is None or ja <= 0 or jb <= 0:
        return None
    return -(math.log(jb) - math.log(ja)) / (b - a)


def b1(record, reference, window=B1_WINDOW):
    """The B1 measures and causes of one record against the ROL reference."""
    lo, hi = window
    its = [i for i in iterations(record) if lo <= i["work"] <= hi]
    rhos = [i["rho_full"] for i in its if i["rho_full"] is not None]
    cuts = [i for i in its if i["step_length"] is not None and i["step_length"] < 1.0]
    work = sum(i["work"] - i["start_work"] for i in its)
    w_r = sum(i["work"] - i["start_work"] for i in its
              if i["reasons"] and i["reasons"][-1] in RADIUS_REASONS)
    tol = [i for i in its if i["reasons"] and i["reasons"][-1] in TOLERANCE_REASONS]
    w_t = sum(i["work"] - i["start_work"] for i in tol)
    rows, ref_rows = record["iterations"], reference["iterations"]
    e_ratio = {}
    for a, b in B1_E_WINDOWS:
        e, e_rol = j_efficiency(rows, a, b), j_efficiency(ref_rows, a, b)
        e_ratio[(a, b)] = e / e_rol if e is not None and e_rol else None
    e_rol = j_efficiency(ref_rows, lo, hi)
    tol_work = sum(i["work"] - i["start_work"] for i in tol)
    tol_fall = sum(-(math.log(i["J"]) - math.log(i["J_before"])) for i in tol)
    e_tol = tol_fall / tol_work if tol_work > 0 else None
    out = {"iterations": len(its), "rho_full": [i["rho_full"] for i in its],
           "median_rho_full": statistics.median(rhos) if rhos else None,
           "failed": sum(1 for r in rhos if r < RHO_GOOD),
           "fail_share": (sum(1 for r in rhos if r < RHO_GOOD) / len(rhos)) if rhos else None,
           "cut_fraction": len(cuts) / len(its) if its else None,
           "W": work, "W_r_share": w_r / work if work else None,
           "W_t_share": w_t / work if work else None, "e_ratio": e_ratio,
           "e_rol": e_rol, "e_tolerance_iterations": e_tol}
    out["causes"] = b1_causes(out)
    return out


def b1_causes(m):
    """The causes (a), (m), (b) that hold, or ["d"]."""
    causes = []
    median, cut, w_r = m["median_rho_full"], m["cut_fraction"], m["W_r_share"]
    if (median is not None and median >= RHO_GOOD and cut is not None and cut < CUT_LIMIT
            and w_r is not None and w_r >= SHARE):
        causes.append("a")
    model_fails = m["fail_share"] is not None and m["fail_share"] >= FAIL_SHARE
    if model_fails:
        causes.append("m")
    if (not model_fails and m["W_t_share"] is not None and m["W_t_share"] >= SHARE
            and m["e_tolerance_iterations"] is not None and m["e_rol"]
            and m["e_tolerance_iterations"] < E_FACTOR * m["e_rol"]):
        causes.append("b")
    return causes or ["d"]


# ---------------------------------------------------------------------------------
# B2
# ---------------------------------------------------------------------------------

def truncation_fraction(cg, bs):
    """``t = 2 (1 + cg / bs)``: the fraction of the first CG step that the radius keeps.

    Along the first CG direction p with the exact preconditioner the model is
    ``q(a) = -a b0 + a^2 b0 / 2`` (``b0 = r^T p``), so the full step is ``a = 1``. A
    step cut to ``a = t`` gives ``bs = r^T (t p) = t b0`` and ``cg = q(t) = -bs + t bs / 2``,
    hence ``t = 2 (1 + cg / bs)``. With the pinned walls the preconditioner is the
    restriction of ``B^-1``, so this is the fraction of the first CG step (PLAN-5 8.2).
    """
    return 2.0 * (1.0 + cg / bs)


def one_iteration_solves(record):
    """``[(work, t, trust radius)]`` of every solve with one Krylov iteration."""
    out = []
    for row in record["iterations"]:
        for s in row.get("krylov_solves") or []:
            if s.get("iterations") == 1 and s.get("rhs_dot_sol"):
                out.append((row["work"], truncation_fraction(s["cg_objective"],
                                                             s["rhs_dot_sol"]),
                            s.get("trust_radius")))
    return out


def _in(work, a, b):
    return (a <= work <= b) if a == B2_WINDOWS[0][0] else (a < work <= b)


def b2(record):
    """Median t, accepted step, cut fraction and radius per window, and the stall."""
    solves = one_iteration_solves(record)
    rows = record["iterations"]
    windows = {}
    for a, b in B2_WINDOWS:
        ts = [t for w, t, _ in solves if _in(w, a, b)]
        radii = [r for w, _, r in solves if _in(w, a, b) and r is not None]
        steps, cut, count = [], 0, 0
        for row in rows[1:]:
            if not _in(row["work"], a, b):
                continue
            count += 1
            length = row.get("step_length")
            norm = [s.get("step_norm") for s in row.get("krylov_solves") or []]
            if length is not None and norm and norm[-1] is not None:
                steps.append(norm[-1] * length)
            if length is not None and length < 1.0:
                cut += 1
        windows[(a, b)] = {"median_t": statistics.median(ts) if ts else None,
                           "solves": len(ts),
                           "median_step": statistics.median(steps) if steps else None,
                           "cut_fraction": cut / count if count else None,
                           "median_radius": statistics.median(radii) if radii else None}
    late = [t for w, t, _ in solves if w >= B2_STALL_FROM]
    median_late = statistics.median(late) if late else None
    stall = None if median_late is None else median_late < B2_STALL_T
    scales = [row.get("j0_scale") for row in rows if row.get("j0_scale") is not None]
    return {"windows": windows, "one_iteration_solves": len(solves),
            "median_t_late": median_late, "stall_present": stall,
            "j0_scales": len(scales)}


# ---------------------------------------------------------------------------------
# B5
# ---------------------------------------------------------------------------------

def b5_p1(probe=None, spectrum=None):
    """``r_1 <= 0.1`` and ``lambda_1 / lambda_2`` of S-I-T at most 14.3; None without
    the inputs."""
    if probe is None or spectrum is None:
        return {"holds": None, "r_1": None, "dominance": None}
    r_1 = probe["rayleigh_quotients"][0] / probe["vectors_eigenvalues"][0]
    lam = spectrum["eigenvalues"]
    dominance = lam[0] / lam[1]
    return {"holds": r_1 <= B5_R1 and dominance <= B5_DOMINANCE, "r_1": r_1,
            "dominance": dominance}


def _solves(record):
    return [s for row in record["iterations"] for s in row.get("krylov_solves") or []]


def b5_p2(g_i, g_l22, level=800.0):
    """Median Krylov iterations per solve and products to work 800, G-I over G-L22."""
    def median_its(record):
        return statistics.median([s["iterations"] for s in _solves(record)])

    def products(record):
        return ur.value_at(record["iterations"], level, "gn_hessian")[0]
    its = median_its(g_i) / median_its(g_l22)
    prods = products(g_i) / products(g_l22)
    lo, hi = B5_RATIO
    return {"holds": lo <= its <= hi and lo <= prods <= hi, "iterations_ratio": its,
            "products_ratio": prods}


def b5_p3(r_l2, r_i, n_l10):
    """The E ratios of R-L2 over R-I at 25 and 100 and the largest early Ritz value of
    N-L10."""
    p = B5_P3

    def ratio(level):
        a = ur.value_at(r_l2["iterations"], level, "control_error")[0]
        b = ur.value_at(r_i["iterations"], level, "control_error")[0]
        return a / b
    early, late = ratio(p["early_level"]), ratio(p["late_level"])
    ritz = [(row["work"], s["ritz_max"]) for row in n_l10["iterations"]
            for s in row.get("krylov_solves") or []
            if row["work"] < p["ritz_before"] and s.get("ritz_max") is not None]
    largest = max(ritz, key=lambda x: x[1]) if ritz else (None, None)
    holds = (early <= p["early_max"] and late >= p["late_min"]
             and largest[1] is not None and largest[1] > p["ritz"])
    return {"holds": holds, "ratio_early": early, "ratio_late": late,
            "largest_ritz": largest[1], "largest_ritz_work": largest[0]}


def b5(records, probe=None, spectrum=None):
    p1 = b5_p1(probe, spectrum)
    p2 = b5_p2(records["G-I"], records["G-L22"])
    p3 = b5_p3(records["R-L2"], records["R-I"], records["N-L10"])
    if p1["holds"] is None:
        answer = "P1 needs the probe and S-I-T"
    elif not p1["holds"]:
        answer = "(S) not supported"
    elif p2["holds"] and p3["holds"]:
        answer = "consistent with (S)"
    else:
        answer = "not decided"
    return {"P1": p1, "P2": p2, "P3": p3, "answer": answer}


# ---------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------

def _fmt(value, spec=".3g"):
    return "-" if value is None else format(value, spec)


def report_b1(results):
    lines = ["B1 (rows with work in [2, 200], record work):"]
    for name, m in results.items():
        e = m["e_ratio"]
        lines.append(
            f"  {name}: {m['iterations']} iterations; rho_full < 0.5 in {m['failed']} "
            f"({_fmt(m['fail_share'])}); median rho_full {_fmt(m['median_rho_full'])}; cut "
            f"{_fmt(m['cut_fraction'])}; W_r/W {_fmt(m['W_r_share'])}, W_t/W "
            f"{_fmt(m['W_t_share'])}; e/e_ROL " + ", ".join(_fmt(v) for v in e.values())
            + "; causes " + ", ".join(f"({c}) {CAUSES[c]}" for c in m["causes"]))
    return "\n".join(lines)


def report_b2(results):
    lines = ["B2 (one-iteration solves, record work):"]
    for name, m in results.items():
        w = m["windows"]
        ts = " / ".join(_fmt(v["median_t"]) for v in w.values())
        lines.append(f"  {name}: median t {ts}"
                     + "; median step " + " / ".join(_fmt(v["median_step"]) for v in w.values())
                     + "; cut " + " / ".join(_fmt(v["cut_fraction"]) for v in w.values())
                     + f"; median radius after 400 {_fmt(w[(400.0, 800.0)]['median_radius'])}"
                     f"; median t over [150, end] {_fmt(m['median_t_late'])}: stall "
                     f"{'present' if m['stall_present'] else 'absent'}")
    return "\n".join(lines)


def report_b5(out):
    p1, p2, p3 = out["P1"], out["P2"], out["P3"]
    return "\n".join([
        f"B5: P1 {p1['holds']} (r_1 {_fmt(p1['r_1'])}, lambda_1/lambda_2 of S-I-T "
        f"{_fmt(p1['dominance'])}); P2 {p2['holds']} (Krylov iterations "
        f"{_fmt(p2['iterations_ratio'])}, products {_fmt(p2['products_ratio'])}); P3 "
        f"{p3['holds']} (E ratio at 25 {_fmt(p3['ratio_early'])}, at 100 "
        f"{_fmt(p3['ratio_late'])}, largest Ritz value of N-L10 before 100 "
        f"{_fmt(p3['largest_ritz'])} at work {_fmt(p3['largest_ritz_work'])})",
        f"B5 answer: {out['answer']}"])


def _json_ready(value):
    if isinstance(value, dict):
        return {(str(k) if not isinstance(k, tuple) else f"{k[0]:g}-{k[1]:g}"): _json_ready(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def parse_runs(items):
    out = {}
    for text in items:
        name, sep, path = text.partition("=")
        if not sep:
            raise SystemExit(f"--run needs NAME=PATH, got {text!r}")
        out[name] = load(path)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("item", choices=("b1", "b2", "b5"))
    p.add_argument("--run", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--reference", default=None, metavar="R-L2=PATH")
    p.add_argument("--probe", default=None)
    p.add_argument("--spectrum", default=None)
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    runs = parse_runs(args.run)
    if args.item == "b1":
        if not args.reference:
            raise SystemExit("b1 needs --reference R-L2=PATH")
        reference = load(args.reference.partition("=")[2])
        out = {name: b1(record, reference) for name, record in runs.items()}
        print(report_b1(out))
    elif args.item == "b2":
        out = {name: b2(record) for name, record in runs.items()}
        print(report_b2(out))
    else:
        out = b5(runs, load(args.probe) if args.probe else None,
                 load(args.spectrum) if args.spectrum else None)
        print(report_b5(out))
    if args.json:
        Path(args.json).write_text(json.dumps(_json_ready(out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
