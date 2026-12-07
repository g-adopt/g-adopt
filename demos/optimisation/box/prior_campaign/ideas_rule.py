"""The rule of parts 2, 3 and 4 of the second box study. Standard library only.

Usage:
    python ideas_rule.py --part 2 --run R-L2=<path-study>/R-L2/record.json \
        --run R-A22=... --run N-L22-R=... --run G-L22=... \
        --run R-B=part2/R-B/record.json ... --floor-json gates/floor.json \
        --beta-json part1/beta.json [--reading T-GN-R=...] [--checks checks.json] \
        [--json verdict.json]
    python ideas_rule.py --part 3 --run R-L2=... --run G-L22=... --run G-L50=... \
        --run A-5-1=... --run A-5-025=... --run A-1-5=... --floor-json ...
    python ideas_rule.py --part 4 --run R-L2=... --run G-L22=... --run R-TU=... \
        --run R-I=... --run G-TU=... --run G-I=... --floor-json ...

The plan is NOTES/team/next-ideas/PLAN.md (revision 2), sections 4.5, 5.4 and 6.5; the
review is REVIEW.md in the same folder; the decisions are DECISIONS items 32 and 33.

Measures. The control error E against work is the primary measure, the misfit part of
J the secondary one. Work is priced with ``unregularised_rule.prices``: for parts 2 and
3 the medians pooled over all records of the part (new and reused); for part 4 the
medians pooled within each forward model (T, TU, I), because a TU forward run costs
more; the reading with prices pooled over all records follows, and a verdict that
differs is printed as "price-dependent".

Test 1 and the pairs use ``path_rule.judge`` (the two ways to win, the reverse test, the
floor guard and the verdict table of the path study); a pair prints
``path_rule.pair_label``. The class at 200 of an arm of
family G (Gauss-Newton, the anisotropic arms and the continuation arms on
Gauss-Newton) is printed but not read, as in the path study: a Gauss-Newton run has
few rows. The ranking is ``path_rule.ranking``.

Validity. A new record counts only if its settings equal its arm in ``ARMS``, every row
has ``J = misfit_term + prior_term (+ velocity_misfit)`` to 1e-10, its beta (fixed or
per stage) equals ``beta.json``, row 0 has the common E of the path study, it holds no
recording error, and the new records share one code commit. A reused record
(``REUSED``) counts through ``path_rule.validity`` of its path-study arm. The gate
check G0 proves that the new code reproduces the reused records.

Part 2, bias (beta > 0 means that the minimiser is not the truth). The target stays the
truth, so the verdicts stay as computed. For each fixed-beta arm the rule gives
``E_beta``: E of the last row when the run converged by the rows (E and the prior term
each change by less than 1 percent over the last 100 work units, review finding 6; the
T runs T-GN-R, T-N and T-N-R pass, T-ROL does not), else, when beta is at or above the
smallest measured eigenvalue at the truth,
``E_pred(beta)`` from the bias reading of part 1 (marked as predicted); below that
eigenvalue ``E_pred`` is an upper estimate (REVIEW-RESULT-1.md finding 4) and is printed
as such; else unknown. A class at a reading level W carries the note "bias-limited" when
a converged or predicted ``E_beta >= E_R-L2(W) / 2``: the arm cannot pass the ratio test
at W even when it converges. An upper estimate gives no note.

Lateral error (DECISIONS item 34). Every record from item 34 on holds, per row, the
error of the lateral anomaly ``control_error_lateral``. The rule prints it beside E at
the reading levels and at the last row, with the classes of ``path_rule.judge`` for the
pairs and against R-L2 where both records hold it per row, and the value of the saved
final control from ``lateral_error.py`` (``--lateral-json``). It is a reading: the
verdicts stay on E. R-C-T and G-C-T (the true initial layer average as prior mean) pair
with R-C and G-C (the effect of the mean) and with R-A22 and G-L22; the T runs are their
fixed-beta readings. The continuation arms end at beta = 0; the rule prints E at the end of each
stage.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cylindrical"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unregularised_rule as ur  # noqa: E402
import path_rule as pr  # noqa: E402
import stage_rule  # noqa: E402

SIGMA, L22 = pr.SIGMA, pr.L22
E0 = 0.3938628339258161
ROW_TOLERANCE = 1e-10
CONVERGED_CHANGE = 0.01
CONVERGED_WINDOW = 100.0
BIAS_FACTOR = 2.0
BETA_FIXED = 1.0

REUSED = ("R-L2", "R-A22", "N-L22-R", "G-L22", "G-L50")


def _arm(part, family, optimiser, radius, cap, length=L22, hessian=None, tao=None,
         reg=None, length_h=None, length_v=None, surface="free", alpha_u=0.0,
         partner=None):
    """The settings of one new arm, as ``inverse.py`` writes them into the record."""
    return {"part": part, "family": family, "optimiser": optimiser,
            "riesz": "regularisation", "sigma": SIGMA, "L": length, "L_h": length_h,
            "L_v": length_v, "initial_radius": radius, "krylov_max_it": cap,
            "hessian_choice": hessian,
            "tao_options": None if tao is None else dict(tao, tao_bnk_ksp_max_it=cap),
            "reg": reg, "surface": surface, "alpha_u": alpha_u, "partner": partner}


def _fixed(beta, reg_L=None, mean="observed-average"):
    return {"beta": beta, "reg_L": reg_L, "schedule": None, "mean": mean}


def _staged(name, mean="observed-average"):
    return {"beta": None, "reg_L": None, "schedule": name, "mean": mean}


N_OPT = pr.N_OPTIONS
ARMS = {
    # Part 2: the term in J (DECISIONS item 33).
    "R-B": _arm(2, "R", "rol-lbfgs", 0.1, 20, reg=_fixed(BETA_FIXED), partner="R-A22"),
    "N-B": _arm(2, "N", "tao-bnls-riesz", 12.8, 100, hessian="full", tao=N_OPT,
                reg=_fixed(BETA_FIXED), partner="N-L22-R"),
    "G-B": _arm(2, "G", "tao-bnls-riesz", 12.8, 100, hessian="gn", tao=N_OPT,
                reg=_fixed(BETA_FIXED), partner="G-L22"),
    "G-Bc": _arm(2, "G", "tao-bnls-riesz", 12.8, 100, hessian="gn", tao=N_OPT,
                 reg=_fixed("beta_c"), partner="G-L22"),
    "R-C": _arm(2, "R", "rol-lbfgs", 0.1, 20, reg=_staged("R-C"), partner="R-A22"),
    "G-C": _arm(2, "G", "tao-bnls-riesz", 12.8, 100, hessian="gn", tao=N_OPT,
                reg=_staged("G-C"), partner="G-L22"),
    "G-CL": _arm(2, "G", "tao-bnls-riesz", 12.8, 100, length=0.5, hessian="gn", tao=N_OPT,
                 reg=_staged("G-CL"), partner="G-C"),
    "R-L2-B": _arm(2, "R", "rol-lbfgs", pr.R_L2_RADIUS, 20, length=0.0,
                   reg=_fixed(BETA_FIXED, reg_L=L22), partner="R-L2"),
    # DECISIONS item 34: the continuations with the true initial layer average.
    "R-C-T": _arm(2, "R", "rol-lbfgs", 0.1, 20, reg=_staged("R-C", mean="true-average"),
                  partner="R-C"),
    "G-C-T": _arm(2, "G", "tao-bnls-riesz", 12.8, 100, hessian="gn", tao=N_OPT,
                  reg=_staged("G-C", mean="true-average"), partner="G-C"),
    # Part 3: anisotropic A, the G-L22 settings (review R6).
    "A-5-1": _arm(3, "G", "tao-bnls-riesz", 12.8, 100, length=None, hessian="gn",
                  tao=N_OPT, length_h=0.5, length_v=0.1, partner="G-L22"),
    "A-5-025": _arm(3, "G", "tao-bnls-riesz", 12.8, 100, length=None, hessian="gn",
                    tao=N_OPT, length_h=0.5, length_v=0.025, partner="G-L50"),
    "A-1-5": _arm(3, "G", "tao-bnls-riesz", 12.8, 100, length=None, hessian="gn",
                  tao=N_OPT, length_h=0.1, length_v=0.5, partner="G-L22"),
    # Part 4: surface velocities.
    "R-TU": _arm(4, "R", "rol-lbfgs", pr.R_L2_RADIUS, 20, length=0.0, alpha_u=0.1,
                 partner="R-L2"),
    "R-I": _arm(4, "R", "rol-lbfgs", pr.R_L2_RADIUS, 20, length=0.0, surface="imposed",
                partner="R-L2"),
    "G-TU": _arm(4, "G", "tao-bnls-riesz", 12.8, 100, hessian="gn", tao=N_OPT,
                 alpha_u=0.1, partner="G-L22"),
    "G-I": _arm(4, "G", "tao-bnls-riesz", 12.8, 100, hessian="gn", tao=N_OPT,
                surface="imposed", partner="G-L22"),
}

PARTS = {
    2: {"new": ("R-B", "N-B", "G-B", "G-Bc", "R-C", "G-C", "G-CL", "R-L2-B", "R-C-T",
                "G-C-T"),
        "reused": ("R-L2", "R-A22", "N-L22-R", "G-L22")},
    3: {"new": ("A-5-1", "A-5-025", "A-1-5"), "reused": ("R-L2", "G-L22", "G-L50")},
    4: {"new": ("R-TU", "R-I", "G-TU", "G-I"), "reused": ("R-L2", "G-L22")},
}

# The fixed pairs, (first, second, kind), each read in both directions.
PAIRS = {
    2: (("R-B", "R-A22", "term in J"), ("N-B", "N-L22-R", "term in J"),
        ("G-B", "G-L22", "term in J"), ("G-Bc", "G-L22", "term in J"),
        ("R-C", "R-A22", "term in J"), ("G-C", "G-L22", "term in J"),
        ("R-L2-B", "R-L2", "term in J"),
        ("G-C", "G-B", "continuation"), ("R-C", "R-B", "continuation"),
        ("G-CL", "G-C", "L in the schedule"), ("G-B", "G-Bc", "beta"),
        ("G-B", "N-B", "method"), ("G-B", "R-B", "method"), ("G-C", "R-C", "method"),
        ("R-L2-B", "R-B", "inner product"),
        ("R-C-T", "R-C", "prior mean"), ("G-C-T", "G-C", "prior mean"),
        ("R-C-T", "R-A22", "term in J"), ("G-C-T", "G-L22", "term in J")),
    3: (("A-5-1", "G-L22", "anisotropy"), ("A-1-5", "G-L22", "anisotropy"),
        ("A-5-1", "G-L50", "vertical length"), ("A-5-025", "G-L50", "vertical length"),
        ("A-5-025", "A-5-1", "vertical length"), ("A-1-5", "A-5-1", "direction")),
    4: (("R-TU", "R-L2", "velocity data"), ("R-I", "R-L2", "imposed velocity"),
        ("G-TU", "G-L22", "velocity data"), ("G-I", "G-L22", "imposed velocity"),
        ("R-I", "R-TU", "imposed against data"), ("G-I", "G-TU", "imposed against data"),
        ("G-I", "R-I", "method"), ("G-TU", "R-TU", "method")),
}

# The readings of part 2 against the T runs (beta = 1, true raw layer average).
# The T runs (beta 1, true raw mean) are also the fixed-beta readings of the true-mean
# continuations (DECISIONS item 34).
T_READINGS = (("G-B", "T-GN-R"), ("G-Bc", "T-GN-R"), ("N-B", "T-N-R"), ("R-L2-B", "T-ROL"),
              ("G-C-T", "T-GN-R"), ("R-C-T", "T-ROL"))
LATERAL = "control_error_lateral"


class RuleError(Exception):
    """An input that the rule must refuse."""


def load(path):
    with open(path) as f:
        return json.load(f)


def family(name):
    return ARMS[name]["family"] if name in ARMS else pr.ARMS[name]["family"]


def model(name):
    """The forward model of an arm: T, TU or I."""
    if name not in ARMS:
        return "T"
    spec = ARMS[name]
    if spec["surface"] == "imposed":
        return "I"
    return "TU" if spec["alpha_u"] > 0 else "T"


# ---------------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------------

def planned_beta(spec, beta_json):
    """The fixed beta of an arm, or None; ``beta_c`` comes from beta.json."""
    reg = spec["reg"]
    if reg is None or reg["schedule"] is not None:
        return None
    if reg["beta"] == "beta_c":
        if beta_json is None:
            raise RuleError("G-Bc needs beta.json (--beta-json)")
        return beta_json["beta_c"]
    return reg["beta"]


def planned_schedule(spec, beta_json):
    reg = spec["reg"]
    if reg is None or reg["schedule"] is None:
        return None
    if beta_json is None:
        raise RuleError("a continuation arm needs beta.json (--beta-json)")
    return beta_json["schedules"][reg["schedule"]]


def row_messages(name, record, beta_json, spec=None):
    """The checks on the rows: the parts of J, beta per row, the order of the stages.

    ``spec`` replaces ``ARMS[name]`` (the true-mean arms of part 5, ``part5_rule.py``).
    """
    spec = ARMS[name] if spec is None else spec
    messages = []
    rows = record["iterations"]
    for row in rows:
        parts = (row.get("misfit_term") or 0.0) + (row.get("prior_term") or 0.0) + \
            (row.get("velocity_misfit") or 0.0)
        if "J" in row and pr.relative_difference(parts, row["J"]) > ROW_TOLERANCE:
            messages.append(f"row {row.get('iteration')}: J {row['J']!r} is not the sum "
                            f"of its parts {parts!r}")
            break
    beta = planned_beta(spec, beta_json)
    schedule = planned_schedule(spec, beta_json)
    if spec["reg"] is None:
        if any((row.get("prior_term") or 0.0) != 0.0 for row in rows):
            messages.append("a prior term in an arm without a term in J")
    elif schedule is None:
        if any("stage" in row for row in rows):
            messages.append("stage rows in a fixed-beta arm")
    else:
        betas = [s["beta"] for s in schedule] + [0.0]
        last = -1
        for row in rows:
            stage = row.get("stage")
            if stage is None or not 0 <= stage < len(betas):
                messages.append(f"row {row.get('iteration')} has stage {stage!r}")
                break
            if stage < last:
                messages.append(f"row {row.get('iteration')}: stage {stage} after {last}")
                break
            if row.get("beta") != betas[stage]:
                messages.append(f"row {row.get('iteration')}: beta {row.get('beta')!r}, "
                                f"stage {stage} has {betas[stage]!r}")
                break
            last = stage
    if beta is not None and record.get("reg_beta") != beta:
        messages.append(f"reg_beta {record.get('reg_beta')!r}, the arm has {beta!r}")
    return messages


def validity(name, record, beta_json=None, tiny=False, spec=None):
    """Why the record of arm ``name`` does not count; empty when it counts.

    ``spec`` (an arm in the form of ``ARMS``) replaces ``ARMS[name]``; part 5 checks its
    arms G-B-T and G-CL-T this way (PLAN-5.md section 3.3).
    """
    if spec is None and name not in ARMS:
        return pr.validity(name, record, tiny=tiny)
    spec = ARMS[name] if spec is None else spec
    messages = []
    if not record.get("iterations"):
        return ["the record has no iteration row"]
    for key in ("optimiser", "riesz", "krylov_max_it", "initial_radius"):
        if record.get(key) != spec[key]:
            messages.append(f"{key} is {record.get(key)!r}, the arm has {spec[key]!r}")
    if spec["family"] != "R" and record.get("hessian_choice") != spec["hessian_choice"]:
        messages.append(f"hessian_choice is {record.get('hessian_choice')!r}")
    prior = record.get("prior") or {}
    expected = {"sigma": spec["sigma"], "L": spec["L"]}
    if spec["L_h"] is not None:
        expected.update(L_h=spec["L_h"], L_v=spec["L_v"])
    for key, value in expected.items():
        if prior.get(key) != value:
            messages.append(f"prior {key} is {prior.get(key)!r}, the arm has {value!r}")
    walls = prior.get("wall_treatment") or {}
    planned = {"bounds": "pinned", "operator_bc": "dirichlet", "first_guess_walls": True}
    if not tiny:
        planned.update(wall_nodes_bottom=pr.WALL_NODES, wall_nodes_top=pr.WALL_NODES)
    for key, value in planned.items():
        if walls.get(key) != value:
            messages.append(f"wall setting {key} is {walls.get(key)!r}, the arm has {value!r}")
    weights = record.get("weights") or {}
    if weights.get("alpha_d") != 0.0 or weights.get("alpha_s") != 0.0:
        messages.append("a taped damping or smoothing term")
    if record.get("initial_guess") != "observed":
        messages.append(f"initial_guess is {record.get('initial_guess')!r}")
    if not tiny:
        expected = {"window": pr.WINDOW, "work_budget_requested": pr.BUDGET,
                    "max_it": pr.MAX_IT, "checkpoint": pr.REFERENCE_STATE,
                    "gradient_rtol": pr.GRADIENT_RTOL}
        for key, value in expected.items():
            if record.get(key) != value:
                messages.append(f"{key} is {record.get(key)!r}, the plan has {value!r}")
    if record.get("surface", "free") != spec["surface"]:
        messages.append(f"surface is {record.get('surface', 'free')!r}")
    if record.get("alpha_u", 0.0) != spec["alpha_u"]:
        messages.append(f"alpha_u is {record.get('alpha_u', 0.0)!r}")
    reg = spec["reg"]
    if reg is not None:
        if record.get("prior_mean") != reg["mean"]:
            messages.append(f"prior_mean is {record.get('prior_mean')!r}, the arm has "
                            f"{reg['mean']!r} (DECISIONS items 32 and 34)")
        if record.get("reg_L") != reg["reg_L"]:
            messages.append(f"reg_L is {record.get('reg_L')!r}, the arm has {reg['reg_L']!r}")
        schedule = planned_schedule(spec, beta_json)
        if schedule is not None:
            if record.get("schedule") != schedule or record.get("schedule_name") != reg["schedule"]:
                messages.append("the schedule of the record differs from beta.json")
            if not tiny and record.get("stage_limits") != stage_rule.default_limits(
                    stage_rule.kind_of(spec["optimiser"])):
                messages.append(f"stage limits {record.get('stage_limits')!r} are not the "
                                "limits of the plan")
    elif "reg_beta" in record:
        messages.append("a term in J in an arm without one")
    if spec["tao_options"] is not None:
        options = record.get("tao_options") or {}
        if options != spec["tao_options"]:
            messages.append(f"TAO options {options!r}, the arm has {spec['tao_options']!r}")
    elif record.get("tao_options"):
        messages.append(f"a ROL arm with TAO options {record['tao_options']!r}")
    messages += row_messages(name, record, beta_json, spec)
    messages += [f"recording error: {e}" for e in record.get("recording_errors") or []]
    return messages


def common_messages(records):
    """Row 0 of every record has the common E; the new records share one commit."""
    out = {}
    for name, record in records.items():
        e = record["iterations"][0]["control_error"]
        if pr.relative_difference(e, E0) > pr.START_E_TOLERANCE:
            out.setdefault(name, []).append(f"row 0 E {e!r}, the common first guess has {E0!r}")
    new = [n for n in records if n in ARMS]
    commits = {(records[n].get("provenance") or {}).get("commit") for n in new}
    if None in commits:
        for n in new:
            if (records[n].get("provenance") or {}).get("commit") is None:
                out.setdefault(n, []).append("provenance commit is missing (CODE_COMMIT)")
    elif len(commits) > 1:
        for n in new:
            out.setdefault(n, []).append(f"the new records hold several commits: {sorted(commits)}")
    return out


# ---------------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------------

def converged_from_rows(rows, change=CONVERGED_CHANGE, window=CONVERGED_WINDOW):
    """Whether E and the prior term changed by less than ``change`` over the last
    ``window`` work units: the last row against the last row at or before
    ``end - window``. False when no row lies that far back."""
    if not rows:
        return False
    end = rows[-1]
    earlier = [r for r in rows if r["work"] <= end["work"] - window]
    if not earlier:
        return False
    before = earlier[-1]
    for key in ("control_error", "prior_term"):
        a, b = end.get(key), before.get(key)
        if a is None or b is None:
            return False
        if a == 0.0 and b == 0.0:
            continue
        if b == 0.0 or abs(a / b - 1.0) >= change:
            return False
    return True


def predicted_bias(beta, beta_json):
    """``E_pred(beta)`` of the observed mean from the bias reading of part 1, or None."""
    bias = (beta_json or {}).get("bias")
    if not bias:
        return None
    betas = bias["beta"]
    j = min(range(len(betas)), key=lambda i: abs(math.log(betas[i]) - math.log(beta)))
    if abs(betas[j] / beta - 1.0) > 0.2:
        return None
    return bias["E_pred"]["observed-average"][j]


def smallest_measured_at_truth(beta_json):
    """The smallest measured eigenvalue of the spectrum at the truth, or None."""
    measured = (((beta_json or {}).get("truth") or {}).get("measured")) or []
    return measured[-1] if measured else None


def bias_reading(name, run, record, reference, beta_json):
    """``E_beta`` and the "bias-limited" note per reading level of a fixed-beta arm."""
    beta = planned_beta(ARMS[name], beta_json)
    if beta is None:
        return None
    if converged_from_rows(run.rows):
        e_beta, source = run.rows[-1]["control_error"], "converged"
    else:
        e_beta, source = predicted_bias(beta, beta_json), "predicted"
        lowest = smallest_measured_at_truth(beta_json)
        if e_beta is None:
            source = "unknown"
        elif lowest is None or beta < lowest:
            # Below the smallest measured eigenvalue the table keeps the unresolved part
            # of m0 - m_true in full, whatever beta is: an upper estimate, not a
            # prediction (REVIEW-RESULT-1.md finding 4). It gives no note.
            source = (f"upper estimate (beta below the smallest measured eigenvalue at "
                      f"the truth, {lowest!r})")
    notes = {}
    for level in pr.READINGS:
        e_ref = ur.value_at(reference.rows, level, "control_error")[0]
        notes[level] = (source in ("converged", "predicted") and e_beta is not None
                        and e_ref is not None and e_beta >= e_ref / BIAS_FACTOR)
    return {"beta": beta, "E_beta": e_beta, "source": source, "bias_limited": notes}


def stage_ends(run):
    """``[(stage, work, E)]`` at the last row of each stage of a continuation run."""
    out = {}
    for row in run.rows:
        if "stage" in row:
            out[row["stage"]] = (row["work"], row["control_error"])
    return [(stage, w, e) for stage, (w, e) in sorted(out.items())]


def final_stage_start(run, record):
    """Where the stage with beta = 0 started: the record's own work and the pooled work.

    W0 is a prediction and not a bound (stage_rule.py), so the result prints this and no
    validity item tests it.
    """
    stages = record.get("stages") or []
    own = next((s["start_work"] for s in stages if s.get("final")), None)
    pooled = next((r["work"] for r in run.rows if r.get("beta") == 0.0), None)
    return {"record_work": own, "pooled_work": pooled}


def has_lateral(record):
    """Whether every iteration row holds the lateral error (records from DECISIONS 34 on)."""
    rows = record.get("iterations") or []
    # A row with None is a reading that failed (problem.py stores None and logs it).
    return bool(rows) and all(row.get(LATERAL) is not None for row in rows)


def lateral_reading(runs, records, part_pairs, offline=None):
    """The lateral error beside E (a reading; verdicts stay on E).

    Returns:
        dict with ``values`` (by run: the lateral error at 100, 200, 400, 800 and at the
        last row, from the rows when the record has them, and the offline value of the
        saved final control when given) and ``pairs`` (the classes of
        ``path_rule.judge`` with the lateral error as key, for the fixed pairs and
        against R-L2 when both records hold it per row).
    """
    offline = offline or {}
    values = {}
    for name, run in runs.items():
        entry = {"rows": has_lateral(records[name]), "final_offline": offline.get(name)}
        if entry["rows"]:
            entry["at"] = {w: ur.value_at(run.rows, w, LATERAL)[0] for w in pr.READINGS}
            entry["last"] = run.rows[-1][LATERAL]
        values[name] = entry
    pairs = {}
    candidates = [(n, pr.REFERENCE, "against R-L2") for n in runs if n != pr.REFERENCE]
    candidates += [(f, s, kind) for f, s, kind in part_pairs]
    for first, second, kind in candidates:
        if first in runs and second in runs and values[first]["rows"] and values[second]["rows"]:
            result = pr.judge(runs[first], runs[second], None, key=LATERAL)
            pairs[(first, second)] = {"kind": kind, "verdict": result["verdict"],
                                      "classes": result["classes"]}
    return {"values": values, "pairs": pairs}


def priced_runs(records, groups):
    """``Run`` objects priced within each group of names (dict: group -> names)."""
    runs, prices = {}, {}
    for group, names in groups.items():
        p = ur.prices([records[n] for n in names])
        prices[group] = p
        for n in names:
            runs[n] = ur.Run(n, ur.priced_rows(records[n], p), records[n].get("stop_reason"))
    return runs, prices


def judge_pairs(part, runs, valid, e_floor):
    out = {}
    for first, second, kind in PAIRS[part]:
        if first not in runs or second not in runs:
            out[(first, second)] = {"kind": kind, "verdict": "absent"}
            continue
        result = pr.judge(runs[first], runs[second], e_floor)
        text = pr.pair_label(result)
        if first not in valid or second not in valid:
            text = "no verdict: a record is not valid"
        out[(first, second)] = {"kind": kind, "verdict": text,
                                "reverse_verdict": pr.reverse_verdict(result),
                                "classes": result["classes"],
                                "reverse_classes": result["reverse_classes"]}
    return out


def apply(part, records, e_floor, beta_json=None, checks=None, readings=None,
          lateral_offline=None):
    """The rule of one part.

    Args:
        part: 2, 3 or 4.
        records: dict by arm of the JSON records; R-L2 must be present.
        e_floor: ``E_floor`` of the path-study gate.
        beta_json: the output of ``spectrum_rule.py`` (part 2), or None.
        checks: dict by arm of the messages of ``check_ideas.py records``, or None.
        readings: dict by name of records that are read only (the T runs), or None.
        lateral_offline: dict by name of ``{"lateral": value}`` of the saved final
            controls (``lateral_error.py``), or None.

    Returns:
        dict with every part of the result.
    """
    if part not in PARTS:
        raise RuleError(f"part must be 2, 3 or 4, got {part!r}")
    if pr.REFERENCE not in records:
        raise RuleError("the reference R-L2 is missing")
    allowed = set(PARTS[part]["new"]) | set(PARTS[part]["reused"])
    unknown = sorted(set(records) - allowed)
    if unknown:
        raise RuleError(f"arms {unknown} are not in part {part}; it has {sorted(allowed)}")
    messages = {n: validity(n, r, beta_json) for n, r in records.items()}
    for n, extra in common_messages(records).items():
        messages[n] += extra
    for n, extra in (checks or {}).items():
        if n in messages:
            messages[n] += [f"check_ideas: {m}" for m in extra]
    valid = {n for n, m in messages.items() if not m}
    if part == 4:
        groups = {}
        for n in records:
            groups.setdefault(model(n), []).append(n)
    else:
        groups = {"all": list(records)}
    runs, prices = priced_runs(records, groups)
    pooled_runs, pooled = priced_runs(records, {"all": list(records)})
    reference = runs[pr.REFERENCE]
    reference_ok = pr.REFERENCE in valid
    out = {"part": part, "valid": {n: n in valid for n in records}, "validity": messages,
           "E_floor": e_floor, "prices": prices,
           "E_R_800": ur.value_at(reference.rows, 800.0, "control_error")[0],
           "runs": {n: {"end": r.end, "kind": r.kind, "stop_reason": r.stop_reason,
                        "last_E": r.rows[-1]["control_error"], "model": model(n),
                        "family": family(n)} for n, r in runs.items()},
           "test1": {}, "verdicts": {}, "pooled_verdicts": {}, "notes": {}}
    for name in records:
        if name == pr.REFERENCE:
            continue
        result = pr.judge(runs[name], reference, e_floor)
        out["test1"][name] = result
        verdict = result["verdict"]
        if name not in valid or not reference_ok:
            verdict = "no verdict: a record is not valid"
        out["verdicts"][name] = verdict
        pooled_verdict = pr.judge(pooled_runs[name], pooled_runs[pr.REFERENCE],
                                  e_floor)["verdict"]
        out["pooled_verdicts"][name] = pooled_verdict
        if part == 4 and pooled_verdict != result["verdict"]:
            out["notes"].setdefault(name, []).append(
                f"price-dependent: '{result['verdict']}' with prices per model, "
                f"'{pooled_verdict}' with pooled prices")
        if family(name) == "G":
            out["notes"].setdefault(name, []).append("class at 200 not read (few rows)")
    out["pairs"] = judge_pairs(part, runs, valid, e_floor)
    out["lateral"] = lateral_reading(
        runs, records, PAIRS[part],
        {n: v.get("lateral") for n, v in (lateral_offline or {}).items()})
    out["ranking"] = pr.ranking({n: runs[n] for n in records if n in valid}, e_floor)
    if part == 2:
        out["bias"] = {n: bias_reading(n, runs[n], records[n], reference, beta_json)
                       for n in records if n in ARMS and planned_beta(ARMS[n], beta_json)
                       is not None}
        staged = [n for n in records
                  if n in ARMS and ARMS[n]["reg"] and ARMS[n]["reg"]["schedule"]]
        out["stages"] = {n: stage_ends(runs[n]) for n in staged}
        out["final_stage_start"] = {n: final_stage_start(runs[n], records[n]) for n in staged}
        out["readings"] = {}
        for name, partner in T_READINGS:
            if name in records and readings and partner in readings:
                mine = ur.Run(partner, ur.priced_rows(readings[partner],
                                                      ur.own_prices({partner: readings[partner]})[partner]),
                              readings[partner].get("stop_reason"))
                out["readings"][(name, partner)] = {
                    w: (ur.value_at(runs[name].rows, w, "control_error")[0],
                        ur.value_at(mine.rows, w, "control_error")[0])
                    for w in pr.READINGS}
    if part == 3:
        statement = [(f, s) for f, s, kind in PAIRS[3]
                     if kind in ("anisotropy", "vertical length") and s in REUSED
                     and out["pairs"][(f, s)]["verdict"] in ("faster", "faster late")
                     and f in ("A-5-1", "A-5-025")]
        out["anisotropy_helps"] = bool(statement)
        out["anisotropy_pairs"] = statement
    return out


# ---------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------

def _fmt(value, spec=".4g"):
    return "-" if value is None else format(value, spec)


def report(out):
    lines = [f"part {out['part']}; E_floor {out['E_floor']:.6e}; E of R-L2 at 800 "
             f"{_fmt(out['E_R_800'])}"]
    for group, p in out["prices"].items():
        lines.append(f"prices ({group}): forward {p['forward']:.2f} s, gradient {p['p_G']:.4g}, "
                     f"full {_fmt(p['p_H'])}, Gauss-Newton {_fmt(p['p_GN'])}")
    for name, m in out["validity"].items():
        if m:
            lines.append(f"INVALID {name}: " + "; ".join(m))
    lines.append("Test 1 against R-L2 (C at 200/400/800; reverse V):")
    for name, result in out["test1"].items():
        c, v = result["classes"], result["reverse_classes"]
        lines.append(f"  {name}: {out['verdicts'][name]}; C {c[200.0]} / {c[400.0]} / "
                     f"{c[800.0]}; V {v[200.0]} / {v[400.0]} / {v[800.0]}")
        for note in out["notes"].get(name, []):
            lines.append(f"     note: {note}")
    lines.append("Pairs:")
    for (first, second), result in out["pairs"].items():
        lines.append(f"  {result['kind']}: {first} against {second}: {result['verdict']}")
    rank = out["ranking"]
    lines.append(f"Ranking at E_rank {rank['E_rank']}: {rank['order']}; groups {rank['groups']}")
    for name in rank["order"]:
        e = rank["E_at"][name]
        lines.append(f"  {name}: E at 100/200/400/800 {_fmt(e[100.0])} / {_fmt(e[200.0])} / "
                     f"{_fmt(e[400.0])} / {_fmt(e[800.0])}; last {rank['last'][name]}")
    for name, b in (out.get("bias") or {}).items():
        lines.append(f"bias {name}: beta {b['beta']:.4g}, E_beta {_fmt(b['E_beta'])} "
                     f"({b['source']}), bias-limited at {[w for w, f in b['bias_limited'].items() if f]}")
    for name, ends in (out.get("stages") or {}).items():
        start = out["final_stage_start"][name]
        lines.append(f"stages {name}: " + ", ".join(f"{s}: work {w:.0f} E {e:.4g}"
                                                    for s, w, e in ends)
                     + f"; beta = 0 from work {_fmt(start['record_work'])} (record), "
                       f"{_fmt(start['pooled_work'])} (pooled prices)")
    for (name, partner), values in (out.get("readings") or {}).items():
        lines.append(f"reading {name} against {partner}: " + ", ".join(
            f"{w:.0f}: {_fmt(a)} / {_fmt(b)}" for w, (a, b) in values.items()))
    if out["part"] == 3:
        lines.append(f"anisotropy helps: {out['anisotropy_helps']} {out['anisotropy_pairs']}")
    lateral = out.get("lateral") or {"values": {}, "pairs": {}}
    lines.append("Lateral error (reading; verdicts stay on E): at 200/400/800, last row, "
                 "final control offline")
    for name, v in lateral["values"].items():
        if v["rows"]:
            at = v["at"]
            text = (f"{_fmt(at[200.0])} / {_fmt(at[400.0])} / {_fmt(at[800.0])}, "
                    f"last {_fmt(v['last'])}")
        else:
            text = "no rows"
        lines.append(f"  {name}: {text}; offline {_fmt(v['final_offline'])}")
    for (first, second), result in lateral["pairs"].items():
        c = result["classes"]
        lines.append(f"  lateral {result['kind']}: {first} against {second}: {result['verdict']} "
                     f"(C {c[200.0]} / {c[400.0]} / {c[800.0]})")
    return "\n".join(lines)


def _json_ready(value):
    if isinstance(value, dict):
        return {(" against ".join(k) if isinstance(k, tuple) else str(k)): _json_ready(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def parse_runs(items):
    out = {}
    for text in items:
        name, sep, path = text.partition("=")
        if not sep:
            raise RuleError(f"--run needs ARM=PATH, got {text!r}")
        out[name] = load(path)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--run", action="append", default=[], metavar="ARM=PATH")
    p.add_argument("--reading", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--floor-json", required=True)
    p.add_argument("--beta-json", default=None)
    p.add_argument("--checks", default=None)
    p.add_argument("--lateral-json", default=None,
                   help="the output of lateral_error.py: the lateral error of the saved "
                        "final control of each run")
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    records = parse_runs(args.run)
    e_floor = pr.read_floor(args.floor_json)
    beta_json = load(args.beta_json) if args.beta_json else None
    checks = None
    if args.checks:
        checks = {arm: entry.get("failures", []) for arm, entry in load(args.checks).items()}
    out = apply(args.part, records, e_floor, beta_json, checks, parse_runs(args.reading),
                load(args.lateral_json) if args.lateral_json else None)
    print(report(out))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(_json_ready(out), f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
