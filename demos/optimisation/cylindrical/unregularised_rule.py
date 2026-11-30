"""The rule of the three unregularised cylinder runs from ROL's best control.

Usage:
    python unregularised_rule.py --rol u-rol.json --newton u-newton.json --gn u-gn.json \
        [--json verdict.json]

    A run that the wall limit cut and that was restarted from its saved control is
    given as several segments, in order, each cut segment with the wall seconds it
    lost after its last recorded row:

        --newton u-newton.json@5400 --newton u-newton-part2.json

The question (DECISIONS.md item 26, approved by Sia on 2026-11-30). Without the
regularisation in the objective, does full Newton (U-Newton) or Gauss-Newton (U-GN)
through TAO BNLS bring the control closer to the truth per unit of work than ROL
L-BFGS (U-ROL)? All three runs start from the best control of P-ROL-L2 (iteration
208) and minimise J = temperature misfit + velocity misfit with the production
weights. The plan is NOTES/team/unregularised/PLAN.md.

Measures. The control error ``E = sqrt(int (m - T_true)^2 dx / int T_true^2 dx)``,
the relative L2 distance of the control from the true initial temperature, is the
primary measure. With no regularisation the minimiser of J is the truth up to the
Q1 representation, so E measures how far a run got. J is the secondary measure.

Work. Every row is priced in forward runs with one set of prices for the three
records: the median forward, gradient, full-product and Gauss-Newton-product times,
pooled over every record that holds such calls, each over the pooled forward
median (as ``summarise.py``). The work of a row is
``forward + p_G adjoint + p_H hessian + p_GN gn_hessian`` from the common start,
so it holds the forward run and the gradient of row 0. A sensitivity reading prices
every record with its own per-call ratios; the output says when its class differs.

The rule, for each challenger X in (U-Newton, U-GN) against U-ROL:

1. ``W*`` is the largest of 100, 200 and 300 that both runs cover. A run covers a
   level when its final work is at or above it. U-ROL also covers it when it
   converged (a positive TAO reason or ROL's relative gradient test), because its
   last value then stays; any other early stop of U-ROL (its own status test, an
   iteration limit, a failure) leaves the value at the level unknown, as in
   ``summarise_gn.py``. X also covers it when it stopped by itself for any reason
   other than the work budget (S is 0 if it never reached the target), or when it
   has no stop reason (cut by the wall limit or a crash); step 5 treats the cut.
2. Floor guard. No Q1 control can have E below ``E_floor = sqrt(initial_misfit_floor
   / norm_ic)`` (3.77e-3 at 125 steps; ROL's control has 0.222). The level ``W*``
   is valid when ``E_ROL(W*) >= 2 E_floor``, that is, when the initial misfit of
   U-ROL is at least 4 times the floor. Then X can still halve ROL's distance to the
   truth. If ``W*`` is not valid, the largest valid level below it replaces it; with
   none, the comparison is not evaluable. The guard applies at every level.
3. ``E_ROL = E`` of U-ROL at its last row with work at or below ``W*``.
4. ``W_X``: the interval ``[W_lo, W_hi]`` between the work of the row before X first
   has ``E <= E_ROL`` and the work of that row (no interpolation, the box
   convention). ``S = W* / W_X``; the class reads ``S_lo = W* / W_hi``.
5. Class:
   - ``works``: ``S_lo >= 3`` and X holds the gain, ``E_X(W*) <= E_ROL``;
   - ``undecided``: ``1.5 <= S_lo < 3``, or ``S_lo >= 3`` without the hold;
   - ``no gain shown``: ``S_lo < 1.5``, or X never reaches ``E_ROL`` and reached
     ``W*`` or stopped by itself;
   - X cut below ``W*`` without reaching ``E_ROL``: ``S <= W* / W_end``. Below 1.5
     the class is ``no gain shown``; otherwise ``not evaluable`` (it cannot be
     ``works`` when the bound is below 3, and the output says so).

Readings beside the rule, which never change the class: the ratio of U-ROL's value to
the challenger's value at the level, at equal work; the same rule on J (no floor
guard, because the floor of J is not measured); the rule with each record's own
prices; U-GN against U-Newton; E, J and the misfit parts at 100, 200 and 300; the
reverse reading (the work at which U-ROL reaches X's E at ``W*``); E over E_floor;
the final work and stop reason of every run; the Krylov record of the TAO runs.

Validity. A record counts only if: row 0 has J equal to the misfit part of P-ROL-L2
at iteration 208 (0.04127392794072262, its temperature plus velocity term) to 1e-8
relative and E equal to 0.22191109052879318 to 1e-10 relative; it names
``rol-lbfgs-L2.control.h5`` of iteration 208 with a node match distance of 0; its
weights are alpha_T 1, alpha_u 0.1, alpha_d 0, alpha_s 0 and its metric keeps the
production coefficients c_d and c_s; it ran the settings of its arm; it holds no
recording error. The two TAO arms must share the initial radius and the Krylov
cap. A restart segment must start from the control file of the segment before it,
at the iteration of that segment's last row, with the same J to 1e-8. An invalid
record gives no class.

Restarts. A segment that the wall limit cut loses the work between its last
recorded row and the kill. The rule counts that wall time as work at the forward
price (lost seconds over the forward median). The next segment re-evaluates the
saved control (one forward run and one gradient), and that row counts too. The
counts of each segment start from zero, so the rows of a later segment are offset
by the counts of the last row before it.

Only the standard library is used, so the script runs anywhere.
"""

import argparse
import json
import re
from pathlib import Path
from statistics import median

# The levels of W*, and the class boundaries of S_lo.
LEVELS = (100.0, 200.0, 300.0)
WORKS = 3.0
UNDECIDED_FROM = 1.5

# The floor guard: E_ROL(W*) must be at least this multiple of E_floor.
FLOOR_GUARD = 2.0

# The common start: P-ROL-L2 (cylindrical-newton/RESULT.md, record md5
# 7ab81e268d8bc0e3b0dce7305991fbbe), iteration 208. The misfit part of its J is
# J - prior_term = temperature_term + velocity_term; without the regularisation it is
# the whole of J.
START_ITERATION = 208
START_CONTROL = "rol-lbfgs-L2.control.h5"
START_J = 0.04127392794072262
START_CONTROL_ERROR = 0.22191109052879318
START_J_TOLERANCE = 1e-8
START_CONTROL_ERROR_TOLERANCE = 1e-10
MATCH_TOLERANCE = 1e-10

# The objective of the three runs, and the metric A that the TAO arms use.
WEIGHTS = {"alpha_T": 1.0, "alpha_u": 0.1, "alpha_d": 0.0, "alpha_s": 0.0}
METRIC = {"metric_c_d": 0.19942932282518036, "metric_c_s": 0.0031385769401102276}
METRIC_TOLERANCE = 1e-10
TRAJECTORY = {"timesteps": 125, "delta_t": 1.2e-5}

# The settings of each arm, as compare.py writes them into the record.
ARMS = {
    "U-ROL": {"optimiser": "rol-lbfgs", "riesz": "L2", "initial_radius": 1e-3,
              "krylov_max_it": 10},
    "U-Newton": {"optimiser": "tao-bnls-riesz", "riesz": "regularisation",
                 "bnk_shift": "zero", "hessian_choice": "full"},
    "U-GN": {"optimiser": "tao-bnls-riesz", "riesz": "regularisation",
             "bnk_shift": "zero", "hessian_choice": "gn"},
}
TAO_ARMS = ("U-Newton", "U-GN")

CLASSES = ("no gain shown", "undecided", "works")
NOT_EVALUABLE = "not evaluable"


class RuleError(Exception):
    """An input that the rule must refuse."""


def load(path):
    """The JSON record of one run."""
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------
# Segments and restarts
# ---------------------------------------------------------------------------------

def parse_segment(text):
    """``PATH`` or ``PATH@LOST_SECONDS`` into ``(path, lost seconds or None)``."""
    path, sep, lost = text.rpartition("@")
    if not sep:
        return text, None
    try:
        seconds = float(lost)
    except ValueError:
        return text, None
    if seconds < 0:
        raise RuleError(f"negative lost seconds in {text!r}")
    return path, seconds


def chain(segments):
    """One run from its segments, in order.

    Args:
        segments: list of ``(name, record, lost seconds or None)``. Every segment
            except the last must be cut (no stop reason) and carry its lost seconds.

    Returns:
        ``(record, messages)``: a record with the iteration rows of all segments,
        the counts and the lost wall time cumulative from the first segment
        (``lost_seconds`` per row), the call times of all segments, the settings of
        the first segment and the stop reason of the last; and the reasons why the
        chain is not valid (empty when it is).
    """
    messages = []
    first = segments[0][1]
    out = dict(first)
    out["segments"] = [name for name, _, _ in segments]
    rows = []
    offset = {"forward": 0, "adjoint": 0, "hessian": 0, "gn_hessian": 0}
    lost = 0.0
    for index, (name, record, lost_seconds) in enumerate(segments):
        last = index == len(segments) - 1
        if not last:
            if record.get("stop_reason"):
                messages.append(f"segment {name} ended with stop reason "
                                f"{record['stop_reason']!r}; only a cut segment can be "
                                "restarted")
            if lost_seconds is None:
                messages.append(f"segment {name} is followed by a restart and needs its "
                                "lost seconds (PATH@SECONDS)")
        elif lost_seconds:
            messages.append(f"the last segment {name} carries lost seconds; they count "
                            "only for a segment that a restart follows")
        if index > 0:
            previous_name, previous, _ = segments[index - 1]
            messages += restart_messages(previous_name, previous, name, record)
        for row in record["iterations"]:
            new = dict(row)
            for key, value in offset.items():
                new[key] = (row.get(key) or 0) + value
            new["lost_seconds"] = lost
            new["segment"] = index
            rows.append(new)
        if record["iterations"]:
            tail = rows[-1]
            offset = {key: tail[key] for key in offset}
        lost += lost_seconds or 0.0
    for key in ("forward_times", "gradient_times", "hessian_times", "gn_hessian_times"):
        out[key] = [t for _, record, _ in segments for t in (record.get(key) or [])]
    out["recording_errors"] = [e for _, record, _ in segments
                               for e in (record.get("recording_errors") or [])]
    out["iterations"] = rows
    out["stop_reason"] = segments[-1][1].get("stop_reason")
    return out, messages


def restart_messages(previous_name, previous, name, record):
    """Why segment ``record`` is not a restart of ``previous``; empty when it is."""
    messages = []
    start = record.get("initial_control") or {}
    expected = Path(previous_name).name
    expected = expected[:-5] if expected.endswith(".json") else expected
    expected += ".control.h5"
    if Path(str(start.get("path", ""))).name != expected:
        messages.append(f"segment {name} starts from {start.get('path')!r}, not from "
                        f"{expected}, the control file of {previous_name}")
    if not previous["iterations"] or not record["iterations"]:
        messages.append(f"segment {previous_name} or {name} has no row")
        return messages
    tail = previous["iterations"][-1]
    if start.get("iteration") != tail["iteration"]:
        messages.append(f"segment {name} starts from iteration {start.get('iteration')!r}; "
                        f"the last row of {previous_name} is {tail['iteration']}")
    head = record["iterations"][0]
    if relative_difference(head["J"], tail["J"]) > START_J_TOLERANCE:
        messages.append(f"segment {name} starts at J {head['J']!r}; {previous_name} ended "
                        f"at {tail['J']!r}")
    for key in ("optimiser", "riesz", "bnk_shift", "hessian_choice", "initial_radius",
                "krylov_max_it", "weights"):
        if record.get(key) != previous.get(key):
            messages.append(f"segment {name} has {key} {record.get(key)!r}, "
                            f"{previous_name} has {previous.get(key)!r}")
    return messages


# ---------------------------------------------------------------------------------
# Prices and work
# ---------------------------------------------------------------------------------

def prices(records):
    """Forward-run prices from the medians of the call times pooled over ``records``.

    Returns:
        dict with the medians (``forward``, ``gradient``, ``hessian``,
        ``gn_hessian`` in seconds, None when no record holds such a call) and the
        prices ``p_G``, ``p_H`` and ``p_GN`` (None likewise).
    """
    def pooled(key):
        times = [t for r in records for t in (r.get(key) or [])]
        return median(times) if times else None

    out = {"forward": pooled("forward_times"), "gradient": pooled("gradient_times"),
           "hessian": pooled("hessian_times"), "gn_hessian": pooled("gn_hessian_times")}
    f = out["forward"]
    out["p_G"] = out["gradient"] / f
    out["p_H"] = out["hessian"] / f if out["hessian"] else None
    out["p_GN"] = out["gn_hessian"] / f if out["gn_hessian"] else None
    return out


def priced_rows(record, p):
    """The iteration rows of a record with ``work`` at the prices ``p``.

    ``forward + p_G adjoint + p_H hessian + p_GN gn_hessian + lost seconds / forward
    median``. A count that is zero or absent adds nothing.

    Raises:
        RuleError: when a row holds a product and the prices have no price for it.
    """
    rows = []
    for row in record["iterations"]:
        work = row["forward"] + p["p_G"] * row["adjoint"]
        for count, price in (("hessian", "p_H"), ("gn_hessian", "p_GN")):
            if row.get(count):
                if p[price] is None:
                    raise RuleError(f"a row holds {count} products and no record gives "
                                    "their time")
                work += p[price] * row[count]
        work += (row.get("lost_seconds") or 0.0) / p["forward"]
        rows.append(dict(row, work=work))
    return rows


def value_at(rows, level, key):
    """``key`` of the last row with work at or below ``level``, and that row."""
    eligible = [r for r in rows if r["work"] <= level]
    return (eligible[-1][key], eligible[-1]) if eligible else (None, None)


def work_to_reach(rows, target, key):
    """``(W_lo, W_hi)`` around the first row with ``key`` at or below ``target``, or None."""
    previous = 0.0
    for row in rows:
        if row[key] <= target:
            return previous, row["work"]
        previous = row["work"]
    return None


# ---------------------------------------------------------------------------------
# How a run ended
# ---------------------------------------------------------------------------------

def end_kind(stop_reason):
    """``"cut"``, ``"budget"``, ``"converged"`` or ``"other"``.

    ``run_tao`` and ``run_rol`` write "work budget of N forward-equivalents spent" for
    the budget, "gradient fell to ..." for ROL's relative gradient test, "TAO
    converged reason N" (N > 0 for a convergence test, N < 0 for an iteration limit
    or a failure) and "ROL status test" for ROL's own end, and nothing while the run
    is going, so a record without a stop reason was cut by the wall limit or a
    crash. The convergence test is the one of ``summarise_gn.stopped_by_convergence``.
    """
    reason = (stop_reason or "").strip()
    if not reason:
        return "cut"
    if reason.startswith("work budget of"):
        return "budget"
    if reason.startswith("gradient fell to"):
        return "converged"
    match = re.fullmatch(r"TAO converged reason (-?\d+)", reason)
    if match and int(match.group(1)) > 0:
        return "converged"
    return "other"


class Run:
    """The priced rows of one run and how it ended."""

    def __init__(self, name, rows, stop_reason):
        self.name = name
        self.rows = rows
        self.stop_reason = stop_reason or ""
        self.kind = end_kind(stop_reason)
        self.end = rows[-1]["work"]

    def covers(self, level, reference):
        """Whether the run covers ``level`` for step 1 of the rule."""
        if self.end >= level:
            return True
        if reference:
            return self.kind == "converged"
        return self.kind in ("converged", "other", "cut")

    def how(self):
        """How the run ended, in words."""
        if self.kind == "cut":
            return "no stop reason: cut by the wall limit or a crash"
        return f"stop reason '{self.stop_reason}'"


# ---------------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------------

def classify(s_lo, holds):
    """The class of ``S_lo`` and the hold condition."""
    if s_lo >= WORKS:
        return "works" if holds else "undecided"
    if s_lo >= UNDECIDED_FROM:
        return "undecided"
    return "no gain shown"


def guard_valid(reference, level, e_floor):
    """Whether ``level`` passes the floor guard for the reference run."""
    value, _ = value_at(reference.rows, level, "control_error")
    return value is not None and value >= FLOOR_GUARD * e_floor


def compare(challenger, reference, key="control_error", e_floor=None, levels=LEVELS):
    """The rule for one challenger against U-ROL on one measure.

    Args:
        challenger: the ``Run`` of X.
        reference: the ``Run`` of U-ROL.
        key: ``"control_error"`` (the rule) or ``"J"`` (the secondary reading).
        e_floor: ``E_floor`` for the floor guard; None switches the guard off (the J
            reading).
        levels: the candidate levels of ``W*``.

    Returns:
        dict with ``W_star`` (before the guard), ``level`` (after it), the target,
        the challenger's ``value_at_level`` and ``ratio_at_level`` (target over that
        value, a reading), the crossing, ``S``, ``hold``, ``class``, ``works`` (True,
        False, or None when not evaluable) and ``notes``.
    """
    out = {"key": key, "W_star": None, "level": None, "target": None, "crossing": None,
           "S": None, "S_bound": None, "hold": None, "class": NOT_EVALUABLE,
           "works": None, "notes": []}
    covered = [w for w in levels
               if reference.covers(w, True) and challenger.covers(w, False)]
    if not covered:
        out["notes"].append(f"no level of {levels} is covered by both runs (ends "
                            f"{reference.end:.1f} and {challenger.end:.1f})")
        return out
    w_star = max(covered)
    out["W_star"] = w_star
    level = w_star
    if e_floor is not None:
        valid = [w for w in covered if w <= w_star and guard_valid(reference, w, e_floor)]
        if not valid:
            out["notes"].append(f"floor guard: no covered level has E_ROL >= "
                                f"{FLOOR_GUARD:g} E_floor = {FLOOR_GUARD * e_floor:.4e}")
            return out
        level = max(valid)
        if level != w_star:
            out["notes"].append(f"floor guard: {w_star:g} is not valid (E_ROL below "
                                f"{FLOOR_GUARD:g} E_floor); {level:g} replaces it")
    out["level"] = level
    target, ref_row = value_at(reference.rows, level, key)
    out["target"] = target
    out["reference_row"] = ref_row["iteration"]
    # The challenger's own value at the level (its last row there), and the ratio of
    # the two values at equal work, a reading beside the rule.
    own, _ = value_at(challenger.rows, level, key)
    out["value_at_level"] = own
    out["ratio_at_level"] = target / own if own else None
    crossing = work_to_reach(challenger.rows, target, key)
    if crossing is not None:
        w_lo, w_hi = crossing
        s_lo = level / w_hi
        s_hi = level / w_lo if w_lo > 0 else float("inf")
        holds = own is not None and own <= target
        out.update(crossing=[w_lo, w_hi], S=[s_lo, s_hi], hold=holds)
        out["class"] = classify(s_lo, holds)
        out["works"] = out["class"] == "works"
        if s_lo >= WORKS and not holds:
            out["notes"].append(f"{challenger.name} reaches the target by {w_hi:.1f} but "
                                f"has {own!r} at {level:g}, above the target: the gain "
                                "does not hold")
        if challenger.end < level and challenger.kind == "cut":
            out["notes"].append(f"{challenger.name} was cut at {challenger.end:.1f}, "
                                f"before {level:g}; the hold reads its last row")
        return out
    if challenger.kind != "cut" or challenger.end >= level:
        out.update(S=[0.0, 0.0], hold=False)
        out["class"] = "no gain shown"
        out["works"] = False
        return out
    bound = level / challenger.end
    out["S_bound"] = bound
    out["works"] = False if bound < WORKS else None
    if bound < UNDECIDED_FROM:
        out["class"] = "no gain shown"
    else:
        out["class"] = NOT_EVALUABLE
        out["notes"].append(f"{challenger.name} was cut at {challenger.end:.1f} without "
                            f"reaching {target!r}: S <= {bound:.3f}"
                            + (", so it cannot work" if bound < WORKS else ""))
    return out


def e_floor_of(records):
    """``sqrt(initial_misfit_floor / norm_ic)``, equal over the records.

    Raises:
        RuleError: when a record lacks the numbers or they differ.
    """
    values = []
    for name, record in records.items():
        floor, norm = record.get("initial_misfit_floor"), record.get("norm_ic")
        if floor is None or not norm:
            raise RuleError(f"{name} has no initial_misfit_floor or norm_ic")
        values.append((floor / norm) ** 0.5)
    if max(values) - min(values) > 1e-12 * max(values):
        raise RuleError(f"E_floor differs between the records: {values}")
    return values[0]


def relative_difference(a, b):
    """``|a - b| / |b|``."""
    return abs(a - b) / abs(b)


def validity(name, record):
    """Whether the (chained) record of arm ``name`` counts, and why not.

    Returns:
        list of messages; empty when the record counts.
    """
    messages = []
    rows = record.get("iterations") or []
    if not rows:
        return ["the record has no iteration row"]
    start = rows[0]
    if relative_difference(start["J"], START_J) > START_J_TOLERANCE:
        messages.append(f"J of row 0 is {start['J']!r}, not the misfit part {START_J!r} "
                        f"of P-ROL-L2 iteration {START_ITERATION} (relative difference "
                        f"{relative_difference(start['J'], START_J):.3e})")
    error = start.get("control_error")
    if error is None or (relative_difference(error, START_CONTROL_ERROR)
                         > START_CONTROL_ERROR_TOLERANCE):
        messages.append(f"control error of row 0 is {error!r}, not {START_CONTROL_ERROR!r}")
    for key, value in ARMS[name].items():
        mine = record.get(key)
        if isinstance(value, float) and isinstance(mine, (int, float)):
            if relative_difference(mine, value) > 1e-12:
                messages.append(f"{key} is {mine!r}, the arm has {value!r}")
        elif mine != value:
            messages.append(f"{key} is {mine!r}, the arm has {value!r}")
    for key, value in TRAJECTORY.items():
        if record.get(key) != value:
            messages.append(f"{key} is {record.get(key)!r}, the plan has {value!r}")
    weights = record.get("weights") or {}
    for key, value in WEIGHTS.items():
        if weights.get(key) != value:
            messages.append(f"weight {key} is {weights.get(key)!r}, the plan has {value!r}")
    for key, value in METRIC.items():
        mine = weights.get(key)
        if mine is None or relative_difference(mine, value) > METRIC_TOLERANCE:
            messages.append(f"{key} is {mine!r}, the production value is {value!r}")
    walls = record.get("wall_treatment") or {}
    if name in TAO_ARMS:
        if walls.get("bounds") != "free" or walls.get("riesz_pc") != "inactive":
            messages.append(f"rings and preconditioner {walls!r}: the plan has free rings "
                            "and the preconditioner 'inactive' (F2)")
    elif walls and walls.get("bounds") != "free":
        messages.append(f"rings {walls!r}: U-ROL runs with free rings")
    first_guess = record.get("initial_control") or {}
    if Path(str(first_guess.get("path", ""))).name != START_CONTROL:
        messages.append(f"first guess {first_guess.get('path')!r}, the plan has "
                        f"{START_CONTROL}")
    if first_guess.get("iteration") != START_ITERATION:
        messages.append(f"first guess of iteration {first_guess.get('iteration')!r}, the "
                        f"plan has {START_ITERATION}")
    distance = first_guess.get("match_distance")
    if distance is None or distance > MATCH_TOLERANCE:
        messages.append(f"node match distance of the first guess {distance!r}")
    messages += [f"recording error: {e}" for e in record.get("recording_errors") or []]
    return messages


def tao_pair_messages(records):
    """The two TAO arms must share the initial radius and the Krylov cap."""
    messages = []
    if all(n in records for n in TAO_ARMS):
        for key in ("initial_radius", "krylov_max_it"):
            a, b = (records[n].get(key) for n in TAO_ARMS)
            if a != b:
                messages.append(f"U-Newton has {key} {a!r} and U-GN {b!r}; the plan "
                                "gives both arms the same value")
    return messages


def apply(records, p, e_floor, levels=LEVELS):
    """The rule and the J reading for both challengers at the prices ``p``.

    Args:
        records: the (chained) records by arm name; U-ROL and at least one
            challenger.
        p: the prices of ``prices``.
        e_floor: ``E_floor``.
        levels: the candidate levels of ``W*``.

    Returns:
        dict by challenger with ``rule`` (control error) and ``J`` (the reading),
        and ``runs`` with the end of every run.
    """
    runs = {name: Run(name, priced_rows(r, p), r.get("stop_reason"))
            for name, r in records.items()}
    out = {"runs": {name: {"end": run.end, "kind": run.kind,
                           "stop_reason": run.stop_reason}
                    for name, run in runs.items()}}
    for name in TAO_ARMS:
        if name in runs:
            out[name] = {"rule": compare(runs[name], runs["U-ROL"], "control_error",
                                         e_floor, levels),
                         "J": compare(runs[name], runs["U-ROL"], "J", None, levels)}
    if all(n in runs for n in TAO_ARMS):
        out["U-GN against U-Newton"] = {
            "rule": compare(runs["U-GN"], runs["U-Newton"], "control_error", e_floor,
                            levels),
            "J": compare(runs["U-GN"], runs["U-Newton"], "J", None, levels)}
    return out, runs


def own_prices(records):
    """Each record priced with its own medians; a missing product time falls back to
    the pooled one, which that record then never uses."""
    pooled = prices(list(records.values()))
    out = {}
    for name, record in records.items():
        mine = prices([record])
        for key in ("p_H", "p_GN"):
            if mine[key] is None:
                mine[key] = pooled[key]
        out[name] = mine
    return out


def verdict(records, levels=LEVELS, validity_messages=None):
    """The whole rule: validity, the pooled prices, the classes and the readings.

    Args:
        records: the (chained) records by arm name.
        levels: the candidate levels of ``W*``.
        validity_messages: messages already found (from ``chain``), by arm name.

    Returns:
        dict with ``valid``, ``validity``, ``E_floor``, ``prices``, ``pooled`` (the
        rule), ``own`` (the reading), ``classes`` and ``verdict``.
    """
    messages = {name: list((validity_messages or {}).get(name, [])) + validity(name, r)
                for name, r in records.items()}
    pair = tao_pair_messages(records)
    if pair:
        for name in TAO_ARMS:
            if name in messages:
                messages[name] += pair
    e_floor = e_floor_of(records)
    p = prices(list(records.values()))
    pooled, _ = apply(records, p, e_floor, levels)
    own = {}
    mine = own_prices(records)
    # The own-price reading: every run priced with its own ratios. ``apply`` takes one
    # price set, so each run is priced separately and the pairs are formed by hand.
    runs = {name: Run(name, priced_rows(r, mine[name]), r.get("stop_reason"))
            for name, r in records.items()}
    for name in TAO_ARMS:
        if name in runs:
            own[name] = {"rule": compare(runs[name], runs["U-ROL"], "control_error",
                                         e_floor, levels),
                         "J": compare(runs[name], runs["U-ROL"], "J", None, levels)}
    out = {"valid": {n: not m for n, m in messages.items()}, "validity": messages,
           "E_floor": e_floor, "prices": p, "own_prices": mine, "pooled": pooled,
           "own": own, "classes": {}}
    works = []
    for name in TAO_ARMS:
        if name not in pooled:
            continue
        if messages[name] or messages["U-ROL"]:
            cls = "no class: a record is not valid"
        else:
            cls = pooled[name]["rule"]["class"]
            if pooled[name]["rule"]["works"]:
                works.append(name)
        out["classes"][name] = cls
    if any(m for m in messages.values()):
        out["verdict"] = "no verdict: a record is not valid"
    elif works:
        out["verdict"] = (f"{' and '.join(works)} works: the next step adds the "
                          "regularisation back (DECISIONS.md item 26)")
    else:
        out["verdict"] = ("no arm works: report to Sia with the classes, the J reading "
                          "and the own-price reading")
    return out


# ---------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------

def describe(result, label):
    """Lines for one comparison."""
    lines = [f"{label}: W* {result['W_star']}, level used {result['level']}, target "
             f"{result['key']} {result['target']!r}"]
    if result["crossing"] is not None:
        w_lo, w_hi = result["crossing"]
        s_lo, s_hi = result["S"]
        lines.append(f"  reached between work {w_lo:.2f} and {w_hi:.2f}: S in "
                     f"[{s_lo:.3f}, {s_hi:.3f}], holds at the level: {result['hold']}")
    elif result["S"] is not None:
        lines.append("  never reached: S = 0")
    elif result["S_bound"] is not None:
        lines.append(f"  cut before the level: S <= {result['S_bound']:.3f}")
    if result.get("ratio_at_level"):
        lines.append(f"  beside the rule: at the level the challenger has "
                     f"{result['value_at_level']!r}, the reference over the challenger "
                     f"is {result['ratio_at_level']:.3f}")
    lines.append(f"  class: {result['class']}")
    lines += [f"  note: {n}" for n in result["notes"]]
    return lines


def table_lines(records, p, e_floor):
    """E, J and the misfit parts at 100, 200 and 300 and at the end of each run."""
    lines = ["run | at | row | work | E | E / E_floor | J | temperature | velocity"]
    for name, record in records.items():
        rows = priced_rows(record, p)
        for level in LEVELS + (float("inf"),):
            row = value_at(rows, level, "J")[1]
            if row is None:
                continue
            lines.append(f"{name} | {'end' if level == float('inf') else int(level)} | "
                         f"{row['iteration']} | {row['work']:.2f} | "
                         f"{row['control_error']:.6e} | {row['control_error'] / e_floor:.2f} | "
                         f"{row['J']:.6e} | {row.get('temperature_term')} | "
                         f"{row.get('velocity_term')}")
    return lines


def reverse_lines(records, p, pooled):
    """The work at which U-ROL reaches each challenger's E at the level of the rule."""
    lines = []
    rol = priced_rows(records["U-ROL"], p)
    for name in TAO_ARMS:
        if name not in pooled or pooled[name]["rule"]["level"] is None:
            continue
        level = pooled[name]["rule"]["level"]
        value, _ = value_at(priced_rows(records[name], p), level, "control_error")
        crossing = work_to_reach(rol, value, "control_error") if value is not None else None
        text = ("never" if crossing is None
                else f"between {crossing[0]:.2f} and {crossing[1]:.2f}")
        lines.append(f"reverse: {name} has E {value!r} at {level:g}; U-ROL reaches it {text}")
    return lines


def krylov_lines(name, record):
    """One line per Krylov solve of a TAO record."""
    lines = []
    for row in record["iterations"]:
        for s in row.get("krylov_solves") or []:
            ritz = s.get("ritz_values") or []
            lines.append(
                f"{name} iteration {row['iteration']}: {s.get('iterations')} products "
                f"({s.get('hessian_product', 'full')}), {s.get('reason_name')}, radius "
                f"{s.get('trust_radius')}, step {s.get('step_norm')}, Ritz "
                f"[{min(ritz) if ritz else float('nan'):.4g}, "
                f"{max(ritz) if ritz else float('nan'):.4g}], line search "
                f"{row.get('step_length')}")
    return lines


def report(records, result):
    """The lines of the rule's output."""
    p = result["prices"]
    lines = [f"pooled medians: forward {p['forward']:.1f} s, gradient {p['gradient']:.1f} s, "
             f"full product {p['hessian']}, Gauss-Newton product {p['gn_hessian']}; prices: "
             f"gradient {p['p_G']:.4f}, full product {p['p_H']}, Gauss-Newton {p['p_GN']}",
             f"E_floor = {result['E_floor']:.6e}; floor guard E_ROL >= "
             f"{FLOOR_GUARD * result['E_floor']:.6e}"]
    for name, end in result["pooled"]["runs"].items():
        lines.append(f"{name}: final work {end['end']:.2f}, {end['kind']}, stop reason "
                     f"{end['stop_reason']!r}, segments {records[name].get('segments')}")
    for name in TAO_ARMS:
        if name not in result["pooled"]:
            continue
        lines += describe(result["pooled"][name]["rule"],
                          f"{name} against U-ROL, control error (the rule)")
        lines += describe(result["pooled"][name]["J"], f"{name} against U-ROL, J (reading)")
        lines += describe(result["own"][name]["rule"],
                          f"{name} against U-ROL, control error, own prices (reading)")
        for key, label in (("J", "the J reading"),):
            if result["pooled"][name][key]["class"] != result["pooled"][name]["rule"]["class"]:
                lines.append(f"NOTE: {label} gives {result['pooled'][name][key]['class']!r} "
                             f"for {name}, the rule {result['pooled'][name]['rule']['class']!r}")
        if result["own"][name]["rule"]["class"] != result["pooled"][name]["rule"]["class"]:
            lines.append(f"NOTE: the own prices give {result['own'][name]['rule']['class']!r} "
                         f"for {name}, the pooled prices "
                         f"{result['pooled'][name]['rule']['class']!r}")
    if "U-GN against U-Newton" in result["pooled"]:
        lines += describe(result["pooled"]["U-GN against U-Newton"]["rule"],
                          "U-GN against U-Newton, control error (reading)")
    lines += table_lines(records, p, result["E_floor"])
    lines += reverse_lines(records, p, result["pooled"])
    for name in TAO_ARMS:
        if name in records:
            lines += krylov_lines(name, records[name])
    for name, messages in result["validity"].items():
        lines.append(f"valid {name}: {not messages}")
        lines += [f"  {m}" for m in messages]
    for name, cls in result["classes"].items():
        lines.append(f"CLASS {name}: {cls}")
    lines.append(f"VERDICT: {result['verdict']}")
    return lines


def read_arm(texts):
    """The chained record of one arm from its segment arguments."""
    segments = []
    for text in texts:
        path, lost = parse_segment(text)
        segments.append((path, load(path), lost))
    return chain(segments)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rol", action="append", required=True,
                        help="U-ROL record; repeat for restart segments, PATH@SECONDS for "
                             "a cut segment")
    parser.add_argument("--newton", action="append", default=[], help="U-Newton record")
    parser.add_argument("--gn", action="append", default=[], help="U-GN record")
    parser.add_argument("--json", default=None, help="write the result to this file")
    args = parser.parse_args(argv)
    records, chain_messages = {}, {}
    for name, texts in (("U-ROL", args.rol), ("U-Newton", args.newton), ("U-GN", args.gn)):
        if texts:
            records[name], chain_messages[name] = read_arm(texts)
    if len(records) < 2:
        parser.error("give U-ROL and at least one of --newton and --gn")
    result = verdict(records, validity_messages=chain_messages)
    print("\n".join(report(records, result)))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
