"""The rule of part 5 of the box studies (NOTES/team/next-ideas/PLAN-5.md, revision 3).

Usage (standard library):
    python part5_rule.py a  --run R-AL=... --run N-AL=... --run G-AL=... --run R-L2=... \
        --run N-L10=... --run G-L22=... [--run R-A22=... N-L0 N-L22 N-L50 G-L50 G-L10 G-CL-T]
        --floor-json gates/floor.json [--merged R-L2=merged.json --replay R-L2=replay.json]
        [--checks checks.json] [--json a.json]
    python part5_rule.py t  --run G-B-T=... --run G-CL-T=... --run G-C-T=... --run G-L22=...
        --run R-L2=... --beta-json part1/beta.json --floor-json ... [--reading T-GN-R=...]
    python part5_rule.py b2 --run Q-J=... --run Q-L22=... --run R-L2=... --run R-A22=...
    python part5_rule.py b3 --run A-20-1=... --run A-025-025=... --run A-5-1=... ...
    python part5_rule.py b5 --run R-D1=... --run R-L2=... --run R-I=... \
        --precheck precheck-R-L2.json --precheck-lambda1 <lambda_1 of S-T-L0>
    python part5_rule.py v  --run V-RG=... --run V-GG=... --run H-TU=... --run G-TU=... \
        --run R-I=... --run G-I=... --run R-TU=... --run R-L2=...

The primary measure of every verdict here is the lateral error (DECISIONS items 37 (4) and
38): ``control_error_lateral`` per row, judged with the classes of ``path_rule.judge``
(work test 1/3, ratio test 2, undecided from 1.5, reverse tests), through this module's
own code (``lateral_compare``, ``lateral_judge``):

- the value at a level W is the lateral error of the last row at or below W whose value is
  not None; a level is not evaluable when no such row lies in [W/2, W] (for either run);
  this window applies to the lateral measure only;
- floor guard: a level counts only if the lateral error of the reference at that level is
  at least ``2 x 0.0216`` (the lateral floor, gate W8 of part 2). The guard reads the
  lateral column of the reference. The lateral floor is never passed as ``e_floor`` to
  ``unregularised_rule.compare`` or ``path_rule.judge``: their guard reads
  ``control_error`` whatever the judged key is (REVIEW-5 finding 13).

A level that is not evaluable or fails the guard is dropped from the candidate levels of
``compare``, which then takes the largest remaining covered level (the way the E floor
guard replaces a level). The E verdict (``path_rule.judge`` with ``e_floor`` 6.80e-4, the
committed rule, no window) stands beside every lateral verdict. When a record of a pair
holds no per-row lateral error, the pair gets the E verdict alone, labelled "E verdict:
the partner has no per-row lateral error". The five replayed partners (item P) carry the
column through the merged records of ``check_replay.py``; the rule refuses a merged record
whose ``lateral_source`` md5 does not match its replay file.

Work: rows are priced with ``unregularised_rule.prices`` pooled over the records of the
item; a two-stage record (items V and H-TU) is priced stage by stage, each stage at the
prices of its own forward model pooled over the V and H-TU records and R-I, G-I, R-TU,
G-TU (``two_stage_rows``).

Items: ``a`` (L continuation, section 4.5), ``t`` (true layer average, 3.3), ``b2``
(BQNKLS, 8.4), ``b3`` (A-5-025, 9.3), ``b5`` (R-D1, 11.3), ``v`` (two-stage, 6.4, and H-TU,
7.2). B1 and the record parts of B5 are in ``cause_analysis.py``.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cylindrical"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unregularised_rule as ur  # noqa: E402
import path_rule as pr  # noqa: E402
import ideas_rule as ir  # noqa: E402
import cause_analysis as ca  # noqa: E402
import check_replay  # noqa: E402
import stage_rule  # noqa: E402

LATERAL = "control_error_lateral"
LATERAL_FLOOR = 0.0216
LATERAL_GUARD = ur.FLOOR_GUARD * LATERAL_FLOOR
E0 = ir.E0
START_E_TOLERANCE = 1e-12
IDENTITY_TOLERANCE = 1e-12
NO_COLUMN = "E verdict: the partner has no per-row lateral error"
BETA_JSON_MD5 = "db64c90e1e44244a107134f0a639e041"
L22 = pr.L22
B3_BUDGET = 400.0
B3_FAILS = 0.05
B3_WORKS = 0.03
B3_LEVEL = 400.0
N_L0_E_400 = 0.0265
PRECHECK_FRACTION = 0.1
SWITCH_WORK = 200.0
WORK_TOLERANCE = 1e-9

# ---------------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------------

LENGTH_SPECS = {"R-AL": f"0.5:150,{L22!r}:350,0",
                "N-AL": f"0.5:150,{L22!r}:350,0.1",
                "G-AL": f"0.5:150,{L22!r}:350,0.1"}
LENGTH_BASES = {"R-AL": "R-A22", "N-AL": "N-L22", "G-AL": "G-L22"}
# The best fixed-L partner of each method (constants; PLAN-5.md 1.2; a test shows that
# they are the best path-study arms of their family at work 800).
PARTNERS = {"R-AL": "R-L2", "N-AL": "N-L10", "G-AL": "G-L22"}
# Stage 0 of N-AL and G-AL repeats N-L50 and G-L50 (PLAN-5.md 4.2).
STAGE0_IDENTITY = {"N-AL": "N-L50", "G-AL": "G-L50"}
# The fixed-L record of each L of a family, for the stage readings.
FIXED_L = {"R": {0.0: "R-L2", L22: "R-A22"},
           "N": {0.0: "N-L0", 0.1: "N-L10", L22: "N-L22", 0.5: "N-L50"},
           "G": {0.1: "G-L10", L22: "G-L22", 0.5: "G-L50"}}
SAME_FAMILY = {"R-AL": ("R-A22",), "N-AL": ("N-L0", "N-L22", "N-L50"),
               "G-AL": ("G-L50",)}
REPLAYED = ("R-L2", "N-L10", "G-L22", "R-I", "G-TU")

STAGE_ARMS = {"V-RG": ("R-I", "G-TU"), "V-GG": ("G-I", "G-TU"), "H-TU": ("R-TU", "G-TU")}


def _length_arm(name):
    spec = dict(pr.ARMS[LENGTH_BASES[name]], L=0.5)
    spec.update(kind="length", base=LENGTH_BASES[name], length_schedule=LENGTH_SPECS[name],
                mean="true-average", partner=PARTNERS[name])
    return spec


def _ideas(spec, kind):
    return dict(spec, kind=kind)


ARMS = {
    "R-AL": _length_arm("R-AL"),
    "N-AL": _length_arm("N-AL"),
    "G-AL": _length_arm("G-AL"),
    # The conditional partner of G-AL at the final L (PLAN-5.md 4.2).
    "G-L10": dict(pr.ARMS["G-L22"], L=0.1, kind="fixed"),
    # Item T: fixed beta and beta-with-L with the true layer average (section 3.2).
    "G-B-T": _ideas(dict(ir.ARMS["G-B"], part=5, reg=ir._fixed(1.0, mean="true-average"),
                         partner="G-L22"), "ideas"),
    "G-CL-T": _ideas(dict(ir.ARMS["G-CL"], part=5, reg=ir._staged("G-CL", mean="true-average"),
                          partner="G-C-T"), "ideas"),
    # Item B2: Q-L22 with J0 = gamma_k A (section 8.3).
    "Q-J": dict(pr.ARMS["Q-L22"], kind="q", j0_rescale=True),
    # Item B3: anisotropic A with the G-L22 settings, budget 400 (section 9.2).
    "A-20-1": _ideas(dict(ir.ARMS["A-5-1"], part=5, L_h=2.0, L_v=0.1, partner="A-5-1"),
                     "aniso"),
    "A-025-025": _ideas(dict(ir.ARMS["A-5-025"], part=5, L_h=0.025, L_v=0.025,
                             partner="A-5-025"), "aniso"),
    # Item B5: ROL with the deflated metric (section 11.3).
    "R-D1": dict(pr.ARMS["R-L2"], kind="deflate"),
    # Items V and H-TU (sections 6.2 and 7.2).
    "V-RG": {"kind": "two-stage", "family": "G", "stages": STAGE_ARMS["V-RG"],
             "switch_work": SWITCH_WORK},
    "V-GG": {"kind": "two-stage", "family": "G", "stages": STAGE_ARMS["V-GG"],
             "switch_work": SWITCH_WORK},
    "H-TU": {"kind": "two-stage", "family": "G", "stages": STAGE_ARMS["H-TU"],
             "switch_work": SWITCH_WORK},
}


class RuleError(Exception):
    """An input that the rule must refuse."""


def load(path):
    with open(path) as f:
        return json.load(f)


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def family(name):
    if name in ARMS:
        return ARMS[name]["family"]
    return ir.family(name)


def model(name, record=None):
    """T, TU or I of a single-model arm."""
    if name in ARMS and ARMS[name]["kind"] in ("length", "fixed", "q", "deflate"):
        return "T"
    if name in ARMS and ARMS[name]["kind"] in ("ideas", "aniso"):
        return "T"
    return ir.model(name)


def stage_arm_spec(arm):
    """The settings of a stage arm in the form of the SPEC files (two_stage.py)."""
    spec = ir.ARMS[arm]
    hessian = spec["hessian_choice"] if spec["family"] != "R" else None
    tao = None
    if spec["tao_options"]:
        tao = {k: v for k, v in spec["tao_options"].items() if k != "tao_bnk_ksp_max_it"}
    return {"arm": arm, "model": ir.model(arm), "optimiser": spec["optimiser"],
            "prior_L": spec["L"], "initial_radius": spec["initial_radius"],
            "krylov_max_it": spec["krylov_max_it"], "hessian": hessian,
            "tao_options": tao, "surface": spec["surface"], "alpha_u": spec["alpha_u"]}


def spec_file(name):
    """The SPEC of a two-stage arm as ``gadi/two_stage_<name>.json`` must hold it."""
    a, b = ARMS[name]["stages"]
    return {"name": name, "switch_work": ARMS[name]["switch_work"],
            "stages": [stage_arm_spec(a), stage_arm_spec(b)]}


# ---------------------------------------------------------------------------------
# Merged records of the replayed partners
# ---------------------------------------------------------------------------------

def check_merged(name, merged, replay_path):
    """Refuse a merged record whose ``lateral_source`` does not name this replay file."""
    source = merged.get("lateral_source") or {}
    if not source.get("md5"):
        raise RuleError(f"{name}: the merged record has no lateral_source")
    actual = file_md5(replay_path)
    if source["md5"] != actual:
        raise RuleError(f"{name}: lateral_source md5 {source['md5']} does not match the "
                        f"replay file {replay_path} ({actual})")
    return merged


def has_column(record):
    """Whether the record holds the lateral error per row (a value that is not None in at
    least one row; a failed reading is None and is skipped)."""
    return any(row.get(LATERAL) is not None for row in record.get("iterations") or [])


# ---------------------------------------------------------------------------------
# The lateral measure
# ---------------------------------------------------------------------------------

def value_of(rows, level, key):
    """``key`` of the last row at or below ``level``; None when there is no such row or the
    row lacks the key (a record without the lateral column)."""
    eligible = [r for r in rows if r["work"] <= level]
    return eligible[-1].get(key) if eligible else None


def lateral_run(run):
    """The ``Run`` with the rows that hold a lateral value; None when there is none.

    ``end`` stays the work of the last row of the full run, so that the coverage of a
    level does not depend on which rows hold a value (REVIEW-IMPL-5 finding 2).
    """
    rows = [r for r in run.rows if r.get(LATERAL) is not None]
    if not rows:
        return None
    out = ur.Run(run.name, rows, run.stop_reason)
    out.end = run.end
    return out


def lateral_value(run, level):
    """``(value, row)`` of the last row at or below ``level`` with a lateral value, when
    that row lies in [level/2, level]; ``(None, None)`` otherwise."""
    value, row = ur.value_at(run.rows, level, LATERAL)
    if row is None or row["work"] < level / 2.0:
        return None, None
    return value, row


def lateral_levels(challenger, reference, reading):
    """The candidate levels up to ``reading`` that both runs can evaluate and that pass
    the lateral floor guard, with a note for each dropped level.

    When the reading level itself has no row in [W/2, W] for either run, the reading is
    not evaluable (no candidate level at all): a lower level would repeat older data
    under the label of the later reading. Only the floor guard drops a level and lets a
    lower one replace it, as in the E rule.
    """
    valid, notes = [], []
    missing = [run.name for run in (challenger, reference)
               if lateral_value(run, reading)[1] is None]
    if missing:
        return [], [f"lateral: the reading {reading:g} is not evaluable (no row of "
                    f"{missing} in [{reading / 2:g}, {reading:g}])"]
    for level in pr.levels_to(reading):
        missing = [run.name for run in (challenger, reference)
                   if lateral_value(run, level)[1] is None]
        if missing:
            notes.append(f"lateral: {level:g} not evaluable (no row of {missing} in "
                         f"[{level / 2:g}, {level:g}])")
            continue
        value = lateral_value(reference, level)[0]
        if value < LATERAL_GUARD:
            notes.append(f"lateral floor guard: {level:g} not valid ({reference.name} "
                         f"{value:.4g} below {LATERAL_GUARD:.4g})")
            continue
        valid.append(level)
    return valid, notes


def lateral_compare(challenger, reference, reading):
    """``unregularised_rule.compare`` on the lateral error at one reading level, with the
    window and the lateral floor guard of this module (never through ``e_floor``)."""
    valid, notes = lateral_levels(challenger, reference, reading)
    if not valid:
        return {"key": LATERAL, "class": ur.NOT_EVALUABLE, "level": None, "works": None,
                "notes": notes}
    out = ur.compare(challenger, reference, LATERAL, None, tuple(valid))
    out["notes"] = notes + out["notes"]
    return out


def lateral_judge(challenger, reference):
    """``path_rule.judge`` on the lateral error, both directions, with this module's guard.

    Args:
        challenger, reference: ``Run`` objects with the lateral rows only
            (``lateral_run``).
    """
    forward = {w: lateral_compare(challenger, reference, w) for w in pr.READINGS}
    reverse = {w: lateral_compare(reference, challenger, w) for w in pr.READINGS}
    c = {w: r["class"] for w, r in forward.items()}
    v = {w: r["class"] for w, r in reverse.items()}
    return {"forward": forward, "reverse": reverse, "classes": c, "reverse_classes": v,
            "verdict": pr.verdict(c[400.0], c[800.0], v[400.0], v[800.0])}


def pair(first, second, runs, records, e_floor, offline=None):
    """The verdict of one pair: lateral (deciding) and E beside, or E alone (labelled).

    Returns:
        dict with ``E`` (the result of ``path_rule.judge``), ``lateral`` (that of
        ``lateral_judge`` or None), ``verdict`` (the deciding one), ``measure`` and
        ``label``.
    """
    e = pr.judge(runs[first], runs[second], e_floor)
    out = {"E": e, "E_verdict": e["verdict"], "lateral": None, "lateral_verdict": None}
    if has_column(records[first]) and has_column(records[second]):
        lat = lateral_judge(lateral_run(runs[first]), lateral_run(runs[second]))
        out.update(lateral=lat, lateral_verdict=lat["verdict"], verdict=lat["verdict"],
                   measure="lateral", label=None)
    else:
        out.update(verdict=e["verdict"], measure="E", label=NO_COLUMN)
        offline = offline or {}
        out["final_lateral"] = {first: offline.get(first), second: offline.get(second)}
    return out


# ---------------------------------------------------------------------------------
# Work
# ---------------------------------------------------------------------------------

def stage_times(record):
    """``[(model, {times})]`` of the stages of a two-stage record (call times split at the
    offsets of each stage)."""
    stages = record["stages"]
    keys = {"forward": "forward_times", "gradient": "gradient_times",
            "hessian": "hessian_times", "gn_hessian": "gn_hessian_times"}
    out = []
    for k, stage in enumerate(stages):
        start = stage["start_times"]
        end = stages[k + 1]["start_times"] if k + 1 < len(stages) else None
        times = {}
        for short, key in keys.items():
            values = record.get(key) or []
            times[key] = values[start[short]:(end[short] if end else None)]
        out.append((stage["model"], times))
    return out


def model_prices(records):
    """Prices per forward model, pooled over the stages and records of each model.

    Args:
        records: dict by name; a two-stage record contributes each stage to its model.
    """
    pools = {}
    for name, record in records.items():
        if record.get("optimiser") == "two-stage":
            for m, times in stage_times(record):
                pools.setdefault(m, []).append(times)
        else:
            pools.setdefault(model(name), []).append(record)
    return {m: ur.prices(pool) for m, pool in pools.items()}


def _priced(counts, p):
    work = counts["forward"] + p["p_G"] * counts["adjoint"]
    for count, price in (("hessian", "p_H"), ("gn_hessian", "p_GN")):
        if counts.get(count):
            if p[price] is None:
                raise RuleError(f"a row holds {count} products and the model has no price")
            work += p[price] * counts[count]
    return work


def two_stage_rows(record, prices):
    """The rows of a two-stage record with the rule work.

    The work of a stage-1 row is its counts at the prices of the stage-1 model; the work
    of a stage-2 row is the work of the last stage-1 row plus the increase of each count
    since that row (the taping run of problem 2 and the first evaluation included) at the
    prices of the stage-2 model.
    """
    rows = record["iterations"]
    keys = ("forward", "adjoint", "hessian", "gn_hessian")
    out, base, base_work = [], None, None
    for row in rows:
        p = prices[row["model"]]
        if row["stage"] == 0:
            work = _priced({k: row.get(k) or 0 for k in keys}, p)
            base, base_work = row, work
        else:
            if base is None:
                raise RuleError("a stage-2 row before any stage-1 row")
            work = base_work + _priced({k: (row.get(k) or 0) - (base.get(k) or 0)
                                        for k in keys}, p)
        out.append(dict(row, work=work))
    return out


def priced_runs(records, groups=None, pool=None, per_model=False):
    """``Run`` objects: single-model records with prices pooled over ``groups`` (dict of
    lists of names; None: one group of all single-model records), two-stage records with
    ``model_prices`` of all records.

    Args:
        pool: names whose call times give the prices of every single-model record (item
            a: the AL records and their partners); None pools each group over itself.
        per_model: price the single-model records with ``model_prices`` too, so that
            every row of one model carries one price set (item V, PLAN-5.md 6.3).
    """
    runs = {}
    single = [n for n, r in records.items() if r.get("optimiser") != "two-stage"]
    if per_model:
        prices = {"per model": model_prices(records)}
        for n, record in records.items():
            p = prices["per model"]
            rows = (two_stage_rows(record, p) if n not in single
                    else ur.priced_rows(record, p[model(n)]))
            runs[n] = ur.Run(n, rows, record.get("stop_reason"))
        return runs, prices
    groups = groups or {"all": single}
    prices = {}
    for group, names in groups.items():
        p = ur.prices([records[n] for n in (pool if pool is not None else names)])
        prices[group] = p
        for n in names:
            runs[n] = ur.Run(n, ur.priced_rows(records[n], p), records[n].get("stop_reason"))
    two = [n for n in records if n not in single]
    if two:
        per_model = model_prices(records)
        prices["per model"] = per_model
        for n in two:
            runs[n] = ur.Run(n, two_stage_rows(records[n], per_model),
                             records[n].get("stop_reason"))
    return runs, prices


def in_run_work(counts, times, hessian_price=1.96, gn_hessian_price=2.0):
    """``optimisers.Recorder.work`` from counts and the call-time lists of the moment."""
    def mean(values):
        return sum(values) / len(values) if values else None
    f = mean(times["forward_times"])
    h, gn = mean(times["hessian_times"]), mean(times["gn_hessian_times"])
    price = h / f if f and h else hessian_price
    gn_price = gn / f if f and gn else gn_hessian_price
    work = counts["forward"] + counts["adjoint"] + price * counts["hessian"]
    if counts["gn_hessian"]:
        work += gn_price * counts["gn_hessian"]
    return work


# ---------------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------------

def stage_rows(record):
    out = {}
    for row in record["iterations"]:
        out.setdefault(row.get("stage"), []).append(row)
    return out


def rows_identical(rows, reference_rows):
    """Whether rows equal the reference rows: E and J bitwise, or to 1e-12 with equal
    Krylov counts and stop reasons. Returns ``(ok, text)``."""
    if len(reference_rows) < len(rows):
        return False, (f"{len(rows)} rows to compare, the reference holds "
                       f"{len(reference_rows)}")
    bitwise = True
    for i, (a, b) in enumerate(zip(rows, reference_rows)):
        for key in ("J", "control_error"):
            if a.get(key) != b.get(key):
                bitwise = False
                if pr.relative_difference(a[key], b[key]) > IDENTITY_TOLERANCE:
                    return False, f"row {i}: {key} {a[key]!r} against {b[key]!r}"
        if check_replay.solves_of(a) != check_replay.solves_of(b):
            return False, f"row {i}: Krylov solves {check_replay.solves_of(a)} against " \
                          f"{check_replay.solves_of(b)}"
    return True, "bitwise" if bitwise else "to 1e-12 with equal Krylov solves"


OWN_STOPS = ("TAO converged reason", "ROL status test")


def own_stop(reason):
    """Whether a stage reason names the optimiser's own stop (REVIEW-IMPL-5, answer 4)."""
    return any((reason or "").startswith(text) for text in OWN_STOPS)


def own_stop_notes(record):
    """One note for every stage before the last that the optimiser ended by its own test
    (accepted: the schedule was shortened by the optimiser)."""
    stages = record.get("stages") or []
    return [f"stage {s['stage']} ended by the optimiser's own stop at work "
            f"{s.get('end_work', float('nan')):.1f} ({s.get('reason')!r}): the schedule "
            "was shortened by the optimiser"
            for s in stages[:-1] if own_stop(s.get("reason"))]


def length_messages(name, record, references=None, tiny=False):
    """The items of PLAN-5.md 4.5 beyond the settings of the base arm.

    ``tiny``: a gate run with small end works; the schedule of the record is tested (its
    L values must be the arm's).
    """
    spec = ARMS[name]
    messages = []
    planned = stage_rule.length_schedule(spec["length_schedule"])
    if tiny:
        try:
            own = stage_rule.length_schedule(record.get("length_schedule") or "")
        except ValueError as error:
            return [f"length_schedule: {error}"]
        if [s["L"] for s in own] != [s["L"] for s in planned]:
            messages.append(f"length_schedule {record.get('length_schedule')!r} has other "
                            f"L than the arm {spec['length_schedule']!r}")
        planned = own
    elif record.get("length_schedule") != spec["length_schedule"]:
        messages.append(f"length_schedule {record.get('length_schedule')!r}, the arm has "
                        f"{spec['length_schedule']!r}")
    if record.get("schedule") != planned:
        messages.append("the stages of the record differ from the length schedule")
    if record.get("stage_limits") != stage_rule.limits_record(stage_rule.LENGTH_LIMITS):
        messages.append(f"stage limits {record.get('stage_limits')!r} are not all off")
    if record.get("stall_ratio") is not None:
        messages.append(f"stall_ratio {record.get('stall_ratio')!r}: the J-stall test is "
                        "outside this approval (R-ALS)")
    if record.get("prior_mean") != spec["mean"]:
        messages.append(f"prior_mean {record.get('prior_mean')!r}, the arm has "
                        f"{spec['mean']!r}")
    if record.get("reg_beta") is not None:
        messages.append(f"reg_beta {record.get('reg_beta')!r} in a length run")
    rows = record["iterations"]
    for row in rows:
        stage = row.get("stage")
        if stage is None or not 0 <= stage < len(planned):
            messages.append(f"row {row.get('iteration')} has stage {stage!r}")
            break
        if row.get("beta") != 0.0 or row.get("prior_term") != 0.0:
            messages.append(f"row {row.get('iteration')}: beta {row.get('beta')!r} and "
                            f"prior_term {row.get('prior_term')!r}, both must be 0.0")
            break
        if row.get("prior_L") != planned[stage]["L"]:
            messages.append(f"row {row.get('iteration')}: prior_L {row.get('prior_L')!r}, "
                            f"stage {stage} has {planned[stage]['L']!r}")
            break
    by_stage = stage_rows(record)
    stages = record.get("stages") or []
    reasons = {s["stage"]: s.get("reason") for s in stages}
    for k, stage in enumerate(planned[:-1]):
        mine = by_stage.get(k) or []
        later = by_stage.get(k + 1)
        if later is None or own_stop(reasons.get(k)):
            continue
        inner = [r for r in mine if (r.get("stage_iteration") or 0) >= 1]
        if not inner or inner[-1]["work"] < stage["end_work"]:
            messages.append(f"stage {k} ended before its end work {stage['end_work']:g}")
        elif any(r["work"] >= stage["end_work"] for r in inner[:-1]):
            messages.append(f"stage {k} went on after a row at or above its end work "
                            f"{stage['end_work']:g}")
    for k in range(1, len(stages)):
        first = (by_stage.get(stages[k]["stage"]) or [None])[0]
        if first is None:
            messages.append(f"stage {k} has no row")
            continue
        counts = stages[k]["start_counts"]
        restart = (first["forward"] - counts["forward"], first["adjoint"] - counts["adjoint"])
        if restart != (1, 1):
            messages.append(f"stage {k} restart (forward, gradient) {restart}, not (1, 1)")
    other = STAGE0_IDENTITY.get(name)
    if other and not tiny and other not in (references or {}):
        messages.append(f"stage-0 identity not checked: {other} missing")
    if other and references and other in references:
        mine = [r for r in by_stage.get(0) or []]
        ok, text = rows_identical(mine[:-1] if len(by_stage) > 1 else mine,
                                  references[other]["iterations"])
        if not ok:
            messages.append(f"stage-0 rows differ from {other}: {text}")
    return messages


def two_stage_messages(name, record, references=None, tiny=False):
    """The items of PLAN-5.md 6.4 (and 7.2) on a two-stage record.

    ``tiny``: a gate run whose SPEC carries a small switch work; the switch work of the
    record's SPEC is then the one tested.
    """
    spec = ARMS[name]
    messages = []
    if record.get("optimiser") != "two-stage":
        return [f"optimiser {record.get('optimiser')!r}, not a two-stage record"]
    planned = spec_file(name)
    w1 = spec["switch_work"]
    if tiny:
        w1 = (record.get("two_stage") or {}).get("switch_work", w1)
        planned["switch_work"] = w1
    if record.get("two_stage") != planned:
        messages.append("the SPEC of the record differs from the arms of the rule")
    settings = record.get("stage_settings") or []
    if len(settings) != 2:
        messages.append(f"{len(settings)} settings blocks, not 2")
    for k, block in enumerate(settings[:2]):
        arm = spec["stages"][k]
        messages += [f"stage {k} ({arm}): {m}" for m in stage_settings_messages(arm, block)]
    rows = record["iterations"]
    first_two = next((i for i, r in enumerate(rows) if r.get("stage") == 1), None)
    one = rows[:first_two] if first_two is not None else rows
    two = rows[first_two:] if first_two is not None else []
    models = [ir.model(a) for a in spec["stages"]]
    if any(r.get("model") != models[0] or r.get("stage") != 0 for r in one):
        messages.append(f"a stage-1 row with another model than {models[0]}")
    if models[0] != "TU" and any("velocity_misfit" in r for r in one):
        messages.append("a stage-1 row with a velocity term")
    if any(r.get("model") != models[1] or "velocity_misfit" not in r for r in two):
        messages.append(f"a stage-2 row without model {models[1]} or the velocity term")
    if not two:
        messages.append("no stage-2 row")
        return messages
    inner = [r for r in one if (r.get("stage_iteration") or 0) >= 1]
    stage1_reason = ((record.get("stages") or [{}])[0]).get("reason")
    if own_stop(stage1_reason):
        pass  # accepted with a note (own_stop_notes)
    elif not inner or inner[-1]["work"] < w1 or any(r["work"] >= w1 for r in inner[:-1]):
        messages.append(f"the switch row is not the first stage-1 row at or above {w1:g}")
    last, first = one[-1], two[0]
    jump = (first["forward"] - last["forward"], first["adjoint"] - last["adjoint"])
    if jump != (2, 1):
        messages.append(f"(forward, gradient) at the switch {jump}, not (2, 1): the taping "
                        "run and the first evaluation")
    switch = record.get("switch") or {}
    if switch.get("taping_forward") != 1:
        messages.append("the taping run of problem 2 is not counted")
    messages += switch_work_messages(record)
    if not tiny:
        expected = {"window": pr.WINDOW, "work_budget_requested": pr.BUDGET,
                    "max_it": pr.MAX_IT, "gradient_rtol": pr.GRADIENT_RTOL,
                    "initial_guess": "observed", "checkpoint": pr.REFERENCE_STATE}
        for key, value in expected.items():
            if record.get(key) != value:
                messages.append(f"{key} is {record.get(key)!r}, the plan has {value!r}")
        if spec["stages"][0] not in (references or {}):
            messages.append(f"stage-1 identity not checked: {spec['stages'][0]} missing")
    if references and spec["stages"][0] in references:
        partner = spec["stages"][0]
        ok, text = rows_identical(one[:-1], references[partner]["iterations"])
        if not ok:
            messages.append(f"stage-1 rows differ from {partner}: {text}")
    return messages


def stage_settings_messages(arm, block):
    """A settings block of a two-stage record against its stage arm."""
    spec = ir.ARMS[arm]
    messages = []
    for key in ("optimiser", "initial_radius", "krylov_max_it", "riesz"):
        if block.get(key) != spec[key]:
            messages.append(f"{key} {block.get(key)!r}, the arm has {spec[key]!r}")
    prior = block.get("prior") or {}
    if prior.get("sigma") != spec["sigma"] or prior.get("L") != spec["L"]:
        messages.append(f"prior sigma {prior.get('sigma')!r} and L {prior.get('L')!r}")
    if block.get("surface") != spec["surface"] or block.get("alpha_u") != spec["alpha_u"]:
        messages.append(f"model {block.get('surface')!r}, {block.get('alpha_u')!r}")
    if spec["family"] != "R" and block.get("hessian_choice") != spec["hessian_choice"]:
        messages.append(f"hessian_choice {block.get('hessian_choice')!r}")
    planned_tao = spec["tao_options"]
    if (block.get("tao_options") or None) != planned_tao:
        messages.append(f"TAO options {block.get('tao_options')!r}, the arm has {planned_tao!r}")
    walls = prior.get("wall_treatment") or {}
    if walls.get("bounds") != "pinned" or walls.get("operator_bc") != "dirichlet":
        messages.append(f"walls {walls!r}")
    weights = block.get("weights") or {}
    if weights.get("alpha_d") != 0.0 or weights.get("alpha_s") != 0.0:
        messages.append("a taped damping or smoothing term")
    return messages


def switch_work_messages(record):
    """The in-run work at the switch: at the last stage-1 row and at the first stage-2 row
    it equals ``Recorder.work`` of the counts and call times of that moment (the taping
    run and the first evaluation at the in-run prices; nothing reset, nothing lost)."""
    rows, stages = record["iterations"], record.get("stages") or []
    if len(stages) < 2:
        return []
    first_two = next(i for i, r in enumerate(rows) if r.get("stage") == 1)
    last, first = rows[first_two - 1], rows[first_two]
    offsets = stages[1]["start_times"]
    keys = {"forward_times": "forward", "gradient_times": "gradient",
            "hessian_times": "hessian", "gn_hessian_times": "gn_hessian"}

    def times(extra):
        return {key: (record.get(key) or [])[:offsets[short] + extra.get(short, 0)]
                for key, short in keys.items()}

    counts = ("forward", "adjoint", "hessian", "gn_hessian")
    before = in_run_work({k: last[k] for k in counts}, times({}))
    # The first evaluation of stage 2: one forward run and one gradient with times.
    after = in_run_work({k: first[k] for k in counts}, times({"forward": 1, "gradient": 1}))
    out = []
    for label, row, expected in (("last stage-1 row", last, before),
                                 ("first stage-2 row", first, after)):
        if abs(row["work"] - expected) > WORK_TOLERANCE * max(1.0, abs(expected)):
            out.append(f"in-run work of the {label} {row['work']!r}, the counts and times "
                       f"give {expected!r}")
    # The in-run work can fall a little at the switch of V-GG: the first replay of the new
    # tape is slow (kernel compilation, about 63 s against 46 s), which raises the pooled
    # mean forward time and re-prices the Gauss-Newton products of stage 1. The equality
    # above is the test; the change itself is a reading.
    return out


def validity(name, record, references=None, beta_json=None, tiny=False):
    """Why the record of arm ``name`` does not count; empty when it counts.

    Args:
        name: a part-5 arm, or a reused arm of the path study or parts 2 to 4.
        record: its record (a merged record for a replayed partner).
        references: dict by name of the records of the identity checks (N-L50, G-L50 for
            the stage 0 of N-AL and G-AL; R-I, G-I, R-TU for stage 1 of V-RG, V-GG, H-TU).
        beta_json: the beta.json of part 1 (items T and the part-2 records).
        tiny: the gate runs on the tiny state.
    """
    if not record.get("iterations"):
        return ["the record has no iteration row"]
    if name not in ARMS:
        return ir.validity(name, record, beta_json, tiny)
    spec = ARMS[name]
    kind = spec["kind"]
    if kind == "length":
        messages = pr.validity(spec["base"], record, tiny=tiny, spec=spec)
        messages += length_messages(name, record, references, tiny)
    elif kind == "fixed":
        messages = pr.validity(name, record, tiny=tiny, spec=spec)
    elif kind == "q":
        messages = pr.validity("Q-L22", record, tiny=tiny, spec=spec)
        if record.get("j0_rescale") is not True:
            messages.append("j0_rescale is not set")
        if any("j0_scale" not in r for r in record["iterations"]):
            messages.append("a row without j0_scale")
    elif kind == "deflate":
        messages = pr.validity("R-L2", record, tiny=tiny, spec=spec)
        deflate = record.get("deflate") or {}
        if deflate.get("point") != "truth" or deflate.get("L") != 0.0:
            messages.append(f"the deflation is not from the truth at L 0: {deflate!r}")
    elif kind in ("ideas", "aniso"):
        messages = ir.validity(name, record, beta_json, tiny, spec=spec)
        if kind == "aniso":
            messages = [m for m in messages if not m.startswith("work_budget_requested")]
            if not tiny and record.get("work_budget_requested") != B3_BUDGET:
                messages.append(f"work_budget_requested {record.get('work_budget_requested')!r}"
                                f", the arm has {B3_BUDGET!r}")
    elif kind == "two-stage":
        messages = two_stage_messages(name, record, references, tiny)
        messages += [f"recording error: {e}" for e in record.get("recording_errors") or []]
    else:
        raise RuleError(f"unknown kind {kind!r}")
    if not tiny and not has_column(record):
        messages.append(f"no row holds {LATERAL}")
    return messages


def common_messages(records):
    """Row 0 E of every record equals E0; the new records share one commit."""
    out = {}
    for name, record in records.items():
        e = record["iterations"][0]["control_error"]
        if pr.relative_difference(e, E0) > START_E_TOLERANCE:
            out.setdefault(name, []).append(f"row 0 E {e!r}, the common first guess has {E0!r}")
    new = [n for n in records if n in ARMS]
    commits = {(records[n].get("provenance") or {}).get("commit") for n in new}
    if None in commits:
        for n in new:
            if (records[n].get("provenance") or {}).get("commit") is None:
                out.setdefault(n, []).append("provenance commit is missing (CODE_COMMIT)")
    elif len(commits) > 1:
        for n in new:
            out.setdefault(n, []).append(f"the new records hold several commits: "
                                         f"{sorted(commits)}")
    return out


def validate(records, references=None, beta_json=None, checks=None):
    messages = {n: validity(n, r, references, beta_json) for n, r in records.items()}
    for n, extra in common_messages(records).items():
        messages[n] += extra
    for n, extra in (checks or {}).items():
        if n in messages:
            messages[n] += [f"check_part5: {m}" for m in extra]
    return messages, {n for n, m in messages.items() if not m}


def prepare(records, merged=None, replays=None):
    """Put the merged records of replayed partners in place of the old ones."""
    records = dict(records)
    for name, record in (merged or {}).items():
        if name not in REPLAYED:
            raise RuleError(f"{name} is not one of the replayed partners {REPLAYED}")
        if not replays or name not in replays:
            raise RuleError(f"the merged record of {name} needs its replay file (--replay)")
        records[name] = check_merged(name, record, replays[name])
    return records


# ---------------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------------

def _answer_a(verdict, method):
    if verdict in ("faster", "faster late"):
        return f"L continuation helps {method}"
    if verdict == "worse":
        return f"L continuation hurts {method}"
    return verdict


METHODS = {"R-AL": "ROL", "N-AL": "Newton", "G-AL": "Gauss-Newton"}


def stage_readings(name, run, record, runs):
    """E and lateral error at the end of each stage against the fixed-L record of the
    stage's L at the same work; end works, restart work and start radius."""
    out = []
    stages = record.get("stages") or []
    fam = ARMS[name]["family"]
    by_stage = {}
    for row in run.rows:
        by_stage.setdefault(row.get("stage"), []).append(row)
    for k, stage in enumerate(stages):
        rows = by_stage.get(stage["stage"]) or []
        if not rows:
            continue
        end = rows[-1]
        other = FIXED_L[fam].get(stage["L"])
        at = None
        if other in runs:
            value, ref_row = ur.value_at(runs[other].rows, end["work"], "control_error")
            lat = value_of(runs[other].rows, end["work"], LATERAL) if ref_row else None
            at = {"name": other, "E": value, "lateral": lat}
        previous = (by_stage.get(stages[k - 1]["stage"]) or [None])[-1] if k else None
        out.append({"stage": stage["stage"], "L": stage["L"],
                    "end_work_planned": stage.get("end_work_planned"),
                    "end_work_record": stage.get("end_work"), "end_work_rule": end["work"],
                    "E": end["control_error"], "lateral": end.get(LATERAL),
                    "fixed_L": at, "start_radius": stage.get("start_radius"),
                    "restart_work": (rows[0]["work"] - previous["work"]) if previous else None,
                    "reason": stage.get("reason")})
    return out


def apply_a(records, e_floor, references=None, checks=None, offline=None):
    al = [n for n in ("R-AL", "N-AL", "G-AL") if n in records]
    if not al:
        raise RuleError("item a needs at least one of R-AL, N-AL, G-AL")
    for need in ["R-L2"] + [PARTNERS[n] for n in al]:
        if need not in records:
            raise RuleError(f"item a needs the record of {need}")
    messages, valid = validate(records, references, checks=checks)
    pool = [n for n in records if n in al or n in PARTNERS.values()]
    runs, prices = priced_runs(records, pool=pool)
    out = {"item": "a", "valid": {n: n in valid for n in records}, "validity": messages,
           "prices": prices, "main": {}, "test1": {}, "readings": {}, "stages": {},
           "answers": {}, "notes": {}}
    for name in al:
        partner = PARTNERS[name]
        result = pair(name, partner, runs, records, e_floor, offline)
        ok = name in valid and partner in valid
        out["main"][name] = result
        out["answers"][name] = (_answer_a(result["verdict"], METHODS[name]) if ok
                                else "no verdict: a record is not valid")
        stops = own_stop_notes(records[name])
        if stops:
            out["notes"].setdefault(name, []).extend(stops)
            out["answers"][name] += "; the schedule was shortened by the optimiser"
        out["test1"][name] = pair(name, "R-L2", runs, records, e_floor, offline)
        if family(name) == "G":
            out["notes"].setdefault(name, []).append("class at 200 not read (few rows)")
        out["readings"][name] = {
            other: pair(name, other, runs, records, e_floor, offline)["verdict"]
            for other in SAME_FAMILY[name] if other in records}
        out["stages"][name] = stage_readings(name, runs[name], records[name], runs)
    if "G-AL" in records and "G-CL-T" in records:
        out["readings"]["G-AL against G-CL-T"] = pair("G-AL", "G-CL-T", runs, records,
                                                      e_floor, offline)["verdict"]
    if "G-AL" in out["main"]:
        out["G-L10"] = out["main"]["G-AL"]["verdict"] in ("faster", "faster late")
    return out


def bias_of(run):
    """The converged E and lateral error of a fixed-beta run (ideas_rule's test)."""
    if ir.converged_from_rows(run.rows):
        last = run.rows[-1]
        return {"converged": True, "E": last["control_error"], "lateral": last.get(LATERAL)}
    return {"converged": False, "E": None, "lateral": None}


T_PAIRS = (("G-C-T", "G-B-T", "continuation in beta against fixed beta"),
           ("G-B-T", "G-L22", "true-mean term in J against J = misfit"),
           ("G-CL-T", "G-C-T", "L with beta against beta alone"),
           ("G-CL-T", "G-L22", "true-mean term in J against J = misfit"))


def apply_t(records, e_floor, beta_json, beta_json_md5=None, checks=None, readings=None,
            offline=None):
    if beta_json_md5 is not None and beta_json_md5 != BETA_JSON_MD5:
        raise RuleError(f"beta.json md5 {beta_json_md5}, part 2 used {BETA_JSON_MD5}")
    messages, valid = validate(records, beta_json=beta_json, checks=checks)
    runs, prices = priced_runs(records)
    out = {"item": "t", "valid": {n: n in valid for n in records}, "validity": messages,
           "prices": prices, "pairs": {}, "readings": {}}
    for first, second, kind in T_PAIRS:
        if first in records and second in records:
            result = pair(first, second, runs, records, e_floor, offline)
            if first not in valid or second not in valid:
                result["verdict"] = "no verdict: a record is not valid"
            out["pairs"][(first, second)] = dict(result, kind=kind)
    if "R-L2" in records:
        out["test1"] = {n: pair(n, "R-L2", runs, records, e_floor, offline)["verdict"]
                        for n in ("G-B-T", "G-CL-T") if n in records}
    if "G-B-T" in records:
        out["readings"]["bias G-B-T"] = bias_of(runs["G-B-T"])
    if "G-CL-T" in records:
        out["readings"]["stage ends G-CL-T"] = ir.stage_ends(runs["G-CL-T"])
    if "G-AL" in records and "G-CL-T" in records:
        out["readings"]["G-AL against G-CL-T"] = pair("G-AL", "G-CL-T", runs, records,
                                                      e_floor, offline)["verdict"]
    for name, record in (readings or {}).items():
        own = ur.Run(name, ur.priced_rows(record, ur.own_prices({name: record})[name]),
                     record.get("stop_reason"))
        if "G-B-T" in runs:
            out["readings"][f"G-B-T against {name}"] = {
                w: (ur.value_at(runs["G-B-T"].rows, w, "control_error")[0],
                    ur.value_at(own.rows, w, "control_error")[0]) for w in pr.READINGS}
    return out


B2_TABLE = {(True, False): "cause: the J0 scale; the rescale fixes BQNKLS",
            (False, False): "the J0 scale causes the truncation, and the truncation does not "
                            "limit E",
            (True, True): "a gain without the mechanism; no fix identified",
            (False, True): "the rescale does not remove the truncation; the cause is not the "
                           "J0 scale alone"}


def covers_800(run):
    return run.end >= 800.0


def b2_answer(challenger, reference, challenger_record, e_floor):
    """The B2 table for a BQNKLS arm against Q-L22 (E verdicts; Q-L22 has no lateral
    column)."""
    for run in (challenger, reference):
        if not covers_800(run):
            raise RuleError(f"{run.name} ends at work {run.end:.1f}: judge needs work 800")
    result = pr.judge(challenger, reference, e_floor)
    faster = result["verdict"] in ("faster", "faster late")
    stall = ca.b2(challenger_record)["stall_present"]
    return {"verdict": result["verdict"], "classes": result["classes"], "faster": faster,
            "stall_present": stall, "answer": B2_TABLE[(faster, bool(stall))],
            "label": NO_COLUMN}


def apply_b2(records, e_floor, checks=None, offline=None, challenger="Q-J"):
    for need in (challenger, "Q-L22"):
        if need not in records:
            raise RuleError(f"item b2 needs {need}")
    messages, valid = validate(records, checks=checks)
    runs, prices = priced_runs(records)
    out = {"item": "b2", "valid": {n: n in valid for n in records}, "validity": messages,
           "prices": prices}
    out["table"] = b2_answer(runs[challenger], runs["Q-L22"], records[challenger], e_floor)
    out["mechanism"] = ca.b2(records[challenger])
    if "R-L2" in records:
        r = pair(challenger, "R-L2", runs, records, e_floor, offline)
        out["against R-L2"] = r["verdict"]
        out["cylinder candidate"] = r["verdict"] in ("faster", "faster late")
        out["early"] = {w: {"E": (ur.value_at(runs[challenger].rows, w, "control_error")[0],
                                  ur.value_at(runs["R-L2"].rows, w, "control_error")[0]),
                            "lateral": (value_of(runs[challenger].rows, w, LATERAL),
                                        value_of(runs["R-L2"].rows, w, LATERAL))}
                        for w in (50.0, 100.0, 200.0)}
    if "R-A22" in records:
        out["against R-A22"] = pair(challenger, "R-A22", runs, records, e_floor)["verdict"]
    scales = {}
    for a, b in ca.B2_WINDOWS:
        values = [r["j0_scale"] for r in runs[challenger].rows
                  if r.get("j0_scale") is not None and a < r["work"] <= b]
        scales[(a, b)] = statistics.median(values) if values else None
    out["median_j0_scale"] = scales
    return out


def b3_class(run, level=B3_LEVEL):
    """fails (E >= 0.05), works (E <= 0.03) or undecided at work 400; undecided also when
    the last row at or below 400 and the first row at or above it differ in class."""
    def cls(e):
        if e is None:
            return None
        return "fails" if e >= B3_FAILS else "works" if e <= B3_WORKS else "undecided"
    below = ur.value_at(run.rows, level, "control_error")[0]
    above = next((r["control_error"] for r in run.rows if r["work"] >= level), None)
    a, b = cls(below), cls(above)
    if a is None:
        return {"class": "undecided", "E": below, "E_above": above}
    if b is not None and a != b:
        return {"class": "undecided", "E": below, "E_above": above}
    return {"class": a, "E": below, "E_above": above}


B3_TABLE = {("fails", "works"): "the length ratio",
            ("works", "fails"): "the vertical length at the mesh scale",
            ("fails", "fails"): "either property alone",
            ("works", "works"): "only the two together"}


def b3_readings(record):
    solves = [s for row in record["iterations"] for s in row.get("krylov_solves") or []]
    rows = record["iterations"]
    return {"interior_at_bound": [(s.get("active_lower") or 0) + (s.get("active_upper") or 0)
                                  for s in solves],
            "first_step_E_change": (rows[1]["control_error"] - rows[0]["control_error"]
                                    if len(rows) > 1 else None),
            "largest_ritz": [s.get("ritz_max") for s in solves]}


def apply_b3(records, checks=None):
    messages, valid = validate(records, checks=checks)
    runs, prices = priced_runs(records)
    classes = {n: b3_class(runs[n]) for n in records}
    out = {"item": "b3", "valid": {n: n in valid for n in records}, "validity": messages,
           "prices": prices, "classes": classes, "N-L0 E at 400": N_L0_E_400,
           "readings": {n: b3_readings(records[n]) for n in ("A-20-1", "A-025-025", "A-5-025")
                        if n in records}}
    if "A-20-1" in records and "A-025-025" in records:
        key = (classes["A-20-1"]["class"], classes["A-025-025"]["class"])
        ok = "A-20-1" in valid and "A-025-025" in valid
        out["cause"] = (B3_TABLE.get(key, "not decided; the curves are reported") if ok
                        else "no verdict: a record is not valid")
    return out


def apply_b5(records, e_floor, precheck=None, precheck_lambda1=None, run_on_decision=False,
             checks=None, offline=None):
    for need in ("R-D1", "R-L2", "R-I"):
        if need not in records:
            raise RuleError(f"item b5 needs {need}")
    messages, valid = validate(records, checks=checks)
    groups = {}
    for n in records:
        groups.setdefault(model(n), []).append(n)
    runs, prices = priced_runs(records, groups)
    d_l2 = pair("R-D1", "R-L2", runs, records, e_floor, offline)
    d_i = pair("R-D1", "R-I", runs, records, e_floor, offline)
    i_d = pair("R-I", "R-D1", runs, records, e_floor, offline)
    quotient = None
    below = False
    if precheck is not None:
        if not precheck_lambda1:
            raise RuleError("the pre-check needs lambda_1 of S-T-L0")
        quotient = precheck["rayleigh_quotients"][0] / precheck_lambda1
        below = quotient < PRECHECK_FRACTION
    faster = d_l2["verdict"] in ("faster", "faster late")
    if below:
        answer = ("not decided: w does not carry the dominant curvature on ROL's path"
                  if run_on_decision else
                  "pre-check below the threshold: report to Sia before R-D1 is submitted")
    elif faster and d_i["verdict"] != "worse":
        answer = "the spectrum explains the gain of R-I"
    elif faster:
        answer = "partly the spectrum"
    elif d_l2["verdict"] == "no gain shown" and i_d["verdict"] in ("faster", "faster late"):
        answer = "the change of the forward model explains it"
    else:
        answer = "not decided"
    if not all(n in valid for n in ("R-D1", "R-L2", "R-I")):
        answer = "no verdict: a record is not valid"
    return {"item": "b5", "valid": {n: n in valid for n in records}, "validity": messages,
            "prices": prices, "R-D1 against R-L2": d_l2, "R-D1 against R-I": d_i,
            "R-I against R-D1": i_d["verdict"], "precheck_quotient": quotient,
            "answer": answer}


V_ANSWERS = {"V-RG": "the two-stage order", "V-GG": "the two-stage order",
             "H-TU": "the ROL start"}


def _answer_v(name, result):
    what = V_ANSWERS[name]
    verdict = result["verdict"]
    if verdict in ("faster", "faster late"):
        return f"{what} helps"
    if verdict == "faster early only":
        return f"{what} helps early"
    if verdict == "worse":
        return f"{what} hurts"
    return verdict


def switch_readings(name, run, record, runs):
    """E and lateral error at the switch against the stage-1 partner and against the
    single-model arms at the same work; the first stage-2 iterations; the memory."""
    rows = run.rows
    first_two = next((i for i, r in enumerate(rows) if r.get("stage") == 1), None)
    if first_two is None:
        return None
    switch = rows[first_two - 1]
    at = {}
    for other in ("R-I", "G-I", "R-TU", "G-TU"):
        if other in runs:
            at[other] = (value_of(runs[other].rows, switch["work"], "control_error"),
                         value_of(runs[other].rows, switch["work"], LATERAL))
    stage2 = {"iterations": rows[first_two - 1:],
              "gradients": [g for g in record.get("gradients") or []
                            if g["adjoint"] >= rows[first_two - 1]["adjoint"]]}
    first = ca.iterations(stage2)[:5]
    return {"switch_work": switch["work"], "E": switch["control_error"],
            "lateral": switch.get(LATERAL), "at_switch_work": at,
            "first_stage2": [{"rho_full": i["rho_full"], "reasons": i["reasons"]}
                             for i in first],
            "krylov_first_stage2": [check_replay.solves_of(r) for r in rows[first_two:
                                                                            first_two + 5]],
            "memory": (record.get("switch") or {}).get("memory_before"),
            "memory_after": (record.get("switch") or {}).get("memory_after")}


V_PAIRS = (("V-RG", "G-TU", "main"), ("V-GG", "G-TU", "main"), ("H-TU", "G-TU", "main"),
           ("V-RG", "V-GG", "stage-1 method in model I"),
           ("V-RG", "H-TU", "stage-1 model with ROL in both"))
VELOCITY_STATEMENT = ("Every result on velocities states the reasoning of "
                      "VELOCITY-REASONING.md section 3 with its own numbers (PLAN-5.md 1.5).")


def apply_v(records, e_floor, references=None, checks=None, offline=None):
    if "G-TU" not in records:
        raise RuleError("item v needs G-TU")
    messages, valid = validate(records, references, checks=checks)
    runs, prices = priced_runs(records, per_model=True)
    out = {"item": "v", "valid": {n: n in valid for n in records}, "validity": messages,
           "prices": prices, "pairs": {}, "answers": {}, "readings": {},
           "statement": VELOCITY_STATEMENT}
    for first, second, kind in V_PAIRS:
        if first in records and second in records:
            result = pair(first, second, runs, records, e_floor, offline)
            ok = first in valid and second in valid
            out["pairs"][(first, second)] = dict(result, kind=kind)
            if kind == "main":
                out["answers"][first] = (_answer_v(first, result) if ok
                                         else "no verdict: a record is not valid")
                stops = own_stop_notes(records[first])
                if stops:
                    out.setdefault("notes", {}).setdefault(first, []).extend(stops)
                    out["answers"][first] += ("; stage 1 was shortened by the optimiser "
                                              "before the switch work")
                out["answers"][first + " class at 400"] = (
                    result["lateral"]["classes"][400.0] if result["lateral"]
                    else result["E"]["classes"][400.0])
    for name in ("V-RG", "V-GG", "H-TU"):
        if name not in records:
            continue
        if "R-L2" in records:
            out.setdefault("test1", {})[name] = pair(name, "R-L2", runs, records, e_floor,
                                                     offline)["verdict"]
        for other in ("G-I", "R-I") + (("R-TU",) if name == "H-TU" else ()):
            if other in records:
                out["readings"][f"{name} against {other}"] = pair(
                    name, other, runs, records, e_floor, offline)["verdict"]
        out["readings"][f"{name} switch"] = switch_readings(name, runs[name], records[name],
                                                            runs)
    return out


ITEMS = {"a": apply_a, "t": apply_t, "b2": apply_b2, "b3": apply_b3, "b5": apply_b5,
         "v": apply_v}


# ---------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------

def _fmt(value, spec=".4g"):
    return "-" if value is None else format(value, spec)


def _pair_line(label, result):
    lat = result.get("lateral_verdict")
    text = (f"lateral {lat}; E {result['E_verdict']}" if lat is not None
            else f"{result['E_verdict']} ({result['label']})")
    return f"  {label}: {text}"


def report(out):
    lines = [f"item {out['item']}"]
    for name, m in out["validity"].items():
        if m:
            lines.append(f"INVALID {name}: " + "; ".join(m))
    for name, result in (out.get("main") or {}).items():
        lines.append(_pair_line(f"{name} against {PARTNERS[name]}", result))
        lines.append(f"     answer: {out['answers'][name]}")
        for note in (out.get("notes") or {}).get(name, []):
            lines.append(f"     note: {note}")
    for name, result in (out.get("test1") or {}).items():
        if isinstance(result, dict):
            lines.append(_pair_line(f"Test 1 {name} against R-L2", result))
        else:
            lines.append(f"  Test 1 {name} against R-L2: {result}")
    for (first, second), result in (out.get("pairs") or {}).items():
        lines.append(_pair_line(f"{result['kind']}: {first} against {second}", result))
    for name, answer in (out.get("answers") or {}).items():
        if out["item"] == "v":
            lines.append(f"  answer {name}: {answer}")
    for name, stages in (out.get("stages") or {}).items():
        for s in stages:
            fixed = s["fixed_L"]
            lines.append(f"  {name} stage {s['stage']} (L {s['L']:.4g}): end work planned "
                         f"{_fmt(s['end_work_planned'])}, rule {s['end_work_rule']:.1f}; E "
                         f"{s['E']:.4g}, lateral {_fmt(s['lateral'])}; fixed-L "
                         f"{fixed['name'] + ' E ' + _fmt(fixed['E']) if fixed else '-'}; "
                         f"start radius {_fmt(s['start_radius'])}, restart work "
                         f"{_fmt(s['restart_work'])}")
    if "table" in out:
        t = out["table"]
        lines.append(f"  B2: Q-J against Q-L22 {t['verdict']} ({t['label']}); stall "
                     f"{'present' if t['stall_present'] else 'absent'}: {t['answer']}")
    if "cause" in out:
        lines.append("  B3: classes at 400 " + ", ".join(
            f"{n} {c['class']} ({_fmt(c['E'])})" for n, c in out["classes"].items())
            + f"; N-L0 at 400 {N_L0_E_400}; cause: {out['cause']}")
    if out["item"] == "b5":
        lines.append(_pair_line("R-D1 against R-L2", out["R-D1 against R-L2"]))
        lines.append(_pair_line("R-D1 against R-I", out["R-D1 against R-I"]))
        lines.append(f"  pre-check quotient {_fmt(out['precheck_quotient'])}; answer: "
                     f"{out['answer']}")
    if out["item"] == "v":
        for name, notes in (out.get("notes") or {}).items():
            for note in notes:
                lines.append(f"  note {name}: {note}")
    for key, value in (out.get("readings") or {}).items():
        lines.append(f"  reading {key}: {value}")
    if out.get("statement"):
        lines.append(out["statement"])
    return "\n".join(lines)


def _json_ready(value):
    if isinstance(value, dict):
        def key(k):
            if isinstance(k, tuple) and all(isinstance(x, str) for x in k):
                return " against ".join(k)
            return str(k)
        return {key(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def parse_named(items, reader=load):
    out = {}
    for text in items:
        name, sep, path = text.partition("=")
        if not sep:
            raise RuleError(f"expected NAME=PATH, got {text!r}")
        out[name] = reader(path)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("item", choices=sorted(ITEMS))
    p.add_argument("--run", action="append", default=[], metavar="ARM=PATH")
    p.add_argument("--merged", action="append", default=[], metavar="ARM=PATH")
    p.add_argument("--replay", action="append", default=[], metavar="ARM=PATH")
    p.add_argument("--reference", action="append", default=[], metavar="ARM=PATH",
                   help="records of the identity checks (N-L50, G-L50, R-I, G-I, R-TU)")
    p.add_argument("--reading", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--floor-json", default=None)
    p.add_argument("--beta-json", default=None)
    p.add_argument("--checks", default=None)
    p.add_argument("--lateral-json", default=None)
    p.add_argument("--precheck", default=None)
    p.add_argument("--precheck-lambda1", type=float, default=None)
    p.add_argument("--run-on-decision", action="store_true")
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    replays = parse_named(args.replay, reader=lambda path: path)
    records = prepare(parse_named(args.run), parse_named(args.merged), replays)
    references = parse_named(args.reference)
    checks = None
    if args.checks:
        checks = {arm: entry.get("failures", []) for arm, entry in load(args.checks).items()}
    offline = ({n: v.get("lateral") for n, v in load(args.lateral_json).items()}
               if args.lateral_json else None)
    e_floor = pr.read_floor(args.floor_json) if args.floor_json else None
    if args.item in ("a", "t", "b2", "b5", "v") and e_floor is None:
        raise RuleError(f"item {args.item} needs --floor-json")
    if args.item == "a":
        out = apply_a(records, e_floor, references, checks, offline)
    elif args.item == "t":
        if not args.beta_json:
            raise RuleError("item t needs --beta-json")
        out = apply_t(records, e_floor, load(args.beta_json), file_md5(args.beta_json),
                      checks, parse_named(args.reading), offline)
    elif args.item == "b2":
        out = apply_b2(records, e_floor, checks, offline)
    elif args.item == "b3":
        out = apply_b3(records, checks)
    elif args.item == "b5":
        out = apply_b5(records, e_floor, load(args.precheck) if args.precheck else None,
                       args.precheck_lambda1, args.run_on_decision, checks, offline)
    else:
        out = apply_v(records, e_floor, references, checks, offline)
    print(report(out))
    if args.json:
        Path(args.json).write_text(json.dumps(_json_ready(out), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
