"""The rule of the box path study: which optimisation path reaches the truth with the least work.

Usage:
    python path_rule.py --run R-L2=R-L2/record.json --run Q-L0=Q-L0/record.json ... \
        --floor-json gates/floor.json --sigma-json gates/sigma.json \
        [--checks checks.json] [--json verdict.json]

    python path_rule.py --dry-run --e-floor 5.6e-5 --run R-L2=... --run N-L22=...

The question (DECISIONS.md items 29 to 31, Sia, 2026-12-01 and 2026-12-02). With J the
data misfit alone (noise-free data, no regularisation term), which path reaches the
true initial temperature with the least work? The regularisation operator
``A = c_d M + c_s K`` (``c_d = 1/sigma^2``, ``c_s = L^2/sigma^2``, Dirichlet form on the
fixed wall nodes) enters only as the inner product and the Krylov preconditioner. The
plan is NOTES/team/path-study/PLAN.md (revision 2), the review NOTES/team/path-study/REVIEW.md.
``ARMS`` holds the 16 arms; ``gadi/path_flags.sh`` holds their command lines, and
``test_path_rule.py`` checks that the two agree.

Measures. The control error ``E = ||m - T_true|| / ||T_true||`` is the primary measure,
J the secondary one. Every row is priced in forward runs with the medians pooled over
all records (``unregularised_rule.prices`` and ``priced_rows``).

Test 1, each arm X against the reference R-L2 (ROL L-BFGS, Dirichlet mass matrix), at
the reading levels 200, 400 and 800: ``unregularised_rule.compare`` with the candidate
levels 100, 200, ..., 800 cut to the reading level. It has the two ways to win of
``unregularised_rule.py``: the work test (X reaches ROL's E at ``W*`` within ``W*/3``
and holds it; undecided from ``W*/1.5``; counts only when ROL moved to 0.95 E_0) and
the ratio test (``E_ROL / E_X >= 2``; undecided from 1.5). The class is the higher of
the two. The floor guard replaces a level where ``E_ROL < 2 E_floor`` by the largest
valid lower level. The reverse test (R-L2 as challenger, X as reference) at the same
levels says when X is worse. ``verdict`` turns the classes at 400 and 800 (C) and the
reverse classes (V) into one verdict, in this order:

    not evaluable              C400 and C800 not evaluable
    faster                     C400 and C800 works
    faster early, worse late   C400 works and V800 works
    faster late                C800 works
    faster early only          C400 works
    worse                      V800 works, or V400 works and C800 is no gain shown
                               or not evaluable
    undecided                  C400 or C800 undecided
    no gain shown              all others

The class at 200 is printed beside the verdict; a Gauss-Newton arm has few rows, so
its value at 200 is not read (review finding 4). Test 1 is also run against
R-L2-free (g-adopt as shipped, free walls) as a reading; the report starts with a
flag when the two ROL runs differ by more than 1.5 in E at 400 or 800 (finding 8).

The fixed pairs (``PAIRS``, review finding 9), with the same test in both directions:
each L against L = 0 in the Q and N families and G-L50 against G-L22; N against Q
and G against Q and N at equal L; the radius pair N-L22-R against N-L22 and G-L22
against N-L22-R; the Krylov cap pair N-L22-K20 against N-L22; the sigma pair
Q-L22-S against Q-L22. A pair with no class above "no gain shown" in either
direction is "no difference shown" (``pair_label``). A pair whose forward verdict is
"no gain shown" and whose reverse verdict (second against first) is not prints both.

Test 2, the ranking of all valid runs by the work ``W_hi`` to reach each level of
the E ladder (0.10 to 0.0075), counted only up to work 800. A ladder level is valid
when it is at least ``2 E_floor``. The ranking level ``E_rank`` is the smallest valid ladder level that
at least half of the valid runs reach. Runs that do not reach it follow, ordered by
E at work 800. Neighbours whose ``W_hi`` differ by less than a factor 1.5 share a
tie group.

The cylinder set: R-L2 always; for each family Q, N and G its best arm (lowest
``W_hi`` at ``E_rank``, then lowest E at 800) if its verdict is "faster" or "faster
late". The Krylov cap of the cylinder's Newton and Gauss-Newton arms is 100 only
when N-L22-K20 is worse than N-L22, else 20 (review finding 17).

Validity (PLAN.md section 5.1). A record counts only if its settings equal its arm
(``validity``), it holds no recording error, row 0 has the common first guess (all
pinned arms equal to 1e-12 in E and 1e-10 in J), all records come from the same code
and the same reference state, and, when ``--checks`` is given, ``check_path.py``
found that the run used its planned options. An invalid record gives no class and
no rank.

Only the standard library is used, so the script runs anywhere.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cylindrical"))
import unregularised_rule as ur  # noqa: E402

# The legacy metric of every box record since S1 (S1-REPORT.md), and its length scale.
SIGMA = 31.594026758304967
L22 = 0.22071129807892717
# Radius 1.0 in L2 for the ROL reference: the A norm at L = 0 is sqrt(2)/sigma times
# the L2 norm, because the form carries twice the coefficient c_d.
R_L2_RADIUS = math.sqrt(2.0) / SIGMA

REFERENCE_STATE = "/scratch/nm03/sg8812/hessian/gauss-newton/reference/r64-s80/reference-state.h5"
WINDOW = 80
BUDGET = 800.0
MAX_IT = 5000
GRADIENT_RTOL = 1e-6
WALL_NODES = 65

LEVELS = (100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0)
READINGS = (200.0, 400.0, 800.0)
LADDER = (0.10, 0.07, 0.05, 0.03, 0.02, 0.015, 0.01, 0.0075)
TIE = 1.5
ROL_SPREAD = 1.5
START_E_TOLERANCE = 1e-12
START_J_TOLERANCE = 1e-10

REFERENCE = "R-L2"
SECOND_ROL = "R-L2-free"
FAMILIES = ("Q", "N", "G")

Q_OPTIONS = {"tao_bnk_imax": "0", "tao_bnk_pmax": "0", "tao_bqnk_mat_type": "lmvmbfgs",
             "tao_bqnk_mat_lmvm_hist_size": "10", "tao_bqnk_mat_lmvm_scale_type": "none"}
N_OPTIONS = {"tao_bnk_imax": "0"}


def _arm(family, optimiser, riesz, sigma, length, radius, cap, hessian=None,
         tao=None, bounds="pinned", operator_bc="dirichlet"):
    """The settings of one arm as ``inverse.py`` writes them into the record."""
    return {"family": family, "optimiser": optimiser, "riesz": riesz, "sigma": sigma,
            "L": length, "bounds": bounds, "operator_bc": operator_bc,
            "initial_radius": radius, "krylov_max_it": cap, "hessian_choice": hessian,
            "tao_options": None if tao is None else dict(tao, tao_bnk_ksp_max_it=cap)}


# The 16 arms. sigma "rule" is the sigma of review finding 5, computed by
# ``check_path.py sigma`` in the gate job and passed with ``--sigma-json``.
ARMS = {
    "R-L2": _arm("R", "rol-lbfgs", "regularisation", SIGMA, 0.0, R_L2_RADIUS, 20),
    "R-L2-free": _arm("R", "rol-lbfgs", "L2", None, None, 1.0, 20, bounds="free",
                      operator_bc="none"),
    "R-A22": _arm("R", "rol-lbfgs", "regularisation", SIGMA, L22, 0.1, 20),
    "Q-L0": _arm("Q", "tao-bqnkls", "regularisation", SIGMA, 0.0, 0.2, 20, "full", Q_OPTIONS),
    "Q-L10": _arm("Q", "tao-bqnkls", "regularisation", SIGMA, 0.1, 0.2, 20, "full", Q_OPTIONS),
    "Q-L22": _arm("Q", "tao-bqnkls", "regularisation", SIGMA, L22, 0.2, 20, "full", Q_OPTIONS),
    "Q-L50": _arm("Q", "tao-bqnkls", "regularisation", SIGMA, 0.5, 0.2, 20, "full", Q_OPTIONS),
    "Q-L22-S": _arm("Q", "tao-bqnkls", "regularisation", "rule", L22, 0.2, 20, "full",
                    Q_OPTIONS),
    "N-L0": _arm("N", "tao-bnls-riesz", "regularisation", SIGMA, 0.0, 0.2, 100, "full",
                 N_OPTIONS),
    "N-L10": _arm("N", "tao-bnls-riesz", "regularisation", SIGMA, 0.1, 0.2, 100, "full",
                  N_OPTIONS),
    "N-L22": _arm("N", "tao-bnls-riesz", "regularisation", SIGMA, L22, 0.2, 100, "full",
                  N_OPTIONS),
    "N-L50": _arm("N", "tao-bnls-riesz", "regularisation", SIGMA, 0.5, 0.2, 100, "full",
                  N_OPTIONS),
    "N-L22-R": _arm("N", "tao-bnls-riesz", "regularisation", SIGMA, L22, 12.8, 100, "full",
                    N_OPTIONS),
    "N-L22-K20": _arm("N", "tao-bnls-riesz", "regularisation", SIGMA, L22, 0.2, 20, "full",
                      N_OPTIONS),
    "G-L22": _arm("G", "tao-bnls-riesz", "regularisation", SIGMA, L22, 12.8, 100, "gn",
                  N_OPTIONS),
    "G-L50": _arm("G", "tao-bnls-riesz", "regularisation", SIGMA, 0.5, 12.8, 100, "gn",
                  N_OPTIONS),
}

# The fixed pairs (first, second, kind). Each is read in both directions.
PAIRS = (
    ("Q-L10", "Q-L0", "along L"), ("Q-L22", "Q-L0", "along L"), ("Q-L50", "Q-L0", "along L"),
    ("N-L10", "N-L0", "along L"), ("N-L22", "N-L0", "along L"), ("N-L50", "N-L0", "along L"),
    ("G-L50", "G-L22", "along L"),
    ("N-L0", "Q-L0", "method"), ("N-L10", "Q-L10", "method"), ("N-L22", "Q-L22", "method"),
    ("N-L50", "Q-L50", "method"), ("G-L22", "Q-L22", "method"), ("G-L50", "Q-L50", "method"),
    ("G-L22", "N-L22", "method"), ("G-L50", "N-L50", "method"),
    ("N-L22-R", "N-L22", "radius"), ("G-L22", "N-L22-R", "product"),
    ("N-L22-K20", "N-L22", "Krylov cap"),
    ("Q-L22-S", "Q-L22", "sigma"),
)

VERDICTS = ("not evaluable", "faster", "faster early, worse late", "faster late",
            "faster early only", "worse", "undecided", "no gain shown")


class RuleError(Exception):
    """An input that the rule must refuse."""


def load(path):
    """The JSON record of one run."""
    with open(path) as f:
        return json.load(f)


def relative_difference(a, b):
    """``|a - b| / |b|``, 0 when both are equal."""
    if a == b:
        return 0.0
    return abs(a - b) / abs(b)


# ---------------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------------

def planned_sigma(name, sigma_rule):
    """sigma of arm ``name``: the legacy value, the rule value or None (L2)."""
    sigma = ARMS[name]["sigma"]
    if sigma == "rule":
        if sigma_rule is None:
            raise RuleError(f"{name} needs the sigma of the Gauss-Newton rule "
                            "(--sigma-json)")
        return sigma_rule
    return sigma


def validity(name, record, sigma_rule=None, tiny=False, spec=None):
    """Why the record of arm ``name`` does not count; empty when it counts.

    Args:
        name: the arm.
        record: its JSON record.
        sigma_rule: sigma of the Gauss-Newton rule, for Q-L22-S.
        tiny: the 40-iteration gate runs on the tiny state; window, budget,
            iteration limit, gradient test and reference state are then not checked.
        spec: an arm in the form of ``ARMS`` that replaces ``ARMS[name]`` (the arms of
            part 5 built on path-study arms, ``part5_rule.py``).
    """
    spec = ARMS[name] if spec is None else spec
    messages = []
    if not record.get("iterations"):
        return ["the record has no iteration row"]
    for key in ("optimiser", "riesz", "krylov_max_it", "hessian_choice"):
        if key == "hessian_choice" and spec["family"] == "R":
            continue
        if record.get(key) != spec[key]:
            messages.append(f"{key} is {record.get(key)!r}, the arm has {spec[key]!r}")
    if record.get("initial_radius") != spec["initial_radius"]:
        messages.append(f"initial_radius is {record.get('initial_radius')!r}, the arm has "
                        f"{spec['initial_radius']!r}")
    prior = record.get("prior") or {}
    sigma = spec["sigma"] if spec["sigma"] != "rule" else planned_sigma(name, sigma_rule)
    if prior.get("sigma") != sigma or prior.get("L") != spec["L"]:
        messages.append(f"prior sigma {prior.get('sigma')!r} and L {prior.get('L')!r}, the "
                        f"arm has {sigma!r} and {spec['L']!r} (exact doubles)")
    walls = prior.get("wall_treatment") or {}
    planned_walls = {"bounds": spec["bounds"], "operator_bc": spec["operator_bc"],
                     "first_guess_walls": spec["bounds"] == "pinned",
                     "wall_nodes_bottom": WALL_NODES, "wall_nodes_top": WALL_NODES}
    for key, value in planned_walls.items():
        if tiny and key.startswith("wall_nodes"):
            continue
        if walls.get(key) != value:
            messages.append(f"wall setting {key} is {walls.get(key)!r}, the arm has {value!r}")
    weights = record.get("weights") or {}
    if weights.get("alpha_d") != 0.0 or weights.get("alpha_s") != 0.0:
        messages.append(f"objective weights alpha_d {weights.get('alpha_d')!r} and alpha_s "
                        f"{weights.get('alpha_s')!r}: J must be the misfit alone")
    if record.get("initial_guess") != "observed":
        messages.append(f"initial_guess is {record.get('initial_guess')!r}, not 'observed'")
    if not tiny and record.get("gradient_rtol") != GRADIENT_RTOL:
        messages.append(f"gradient_rtol is {record.get('gradient_rtol')!r}")
    if not tiny:
        expected = {"window": WINDOW, "work_budget_requested": BUDGET, "max_it": MAX_IT,
                    "checkpoint": REFERENCE_STATE}
        for key, value in expected.items():
            if record.get(key) != value:
                messages.append(f"{key} is {record.get(key)!r}, the plan has {value!r}")
    if spec["tao_options"] is not None:
        options = record.get("tao_options") or {}
        for key, value in spec["tao_options"].items():
            if options.get(key) != value:
                messages.append(f"TAO option {key} is {options.get(key)!r}, the arm has "
                                f"{value!r}")
        extra = sorted(set(options) - set(spec["tao_options"]))
        if extra:
            messages.append(f"TAO options outside the arm: {extra}")
    elif record.get("tao_options"):
        messages.append(f"a ROL arm with TAO options {record['tao_options']!r}")
    messages += [f"recording error: {e}" for e in record.get("recording_errors") or []]
    return messages


def common_messages(records):
    """The checks across records: one first guess, one code, one reference state.

    Returns:
        dict by arm name of messages (only arms with a message appear).
    """
    out = {}
    pinned = [n for n in records if ARMS[n]["bounds"] == "pinned"]
    if pinned:
        base = REFERENCE if REFERENCE in pinned else pinned[0]
        start = records[base]["iterations"][0]
        for name in pinned:
            row = records[name]["iterations"][0]
            e = relative_difference(row["control_error"], start["control_error"])
            j = relative_difference(row["J"], start["J"])
            if e > START_E_TOLERANCE or j > START_J_TOLERANCE:
                out.setdefault(name, []).append(
                    f"row 0 differs from {base}: E {row['control_error']!r} against "
                    f"{start['control_error']!r} ({e:.2e}), J {row['J']!r} against "
                    f"{start['J']!r} ({j:.2e}); every arm must start from one first guess")
    names = list(records)
    base = names[0]
    for key in ("demo_files", "commit"):
        value = (records[base].get("provenance") or {}).get(key)
        for name in names[1:]:
            mine = (records[name].get("provenance") or {}).get(key)
            if mine != value:
                out.setdefault(name, []).append(f"provenance {key} differs from {base}")
    return out


# ---------------------------------------------------------------------------------
# Test 1 and the pairs
# ---------------------------------------------------------------------------------

def levels_to(reading):
    """The candidate levels of ``W*`` for one reading level."""
    return tuple(w for w in LEVELS if w <= reading)


def classes(challenger, reference, key="control_error", e_floor=None):
    """``compare`` of the challenger against the reference at every reading level.

    Returns:
        dict by reading level of the result of ``unregularised_rule.compare``.
    """
    return {w: ur.compare(challenger, reference, key, e_floor, levels_to(w))
            for w in READINGS}


def verdict(c400, c800, v400, v800):
    """One verdict from the classes at 400 and 800 and the reverse classes.

    The rows of the table in the module docstring, in order.
    """
    if c400 == ur.NOT_EVALUABLE and c800 == ur.NOT_EVALUABLE:
        return "not evaluable"
    if c400 == "works" and c800 == "works":
        return "faster"
    if c400 == "works" and v800 == "works":
        return "faster early, worse late"
    if c800 == "works":
        return "faster late"
    if c400 == "works":
        return "faster early only"
    if v800 == "works" or (v400 == "works" and c800 not in ("works", "undecided")):
        return "worse"
    if "undecided" in (c400, c800):
        return "undecided"
    return "no gain shown"


def judge(challenger, reference, e_floor, key="control_error"):
    """Test 1 of ``challenger`` against ``reference`` in both directions.

    Returns:
        dict with ``forward`` and ``reverse`` (by reading level), ``classes`` and
        ``reverse_classes`` (by reading level) and ``verdict``.
    """
    forward = classes(challenger, reference, key, e_floor)
    reverse = classes(reference, challenger, key, e_floor)
    c = {w: r["class"] for w, r in forward.items()}
    v = {w: r["class"] for w, r in reverse.items()}
    return {"forward": forward, "reverse": reverse, "classes": c, "reverse_classes": v,
            "verdict": verdict(c[400.0], c[800.0], v[400.0], v[800.0])}


def reverse_verdict(result):
    """The verdict of ``judge`` with challenger and reference swapped, from its classes."""
    c, v = result["classes"], result["reverse_classes"]
    return verdict(v[400.0], v[800.0], c[400.0], c[800.0])


def pair_label(result):
    """The printed verdict of a pair from the result of ``judge``.

    "no difference shown" only when both directions give "no gain shown". When only
    the forward direction gives it, the forward and the reverse verdict.
    """
    text = result["verdict"]
    if text != "no gain shown":
        return text
    reverse = reverse_verdict(result)
    if reverse == "no gain shown":
        return "no difference shown"
    return f"no gain shown; reverse verdict {reverse}"


def rol_spread(runs):
    """E of the two ROL runs at 400 and 800 and whether they differ by more than 1.5.

    Returns:
        dict with ``values`` by level (``[E R-L2, E R-L2-free]``), ``ratios`` and
        ``flag``; None when one of the two runs is absent.
    """
    if REFERENCE not in runs or SECOND_ROL not in runs:
        return None
    values, ratios = {}, {}
    for level in (400.0, 800.0):
        a = ur.value_at(runs[REFERENCE].rows, level, "control_error")[0]
        b = ur.value_at(runs[SECOND_ROL].rows, level, "control_error")[0]
        values[level] = [a, b]
        ratios[level] = max(a, b) / min(a, b) if a and b else None
    flag = any(r is not None and r > ROL_SPREAD for r in ratios.values())
    return {"values": values, "ratios": ratios, "flag": flag}


# ---------------------------------------------------------------------------------
# Test 2: the ranking
# ---------------------------------------------------------------------------------

def ranking(runs, e_floor):
    """The ranking of ``runs`` by the work to reach each level of the E ladder.

    Args:
        runs: dict by arm name of ``unregularised_rule.Run``, the valid runs only.
        e_floor: ``E_floor``; ladder levels below ``2 E_floor`` are dropped.

    A level counts as reached only at work up to the budget (800): Newton and
    Gauss-Newton runs end at 850 to 1010, because the budget is tested after the last
    Krylov solve, and a later crossing would give them up to 200 work units more than
    the gradient methods. A later crossing is kept in ``late`` for the report.

    Returns:
        dict with ``ladder`` (the valid levels), ``dropped``, ``W_hi`` (by run, by
        level, None when not reached by work 800), ``late`` (by run, by level, the
        work of a crossing after 800), ``E_at`` (by run, at 100, 200, 400, 800),
        ``work_at`` (by run, the work of the row that gave those values), ``last`` (by
        run, the work and E of the last row), ``E_rank``, ``order`` (names),
        ``groups`` (lists of names) and ``not_reached`` (names).
    """
    ladder = [e for e in LADDER if e >= ur.FLOOR_GUARD * e_floor]
    dropped = [e for e in LADDER if e not in ladder]
    w_hi, late = {}, {}
    for name, run in runs.items():
        w_hi[name], late[name] = {}, {}
        for level in ladder:
            crossing = ur.work_to_reach(run.rows, level, "control_error")
            w = None if crossing is None else crossing[1]
            w_hi[name][level] = w if w is not None and w <= BUDGET else None
            if w is not None and w > BUDGET:
                late[name][level] = w
    readings = (100.0, 200.0, 400.0, 800.0)
    e_at, work_at = {}, {}
    for name, run in runs.items():
        e_at[name], work_at[name] = {}, {}
        for w in readings:
            value, row = ur.value_at(run.rows, w, "control_error")
            e_at[name][w] = value
            work_at[name][w] = None if row is None else row["work"]
    last = {name: {"work": run.rows[-1]["work"], "E": run.rows[-1]["control_error"]}
            for name, run in runs.items()}
    out = {"ladder": ladder, "dropped": dropped, "W_hi": w_hi, "late": late, "E_at": e_at,
           "work_at": work_at, "last": last, "E_rank": None, "order": [], "groups": [],
           "not_reached": []}
    if not runs:
        return out
    qualifying = [level for level in ladder
                  if 2 * sum(w_hi[n][level] is not None for n in runs) >= len(runs)]
    if not qualifying:
        out["order"] = sorted(runs, key=lambda n: _e800(e_at, n))
        out["not_reached"] = list(out["order"])
        return out
    e_rank = min(qualifying)
    out["E_rank"] = e_rank
    reached = sorted((n for n in runs if w_hi[n][e_rank] is not None),
                     key=lambda n: w_hi[n][e_rank])
    missed = sorted((n for n in runs if w_hi[n][e_rank] is None),
                    key=lambda n: _e800(e_at, n))
    groups = []
    for name in reached:
        if groups and w_hi[name][e_rank] < TIE * w_hi[groups[-1][-1]][e_rank]:
            groups[-1].append(name)
        else:
            groups.append([name])
    out.update(order=reached + missed, groups=groups, not_reached=missed)
    return out


def _e800(e_at, name):
    """E at work 800 for sorting; a run without a row there sorts last."""
    value = e_at[name][800.0]
    return float("inf") if value is None else value


def tie_groups_at(rank, level):
    """The tie groups of the runs that reach ``level`` of the ladder, in work order."""
    reached = sorted((n for n, w in rank["W_hi"].items() if w.get(level) is not None),
                     key=lambda n: rank["W_hi"][n][level])
    groups = []
    for name in reached:
        if groups and rank["W_hi"][name][level] < TIE * rank["W_hi"][groups[-1][-1]][level]:
            groups[-1].append(name)
        else:
            groups.append([name])
    return groups


# ---------------------------------------------------------------------------------
# The cylinder set
# ---------------------------------------------------------------------------------

def best_of_family(family, rank):
    """The best valid arm of a family: lowest ``W_hi`` at ``E_rank``, then lowest E at 800."""
    members = [n for n in rank["W_hi"] if ARMS[n]["family"] == family]
    if not members:
        return None
    level = rank["E_rank"]

    def key(name):
        w = rank["W_hi"][name].get(level) if level is not None else None
        return (w is None, w if w is not None else 0.0, _e800(rank["E_at"], name))
    return min(members, key=key)


def cylinder_set(verdicts, rank, pairs):
    """The runs of the cylinder phase (PLAN.md section 5.10).

    Args:
        verdicts: dict by arm of the verdict against R-L2.
        rank: the result of ``ranking``.
        pairs: dict by ``(first, second)`` of the pair results.

    Returns:
        dict with ``runs`` (arm names, R-L2 first), ``families`` (by family: best
        arm, its verdict and whether it goes) and ``krylov_cap`` (the cap of the
        Newton and Gauss-Newton arms on the cylinder, and the reason).
    """
    families = {}
    chosen = [REFERENCE]
    for family in FAMILIES:
        best = best_of_family(family, rank)
        goes = best is not None and verdicts.get(best) in ("faster", "faster late")
        families[family] = {"best": best, "verdict": verdicts.get(best), "goes": goes}
        if goes:
            chosen.append(best)
    cap_pair = pairs.get(("N-L22-K20", "N-L22"))
    cap_verdict = cap_pair["verdict"] if cap_pair else None
    cap = 100 if cap_verdict == "worse" else 20
    reason = (f"N-L22-K20 against N-L22: {cap_verdict!r}; cap 100 only when cap 20 is "
              "worse, else 20 (review finding 17)")
    return {"runs": chosen, "families": families,
            "krylov_cap": {"cap": cap, "reason": reason}}


# ---------------------------------------------------------------------------------
# The whole rule
# ---------------------------------------------------------------------------------

def apply(records, e_floor, sigma_rule=None, checks=None, dry_run=False):
    """Validity, prices, Test 1, the pairs, the ranking and the cylinder set.

    Args:
        records: dict by arm name of the JSON records; R-L2 must be present.
        e_floor: ``E_floor``.
        sigma_rule: sigma of the Gauss-Newton rule, for the validity of Q-L22-S.
        checks: dict by arm name of the messages of ``check_path.py`` (failed
            checks), or None.
        dry_run: skip every validity check (for earlier records that ran other
            settings); the measure part of the rule runs unchanged.

    Returns:
        dict with every part of the result.
    """
    if REFERENCE not in records:
        raise RuleError(f"the reference {REFERENCE} is missing")
    unknown = sorted(set(records) - set(ARMS))
    if unknown:
        raise RuleError(f"unknown arms {unknown}; the arms are {list(ARMS)}")
    messages = {name: [] for name in records}
    if not dry_run:
        for name, record in records.items():
            messages[name] += validity(name, record, sigma_rule)
        for name, extra in common_messages(records).items():
            messages[name] += extra
        for name, extra in (checks or {}).items():
            if name in messages:
                messages[name] += [f"check_path: {m}" for m in extra]
    valid = {n for n, m in messages.items() if not m}
    p = ur.prices([records[n] for n in records if n in valid] or list(records.values()))
    runs = {name: ur.Run(name, ur.priced_rows(record, p), record.get("stop_reason"))
            for name, record in records.items()}
    mine = ur.own_prices(records)
    own_runs = {name: ur.Run(name, ur.priced_rows(record, mine[name]),
                             record.get("stop_reason")) for name, record in records.items()}
    reference_ok = REFERENCE in valid
    out = {"valid": {n: n in valid for n in records}, "validity": messages,
           "E_floor": e_floor, "prices": p, "own_prices": mine,
           "runs": {n: {"end": r.end, "kind": r.kind, "stop_reason": r.stop_reason,
                        "last_E": r.rows[-1]["control_error"]} for n, r in runs.items()},
           "rol_spread": rol_spread(runs), "test1": {}, "test1_free": {}, "J": {},
           "own": {}, "verdicts": {}, "pairs": {}}
    for name in records:
        if name == REFERENCE:
            continue
        result = judge(runs[name], runs[REFERENCE], e_floor)
        out["test1"][name] = result
        out["J"][name] = classes(runs[name], runs[REFERENCE], "J", None)
        out["own"][name] = judge(own_runs[name], own_runs[REFERENCE], e_floor)["verdict"]
        if name in valid and reference_ok:
            out["verdicts"][name] = result["verdict"]
        else:
            out["verdicts"][name] = "no verdict: a record is not valid"
        if SECOND_ROL in records and name != SECOND_ROL:
            out["test1_free"][name] = judge(runs[name], runs[SECOND_ROL], e_floor)["verdict"]
    for first, second, kind in PAIRS:
        if first not in records or second not in records:
            out["pairs"][(first, second)] = {"kind": kind, "verdict": "absent"}
            continue
        result = judge(runs[first], runs[second], e_floor)
        text = pair_label(result)
        if first not in valid or second not in valid:
            text = "no verdict: a record is not valid"
        out["pairs"][(first, second)] = {"kind": kind, "verdict": text,
                                         "reverse_verdict": reverse_verdict(result),
                                         "classes": result["classes"],
                                         "reverse_classes": result["reverse_classes"]}
    rank = ranking({n: runs[n] for n in records if n in valid}, e_floor)
    out["ranking"] = rank
    out["cylinder"] = cylinder_set(out["verdicts"], rank, out["pairs"])
    return out


# ---------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------

def _fmt(value, spec=".4g"):
    return "-" if value is None else format(value, spec)


def report(result):
    """The lines of the rule's output. The ROL flag comes first when it fires."""
    lines = []
    spread = result["rol_spread"]
    if spread and spread["flag"]:
        lines.append(f"FLAG: the two ROL runs differ by more than {ROL_SPREAD:g} in E: "
                     + "; ".join(f"at {w:g}: R-L2 {_fmt(a)}, R-L2-free {_fmt(b)}, ratio "
                                 f"{_fmt(spread['ratios'][w], '.3f')}"
                                 for w, (a, b) in spread["values"].items()))
    p = result["prices"]
    lines.append(f"pooled prices: forward {p['forward']:.2f} s, gradient {p['p_G']:.4f}, "
                 f"full product {_fmt(p['p_H'])}, Gauss-Newton product {_fmt(p['p_GN'])}")
    lines.append(f"E_floor {result['E_floor']:.6e}; floor guard E >= "
                 f"{ur.FLOOR_GUARD * result['E_floor']:.6e}")
    for name, end in result["runs"].items():
        lines.append(f"{name}: last row at work {end['end']:.1f} with E {end['last_E']:.6g}, "
                     f"{end['kind']}, stop reason {end['stop_reason']!r}")
    lines.append("Test 1 against R-L2: classes at 200 / 400 / 800, reverse classes, "
                 "verdict, J classes, own-price verdict")
    for name, t in result["test1"].items():
        c, v = t["classes"], t["reverse_classes"]
        j = {w: r["class"] for w, r in result["J"][name].items()}
        note = " (200 not read for G)" if ARMS[name]["family"] == "G" else ""
        lines.append(f"  {name}: C {c[200.0]} / {c[400.0]} / {c[800.0]}{note}; V {v[200.0]} / "
                     f"{v[400.0]} / {v[800.0]}; VERDICT {result['verdicts'][name]}; J "
                     f"{j[200.0]} / {j[400.0]} / {j[800.0]}; own prices "
                     f"{result['own'][name]}")
        for w in READINGS:
            for kind, r in (("C", t["forward"][w]), ("V", t["reverse"][w])):
                if r["level"] is not None and r["level"] != w:
                    lines.append(f"    {kind} at {w:g} used the level {r['level']:g}")
        for w in (400.0, 800.0):
            for note_text in t["forward"][w]["notes"]:
                lines.append(f"    at {w:g}: {note_text}")
        if j[800.0] != c[800.0] or j[400.0] != c[400.0]:
            lines.append(f"    NOTE: the J classes differ from the E classes for {name}")
        if result["own"][name] != t["verdict"]:
            lines.append(f"    NOTE: the own prices give {result['own'][name]!r}")
    if result["test1_free"]:
        lines.append("Test 1 against R-L2-free (reading): "
                     + "; ".join(f"{n} {v}" for n, v in result["test1_free"].items()))
    lines.append("Pairs (first against second):")
    for (first, second), pair in result["pairs"].items():
        extra = ""
        if "classes" in pair:
            c, v = pair["classes"], pair["reverse_classes"]
            extra = (f" (C {c[400.0]} / {c[800.0]}, V {v[400.0]} / {v[800.0]})")
        lines.append(f"  {pair['kind']}: {first} against {second}: {pair['verdict']}{extra}")
    rank = result["ranking"]
    lines.append(f"Ranking: ladder {rank['ladder']}, dropped by the floor {rank['dropped']}, "
                 f"E_rank {rank['E_rank']}")
    for place, name in enumerate(rank["order"], 1):
        w = rank["W_hi"][name].get(rank["E_rank"]) if rank["E_rank"] else None
        e = rank["E_at"][name]
        lines.append(f"  {place}. {name}: W_hi {_fmt(w, '.1f')}; E at 100 / 200 / 400 / 800 "
                     f"{_fmt(e[100.0])} / {_fmt(e[200.0])} / {_fmt(e[400.0])} / "
                     f"{_fmt(e[800.0])} (E at 800 from the row at work "
                     f"{_fmt(rank['work_at'][name][800.0], '.1f')}); last row work "
                     f"{rank['last'][name]['work']:.1f}, E {rank['last'][name]['E']:.4g}")
        for level, work in rank["late"][name].items():
            lines.append(f"     note: reaches E {level:g} at work {work:.1f}, after the "
                         "budget; not counted")
    lines.append(f"  tie groups at E_rank: {rank['groups']}")
    for level in rank["ladder"]:
        row = {n: rank["W_hi"][n][level] for n in rank["order"]}
        lines.append(f"  W_hi at E {level:g}: " + ", ".join(f"{n} {_fmt(w, '.1f')}"
                                                            for n, w in row.items()))
    for name, messages in result["validity"].items():
        if messages:
            lines.append(f"INVALID {name}:")
            lines += [f"  {m}" for m in messages]
    cylinder = result["cylinder"]
    for family, entry in cylinder["families"].items():
        lines.append(f"family {family}: best {entry['best']}, verdict {entry['verdict']}, "
                     f"goes to the cylinder: {entry['goes']}")
    lines.append(f"Krylov cap on the cylinder: {cylinder['krylov_cap']['cap']} "
                 f"({cylinder['krylov_cap']['reason']})")
    lines.append(f"CYLINDER SET: {', '.join(cylinder['runs'])}"
                 + ("" if len(cylinder["runs"]) > 1 else " (no family qualifies: report to Sia)"))
    return lines


def _json_ready(value):
    """The result with tuple keys turned into text, for ``json.dump``."""
    if isinstance(value, dict):
        return {(" against ".join(k) if isinstance(k, tuple) else
                 (format(k, "g") if isinstance(k, float) else k)): _json_ready(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, ur.Run):
        return value.name
    return value


def parse_runs(items):
    """``ARM=PATH`` arguments into a dict of records."""
    records = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep:
            raise RuleError(f"--run needs ARM=PATH, got {item!r}")
        if name in records:
            raise RuleError(f"{name} is given twice")
        records[name] = load(path)
    return records


def read_floor(path):
    """``E_floor`` of the pinned walls from the ``floor.json`` of the gate job.

    Raises:
        RuleError: when the pinned floor is below the free floor, which cannot be.
    """
    data = load(path)
    if data["floor_pinned"] < data["floor_free"]:
        raise RuleError(f"pinned floor {data['floor_pinned']} below the free floor "
                        f"{data['floor_free']}")
    return math.sqrt(data["floor_pinned"] / data["norm_ic"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="append", default=[], metavar="ARM=PATH",
                        help="the record of one arm; repeat for every arm")
    parser.add_argument("--floor-json", default=None, help="floor.json of the gate job")
    parser.add_argument("--e-floor", type=float, default=None,
                        help="E_floor directly (dry runs on earlier records)")
    parser.add_argument("--sigma-json", default=None, help="sigma.json of the gate job")
    parser.add_argument("--checks", default=None,
                        help="the JSON of check_path.py records; a failed check makes "
                             "the arm invalid")
    parser.add_argument("--dry-run", action="store_true",
                        help="skip the validity checks (earlier records)")
    parser.add_argument("--json", default=None, help="write the result to this file")
    args = parser.parse_args(argv)
    if (args.floor_json is None) == (args.e_floor is None):
        parser.error("give one of --floor-json and --e-floor")
    e_floor = read_floor(args.floor_json) if args.floor_json else args.e_floor
    sigma_rule = load(args.sigma_json)["sigma"] if args.sigma_json else None
    checks = None
    if args.checks:
        checks = {name: entry["failures"] for name, entry in load(args.checks).items()}
    result = apply(parse_runs(args.run), e_floor, sigma_rule, checks, args.dry_run)
    print("\n".join(report(result)))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(_json_ready(result), f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
