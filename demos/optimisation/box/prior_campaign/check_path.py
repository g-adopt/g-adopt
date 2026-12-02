"""Checks of the box path study (NOTES/team/path-study/PLAN.md section 8, revision 2).

Usage:
    # Every run directory under BASE: complete, and run with its planned options
    python check_path.py records BASE [--arms R-L2 N-L22 ...] [--tiny]
        [--sigma-json sigma.json] [--json checks.json]

    # The node check of one run: forward_times[0], row 0 and the first Krylov solve
    python check_path.py node RUN_DIR

    # The two memory reads of a run job, and the straight line through them
    python check_path.py memory RUN_DIR/memory.txt

    # Firedrake: sigma of the Gauss-Newton rule at the first guess (64-cell state)
    python check_path.py sigma REFERENCE_STATE.h5 --json sigma.json

    # Firedrake: the pinned and free floors of the initial misfit, E_floor, J_floor
    python check_path.py floor REFERENCE_STATE.h5 --json floor.json

    # Firedrake, tiny state: ROL's gradient with the Dirichlet mass matrix (P2) and
    # the metric with fixed walls (P3)
    python check_path.py rol-gradient TINY_STATE.h5
    python check_path.py metric TINY_STATE.h5

``records`` reads what each run used, not what its script passed: the text of
``-tao_view`` after the run (TAO type, Krylov type, cap and tolerance, the
preconditioner, and for BQNKLS the LMVM matrix type, its memory, its rescale type
and J0), the Krylov record of every solve (cap, first trust radius, the shift, the
product, the active set), the wall deviations of every gradient row, the prior block
that the problem computed, the ROL table of the log (the radius of iteration 0 and
the Krylov counts), and the unused-option reports of PETSc and petsctools in the
log (``PETSC_OPTIONS=-options_left``). It also applies ``path_rule.validity`` to
the settings in the record. ``records`` exits with status 1 when a check fails;
``path_rule.py --checks`` reads its JSON.

The Firedrake parts need the environment of the runs and run on Gadi in
``gadi/gates_path.pbs``. Everything else uses the standard library only.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOX = HERE.parent
sys.path.insert(0, str(HERE))
import path_rule as rule  # noqa: E402

# The node check: a forward run slower than 1.3 times the Gadi median of GATES.md
# (46.23 s) means a slow node, and the run is submitted again. The first forward run
# of every Gadi record takes 63 to 64 s (it builds the solvers and kernels), so the
# check reads the second one.
NODE_FORWARD_LIMIT = 60.0
# The memory guard of review finding 15.
MEMORY_LIMIT_GB = 10.0
MEMORY_HOURS = 24.0
ROL_HEADER = "Lin-More Trust-Region Method (Type B, Bound Constraints)"
# The relative tolerance of BNK's Krylov solve, ``tao_parameters`` default.
KSP_RTOL = 0.01
# The tiny gate run of a BQNKLS arm must hold this many iteration rows.
TINY_Q_ROWS = 12
# The free floor of the 64-cell state (NOTES/team/unregularised/IMPLEMENTATION.md, U8),
# which the gate must reproduce.
FREE_FLOOR = 9.870896601755222e-10


def load(path):
    """A JSON file."""
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------
# The text of -tao_view and of the log
# ---------------------------------------------------------------------------------

def parse_tao_view(text):
    """The settings that ``-tao_view`` shows after a BNK run (PETSc 3.26.0 format).

    Returns:
        dict with ``tao_type``, ``ksp_type``, ``ksp_max_it``, ``ksp_rtol``,
        ``pc_type``, ``pc_python``, ``max_it`` (the iteration limit of the
        top-level solver), ``gttol``, ``lmvm_types``, ``lmvm_storage`` and
        ``rescale_types`` and ``j0_types`` (one entry per view of the LMVM matrix),
        ``j0_python`` (J0 of every LMVM view is a Python matrix) and ``steps`` (the
        step counts).
    """
    lines = text.splitlines()
    out = {"tao_type": None, "ksp_type": None, "ksp_max_it": None, "ksp_rtol": None,
           "pc_type": None, "pc_python": None, "max_it": None, "gttol": None,
           "lmvm_types": [], "lmvm_storage": [], "rescale_types": [], "j0_types": [],
           "j0_python": None, "steps": {}}
    for k, line in enumerate(lines):
        if line.startswith("Tao Object:"):
            out["tao_type"] = _next_value(lines, k, "type:")
            break
    for k, line in enumerate(lines):
        # BNK's own solver and preconditioner sit at an indent of two; the J0 solver
        # of an LMVM matrix is deeper.
        if re.match(r"^  KSP Object: \(\S*tao_bnk_\)", line):
            out["ksp_type"] = _next_value(lines, k, "type:")
            for nxt in lines[k + 1:k + 6]:
                m = re.search(r"maximum iterations=(\d+)", nxt)
                if m:
                    out["ksp_max_it"] = int(m.group(1))
                m = re.search(r"tolerances: relative=([0-9.eE+-]+),", nxt)
                if m:
                    out["ksp_rtol"] = float(m.group(1))
        if re.match(r"^  PC Object: \(\S*tao_bnk_\)", line):
            out["pc_type"] = _next_value(lines, k, "type:")
            if out["pc_type"] == "python":
                out["pc_python"] = _next_value(lines, k, "Python:")
        m = re.match(r"^  total number of iterations=\s*(\d+),\s*\(max: (\d+)\)", line)
        if m:
            out["max_it"] = int(m.group(2))
        m = re.match(r"^  convergence tolerances: .*gttol=([0-9.eE+-]+)", line)
        if m:
            out["gttol"] = float(m.group(1).rstrip("."))
        m = re.match(r"^    (Newton|BFGS|Scaled gradient|Gradient|CG) steps: (\d+)", line)
        if m:
            out["steps"][m.group(1)] = int(m.group(2))
        m = re.match(r"^\s+type: (lmvm\w+)$", line)
        if m:
            out["lmvm_types"].append(m.group(1))
        m = re.match(r"^\s+Max\. storage: (\d+)$", line)
        if m:
            out["lmvm_storage"].append(int(m.group(1)))
        m = re.match(r"^\s+Rescale type: (\w+)$", line)
        if m:
            out["rescale_types"].append(m.group(1))
        if line.strip() in ("J0:", "J0 KSP:"):
            # The type of the first matrix in the J0 block; for "J0 KSP:" the solver and
            # its preconditioner come first and can be Python objects too.
            j0 = None
            for m_index in range(k + 1, min(k + 16, len(lines))):
                if "Mat Object" in lines[m_index]:
                    j0 = _next_value(lines, m_index, "type:")
                    break
            out["j0_types"].append(j0)
    out["j0_python"] = (all(t == "python" for t in out["j0_types"])
                        if out["j0_types"] else None)
    return out


def _next_value(lines, k, key):
    """The value of the first line after ``k`` that starts with ``key``."""
    for nxt in lines[k + 1:]:
        stripped = nxt.strip()
        if stripped.startswith(key):
            return stripped[len(key):].strip()
    return None


def unused_options(log):
    """The unused PETSc options that a log reports.

    PETSc lists every driver argument in its ``Option left`` report: once as given
    (``--alpha-d ... source: command line``) and, with ``-options_left`` set, once more
    with one dash (``-alpha-d ... source: code``). Both forms are skipped. A driver
    argument has hyphens in its name and a PETSc option has underscores, so the two
    sets cannot meet.

    Returns:
        ``(petsc, petsctools)``: the names of PETSc's ``Option left`` report that are
        not driver arguments, and the names of the ``Unused PETSc option`` warnings of
        petsctools.
    """
    entries, tools = [], []
    for line in log.splitlines():
        if line.startswith("Option left: name:"):
            name = line.split("name:", 1)[1].split()[0]
            entries.append((name, line.endswith("source: command line")))
        m = re.search(r"Unused PETSc option: (\S+)", line)
        if m:
            tools.append(m.group(1))
    driver = {name.lstrip("-") for name, command_line in entries
              if command_line and name.startswith("--")}
    petsc = [name for name, command_line in entries
             if not name.startswith("--") and name.lstrip("-") not in driver]
    return petsc, tools


def parse_rol_log(log):
    """ROL's own table in the log.

    Returns:
        dict with ``header`` (ROL's algorithm line was found), ``delta0`` (the radius
        of iteration 0), ``iter_cg`` (the Krylov counts of every row) and ``rows``;
        None for an entry that the log does not hold.
    """
    out = {"header": ROL_HEADER in log, "delta0": None, "iter_cg": [], "rows": 0}
    table = False
    for line in log.splitlines():
        if line.strip().startswith("iter  value"):
            table = True
            continue
        if not table:
            continue
        tokens = line.split()
        if len(tokens) != 12 or not tokens[0].isdigit():
            continue
        out["rows"] += 1
        if tokens[0] == "0" and out["delta0"] is None:
            out["delta0"] = float(tokens[4])
        if tokens[10] != "---":
            out["iter_cg"].append(int(tokens[10]))
    return out


def inner_product_of_log(log):
    """The inner product that ``inverse.py`` reports after it built the problem."""
    m = re.search(r"^Problem built: .*inner product (\S+),", log, re.MULTILINE)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------------

def all_solves(record):
    """Every Krylov solve of a record, in order."""
    out = []
    for row in record["iterations"]:
        out.extend(row.get("krylov_solves") or [])
    out.extend(record.get("krylov_solves_unassigned") or [])
    return out


def check_run(arm, record, view, log, sigma_rule=None, tiny=False, settings=True):
    """The checks of one run against its arm.

    Args:
        arm: the arm name, a key of ``path_rule.ARMS``.
        record: the JSON record.
        view: the text of ``-tao_view`` (TAO arms), or None.
        log: the text of the job log, or None.
        sigma_rule: sigma of the Gauss-Newton rule, for Q-L22-S.
        tiny: the 40-iteration gate runs on the tiny state.
        settings: also apply ``path_rule.validity`` to the settings in the record.

    Returns:
        dict with ``failures`` (messages; empty when the run passes) and ``info``.
    """
    spec = rule.ARMS[arm]
    failures, info = [], []
    rows = record.get("iterations") or []
    if not rows:
        return {"failures": ["no iteration row"], "info": info}
    if settings:
        failures += [f"setting: {m}" for m in rule.validity(arm, record, sigma_rule, tiny)]
    kind = rule.ur.end_kind(record.get("stop_reason"))
    info.append(f"stop reason {record.get('stop_reason')!r} ({kind}), {len(rows)} rows")
    if kind == "cut":
        failures.append("no stop reason: cut by the wall limit or a crash")
    if "final_control_error" not in record:
        failures.append("no final_control_error: the run did not write its final record")
    if kind == "other":
        # A method that stops by itself (a line-search failure, ROL's status test) is a
        # result, not a wrong run; the rule reads it through Run.covers.
        info.append("the optimiser stopped by itself before the budget")
    failures += [f"recording error: {e}" for e in record.get("recording_errors") or []]

    # The fixed walls: no gradient row may move a wall node.
    walls = (record.get("prior") or {}).get("wall_treatment") or {}
    wall_count = (walls.get("wall_nodes_bottom") or 0) + (walls.get("wall_nodes_top") or 0)
    if spec["bounds"] == "pinned":
        deviation = max((max(g["wall_max_dev_bottom"], g["wall_max_dev_top"])
                         for g in record.get("gradients") or []), default=None)
        if deviation != 0.0:
            failures.append(f"largest wall deviation {deviation!r}, the walls are pinned")

    # The metric that the problem built.
    prior = record.get("prior") or {}
    sigma = rule.planned_sigma(arm, sigma_rule)
    if spec["riesz"] == "regularisation":
        form_c_d = 2.0 / sigma ** 2
        form_c_s = 2.0 * spec["L"] ** 2 / sigma ** 2
        for key, value in (("form_c_d", form_c_d), ("form_c_s", form_c_s)):
            got = prior.get(key)
            if got is None:
                wrong = True
            elif value == 0.0:
                wrong = got != 0.0
            else:
                wrong = rule.relative_difference(got, value) > 1e-12
            if wrong:
                failures.append(f"prior {key} {got!r}, planned {value!r}")
    elif prior.get("kind") != "L2":
        failures.append(f"prior kind {prior.get('kind')!r}, the arm uses the L2 inner product")

    if log is not None:
        petsc, tools = unused_options(log)
        if petsc:
            failures.append(f"PETSc options left unused: {petsc}")
        tao_unused = [n for n in tools if "tao_" in n]
        if tao_unused:
            failures.append(f"TAO options left unused: {tao_unused}")
        info.append(f"petsctools unused-option warnings: {len(tools)} ({len(tao_unused)} TAO)")
        if "Cannot solve a MatLMVM" in log:
            failures.append("the log holds 'Cannot solve a MatLMVM' (a shifted LMVM matrix)")
        used = inner_product_of_log(log)
        if used != spec["riesz"]:
            failures.append(f"inner product {used!r} in the log, the arm has {spec['riesz']!r}")
    else:
        info.append("no log: the unused-option and inner-product checks did not run")

    if spec["family"] == "R":
        failures += _check_rol(spec, log, info)
    else:
        failures += _check_tao(spec, record, view, wall_count, tiny, info)
    return {"failures": failures, "info": info}


def _check_rol(spec, log, info):
    """The ROL table of the log: the algorithm, the radius of iteration 0, the cap."""
    if log is None:
        return ["no log: ROL's radius and Krylov counts cannot be read"]
    failures = []
    table = parse_rol_log(log)
    if not table["header"]:
        failures.append(f"no '{ROL_HEADER}' in the log")
    delta = table["delta0"]
    # ROL prints seven significant digits.
    if delta is None or abs(delta - spec["initial_radius"]) > 1e-6 * spec["initial_radius"]:
        failures.append(f"ROL radius of iteration 0 is {delta!r}, planned "
                        f"{spec['initial_radius']!r}")
    top = max(table["iter_cg"], default=0)
    if top > spec["krylov_max_it"]:
        failures.append(f"ROL used {top} Krylov iterations, the cap is {spec['krylov_max_it']}")
    info.append(f"ROL: {table['rows']} rows, radius of iteration 0 {delta!r}, largest "
                f"Krylov count {top} (cap {spec['krylov_max_it']})")
    return failures


def _check_tao(spec, record, view, wall_count, tiny, info):
    """The view after the run and the Krylov record of every solve."""
    failures = []
    if not view:
        return ["no -tao_view text"]
    v = parse_tao_view(view)
    tao_type = spec["optimiser"].split("-")[1]
    expected = {"tao_type": tao_type, "ksp_type": "stcg", "ksp_max_it": spec["krylov_max_it"],
                "ksp_rtol": KSP_RTOL}
    if not tiny:
        # The gate runs on the tiny state use --gradient-rtol 0 and --max-it 40.
        expected.update(max_it=rule.MAX_IT, gttol=rule.GRADIENT_RTOL)
    if spec["family"] == "Q":
        expected["pc_type"] = "lmvm"
    else:
        expected.update(pc_type="python", pc_python="riesz_hessian.RieszPC")
    for key, value in expected.items():
        if v[key] != value:
            failures.append(f"-tao_view: {key} is {v[key]!r}, planned {value!r}")
    if spec["family"] == "Q":
        options = spec["tao_options"]
        storage = int(options["tao_bqnk_mat_lmvm_hist_size"])
        if not v["lmvm_types"] or set(v["lmvm_types"]) != {options["tao_bqnk_mat_type"]}:
            failures.append(f"-tao_view: LMVM types {v['lmvm_types']}")
        if not v["lmvm_storage"] or set(v["lmvm_storage"]) != {storage}:
            failures.append(f"-tao_view: LMVM storage {v['lmvm_storage']}, planned {storage}")
        if not v["rescale_types"] or set(v["rescale_types"]) != {
                options["tao_bqnk_mat_lmvm_scale_type"]}:
            failures.append(f"-tao_view: rescale types {v['rescale_types']}")
        if v["j0_python"] is not True:
            failures.append("-tao_view: J0 is not the Python matrix A")
    elif v["lmvm_types"]:
        failures.append(f"-tao_view: an LMVM matrix {v['lmvm_types']} in a Newton run")
    info.append(f"-tao_view: {v['tao_type']}, {v['ksp_type']} cap {v['ksp_max_it']}, PC "
                f"{v['pc_type']}, steps {v['steps']}")

    solves = all_solves(record)
    if not solves:
        return failures + ["no Krylov solve recorded"]
    caps = sorted({s.get("max_it") for s in solves})
    if caps != [spec["krylov_max_it"]]:
        failures.append(f"Krylov caps {caps}, planned {spec['krylov_max_it']}")
    first = solves[0].get("trust_radius")
    if first is None or rule.relative_difference(first, spec["initial_radius"]) > 1e-12:
        failures.append(f"trust radius of the first solve {first!r}, planned "
                        f"{spec['initial_radius']!r}")
    if spec["family"] in ("N", "G"):
        shifted = [s["solve"] for s in solves
                   if s.get("hessian_shift") != 0.0 or s.get("hessian_shift_calls") != 0]
        if shifted:
            failures.append(f"solves with a Hessian shift: {shifted}")
        products = sorted({s.get("hessian_product") for s in solves}, key=str)
        if products != [spec["hessian_choice"]]:
            failures.append(f"products {products}, planned {spec['hessian_choice']!r}")
        fixed = sorted({s.get("active_fixed") for s in solves}, key=str)
        if fixed != [wall_count]:
            failures.append(f"active_fixed {fixed}, the walls hold {wall_count} nodes")
    else:
        products = {s.get("hessian_product") for s in solves}
        if products != {None}:
            failures.append(f"a BQNKLS solve used a Hessian product: {products}")
        # Review finding 2: with only the walls active, B on the inactive set and the
        # preconditioner PCLMVM on the same set are exact inverses of each other.
        walls_only = [s for s in solves if s.get("active") == wall_count]
        wrong = [(s["solve"], s["iterations"]) for s in walls_only if s["iterations"] != 1]
        if wrong:
            failures.append(f"solves with only the walls active that took more than one "
                            f"iteration (solve, iterations): {wrong}")
        info.append(f"one-iteration check: {len(walls_only)} of {len(solves)} solves had "
                    "only the walls active")
        if tiny:
            # The gate must show more than 10 LMVM updates (the history of 10 wraps), a
            # run past iteration 7 and at least one solve for the one-iteration check
            # (plan review finding 2, REVIEW-IMPL finding 4).
            rows = len(record["iterations"])
            if rows < TINY_Q_ROWS:
                failures.append(f"{rows} iteration rows, the tiny gate of a Q arm needs "
                                f"{TINY_Q_ROWS}")
            if not walls_only:
                failures.append("no solve with only the walls active: the one-iteration "
                                "check did not run")
    info.append(f"{len(solves)} Krylov solves; iterations "
                f"{[s.get('iterations') for s in solves]}")
    return failures


def read_run(directory):
    """The record, the view and the log of one run directory.

    Returns:
        ``(record, view, log)``; the view and the log are None when absent.
    """
    directory = Path(directory)
    record = load(directory / "record.json")
    view = record.get("tao_view")
    path = directory / "record.tao_view.txt"
    if not view and path.exists():
        view = path.read_text()
    log = None
    for name in ("pbs.log", "run.log"):
        if (directory / name).exists():
            log = (directory / name).read_text(errors="replace")
            break
    return record, view, log


def check_records(base, arms, sigma_rule=None, tiny=False):
    """``check_run`` for every arm with a directory under ``base``.

    Returns:
        dict by arm of the result of ``check_run``; an arm without a record gets a
        failure.
    """
    out = {}
    for arm in arms:
        directory = Path(base) / arm
        if not (directory / "record.json").exists():
            out[arm] = {"failures": [f"no record in {directory}"], "info": []}
            continue
        record, view, log = read_run(directory)
        out[arm] = check_run(arm, record, view, log, sigma_rule, tiny)
    return out


# ---------------------------------------------------------------------------------
# The node check and the memory reads of a run job
# ---------------------------------------------------------------------------------

def node_check(directory):
    """What the node check may read of a running job, and nothing else.

    The first two forward times, row 0 (E and J, the common first guess) and the
    first Krylov solve of a TAO run (its count and reason: the Gauss-Newton smoke at
    the real cap, review finding 16).

    Returns:
        dict with the values, ``slow`` (True when the second forward run is above
        ``NODE_FORWARD_LIMIT``) and ``ready`` (False before the second forward run).
    """
    record = load(Path(directory) / "record.json")
    times = record.get("forward_times") or []
    steady = times[1] if len(times) > 1 else None
    row = (record.get("iterations") or [{}])[0]
    out = {"forward_times": times[:2], "row0_E": row.get("control_error"),
           "row0_J": row.get("J"), "first_solve": None, "ready": steady is not None,
           "slow": steady is not None and steady > NODE_FORWARD_LIMIT}
    solves = all_solves(record) if record.get("iterations") else []
    if solves:
        out["first_solve"] = {k: solves[0].get(k) for k in
                              ("iterations", "reason_name", "at_cap", "hessian_product",
                               "max_it", "trust_radius")}
    return out


def memory_projection(path, limit_gb=MEMORY_LIMIT_GB, hours=MEMORY_HOURS):
    """The straight line through the two memory reads of a run job (review finding 15).

    Each line of the file is ``ELAPSED_S HWM_KB RSS_KB PBS_MEM``: the seconds since
    the job started, the peak and current resident memory of the Python process
    (``VmHWM`` and ``VmRSS``) and PBS's ``resources_used.mem``.

    Returns:
        dict with the reads, the projected peak at ``hours`` in GB and ``flag``
        (the projection passes ``limit_gb``, or a read is 0: it found no process
        of the run).
    """
    reads = []
    for line in Path(path).read_text().splitlines():
        tokens = line.split()
        if len(tokens) >= 2 and tokens[0].replace(".", "", 1).isdigit():
            reads.append({"elapsed": float(tokens[0]), "hwm_gb": int(tokens[1]) / 1024 ** 2,
                          "pbs_mem": tokens[3] if len(tokens) > 3 else None})
    out = {"reads": reads, "projected_gb": None, "flag": False}
    if any(r["hwm_gb"] == 0 for r in reads):
        # The read found no process of the run, so the guard cannot see the memory.
        out["flag"] = True
        out["zero_read"] = True
        return out
    if len(reads) >= 2:
        a, b = reads[0], reads[-1]
        slope = (b["hwm_gb"] - a["hwm_gb"]) / (b["elapsed"] - a["elapsed"])
        out["projected_gb"] = b["hwm_gb"] + max(slope, 0.0) * (hours * 3600.0 - b["elapsed"])
        out["flag"] = out["projected_gb"] > limit_gb
    elif reads:
        out["flag"] = reads[-1]["hwm_gb"] > limit_gb
    return out


# ---------------------------------------------------------------------------------
# Firedrake: sigma of the Gauss-Newton rule, the floor, P2 and P3
# ---------------------------------------------------------------------------------

def _firedrake_path():
    """Put the box code on the path; the Firedrake parts import it."""
    sys.path.insert(0, str(BOX))


def sigma_of_the_rule(state, length=rule.L22, sigma=rule.SIGMA, window=rule.WINDOW):
    """sigma of review finding 5, from one Gauss-Newton product at the first guess.

    With ``d = A^-1 g`` (``g`` the gradient of J = misfit, A the Dirichlet metric at
    ``sigma`` and ``length``), the rule asks ``2/s^2 (M + L^2 K)`` to have the
    Gauss-Newton curvature along ``d``: ``d^T A_s d = d^T H_GN d``. Because
    ``A_s = (sigma/s)^2 A``, ``s = sigma / sqrt(d^T H_GN d / d^T A d)``. The ratio
    scales with ``sigma^2`` and ``d`` only with a scalar, so ``s`` does not depend on
    the ``sigma`` that the computation starts from.

    Returns:
        dict with ``sigma`` (the rule), ``L``, ``sigma_start``, the curvatures of
        ``gn_checks.first_direction_curvature`` and the time of each call.
    """
    _firedrake_path()
    from pyadjoint import stop_annotating
    import gn_checks
    from gauss_newton import GaussNewtonOperator, expected_term_count_box
    from problem import build_problem

    problem = build_problem(state, window=window, alpha_d=0.0, alpha_s=0.0,
                            inner_product="regularisation", initial_guess="observed",
                            prior_sigma=sigma, prior_L=length, wall_treatment="pinned",
                            prior_wall_bc="dirichlet")
    rf = problem.reduced_functional
    with stop_annotating():
        rf(problem.control.tape_value())
        operator = GaussNewtonOperator(rf, expected_count=expected_term_count_box(
            problem.weights))
        values = gn_checks.first_direction_curvature(problem, operator)
    ratio = values["pHGNp_over_pAp"]
    out = dict(values, L=length, sigma_start=sigma, pass_=bool(ratio > 0.0))
    out["sigma"] = sigma / math.sqrt(ratio) if ratio > 0.0 else None
    return out


def floor_values(state, window=rule.WINDOW):
    """The floors of the initial misfit: the L2-best CG1 control, free and pinned.

    The pinned control is the L2 projection of the true initial temperature with the
    wall values imposed (1 at the bottom, 0 at the top), which is the best control
    that the fixed walls allow. ``J_floor`` is J there (one forward run).

    Returns:
        dict with ``floor_free``, ``floor_pinned``, ``norm_ic``, ``E_floor_free``,
        ``E_floor_pinned``, ``J_floor`` and ``pass_`` (the free floor equals
        ``FREE_FLOOR`` to 1e-6 relative, and the pinned floor is at or above it).
    """
    _firedrake_path()
    from firedrake import DirichletBC, Function
    from gadopt import get_boundary_ids
    from pyadjoint import stop_annotating
    from problem import build_problem

    problem = build_problem(state, window=window, alpha_d=0.0, alpha_s=0.0,
                            inner_product="L2", initial_guess="observed",
                            wall_treatment="pinned")
    Q1 = problem.Tic.function_space()
    boundary = get_boundary_ids(problem.mesh)
    with stop_annotating():
        free = Function(Q1).project(problem.Tic_true)
        walls = [DirichletBC(Q1, 1.0, boundary.bottom), DirichletBC(Q1, 0.0, boundary.top)]
        pinned = Function(Q1).project(problem.Tic_true, bcs=walls)
        floor_free = problem.initial_misfit(free)
        floor_pinned = problem.initial_misfit(pinned)
        j_floor = float(problem.reduced_functional(pinned))
    out = {"floor_free": floor_free, "floor_pinned": floor_pinned,
           "norm_ic": problem.norm_ic,
           "E_floor_free": math.sqrt(floor_free / problem.norm_ic),
           "E_floor_pinned": math.sqrt(floor_pinned / problem.norm_ic),
           "J_floor": j_floor}
    out["free_floor_difference"] = abs(floor_free - FREE_FLOOR) / FREE_FLOOR
    # FREE_FLOOR comes from another copy of the reference state on another machine;
    # the rule needs E_floor to a factor 2 only.
    out["pass_"] = floor_pinned >= floor_free and out["free_floor_difference"] < 1e-6
    return out


def rol_gradient(state):
    """P2: ROL's gradient with the Dirichlet mass matrix (the R-L2 arm) on the tiny state.

    ROL's gradient vector at the first guess must equal ``A_D^-1 g`` and be exactly
    zero on the wall nodes. The function also prints the ``ROL.Bounds`` call of the
    image's pyadjoint, which builds the equal bounds of the walls.

    Returns:
        dict with ``relative_difference``, ``wall_max``, ``bounds_lines`` and ``pass_``.
    """
    _firedrake_path()
    import numpy as np
    import pyadjoint.optimization.rol_solver as rol_module
    import ROL
    from pyadjoint import MinimizationProblem, stop_annotating
    from gadopt.inverse import ROLSolver
    import optimisers
    from problem import build_problem

    problem = build_problem(state, window=5, alpha_d=0.0, alpha_s=0.0,
                            inner_product="regularisation", initial_guess="observed",
                            prior_sigma=rule.SIGMA, prior_L=0.0, wall_treatment="pinned",
                            prior_wall_bc="dirichlet")
    rf = problem.reduced_functional
    ip = problem.inner_product
    params = optimisers.rol_parameters("rol-lbfgs", 3, initial_radius=rule.R_L2_RADIUS)
    solver = ROLSolver(MinimizationProblem(rf, bounds=problem.bounds), params,
                       inner_product=ip.name, vector_class=optimisers.FormROLVector,
                       vector_args=[ip])
    with stop_annotating():
        x = solver.rolvector
        objective = solver.rolobjective
        objective.update(x, ROL.UpdateType.Initial, 0)
        objective.value(x, 0.0)
        g = x.clone()
        objective.gradient(g, x, 0.0)
        g_rol = np.array(g.dat[0].dat.data_ro, dtype=float)
        rf(problem.control.tape_value())
        g_ref = np.array(ip.riesz_map(rf.derivative(apply_riesz=False)).dat.data_ro,
                         dtype=float)
    walls = np.concatenate([problem.wall_nodes["bottom"], problem.wall_nodes["top"]])
    source = Path(rol_module.__file__)
    bounds_lines = [f"{source}:{k}: {line.strip()}"
                    for k, line in enumerate(source.read_text().splitlines(), 1)
                    if "Bounds(" in line]
    out = {"relative_difference": float(np.linalg.norm(g_rol - g_ref) / np.linalg.norm(g_ref)),
           "wall_max": float(np.max(np.abs(g_rol[walls]))), "bounds_lines": bounds_lines}
    out["pass_"] = out["relative_difference"] < 1e-12 and out["wall_max"] == 0.0
    return out


def metric_checks(state, lengths=(0.0, 0.1, rule.L22, 0.5)):
    """P3 (C4 and C5): the Dirichlet metric with fixed walls, on the tiny state.

    For a dual vector ``b`` that is zero on the wall nodes, ``x = A_D^-1 b`` must be
    zero on the walls and solve ``A x = b`` on the free nodes. The two together are
    ``Z^T A_D^-1 Z = A_II^-1``, the preconditioner that matches the metric on the
    free nodes.

    Returns:
        dict by L with ``residual`` (relative, free nodes), ``wall_max``, and ``pass_``.
    """
    _firedrake_path()
    import numpy as np
    from firedrake import Cofunction, TestFunction, assemble
    from pyadjoint import stop_annotating
    from problem import build_problem

    out = {}
    ok = True
    for length in lengths:
        problem = build_problem(state, window=5, alpha_d=0.0, alpha_s=0.0,
                                inner_product="regularisation", initial_guess="observed",
                                prior_sigma=rule.SIGMA, prior_L=length,
                                wall_treatment="pinned", prior_wall_bc="dirichlet")
        Q1 = problem.Tic.function_space()
        ip = problem.inner_product
        walls = np.concatenate([problem.wall_nodes["bottom"], problem.wall_nodes["top"]])
        with stop_annotating():
            b = Cofunction(Q1.dual())
            b.dat.data[:] = np.random.default_rng(1).standard_normal(b.dat.data.shape)
            b.dat.data[walls] = 0.0
            x = ip.riesz_map(b)
            ax = assemble(ip.form(x, TestFunction(Q1)))
        free = np.ones(len(b.dat.data_ro), dtype=bool)
        free[walls] = False
        b_free = np.asarray(b.dat.data_ro)[free]
        r = np.asarray(ax.dat.data_ro)[free] - b_free
        entry = {"residual": float(np.linalg.norm(r) / np.linalg.norm(b_free)),
                 "wall_max": float(np.max(np.abs(np.asarray(x.dat.data_ro)[walls])))}
        entry["pass_"] = entry["residual"] < 1e-12 and entry["wall_max"] == 0.0
        ok &= entry["pass_"]
        out[repr(length)] = entry
    out["pass_"] = ok
    return out


# ---------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------

def _write(result, path):
    if path:
        Path(path).write_text(json.dumps(result, indent=1, default=str))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    # No required=True: Python 3.6 of the Gadi login node has no such keyword.
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("records", help="check the run directories under BASE")
    p.add_argument("base")
    p.add_argument("--arms", nargs="+", default=list(rule.ARMS))
    p.add_argument("--tiny", action="store_true", help="the 40-iteration gate runs")
    p.add_argument("--sigma-json", default=None)
    p.add_argument("--json", default=None)
    p = sub.add_parser("node", help="the node check of one run directory")
    p.add_argument("directory")
    p = sub.add_parser("memory", help="the memory reads of one run job")
    p.add_argument("path")
    for name in ("sigma", "floor", "rol-gradient", "metric"):
        p = sub.add_parser(name)
        p.add_argument("state")
        p.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.error("name a command")

    if args.command == "records":
        sigma_rule = load(args.sigma_json)["sigma"] if args.sigma_json else None
        result = check_records(args.base, args.arms, sigma_rule, args.tiny)
        for arm, entry in result.items():
            print(f"{arm}: {'PASS' if not entry['failures'] else 'FAIL'}")
            for line in entry["info"]:
                print(f"    {line}")
            for line in entry["failures"]:
                print(f"    FAIL {line}")
        _write(result, args.json)
        return 0 if all(not e["failures"] for e in result.values()) else 1
    if args.command == "node":
        result = node_check(args.directory)
        print(json.dumps(result, indent=1))
        return 1 if result["slow"] else 0
    if args.command == "memory":
        result = memory_projection(args.path)
        print(json.dumps(result, indent=1))
        return 1 if result["flag"] else 0
    state = str(Path(args.state).resolve())
    function = {"sigma": sigma_of_the_rule, "floor": floor_values,
                "rol-gradient": rol_gradient, "metric": metric_checks}[args.command]
    result = function(state)
    print(json.dumps(result, indent=1, default=str))
    _write(result, args.json)
    return 0 if result.get("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
