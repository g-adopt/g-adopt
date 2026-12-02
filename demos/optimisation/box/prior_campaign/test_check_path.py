"""Tests of the standard-library parts of ``check_path.py``.

Run with ``python -m pytest test_check_path.py`` from this directory. The Firedrake
parts (``sigma``, ``floor``, ``rol-gradient``, ``metric``) run in the gate job on
Gadi and are not tested here. The tests on real records read the Gadi box runs of
November (``~/runs/prior-campaign/GN``) and a September view of a BNLS run with an
LMVM preconditioner (``~/runs/tao-view/run.log``), and are skipped when the copies
are absent. Each check is shown to pass and to fail on real or hand-made input.
"""

import copy
import json
from pathlib import Path

import pytest

import check_path as cp
import path_rule as rule
import test_path_rule as tp

GN = Path.home() / "runs/prior-campaign/GN"
SEPT_VIEW = Path.home() / "runs/tao-view/run.log"


def need(path):
    if not path.exists():
        pytest.skip(f"no copy of {path}")


def real(name):
    need(GN / name / "record.json")
    return cp.read_run(GN / name)


# A view of BQNKLS with the planned LMVM matrix, in the format of PETSc 3.26.0
# (TaoView_BNK, TaoView_BQNK, MatView_LMVM, SymBroydenRescaleView).
BQNK_VIEW = """\
Tao Object: (pyadjoint_8_) 1 MPI process
  type: bqnkls
    Rejected BFGS updates: 0
    CG steps: 0
    Newton steps: 40
    BFGS steps: 0
    Scaled gradient steps: 0
    Gradient steps: 0
    KSP termination reasons:
      atol: 0
      rtol: 40
    Mat Object: (pyadjoint_8_tao_bqnk_) 1 MPI process
      type: lmvmbfgs
      rows=4225, cols=4225
        Max. storage: 10
        Used storage: 10
        Number of updates: 39
        Number of rejects: 0
        Number of resets: 0
        J0 KSP:
          KSP Object: 1 MPI process
            type: preonly
            maximum iterations=1, initial guess is zero
          PC Object: 1 MPI process
            type: python
          Mat Object: 1 MPI process
            type: python
            rows=4225, cols=4225
        Rescale type: none
  TaoLineSearch Object: (pyadjoint_8_) 1 MPI process
    type: more-thuente
  KSP Object: (pyadjoint_8_tao_bnk_) 1 MPI process
    type: stcg
    maximum iterations=20, initial guess is zero
    tolerances: relative=0.01, absolute=1e-50, divergence=10000.
    left preconditioning
  PC Object: (pyadjoint_8_tao_bnk_) 1 MPI process
    type: lmvm
    Mat Object: (pyadjoint_8_tao_bqnk_) 1 MPI process
      type: lmvmbfgs
      rows=4225, cols=4225
        Max. storage: 10
        Used storage: 10
        Number of updates: 39
        Number of rejects: 0
        Number of resets: 0
        J0 KSP:
          KSP Object: 1 MPI process
            type: preonly
          Mat Object: 1 MPI process
            type: python
        Rescale type: none
  total KSP iterations: 40
  Active Set subset type: subvec
  convergence tolerances: gatol=0.,   grtol=0.,   steptol=0.,   gttol=1e-06
  Residual in Function/Gradient:=1e-08
  Objective value=1e-06
  total number of iterations=40,                          (max: 5000)
"""


def q_record(arm="Q-L22", walls_only_iterations=(1, 1, 1)):
    """A complete BQNKLS record of the plan with three solves on the walls alone and
    one with interior active nodes."""
    spec = rule.ARMS[arm]
    sigma = tp.SIGMA_RULE if spec["sigma"] == "rule" else spec["sigma"]
    solves = [{"solve": k, "max_it": 20, "trust_radius": 0.2 if k == 0 else 0.5,
               "hessian_product": None, "active": 130, "iterations": n,
               "hessian_shift": 0.0, "hessian_shift_calls": 0}
              for k, n in enumerate(walls_only_iterations)]
    solves.append({"solve": len(solves), "max_it": 20, "trust_radius": 0.5,
                   "hessian_product": None, "active": 140, "iterations": 7,
                   "hessian_shift": 0.0, "hessian_shift_calls": 0})
    record = tp.settings(arm)
    record["prior"].update(kind="sigma-L", form_c_d=2.0 / sigma ** 2,
                           form_c_s=2.0 * spec["L"] ** 2 / sigma ** 2)
    record.update(iterations=[{"iteration": 0, "J": 0.1, "control_error": tp.E0,
                               "krylov_solves": solves[:2]},
                              {"iteration": 1, "J": 0.05, "control_error": 0.2,
                               "krylov_solves": solves[2:]}],
                  stop_reason="work budget of 800 forward-equivalents spent",
                  final_control_error=0.01,
                  gradients=[{"wall_max_dev_bottom": 0.0, "wall_max_dev_top": 0.0}])
    return record


GOOD_Q_LOG = "Problem built: window 80 steps, control dofs 4225, inner product regularisation, x\n"


# ---------------------------------------------------------------------------------
# The view
# ---------------------------------------------------------------------------------

def test_parse_the_view_of_a_newton_run():
    _, view, _ = real("T-N")
    v = cp.parse_tao_view(view)
    assert (v["tao_type"], v["ksp_type"], v["ksp_max_it"], v["ksp_rtol"]) == (
        "bnls", "stcg", 100, 0.01)
    assert (v["pc_type"], v["pc_python"]) == ("python", "riesz_hessian.RieszPC")
    assert (v["max_it"], v["gttol"]) == (500, 1e-6)
    assert v["lmvm_types"] == [] and v["j0_python"] is None
    assert v["steps"]["Newton"] == 24


def test_parse_the_planned_bqnk_view():
    v = cp.parse_tao_view(BQNK_VIEW)
    assert (v["tao_type"], v["ksp_type"], v["ksp_max_it"], v["pc_type"]) == (
        "bqnkls", "stcg", 20, "lmvm")
    assert v["lmvm_types"] == ["lmvmbfgs", "lmvmbfgs"]
    assert v["lmvm_storage"] == [10, 10]
    assert v["rescale_types"] == ["none", "none"]
    assert v["j0_python"] is True
    assert v["max_it"] == 5000


def test_node_check_fires_on_a_slow_second_forward(tmp_path):
    record = {"forward_times": [64.0, 61.0], "iterations": [{"control_error": 0.39, "J": 0.1}]}
    (tmp_path / "record.json").write_text(json.dumps(record))
    assert cp.node_check(tmp_path)["slow"] is True
    record["forward_times"] = [64.0]
    (tmp_path / "record.json").write_text(json.dumps(record))
    out = cp.node_check(tmp_path)
    assert out["ready"] is False and out["slow"] is False


def test_parse_a_real_lmvm_view_with_the_wrong_settings():
    """The September BNLS run with an LMVM preconditioner: memory 5, diagonal rescale
    and a diagonal J0, which the Q checks must refuse."""
    need(SEPT_VIEW)
    lines = SEPT_VIEW.read_text().splitlines()
    start = max(k for k, line in enumerate(lines) if line.startswith("Tao Object:"))
    v = cp.parse_tao_view("\n".join(lines[start:start + 90]))
    assert v["lmvm_types"] == ["lmvmbfgs"]
    assert v["lmvm_storage"] == [5]
    assert v["rescale_types"] == ["diagonal"]
    assert v["j0_types"] == ["diagonal"] and v["j0_python"] is False
    assert v["ksp_max_it"] == 20 and v["pc_type"] == "lmvm"


# ---------------------------------------------------------------------------------
# The log
# ---------------------------------------------------------------------------------

def test_unused_options():
    log = ("Option left: name:--alpha-d value: 0 source: command line\n"
           "Option left: name:-pyadjoint_8_tao_bqnk_mat_lmvm_hist_siz value: 10\n"
           "/x/options.py:160: PetscToolsWarning: Unused PETSc option: "
           "pyadjoint_8_tao_bnk_pmax\n"
           "PetscToolsWarning: Unused PETSc option: firedrake_3_snes_monitor\n")
    petsc, tools = cp.unused_options(log)
    assert petsc == ["-pyadjoint_8_tao_bqnk_mat_lmvm_hist_siz"]
    assert tools == ["pyadjoint_8_tao_bnk_pmax", "firedrake_3_snes_monitor"]


# The end of the log of the tiny gate run of Q-L22 (job 185737624), with
# PETSC_OPTIONS=-options_left: every driver argument in both forms.
OPTIONS_LEFT_LOG = """\
WARNING! There are options you set that were not used!
WARNING! could be spelling mistake, etc!
There are 38 unused database options. They are:
Option left: name:--alpha-d value: 0 source: command line
Option left: name:--save-control (no value) source: command line
Option left: name:--tao-opt value: tao_bqnk_mat_lmvm_scale_type=none source: command line
Option left: name:-alpha-d value: 0 source: code
Option left: name:-save-control (no value) source: code
Option left: name:-tao-opt value: tao_bqnk_mat_lmvm_scale_type=none source: code
"""
UNUSED_TAO_LINE = ("Option left: name:-pyadjoint_8_tao_bqnk_mat_lmvm_hist_siz value: 10 "
                   "source: code\n")


def test_options_left_lists_driver_arguments_twice():
    assert cp.unused_options(OPTIONS_LEFT_LOG) == ([], [])
    petsc, _ = cp.unused_options(OPTIONS_LEFT_LOG + UNUSED_TAO_LINE)
    assert petsc == ["-pyadjoint_8_tao_bqnk_mat_lmvm_hist_siz"]


def test_an_unused_tao_option_still_fails_the_run():
    log = GOOD_Q_LOG + OPTIONS_LEFT_LOG
    assert cp.check_run("Q-L22", q_record(), BQNK_VIEW, log)["failures"] == []
    failures = cp.check_run("Q-L22", q_record(), BQNK_VIEW, log + UNUSED_TAO_LINE)["failures"]
    assert failures == ["PETSc options left unused: "
                        "['-pyadjoint_8_tao_bqnk_mat_lmvm_hist_siz']"]


def test_the_tiny_gate_logs_hold_only_driver_arguments():
    """The 16 fetched logs of the tiny gate runs (job 185737624)."""
    base = Path.home() / "runs/path-study/gates/tiny"
    need(base)
    logs = sorted(base.glob("*/run.log"))
    assert len(logs) == 16
    for log in logs:
        text = log.read_text(errors="replace")
        assert text.count("source: code") > 0
        petsc, tools = cp.unused_options(text)
        assert petsc == [] and not [n for n in tools if "tao_" in n], log


def test_real_logs_have_only_driver_arguments_left():
    for name in ("T-N", "T-ROL"):
        _, _, log = real(name)
        assert cp.unused_options(log) == ([], [])


def test_rol_table_of_a_real_log():
    _, _, log = real("T-ROL")
    table = cp.parse_rol_log(log)
    assert table["header"] and table["delta0"] == 1.0
    assert max(table["iter_cg"]) == 20
    assert table["rows"] == 457
    assert cp.inner_product_of_log(log) == "L2"


# ---------------------------------------------------------------------------------
# Whole runs
# ---------------------------------------------------------------------------------

def test_real_newton_run_against_n_l22():
    """T-N ran the N-L22 command with the tutorial metric, whose coefficients are
    those of the legacy sigma (so the metric checks pass), and an iteration limit of
    500, which is the one check that fails."""
    record, view, log = real("T-N")
    failures = cp.check_run("N-L22", record, view, log, settings=False)["failures"]
    assert failures == ["-tao_view: max_it is 500, planned 5000"]


def test_real_gauss_newton_run_against_the_product():
    record, view, log = real("T-GN-R")
    failures = cp.check_run("N-L22-R", record, view, log, settings=False)["failures"]
    assert any("products ['gn'], planned 'full'" in f for f in failures)
    failures = cp.check_run("G-L22", record, view, log, settings=False)["failures"]
    assert not any("products" in f for f in failures)


@pytest.mark.parametrize("arm, needle", [
    ("N-L22-K20", "ksp_max_it is 100"),
    ("N-L22-R", "trust radius of the first solve 0.2"),
    ("Q-L22", "tao_type is 'bnls'"),
])
def test_real_newton_run_against_other_arms(arm, needle):
    record, view, log = real("T-N")
    failures = cp.check_run(arm, record, view, log, settings=False)["failures"]
    assert any(needle in f for f in failures), failures


def test_real_newton_run_with_a_shift_or_a_moved_wall():
    record, view, log = real("T-N")
    shifted = copy.deepcopy(record)
    shifted["iterations"][3]["krylov_solves"][0]["hessian_shift"] = 1e-4
    assert any("Hessian shift" in f
               for f in cp.check_run("N-L22", shifted, view, log, settings=False)["failures"])
    moved = copy.deepcopy(record)
    moved["gradients"][5]["wall_max_dev_top"] = 1e-17
    assert any("wall deviation" in f
               for f in cp.check_run("N-L22", moved, view, log, settings=False)["failures"])
    cut = copy.deepcopy(record)
    cut["stop_reason"] = ""
    assert any("cut" in f for f in cp.check_run("N-L22", cut, view, log, settings=False)["failures"])


def test_real_rol_run():
    """T-ROL is g-adopt's ROL with free walls: the R-L2-free settings that the log
    and the record show, and not those of R-L2."""
    record, view, log = real("T-ROL")
    assert cp.check_run("R-L2-free", record, view, log, settings=False)["failures"] == []
    failures = cp.check_run("R-L2", record, view, log, settings=False)["failures"]
    for needle in ("radius of iteration 0", "inner product 'L2'", "wall deviation",
                   "form_c_d"):
        assert any(needle in f for f in failures), (needle, failures)


def test_planned_bqnk_run_passes():
    result = cp.check_run("Q-L22", q_record(), BQNK_VIEW, GOOD_Q_LOG)
    assert result["failures"] == []


def test_q_sigma_arm_uses_the_rule_sigma():
    record = q_record("Q-L22-S")
    assert cp.check_run("Q-L22-S", record, BQNK_VIEW, GOOD_Q_LOG,
                        sigma_rule=tp.SIGMA_RULE)["failures"] == []
    failures = cp.check_run("Q-L22-S", record, BQNK_VIEW, GOOD_Q_LOG, sigma_rule=2.0)[
        "failures"]
    assert any("form_c_d" in f for f in failures)
    assert any(f.startswith("setting: prior sigma") for f in failures)


def test_settings_of_the_record_are_checked():
    record = q_record()
    record["tao_options"].pop("tao_bnk_pmax")
    failures = cp.check_run("Q-L22", record, BQNK_VIEW, GOOD_Q_LOG)["failures"]
    assert failures == ["setting: TAO option tao_bnk_pmax is None, the arm has '0'"]


@pytest.mark.parametrize("change, needle", [
    (lambda r, v, log: (r, v.replace("Max. storage: 10", "Max. storage: 5", 1), log),
     "LMVM storage"),
    (lambda r, v, log: (r, v.replace("Rescale type: none", "Rescale type: decide", 1), log),
     "rescale types"),
    (lambda r, v, log: (r, v.replace("type: lmvmbfgs", "type: lmvmsr1"), log), "LMVM types"),
    (lambda r, v, log: (r, v.replace("            type: python\n            rows",
                                     "            type: diagonal\n            rows"), log),
     "J0"),
    (lambda r, v, log: (q_record(walls_only_iterations=(1, 2, 1)), v, log),
     "more than one iteration"),
    (lambda r, v, log: (r, v, log + "PetscToolsWarning: Unused PETSc option: "
                        "pyadjoint_8_tao_bnk_pmax\n"), "TAO options left unused"),
    (lambda r, v, log: (r, v, log + "Cannot solve a MatLMVM when it has a nonzero shift\n"),
     "Cannot solve a MatLMVM"),
])
def test_each_bqnk_check_fails_when_broken(change, needle):
    record, view, log = change(q_record(), BQNK_VIEW, GOOD_Q_LOG)
    failures = cp.check_run("Q-L22", record, view, log)["failures"]
    assert any(needle in f for f in failures), failures


def tiny_q_record(rows=12, walls_only=True):
    """A Q record of a tiny gate run: ``rows`` iteration rows, stopped by the limit."""
    record = q_record()
    record["stop_reason"] = "TAO converged reason -2"
    record["gradient_rtol"] = 0.0
    record["iterations"] += [{"iteration": k, "J": 0.01, "control_error": 0.1}
                             for k in range(2, rows)]
    if not walls_only:
        for row in record["iterations"]:
            for solve in row.get("krylov_solves", []):
                solve["active"] = 140
    return record


TINY_VIEW = BQNK_VIEW.replace("(max: 5000)", "(max: 40)").replace("gttol=1e-06", "gttol=0.")


def test_tiny_runs_may_stop_on_the_iteration_limit():
    record = tiny_q_record()
    assert cp.check_run("Q-L22", record, TINY_VIEW, GOOD_Q_LOG, tiny=True)["failures"] == []
    failures = cp.check_run("Q-L22", record, TINY_VIEW, GOOD_Q_LOG)["failures"]
    assert any("max_it is 40" in f for f in failures)
    assert any("gttol" in f for f in failures)
    assert any("gradient_rtol" in f for f in failures)


@pytest.mark.parametrize("rows, walls_only, needle", [
    (11, True, "11 iteration rows"),
    (12, False, "no solve with only the walls active"),
])
def test_tiny_q_run_must_reach_the_conditions_it_tests(rows, walls_only, needle):
    """REVIEW-IMPL finding 4: more than 10 LMVM updates and one walls-only solve."""
    record = tiny_q_record(rows, walls_only)
    failures = cp.check_run("Q-L22", record, TINY_VIEW, GOOD_Q_LOG, tiny=True)["failures"]
    assert any(needle in f for f in failures), failures


@pytest.mark.parametrize("reason", ["TAO converged reason -6", "ROL status test"])
def test_an_optimiser_that_stops_by_itself_is_not_a_failure(reason):
    """REVIEW-IMPL finding 2: a line-search failure is a result; only a cut run fails."""
    record = q_record()
    record["stop_reason"] = reason
    result = cp.check_run("Q-L22", record, BQNK_VIEW, GOOD_Q_LOG)
    assert result["failures"] == []
    assert any("stopped by itself" in line for line in result["info"])


def test_records_command(tmp_path, capsys):
    for name, (record, view, log) in (("Q-L22", (q_record(), BQNK_VIEW, GOOD_Q_LOG)),):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "record.json").write_text(json.dumps(record))
        (directory / "record.tao_view.txt").write_text(view)
        (directory / "pbs.log").write_text(log)
    out = tmp_path / "checks.json"
    assert cp.main(["records", str(tmp_path), "--arms", "Q-L22", "--json", str(out)]) == 0
    assert cp.main(["records", str(tmp_path), "--arms", "Q-L22", "N-L22"]) == 1
    assert json.loads(out.read_text())["Q-L22"]["failures"] == []
    assert "N-L22: FAIL" in capsys.readouterr().out


# ---------------------------------------------------------------------------------
# The node check and the memory reads
# ---------------------------------------------------------------------------------

def test_node_check_on_a_real_run():
    need(GN / "T-GN-R")
    out = cp.node_check(GN / "T-GN-R")
    # The first forward run builds the solvers (62.6 s); the second is steady.
    assert out["forward_times"][0] > cp.NODE_FORWARD_LIMIT
    assert out["ready"] and out["slow"] is False
    assert out["row0_E"] == pytest.approx(0.3938628339258161, rel=1e-15)
    assert out["first_solve"]["hessian_product"] == "gn"
    assert out["first_solve"]["max_it"] == 100


def test_memory_read_of_zero_is_a_flag(tmp_path):
    path = tmp_path / "memory.txt"
    path.write_text("3600 0 0 unknown\n14400 0 0 unknown\n")
    out = cp.memory_projection(path)
    assert out["flag"] is True and out["zero_read"] is True


def test_command_line_needs_a_command():
    with pytest.raises(SystemExit):
        cp.main([])


@pytest.mark.parametrize("lines, flag, projected", [
    (["3600 2097152 2000000 2.0gb", "14400 3145728 3000000 3.0gb"], False, 3.0 + 20 / 3),
    (["3600 2097152 2000000 2.0gb", "14400 4194304 4000000 4.0gb"], True, 4.0 + 40 / 3),
    (["3600 3145728 3000000 3.0gb", "14400 3145728 3000000 3.0gb"], False, 3.0),
])
def test_memory_projection(tmp_path, lines, flag, projected):
    path = tmp_path / "memory.txt"
    path.write_text("# elapsed_s hwm_kb rss_kb pbs_mem\n" + "\n".join(lines) + "\n")
    out = cp.memory_projection(path)
    assert out["flag"] is flag
    assert out["projected_gb"] == pytest.approx(projected)
