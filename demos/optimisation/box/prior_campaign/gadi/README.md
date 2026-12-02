# Gauss-Newton box runs on Gadi

This directory holds the job scripts of the Gauss-Newton box runs of the branch
`sghelichkhani/hessian` on Gadi, project `nm03`, queue `normal`. The plan, the costs
and the decision rule are in `NOTES/team/gauss-newton/PLAN.md` of the reunion
worktree (revision 3, sections 3 and 4). The run outputs are not in git.

## Files

| file | purpose |
|---|---|
| `job_env.sh` | The environment block of every job. It sets `ENV_FILE`, sources it after `MY_GADOPT`, and prints the code, the versions and the node. |
| `run_flags.sh` | The flags of the runs: `COMMON`, `NEWTON`, `ROL` and one array per arm. |
| `gates_gn.pbs` | The tiny-case gates: G0 against the parent commit, `check_gauss_newton.py` and `check_box_hessian.py`. 16 GB, 1 h. |
| `smoke_gn.pbs` | The 64-cell smoke: `timing.json`, case (c) against Setonix, G11, and short runs of T-ROL and T-N (2 iterations) and of T-GN-R-EW and T-GN-R (2 iterations, Krylov cap 5). 24 GB, 4 h. |
| `inverse.pbs` | One run of `inverse.py` with the arguments of `<run directory>/args`. 24 GB, 20 h. |
| `submit_gn.sh` | Submits phase `gates`, `runs` or `optional <arm>`. Runs on a Gadi login node. The header holds the decision rule in words. |
| `sync_code.sh` | Copies one commit to Gadi and compares the md5 of every tracked file under `gadopt/` and `demos/optimisation/box/`. Runs on reunion. |
| `fetch.sh` | Copies the records from Gadi to reunion. Source and target are `GADI_BASE` and `LOCAL_TARGET`, by default the Gauss-Newton runs and `~/runs/prior-campaign/GN/`. Runs on reunion. |

## Locations

| item | location |
|---|---|
| environment file | `/g/data/nm03/sg8812/firedrake-hessian/env-hessian.sh` (`ENV_FILE` in `job_env.sh`) |
| code copies | `/scratch/nm03/sg8812/hessian/gauss-newton/code-<commit>/` |
| parent code copy for G0 | `/scratch/nm03/sg8812/hessian/gauss-newton/code-84ade15f/` |
| reference state | `/scratch/nm03/sg8812/hessian/gauss-newton/reference/r64-s80/reference-state.h5` |
| Setonix records for the container gate | `/scratch/nm03/sg8812/hessian/gauss-newton/env/setonix-ref/` |
| run directories | `/scratch/nm03/sg8812/hessian/gauss-newton/{gates,smoke,T-ROL,T-N,T-N-R,T-GN-R,T-GN,T-GN-R-EW}/` |
| records on reunion | `~/runs/prior-campaign/GN/` |

Every PBS script requests `-l storage=gdata/nm03+scratch/nm03+gdata/fp50`. The
environment reads its images from private copies in `gdata/nm03`, but petsc4py names
`/g/data/fp50/apps/petsc/3.26.0` in its RPATH, so `gdata/fp50` must be visible.

## Procedure

Every command to Gadi starts with `source /etc/profile`, without which Gadi does not
find `qsub`, `qstat` or `module`.

1. Commit the reviewed code on reunion.
2. Run `sync_code.sh <commit>` from the worktree. If a file differs, do not submit.
3. Submit the gates:
   `ssh gadi 'source /etc/profile && bash <code>/demos/optimisation/box/prior_campaign/gadi/submit_gn.sh <code> gates'`.
4. Wait for state `F` with `qstat -x <job id>`. Do not use a `pgrep` loop.
5. Read `gates/gates.status`, `smoke/smoke.status` and the logs of each part. Write
   `NOTES/team/gauss-newton/GATES.md` with one line per pass item, the measured value
   and PASS or FAIL.
6. Write `r_GN = gn_over_full`, `full_per_forward` and the forward time of
   `smoke/timing.json` into GATES.md. If the forward time gives an expected run time
   above 1.5 times the estimate of PLAN.md section 4.4, report to Sia first.
7. Submit the runs: `submit_gn.sh <code> runs`. Write the job ids into GATES.md.
8. When every run has state `F`, run `fetch.sh` on reunion, then `summarise_gn.py`
   with `--timing-json ~/runs/prior-campaign/GN/smoke/timing.json`.

The smoke job runs the parts that the rule needs first (timing, the container gate,
G11). The Gauss-Newton smoke runs have a Krylov cap of 5, so the job ends inside its
4 h limit. Each job exits with status 1 when one of its parts failed.

CAUTION: do not change a code copy while a job uses it. `sync_code.sh` refuses an
existing directory for this reason.

# Box path study on Gadi

The path study (`NOTES/team/path-study/PLAN.md`, revision 2) runs 16 arms with J the
misfit alone. The regularisation operator enters only the inner product and the Krylov
preconditioner. It uses `job_env.sh`, `sync_code.sh` and `fetch.sh` of this directory
and the files below. The rule is `../path_rule.py`, and the checks are
`../check_path.py`.

| file | purpose |
|---|---|
| `path_flags.sh` | The flags of the 16 arms (`arm_args <arm>`) and their order of submission (`PATH_ARMS`). `../test_path_rule.py` checks that they equal `path_rule.ARMS`. |
| `gates_path.pbs` | The gate job: sigma of the Gauss-Newton rule, the floors, P0 against the parent copy, P2 and P3, every arm on the tiny state for 40 iterations with `check_path.py records --tiny`, P7, P8 against `a-pinned-c.json`, the timing and four 64-cell smoke runs with their peak memory. 12 GB, 6 h. |
| `inverse_path.pbs` | One run with the arguments of `<run directory>/args`. 12 GB, 24 h. It reads its own memory at 1 h and 4 h into `memory.txt` and projects it to 24 h. |
| `submit_path.sh` | Submits phase `gates` or `runs`. Runs on a Gadi login node. `ENV_FILE` set before it goes into every job; the `runs` phase needs it set and equal to the `### environment` line of `gates/pbs.log`. |

| item | location |
|---|---|
| base directory | `/scratch/nm03/sg8812/hessian/path-study/` (`PATH_BASE` in `submit_path.sh`) |
| code copies | `<base>/code-<commit>/`, made with `sync_code.sh <commit> <base>/code-<short>` |
| parent code copy for P0 | `<base>/code-b3b0af70/` |
| gate job | `<base>/gates/`, with `sigma.json`, `floor.json`, `timing.json`, `tiny/<arm>/` and `memory.txt` |
| run directories | `<base>/<arm>/` |
| records on reunion | `~/runs/path-study/` |

## Procedure of the path study

1. Commit and push the reviewed code on reunion.
2. Run `sync_code.sh b3b0af70 /scratch/nm03/sg8812/hessian/path-study/code-b3b0af70`
   and `sync_code.sh <commit> /scratch/nm03/sg8812/hessian/path-study/code-<short>`. If
   a file differs, do not submit.
3. Submit the gate job:
   `ssh gadi 'source /etc/profile && bash <code>/demos/optimisation/box/prior_campaign/gadi/submit_path.sh <code> gates'`.
4. Wait for state `F` with `qstat -x <job id>`. Do not use a `pgrep` loop.
5. Read `gates/gates.status`, the log of each part, `sigma.json`, `floor.json`,
   `timing.json` and `memory.txt`. Write `NOTES/team/path-study/GATES.md` with one line
   per item, the measured value and PASS or FAIL. If a peak in `memory.txt` is above
   6 GB, or the forward time of `timing.json` gives a run time above 1.5 times the
   estimate of PLAN.md section 10, report to Sia first.
6. Submit the runs: `submit_path.sh <code> runs`. The phase refuses to start when a
   gate part failed. Write the job ids into `NOTES/team/path-study/RUNS.md`.
7. Node check of each run, one time, when its record has a second forward time:
   `check_path.py node <run directory>` (exit status 1 for a slow node: delete the job,
   move the directory away and submit the arm again). Read nothing else of a record.
8. At 4 h, read `memory-projection.txt` of each run (PBS writes `pbs.log` only at the end
   of the job). `"flag": true` means a projection above 10 GB or a read that found no
   process: report it.
9. When every run has state `F`: `GADI_BASE=/scratch/nm03/sg8812/hessian/path-study
   LOCAL_TARGET=~/runs/path-study fetch.sh gates <every arm>` on reunion, then
   `check_path.py records ~/runs/path-study --sigma-json ~/runs/path-study/gates/sigma.json
   --json checks.json` and `path_rule.py --run <arm>=<record> ... --floor-json
   ~/runs/path-study/gates/floor.json --sigma-json ... --checks checks.json --json
   verdict.json`.
