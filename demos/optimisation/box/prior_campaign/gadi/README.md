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

## The second box study (NOTES/team/next-ideas/PLAN.md, revision 2)

Compute on project `au88`; every directory on `/scratch/q97/sg8812/hessian/next-ideas/`
(DECISIONS item 33). The reference state, the images, the environment file and the
path-study records stay on `/scratch/nm03`. Every job requests
`-l storage=gdata/nm03+scratch/nm03+scratch/q97+gdata/fp50`.

| file | purpose |
|---|---|
| `ideas_env.sh` | The environment block of the study: `ENV_FILE` (default the scratch copy of the path study), the base directory, the path-study records, the parent code copy for G0, and `CODE_COMMIT` from `CODE_STATE` for the records. |
| `ideas_flags.sh` | The flags of the arms of parts 2 to 4 (`ideas_args <arm>`), `IDEAS_ARMS_2`, `_3`, `_4`. Part 2 needs `BETA_JSON` (and `BETA_C` for G-Bc). |
| `gates_ideas.pbs` | The gate job of one part (`PART`): G0 (bitwise against the path-study code and records) and the checks of the part. 12 GB, 8 h. |
| `spectrum.pbs` | One spectrum job of part 1 (`STEP=first` or `second`). 12 GB, 5 h. |
| `inverse_ideas.pbs` | One run with the arguments of `<run directory>/args`. 12 GB, 24 h. |
| `submit_ideas.sh` | Phases `gates <part>`, `spectrum`, `runs <part>`. Runs on a Gadi login node. |
| `lateral.pbs` | `lateral_error.py` on the saved final controls named in `RUNS` (`NAME=DIR ...`). 12 GB, 1 h. |

Procedure:

1. Commit and push the reviewed code on reunion. Run
   `sync_code.sh <commit> /scratch/q97/sg8812/hessian/next-ideas/code-<short>`.
2. Gate job of a part: `submit_ideas.sh <code> gates <part>`. Part 2 needs
   `part1/beta.json` (step 5). Wait for state `F` with `qstat -x <job id>`.
3. Read `part<n>/gates/gates.status` and the log of each check; write
   `NOTES/team/next-ideas/GATES-<n>.md`.
4. Part 1: `submit_ideas.sh <code> spectrum` (S-first, S-L0, S-L10, S-L22, S-L50, S-full,
   S-T-first, S-T; the second passes wait for their first pass).
5. Part 1, on reunion: fetch the `part1` directories (the `.npz` files too), run
   `spectrum.py combine --gn S-L22/second.npz --full S-full/second.npz --json combined.json`,
   then `spectrum_rule.py --spectrum 0=S-L0/second.json --spectrum 0.1=... --spectrum
   0.22071129807892717=... --spectrum 0.5=... --truth S-T/second.json --full combined.json
   --tol-json gates/tol.json --ritz-record ~/runs/path-study/G-L22/record.json --json
   beta.json`. Copy `beta.json` to `part1/beta.json` on Gadi.
6. Runs of parts 2 to 4: `submit_ideas.sh <code> runs <part>`.
7. Node check of each run once, with `check_ideas.py node <run directory>` (Python 3.6 of
   the login node works). Read nothing else of a record before every run of the part has
   state `F`.
8. Fetch, then on reunion `check_ideas.py records <part dir> --part <n> --beta-json
   beta.json --json checks.json` and `ideas_rule.py --part <n> --run ... --floor-json
   ~/runs/path-study/gates/floor.json --beta-json beta.json --checks checks.json --json
   verdict.json`, with the reused path-study records as `--run` and, for part 2, the T
   records as `--reading`.

## Part 5 of the box studies (NOTES/team/next-ideas/PLAN-5.md, revision 3)

Project `au88`, directories on `/scratch/q97/sg8812/hessian/next-ideas/part5/`, 12 GB for
every job, `ENV_FILE` the scratch copy of the path study. Every part-5 job starts with the
node guard (`gadi-cpu-clx-1114`: `NODE_GUARD`, exit 3) and the import check (`import
firedrake, h5py, ROL`: `IMPORT_FAILED`, exit 4).

| file | purpose |
|---|---|
| `part5_env.sh` | The node guard, `ideas_env.sh`, `part5_flags.sh` and the import check. |
| `part5_flags.sh` | The flags of the part-5 arms (`part5_args <arm>`), the replay budget per arm (`replay_budget`), `PART5_RUNS`, `PART5_CAUSES`, `PART5_REPLAYS`, `PART5_LATER`. G-CL-T needs `BETA_JSON`, R-D1 `DEFLATE_NPZ`. |
| `two_stage_V-RG.json`, `two_stage_V-GG.json`, `two_stage_H-TU.json` | The SPEC files of `inverse.py --two-stage`; `part5_rule.spec_file` equals them by test. |
| `gates_part5_tiny.pbs` | Gate job 1, tiny state: G0a, G0d, L1, T1, Q1, Q2, A3, V1, V2, D1, D2, P2, P3, R0, PC. 4 h. |
| `gates_part5.pbs` | Gate job 2, 64 cells: G0b, G0c, G0e, R1, L2, V3, P1. 14 h (about 9.6 h measured). |
| `inverse_part5.pbs` | One run or replay with the arguments of `<run directory>/args`. 24 h. |
| `spectrum_part5.pbs` | One spectrum job of item B4b with the model (`SURFACE`, `ALPHA_U`). 5 h. |
| `probe.pbs` | One probe (`spectrum.py probe`); with `DEFLATE_FROM` it writes `deflate.npz` first (the R-D1 pre-check). 3 h. |
| `submit_part5.sh` | Phases `gates-tiny`, `gates`, `replays`, `probe`, `spectrum`, `causes`, `precheck`, `runs`, `later`, `resubmit` (also `submit_ideas.sh <code> part5 ...`). |

Procedure: gate job 1, then gate job 2 (`submit_part5.sh <code> gates-tiny`, then
`gates`), `GATES-5.md`; then `replays`, `probe`, `spectrum`, `causes`; `precheck` after
S-T-L0, then `later R-D1` when the quotient is at least 0.1 (else Sia decides,
`R_D1_DECIDED=1`); `runs` after the coordinator wrote `part5/PART2_RECORDS_PASS`. On
reunion: `check_replay.py` on each replay (merged records), `check_part5.py records` (with
`--reference` N-L50, G-L50, R-I, G-I and R-TU for the identity checks), then
`cause_analysis.py`, `spectrum_rule.py probe` and `part5_rule.py <item>`.
