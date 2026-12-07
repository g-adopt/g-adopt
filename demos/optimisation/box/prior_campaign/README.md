# Prior-covariance campaign on the box case

This directory holds the job scripts of the box campaign of the branch
`sghelichkhani/hessian`. The campaign runs on Setonix, account `pawsey0821`.
The run outputs are not in git.

## Files

| file | purpose |
|---|---|
| `sync_code.sh` | Copies one commit to a directory on Setonix and compares the md5 of the tracked files. Runs on reunion. |
| `forward.slurm` | Makes the reference state of one mesh. |
| `inverse.slurm` | Runs `inverse.py` once, serial, with the arguments you give. |
| `smoke.slurm` | Runs the tiny box case with two code copies and compares the two records. |
| `submit_s0.sh` | Submits step S0. Runs on a Setonix login node. |
| `submit_s1.sh` | Submits acceptance test 3 of step S1. Runs on a Setonix login node. |
| `submit_s2.sh` | Submits step S2, the wall treatment: a smoke job, a regression run and five long runs. Runs on a Setonix login node. |
| `smoke_pinned.slurm` | Runs the two pinned cases of S2 for two iterations and checks them. |
| `check_pinned.py` | Checks that pinned wall nodes stay in BNK's fixed set and do not move. |
| `summarise_walls.py` | Prints the S2 tables: misfit against work by wall row, Krylov counts, active sets, wall-node entries and exits. |
| `submit_s2b.sh` | Submits step S2b, the Hessian shift of BNK: two smoke jobs and four long runs. Runs on a Setonix login node. |
| `smoke_s2b.slurm` | Checks the shift recording and the shift options on short runs, and checks a default run bitwise against its S2 record. |
| `check_shift.py` | Checks that every recorded shift follows the update rules of BNK. |
| `submit_s2c.sh` | Submits step S2c, BNK's shift in the metric: the 150-cell reference, three smoke jobs, five 64-cell runs and two 150-cell runs. Runs on a Setonix login node. |
| `smoke_s2c.slurm` | Runs one short 64-cell case, compares it with its S2 record and runs `check_s2c.py`. |
| `check_wrapper.py` | Checks the metric-shifted Hessian against an assembled reference on the tiny case, and that it differs from an identity shift. Runs in seconds. |
| `check_s2c.py` | Checks the shift mode, that the Hessian operator applied BNK's shift, and the curvature record of every negative-curvature solve. |
| `submit_s2d.sh` | Submits step S2d, the wall treatment under the zero shift: an optional smoke job, five 64-cell runs and the 150-cell run Z150. Takes the step directory. Runs on a Setonix login node. |
| `submit_v2.sh` | Submits step V2, the move to the container of 2026-11-20. Phase `gates` submits the short checks of the container, phase `runs` calls `submit_s2d.sh` without a smoke job. Runs on a Setonix login node. |
| `gates_v2.slurm` | Runs the tiny-case gates of a container: `check_wrapper.py` in three wall settings, the Hessian Taylor harness, `check_box_hessian.py` and gate 1. |
| `check_box_hessian.py` | Checks the Hessian-vector product of the tape of `problem.py` on the tiny case: second-order Taylor remainders and a central difference of the gradient. Runs in about a minute. |
| `summarise_shift.py` | Prints the S2b tables: work to reach values of `J`, `initial_misfit` there, negative-curvature solves, `ritz_min` and the shift per solve. |
| `fetch.sh` | Copies the records of one step from Setonix to reunion. Runs on reunion. |
| `compare_records.py` | Compares two JSON records row by row. |
| `check_gauss_newton.py` | Checks G1 to G13 of the Gauss-Newton product on the tiny case, G11 on the 64-cell state (`--g11`), and the product prices of the box rule (`--timing`). |
| `summarise_gn.py` | The decision rule of the Gauss-Newton box runs (tests A, B, C, the floor guard and the side readings). |
| `test_summarise_gn.py` | Tests of `summarise_gn.py` on synthetic records. Pure Python, not part of CI. |
| `path_rule.py` | The rule of the box path study: each arm against ROL, the fixed pairs, the ranking and the cylinder set. Pure Python. |
| `test_path_rule.py` | Tests of `path_rule.py` on hand-made records and on the earlier box records. Pure Python, not part of CI. |
| `check_path.py` | The checks of the path study: what each run used, the node check, the memory projection; with Firedrake, sigma of the Gauss-Newton rule, the floors and the gate checks P2 and P3. |
| `test_check_path.py` | Tests of the pure-Python parts of `check_path.py`. Not part of CI. |
| `spectrum_rule.py` | Part 1 of the second box study: from the spectra of `../spectrum.py` to `beta.json` (resolved count, counts above thresholds, beta_c, the continuation schedules, the bias reading). Pure Python. |
| `test_spectrum_rule.py` | Tests of `spectrum_rule.py`, with the Ritz values of the path-study and T-run records. Not part of CI. |
| `ideas_rule.py` | Parts 2 to 4 of the second box study: validity, each arm against R-L2, the fixed pairs, the ranking, the bias of the fixed-beta arms, the prices per forward model. Pure Python. |
| `test_ideas_rule.py` | Tests of `ideas_rule.py` on records built from the real path-study and T-run records. Not part of CI. |
| `check_ideas.py` | The checks of the second box study: what each run used, the stage, memory and tolerance checks; with Firedrake, the gate checks of the four parts. |
| `test_check_ideas.py` | Tests of the pure-Python parts of `check_ideas.py`. Not part of CI. |
| `lateral_error.py` | The lateral error of the saved final control of finished runs (DECISIONS item 34), for `ideas_rule.py --lateral-json`. Firedrake; `gadi/lateral.pbs`. |
| `test_lateral_error.py` | Tests of the node matching of `lateral_error.py`. Not part of CI. |
| `part5_rule.py` | Part 5 of the box studies (PLAN-5.md): lateral verdicts with their own floor guard, the rules of items A, T, B2, B3, B5, V and H-TU. Pure Python. |
| `cause_analysis.py` | Part 5, items B1, B2 and the record parts of B5 on finished records. Pure Python. |
| `check_replay.py` | Part 5, item P: a replay against its old record, bitwise; the merged record with the lateral column. Pure Python. |
| `check_part5.py` | The checks of part 5: record checks of its arms; with Firedrake, the gate checks Q1, V2, D2, P2. |
| `test_part5_rule.py`, `test_cause_analysis.py`, `test_check_replay.py`, `test_check_part5.py` | Tests of the four files above on real records. Not part of CI. |
| `gadi/` | The job scripts of the Gauss-Newton box runs, the path study and the second box study on Gadi; see `gadi/README.md`. |

## Locations

| item | location |
|---|---|
| code copy of the campaign | `/software/projects/pawsey0821/sghelichkhani/g-adopt-hessian/` |
| other code copies | `/scratch/pawsey0821/sghelichkhani/hessian/prior-campaign/<step>/code-<commit>/` |
| reference states | `/scratch/pawsey0821/sghelichkhani/hessian/prior-campaign/reference/` |
| run outputs on Setonix | `/scratch/pawsey0821/sghelichkhani/hessian/prior-campaign/<step>/` |
| run outputs on reunion | `~/runs/prior-campaign/<step>/` |
| environment file | `/software/projects/pawsey0821/sghelichkhani/env-hessian-v2.sh` (the container of 2026-11-20); `env-hessian.sh` holds the environment of the runs before 2026-11-21 |

Setonix accepts the ssh key of phoenix only. Every command from reunion goes through
phoenix: `ssh phoenix 'ssh setonix "<command>"'`.

## Sync the code

1. Commit the change on reunion.
2. Run `sync_code.sh <commit> <Setonix directory>` from the worktree.
3. Read the last lines of the output.
4. If a file differs, do not submit a job.
5. If a line starts with "untracked on Setonix", remove that file or explain it.

The script replaces the directory. It keeps the old copy as `<directory>.previous`.
It moves `tests/adjoint/adjoint-demo-checkpoint-state.h5` into the new copy.

CAUTION: do not change a code copy while a job uses it. Python can load a module
late, and the job then runs a mix of two commits.

## Submit a step

1. Log in to Setonix through phoenix.
2. Run the submit script of the step, for example
   `submit_s0.sh <code directory D1> <code directory D2>`.
3. Write down the job numbers that the script prints.
4. Monitor the jobs with `squeue -u $USER`.

Every job script holds the four lines that `srun` needs on Setonix:
`#!/bin/bash --login`, `#SBATCH --export=NONE`, `unset SLURM_CPUS_PER_TASK` and
`export SRUN_CPUS_PER_TASK=1`. Keep them in every new job script.

Every job prints the path of `gadopt` before it starts. The path must be in the code
copy that you gave to the job.

## Fetch the records

1. Wait until the jobs of the step stop.
2. Run `fetch.sh <step>` on reunion.
3. Find the records in `~/runs/prior-campaign/<step>/`.

The script does not copy `.h5` files and code copies.

## Compare two records

Run `python compare_records.py <reference.json> <run.json>`.

The default fields are `J`, `initial_misfit`, `gradient_norm` and the three sweep
counts. Add `--all-fields` to compare every numeric field that both records hold.
Add `--rows both` to compare the gradient rows as well as the iteration rows. Add
`--solves` to compare the Krylov solve records of the shared iteration rows. Add
`--max-rows N` to compare only the first N rows. The
exit status is 0 only when every compared field is bitwise equal.

The field `work` uses the measured wall time of a Hessian-vector product. Thus
`work` is the one old field that differs between two runs with bitwise-equal paths.
The script does not compare it. The work budget tests `work`, so two runs with the
same path can stop at different iterations. The script compares only the rows that
both records hold.
