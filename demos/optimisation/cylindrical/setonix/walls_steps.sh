#!/bin/bash
# The steps of the wall-treatment jobs (NOTES/team/cylindrical-walls/PLAN.md sections
# 4.2 and 5.2). job.slurm runs this script with bash after it has set the
# environment, inside the work directory of the job.
#
# Usage (through submit.sh walls-gate and walls-test):
#     walls_steps.sh <code dir> gate <base dir> <parent code dir>
#     walls_steps.sh <code dir> diag <base dir>
#
#   <base dir>         /scratch/pawsey0821/sghelichkhani/hessian/cylindrical-newton,
#                      which holds the 2-step state of the gn-gate job
#                      (gn-gate/run-t2), the 125-step reference state
#                      (reference/s125-dt1.2e-5) and the P-ROL-L2 control
#                      (runs-P-b400-n16/rol-lbfgs-L2.control.h5)
#   <parent code dir>  the code copy of the default path to compare against
#                      (code-gn-f52bd1b0: the same box and cylinder files as fd4985ca)
#
# Treatment (c): --wall-treatment pinned --prior-wall-bc dirichlet. Arm F2:
# --wall-treatment free --riesz-pc inactive (free rings, the exact inverse of the
# metric on BNK's inactive set as the preconditioner).
#
# "gate" (serial job on work): every step must pass, set -e ends the job at the first
# failure, and each check writes a JSON file whose top-level "pass" submit.sh reads.
#   1. the default path against the parent code: one Newton smoke of 2 iterations at
#      Krylov cap 5 from each copy, compared field by field (compare_records.py
#      --rows both --all-fields --solves). Allowed differences are the new keys only,
#      which the script does not compare;
#   2. checks.py gn --gn-parts G13 G3 at 2 steps with (c);
#   3. checks.py spd with (c) (C4 and C5) and with F2 (C4);
#   4. the (c) smokes at 2 steps (Newton 2 iterations at radius 0.79, GN 1 iteration at
#      radius 50.6, cap 5) with the checks of check_pinned.py, and an F2 GN smoke
#      (1 iteration, radius 50.6, cap 5); C7 and the recording errors of all three
#      with step_test.py --validity-only.
#
# "diag" (job D, 16 ranks): checks.py gn-curvature at 125 steps with (c): the
#   curvature along A_D^-1 g at the pinned first guess, J of ROL's control of
#   iteration 208 as saved and with the ring values imposed (Delta_ring), and the
#   curvature along A_N^-1 g at ROL's control with free rings.
set -euo pipefail
CODE_DIR=$1
MODE=$2
BASE=$3
D=$CODE_DIR/demos/optimisation/cylindrical
B=$CODE_DIR/demos/optimisation/box/prior_campaign
T2=$BASE/gn-gate/run-t2
REF=$BASE/reference/s125-dt1.2e-5
ROL_CONTROL=$BASE/runs-P-b400-n16/rol-lbfgs-L2.control.h5
C=(--wall-treatment pinned --prior-wall-bc dirichlet)
F2=(--wall-treatment free --riesz-pc inactive)
t2=(--rundir "$T2" --timesteps 2 --delta-t 1.2e-5)
newton=(--optimiser tao-bnls-riesz --riesz regularisation --bnk-shift zero)

case $MODE in
gate)
    PARENT=$4
    echo "### step 1: default path, parent against this code ($(date -u +%H:%M:%SZ))"
    srun -n 1 -c 1 python3 "$PARENT/demos/optimisation/cylindrical/compare.py" "${t2[@]}" \
        "${newton[@]}" --max-it 2 --krylov-max-it 5 --output "$PWD/c1-parent.json"
    srun -n 1 -c 1 python3 "$D/compare.py" "${t2[@]}" "${newton[@]}" --max-it 2 \
        --krylov-max-it 5 --output "$PWD/c1-new.json"
    python3 "$B/compare_records.py" "$PWD/c1-parent.json" "$PWD/c1-new.json" \
        --rows both --all-fields --solves --quiet

    echo "### step 2: checks.py gn G13 G3 with (c) ($(date -u +%H:%M:%SZ))"
    srun -n 1 -c 1 python3 "$D/checks.py" gn "${t2[@]}" "${C[@]}" --gn-parts G13 G3 \
        --json "$PWD/gate-gn-c.json"

    echo "### step 3: checks.py spd with (c) and with F2 ($(date -u +%H:%M:%SZ))"
    srun -n 1 -c 1 python3 "$D/checks.py" spd "${t2[@]}" "${C[@]}" \
        --json "$PWD/gate-spd-c.json"
    srun -n 1 -c 1 python3 "$D/checks.py" spd "${t2[@]}" "${F2[@]}" \
        --active-set rings-half --json "$PWD/gate-spd-f2.json"

    echo "### step 4: (c) smokes, pinning and C7 ($(date -u +%H:%M:%SZ))"
    srun -n 1 -c 1 python3 "$D/compare.py" "${t2[@]}" "${newton[@]}" "${C[@]}" \
        --max-it 2 --krylov-max-it 5 --output "$PWD/smoke-newton-c.json"
    # Radius 50.6 as in W-GN, so that the solve ends at the cap and C7 has a solve
    # to check; at the default radius the first step ends on the radius.
    srun -n 1 -c 1 python3 "$D/compare.py" "${t2[@]}" "${newton[@]}" "${C[@]}" \
        --hessian gn --initial-radius 50.6 --max-it 1 --krylov-max-it 5 \
        --output "$PWD/smoke-gn-c.json"
    python3 "$B/check_pinned.py" "$PWD/smoke-newton-c.json" "$PWD/smoke-gn-c.json"
    # The F2 smoke: the only TAO run with the exact inactive-set preconditioner in
    # the image before the long F2 jobs. check_pinned.py does not apply (free rings).
    srun -n 1 -c 1 python3 "$D/compare.py" "${t2[@]}" "${newton[@]}" "${F2[@]}" \
        --hessian gn --initial-radius 50.6 --max-it 1 --krylov-max-it 5 \
        --output "$PWD/smoke-gn-f2.json"
    python3 "$D/step_test.py" --validity-only --arm "$PWD/smoke-newton-c.json" \
        --arm "$PWD/smoke-gn-c.json" --arm "$PWD/smoke-gn-f2.json"
    # Reached only when every step above passed (set -e); submit.sh walls-test reads
    # this file together with the JSON files of steps 2 and 3.
    echo '{"pass": true}' > "$PWD/gate-pass.json"
    echo "### the gate passed ($(date -u +%H:%M:%SZ))"
    ;;
diag)
    echo "### job D: gn-curvature with (c) at 125 steps ($(date -u +%H:%M:%SZ))"
    srun -n "$SLURM_NTASKS" -c 1 python3 "$D/checks.py" gn-curvature --rundir "$REF" \
        --timesteps 125 --delta-t 1.2e-5 "${C[@]}" --control-files "$ROL_CONTROL" \
        --curvature-at-control "$ROL_CONTROL" --json "$PWD/gn-curvature-c-s125.json"
    ;;
*)
    echo "unknown mode $MODE (gate or diag)" >&2
    exit 2
    ;;
esac
