# The flags of the arms of part 5 of the box studies (NOTES/team/next-ideas/PLAN-5.md,
# revision 3). part5_rule.ARMS holds the same settings, and test_part5_rule.py checks that
# the two agree. submit_ideas.sh part5 writes the flags of an arm into the argument file
# of its run; gates_part5_tiny.pbs runs the arms on the tiny state.
#
# This file sources ideas_flags.sh (the arrays COMMON, PINNED, ROLA, GN, TRUE_MEAN and the
# radius R_L2_RADIUS). The replays P-<arm> print the flags of the old arm: path_flags.sh
# (in a subshell, because it defines arrays with the same names) or ideas_args.
#
# BETA_JSON: the beta.json of part 1 (G-CL-T). DEFLATE_NPZ: the deflation file of R-D1
# (deflated.py make from S-T-L0).

PART5_GADI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1090
source "$PART5_GADI/ideas_flags.sh"

# The budget-400 arms of item B3 (the common flags with --work-budget 400).
COMMON400=(--window 80 --alpha-d 0 --alpha-s 0 --initial-guess observed --work-budget 400
           --max-it 5000 --gradient-rtol 1e-6 --save-control)
NEWTON02=(--optimiser tao-bnls-riesz --tao-opt tao_bnk_imax=0 --hessian full
          --krylov-max-it 100 --initial-radius 0.2)
QN22=(--optimiser tao-bqnkls --krylov-max-it 20 --initial-radius 0.2 --tao-opt tao_bnk_imax=0
      --tao-opt tao_bnk_pmax=0 --tao-opt tao_bqnk_mat_type=lmvmbfgs
      --tao-opt tao_bqnk_mat_lmvm_hist_size=10 --tao-opt tao_bqnk_mat_lmvm_scale_type=none)
# The length schedules of item A (absolute end works 150 and 350; R-AL ends at L 0).
SCHED_R="0.5:150,$L22:350,0"
SCHED_NG="0.5:150,$L22:350,0.1"

# The runs of items A, T, V and H-TU; the cause runs of B2 and B3; the replays of item P.
PART5_RUNS=(R-AL N-AL G-AL G-B-T G-CL-T V-RG V-GG H-TU)
PART5_CAUSES=(Q-J A-20-1 A-025-025)
PART5_REPLAYS=(P-R-L2 P-N-L10 P-G-L22 P-R-I P-G-TU)
# R-D1 runs after its pre-check (PLAN-5.md 11.3); G-L10 only if G-AL wins (4.2).
PART5_LATER=(R-D1 G-L10)

replay_budget() {
    # $1: a replay arm. The work budget of the replays of item P, in one place. 800 is the
    # budget of the old runs (DECISIONS item 38). The TAO replays run to 850 (DECISIONS
    # item 40), so a slightly higher in-run product price cannot end them one row before
    # the old record; check_replay.py accepts at most one row more than the old record.
    case $1 in
    P-R-L2|P-R-I)          echo 800 ;;
    P-N-L10|P-G-L22|P-G-TU) echo 850 ;;
    *) echo "replay_budget: unknown replay $1" >&2; return 1 ;;
    esac
}

part5_args() {
    # $1: the arm. Prints its flags, one per line.
    case $1 in
    R-AL)  printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --prior-L 0.5 \
               --initial-radius 0.1 --length-schedule "$SCHED_R" "${TRUE_MEAN[@]}" ;;
    N-AL)  printf '%s\n' "${COMMON[@]}" "${NEWTON02[@]}" "${PINNED[@]}" --prior-L 0.5 \
               --length-schedule "$SCHED_NG" "${TRUE_MEAN[@]}" ;;
    G-AL)  printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L 0.5 \
               --length-schedule "$SCHED_NG" "${TRUE_MEAN[@]}" ;;
    G-L10) printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L 0.1 ;;
    G-B-T) printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L "$L22" \
               --reg-beta 1 "${TRUE_MEAN[@]}" ;;
    G-CL-T)
        if [ -z "${BETA_JSON:-}" ]; then
            echo "part5_args G-CL-T: set BETA_JSON to the beta.json of part 1" >&2
            return 1
        fi
        printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L 0.5 \
            --continuation "$BETA_JSON" --schedule G-CL "${TRUE_MEAN[@]}" ;;
    Q-J)   printf '%s\n' "${COMMON[@]}" "${QN22[@]}" "${PINNED[@]}" --prior-L "$L22" \
               --j0-rescale ;;
    A-20-1)    printf '%s\n' "${COMMON400[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L-h 2.0 \
                   --prior-L-v 0.1 ;;
    A-025-025) printf '%s\n' "${COMMON400[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L-h 0.025 \
                   --prior-L-v 0.025 ;;
    R-D1)
        if [ -z "${DEFLATE_NPZ:-}" ]; then
            echo "part5_args R-D1: set DEFLATE_NPZ to the deflation file (deflated.py make)" >&2
            return 1
        fi
        printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --prior-L 0 \
            --initial-radius "$R_L2_RADIUS" --deflate "$DEFLATE_NPZ" ;;
    V-RG|V-GG|H-TU)
        printf '%s\n' "${COMMON[@]}" "${PINNED[@]}" --two-stage "$PART5_GADI/two_stage_$1.json" ;;
    P-R-L2|P-N-L10|P-G-L22)
        ( source "$PART5_GADI/path_flags.sh" && arm_args "${1#P-}" ) || return 1
        printf '%s\n' --work-budget "$(replay_budget "$1")" ;;
    P-R-I|P-G-TU)
        ideas_args "${1#P-}" || return 1
        printf '%s\n' --work-budget "$(replay_budget "$1")" ;;
    *) echo "part5_args: unknown arm $1" >&2; return 1 ;;
    esac
}
