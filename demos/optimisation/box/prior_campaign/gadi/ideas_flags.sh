# The flags of the arms of the second box study (NOTES/team/next-ideas/PLAN.md, revision
# 2). ideas_rule.ARMS holds the same settings, and test_ideas_rule.py checks that the two
# agree. submit_ideas.sh writes the flags of an arm into the argument file of its run;
# gates_ideas.pbs runs every arm of a part on the tiny state.
#
# All runs: 64 cells, window 80, J = misfit (part 2 adds a term), first guess the
# observed temperature, pinned walls, Dirichlet metric with sigma 31.594..., budget 800,
# serial. The checkpoint and the output name are added by the job script.
#
# BETA_JSON (part 2): the beta.json of part 1 (spectrum_rule.py); the continuation arms
# read their schedule from it. BETA_C (part 2): its beta_c, for G-Bc.

SIG=31.594026758304967
L22=0.22071129807892717
# Radius 1.0 in L2, in the A norm at L = 0: sqrt(2)/SIG (the form carries 2 c_d).
R_L2_RADIUS=0.04476205496665118

COMMON=(--window 80 --alpha-d 0 --alpha-s 0 --initial-guess observed --work-budget 800
        --max-it 5000 --gradient-rtol 1e-6 --save-control)
PINNED=(--wall-treatment pinned --prior-wall-bc dirichlet --riesz regularisation
        --prior-sigma "$SIG")
ROLA=(--optimiser rol-lbfgs --krylov-max-it 20)
# Gauss-Newton and Newton as G-L22 and N-L22-R of the path study: zero shift, cap 100,
# radius 12.8.
GN=(--optimiser tao-bnls-riesz --tao-opt tao_bnk_imax=0 --hessian gn --krylov-max-it 100
    --initial-radius 12.8)
NEWTON=(--optimiser tao-bnls-riesz --tao-opt tao_bnk_imax=0 --hessian full
        --krylov-max-it 100 --initial-radius 12.8)
MEAN=(--prior-mean observed-average)
# DECISIONS item 34: the true initial layer average with the wall values.
TRUE_MEAN=(--prior-mean true-average)

IDEAS_ARMS_2=(R-B R-C R-L2-B N-B G-B G-Bc G-C G-CL R-C-T G-C-T)
IDEAS_ARMS_3=(A-5-1 A-5-025 A-1-5)
IDEAS_ARMS_4=(R-TU R-I G-TU G-I)

ideas_args() {
    # $1: the arm. Prints its flags, one per line.
    local need_json=(R-C G-C G-CL R-C-T G-C-T)
    case " ${need_json[*]} " in
    *" $1 "*)
        if [ -z "${BETA_JSON:-}" ]; then
            echo "ideas_args $1: set BETA_JSON to the beta.json of part 1" >&2
            return 1
        fi ;;
    esac
    case $1 in
    R-B)     printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --prior-L "$L22" \
                 --initial-radius 0.1 --reg-beta 1 "${MEAN[@]}" ;;
    R-C)     printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --prior-L "$L22" \
                 --initial-radius 0.1 --continuation "$BETA_JSON" --schedule R-C "${MEAN[@]}" ;;
    R-L2-B)  printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --prior-L 0 \
                 --initial-radius "$R_L2_RADIUS" --reg-beta 1 --reg-L "$L22" "${MEAN[@]}" ;;
    N-B)     printf '%s\n' "${COMMON[@]}" "${NEWTON[@]}" "${PINNED[@]}" --prior-L "$L22" \
                 --reg-beta 1 "${MEAN[@]}" ;;
    G-B)     printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L "$L22" \
                 --reg-beta 1 "${MEAN[@]}" ;;
    G-Bc)
        if [ -z "${BETA_C:-}" ]; then
            echo "ideas_args G-Bc: set BETA_C to beta_c of beta.json" >&2
            return 1
        fi
        printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L "$L22" \
            --reg-beta "$BETA_C" "${MEAN[@]}" ;;
    G-C)     printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L "$L22" \
                 --continuation "$BETA_JSON" --schedule G-C "${MEAN[@]}" ;;
    G-CL)    printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L 0.5 \
                 --continuation "$BETA_JSON" --schedule G-CL "${MEAN[@]}" ;;
    R-C-T)   printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --prior-L "$L22" \
                 --initial-radius 0.1 --continuation "$BETA_JSON" --schedule R-C \
                 "${TRUE_MEAN[@]}" ;;
    G-C-T)   printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L "$L22" \
                 --continuation "$BETA_JSON" --schedule G-C "${TRUE_MEAN[@]}" ;;
    A-5-1)   printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L-h 0.5 \
                 --prior-L-v 0.1 ;;
    A-5-025) printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L-h 0.5 \
                 --prior-L-v 0.025 ;;
    A-1-5)   printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L-h 0.1 \
                 --prior-L-v 0.5 ;;
    R-TU)    printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --prior-L 0 \
                 --initial-radius "$R_L2_RADIUS" --alpha-u 0.1 ;;
    R-I)     printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --prior-L 0 \
                 --initial-radius "$R_L2_RADIUS" --surface imposed ;;
    G-TU)    printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L "$L22" \
                 --alpha-u 0.1 ;;
    G-I)     printf '%s\n' "${COMMON[@]}" "${GN[@]}" "${PINNED[@]}" --prior-L "$L22" \
                 --surface imposed ;;
    *) echo "ideas_args: unknown arm $1" >&2; return 1 ;;
    esac
}
