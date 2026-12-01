# The flags of the 16 arms of the box path study (NOTES/team/path-study/PLAN.md section
# 3.4, revision 2). path_rule.ARMS holds the same settings, and test_path_rule.py checks
# that the two agree. submit_path.sh writes the flags of an arm into the argument file
# of its run; gates_path.pbs runs every arm on the tiny state with 40 iterations and
# four arms on the 64-cell state with 2 iterations.
#
# All runs: 64 cells, window 80, J = misfit only, first guess the observed temperature,
# budget 800 forward-equivalents, serial. The checkpoint and the output name are added
# by the job script.

SIG=31.594026758304967
L22=0.22071129807892717
# Radius 1.0 in L2, in the A norm at L = 0: sqrt(2)/SIG (the form carries 2 c_d).
R_L2_RADIUS=0.04476205496665118

COMMON=(--window 80 --alpha-d 0 --alpha-s 0 --initial-guess observed --work-budget 800
        --max-it 5000 --gradient-rtol 1e-6 --save-control)
PINNED=(--wall-treatment pinned --prior-wall-bc dirichlet)
ROLA=(--optimiser rol-lbfgs --krylov-max-it 20)
# BQNKLS with BFGS memory 10 and J0 = A unscaled. The zero shift (imax, pmax) keeps
# PETSc from shifting the LMVM matrix, which it cannot invert (review finding 1).
QN=(--optimiser tao-bqnkls --riesz regularisation "${PINNED[@]}" --krylov-max-it 20
    --initial-radius 0.2 --tao-opt tao_bnk_imax=0 --tao-opt tao_bnk_pmax=0
    --tao-opt tao_bqnk_mat_type=lmvmbfgs --tao-opt tao_bqnk_mat_lmvm_hist_size=10
    --tao-opt tao_bqnk_mat_lmvm_scale_type=none)
NEWTON=(--optimiser tao-bnls-riesz --riesz regularisation --prior-sigma "$SIG" "${PINNED[@]}"
        --tao-opt tao_bnk_imax=0)

# The order of submission: the ROL runs first (the longest), then N, G and Q.
PATH_ARMS=(R-L2 R-L2-free R-A22 N-L0 N-L10 N-L22 N-L50 N-L22-R N-L22-K20 G-L22 G-L50
           Q-L0 Q-L10 Q-L22 Q-L50 Q-L22-S)

arm_args() {
    # $1: the arm. Prints its flags, one per line. Q-L22-S needs SIGMA_RULE, the sigma
    # of the Gauss-Newton rule from the sigma.json of the gate job.
    local q_sig=(--prior-sigma "$SIG")
    case $1 in
    R-L2)      printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --riesz regularisation \
                   --prior-sigma "$SIG" --prior-L 0 --initial-radius "$R_L2_RADIUS" ;;
    R-L2-free) printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" --wall-treatment free \
                   --prior-wall-bc none --riesz L2 --initial-radius 1.0 ;;
    R-A22)     printf '%s\n' "${COMMON[@]}" "${ROLA[@]}" "${PINNED[@]}" --riesz regularisation \
                   --prior-sigma "$SIG" --prior-L "$L22" --initial-radius 0.1 ;;
    Q-L0)      printf '%s\n' "${COMMON[@]}" "${QN[@]}" "${q_sig[@]}" --prior-L 0 ;;
    Q-L10)     printf '%s\n' "${COMMON[@]}" "${QN[@]}" "${q_sig[@]}" --prior-L 0.1 ;;
    Q-L22)     printf '%s\n' "${COMMON[@]}" "${QN[@]}" "${q_sig[@]}" --prior-L "$L22" ;;
    Q-L50)     printf '%s\n' "${COMMON[@]}" "${QN[@]}" "${q_sig[@]}" --prior-L 0.5 ;;
    Q-L22-S)
        if [ -z "${SIGMA_RULE:-}" ]; then
            echo "arm_args Q-L22-S: set SIGMA_RULE from the sigma.json of the gate job" >&2
            return 1
        fi
        printf '%s\n' "${COMMON[@]}" "${QN[@]}" --prior-sigma "$SIGMA_RULE" --prior-L "$L22" ;;
    N-L0)      printf '%s\n' "${COMMON[@]}" "${NEWTON[@]}" --prior-L 0 --hessian full \
                   --krylov-max-it 100 --initial-radius 0.2 ;;
    N-L10)     printf '%s\n' "${COMMON[@]}" "${NEWTON[@]}" --prior-L 0.1 --hessian full \
                   --krylov-max-it 100 --initial-radius 0.2 ;;
    N-L22)     printf '%s\n' "${COMMON[@]}" "${NEWTON[@]}" --prior-L "$L22" --hessian full \
                   --krylov-max-it 100 --initial-radius 0.2 ;;
    N-L50)     printf '%s\n' "${COMMON[@]}" "${NEWTON[@]}" --prior-L 0.5 --hessian full \
                   --krylov-max-it 100 --initial-radius 0.2 ;;
    N-L22-R)   printf '%s\n' "${COMMON[@]}" "${NEWTON[@]}" --prior-L "$L22" --hessian full \
                   --krylov-max-it 100 --initial-radius 12.8 ;;
    N-L22-K20) printf '%s\n' "${COMMON[@]}" "${NEWTON[@]}" --prior-L "$L22" --hessian full \
                   --krylov-max-it 20 --initial-radius 0.2 ;;
    G-L22)     printf '%s\n' "${COMMON[@]}" "${NEWTON[@]}" --prior-L "$L22" --hessian gn \
                   --krylov-max-it 100 --initial-radius 12.8 ;;
    G-L50)     printf '%s\n' "${COMMON[@]}" "${NEWTON[@]}" --prior-L 0.5 --hessian gn \
                   --krylov-max-it 100 --initial-radius 12.8 ;;
    *) echo "arm_args: unknown arm $1 (${PATH_ARMS[*]})" >&2; return 1 ;;
    esac
}
