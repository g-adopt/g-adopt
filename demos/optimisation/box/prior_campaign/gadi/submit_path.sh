#!/bin/bash
# Submit the box path study on Gadi (project nm03, queue normal, serial).
#
# Usage (on a Gadi login node; from reunion through
#        ssh gadi 'source /etc/profile && bash <code>/demos/optimisation/box/prior_campaign/gadi/submit_path.sh ...'):
#     submit_path.sh <code dir> gates [<parent code dir>]
#     submit_path.sh <code dir> runs [<arm> ...]
#
# The plan, the costs and the checks are in NOTES/team/path-study/PLAN.md (revision 2)
# of the reunion worktree. No PBS dependency links the two phases: a person reads the
# gate job, writes GATES.md, and only then submits the runs.
#
# Phase "gates": gates_path.pbs, one job of 12 GB and 6 h (about 36 SU at most). The
#   parent code copy (default code-b3b0af70 in the base directory) is for P0. The phase
#   writes gates/SUBMITTED and refuses to run while that file exists.
# Phase "runs": the 16 arms of path_flags.sh (or the arms named), 12 GB and 24 h each,
#   in the order of PATH_ARMS. The phase refuses to start when gates/gates.status has no
#   "complete" line (the gate job did not finish) or holds a failed part, or when the
#   gate job ran another code copy; it refuses an arm whose run directory holds a record
#   or an argument file (submitted before). Q-L22-S takes its sigma from
#   gates/sigma.json. OPTIONS_LEFT=0 in the environment of this script runs the jobs
#   without PETSC_OPTIONS=-options_left.
# ENV_FILE in the environment of this script names the environment file of the jobs
#   (job_env.sh uses the accepted file on /g/data when it is empty). qsub passes only
#   the variables of its -v list, so the script adds it there. The runs phase needs
#   ENV_FILE set and equal to the file of the "### environment" line of gates/pbs.log.
#
# The rule (path_rule.py, committed with its tests before any run; nobody reads a run
# record, except for the node check of check_path.py node, before every run has state
# F). Each arm against R-L2 (ROL L-BFGS, Dirichlet mass matrix) at 200, 400 and 800:
# the work test (ROL's E at W* reached within W*/3 and held) or the ratio test
# (E_ROL / E_X >= 2), undecided from 1.5, with the reverse test; the verdicts faster,
# faster early worse late, faster late, faster early only, worse, undecided, no gain
# shown. The fixed pairs along L, between the methods, for the radius, the Krylov cap
# and sigma. The ranking by the work to fixed E levels, ties within 1.5. The cylinder
# set: R-L2 and the best arm of each family Q, N, G whose verdict is faster or faster
# late.
set -euo pipefail
CODE=$(cd "$1" && pwd)
PHASE=$2
shift 2
GADI_DIR=$CODE/demos/optimisation/box/prior_campaign/gadi
source "$GADI_DIR/path_flags.sh"
PATH_BASE=${PATH_BASE:-/scratch/nm03/sg8812/hessian/path-study}
mkdir -p "$PATH_BASE"
ENV_FILE=${ENV_FILE:-}
if [ -n "$ENV_FILE" ] && [ ! -r "$ENV_FILE" ]; then
    echo "ENV_FILE $ENV_FILE is not readable" >&2
    exit 2
fi
ENV_VAR=${ENV_FILE:+,ENV_FILE=$ENV_FILE}

submit_arm() {
    # $1: the arm. Prints the job id.
    local arm=$1 out=$PATH_BASE/$1 args
    if [ -e "$out/record.json" ]; then
        echo "$out/record.json exists; a finished run is never repeated" >&2
        return 1
    fi
    # A queued run has no record yet. To submit an arm again after qdel (the node
    # check), move its directory away first.
    if [ -e "$out/args" ]; then
        echo "$out/args exists: $arm was submitted already" >&2
        return 1
    fi
    # A command substitution does not inherit set -e, so the failure is passed on.
    args=$(arm_args "$arm") || return 1
    mkdir -p "$out"
    printf '%s\n' "$args" > "$out/args"
    qsub -v CODE="$CODE",OUT="$out",OPTIONS_LEFT="${OPTIONS_LEFT:-1}$ENV_VAR" -N "ps-$arm" \
        -o "$out/pbs.log" "$GADI_DIR/inverse_path.pbs"
}

case $PHASE in
gates)
    PARENT=${1:-$PATH_BASE/code-b3b0af70}
    [ -d "$PARENT/demos/optimisation/box" ] || { echo "no parent copy $PARENT" >&2; exit 2; }
    # A queued gate job has no gates.status yet, so the marker of the submission is
    # the test.
    if [ -e "$PATH_BASE/gates/SUBMITTED" ] || [ -e "$PATH_BASE/gates/gates.status" ]; then
        echo "$PATH_BASE/gates holds a gate job already; move it away first" >&2
        exit 1
    fi
    mkdir -p "$PATH_BASE/gates"
    g=$(qsub -v CODE="$CODE",PARENT="$PARENT",OUT="$PATH_BASE/gates$ENV_VAR" \
        -o "$PATH_BASE/gates/pbs.log" "$GADI_DIR/gates_path.pbs")
    echo "$g $CODE ${ENV_FILE:-default} $(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        > "$PATH_BASE/gates/SUBMITTED"
    echo "gates: $g (in $PATH_BASE/gates)"
    ;;
runs)
    STATUS=$PATH_BASE/gates/gates.status
    [ -s "$STATUS" ] || { echo "no $STATUS: run the gates first" >&2; exit 1; }
    grep -q '^complete ' "$STATUS" || { echo "the gate job did not finish ($STATUS)" >&2; exit 1; }
    cmp -s "$CODE/CODE_STATE" "$PATH_BASE/gates/CODE_STATE" \
        || { echo "the gate job ran another code copy than $CODE" >&2; exit 1; }
    [ -n "$ENV_FILE" ] || { echo "set ENV_FILE to the environment file of the gate job" >&2; exit 1; }
    GATE_ENV=$(sed -n 's/^### environment //p' "$PATH_BASE/gates/pbs.log" 2>/dev/null | head -n 1)
    [ "$GATE_ENV" = "$ENV_FILE" ] \
        || { echo "the gate job used '$GATE_ENV', not ENV_FILE $ENV_FILE" >&2; exit 1; }
    if awk '$2 != 0 {bad = 1} END {exit !bad}' "$STATUS"; then
        echo "a gate part failed:" >&2
        awk '$2 != 0' "$STATUS" >&2
        exit 1
    fi
    SIGMA_RULE=$(python3 -c 'import json, sys; print(repr(json.load(open(sys.argv[1]))["sigma"]))' \
        "$PATH_BASE/gates/sigma.json")
    export SIGMA_RULE
    echo "sigma of the Gauss-Newton rule for Q-L22-S: $SIGMA_RULE"
    ARMS=("$@")
    [ ${#ARMS[@]} -gt 0 ] || ARMS=("${PATH_ARMS[@]}")
    for arm in "${ARMS[@]}"; do
        # The id first, so that a failed qsub stops the script (set -e).
        job=$(submit_arm "$arm")
        echo "$arm: $job"
    done
    ;;
*)
    echo "unknown phase $PHASE (gates or runs)" >&2
    exit 2
    ;;
esac
