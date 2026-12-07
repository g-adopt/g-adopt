#!/bin/bash
# Submit the second box study on Gadi (project au88, queue normal, serial; directories on
# /scratch/q97). The plan is NOTES/team/next-ideas/PLAN.md (revision 2) of the reunion
# worktree.
#
# Usage (on a Gadi login node; from reunion through
#        ssh gadi 'source /etc/profile && bash <code>/demos/optimisation/box/prior_campaign/gadi/submit_ideas.sh ...'):
#     submit_ideas.sh <code dir> gates <part>
#     submit_ideas.sh <code dir> spectrum
#     submit_ideas.sh <code dir> runs <part> [<arm> ...]
#     submit_ideas.sh <code dir> part5 <phase> [...]      (submit_part5.sh, part 5)
#
# Phase "gates <part>": gates_ideas.pbs with PART=<part> into part<part>/gates. Refuses
#   while that directory holds a gate job. Part 2 needs BETA_JSON (default
#   part1/beta.json, written on reunion by spectrum_rule.py and copied here), for W7.
# Phase "spectrum": the jobs of part 1 (spectrum.pbs): S-first (first pass at the first
#   guess), S-L0, S-L10, S-L22, S-L50 (second passes, Gauss-Newton) and S-full (second
#   pass at L 0.2207 with the full Hessian), each after S-first; S-T-first (first pass at
#   the pinned truth) and S-T (second pass at L 0.2207) after it. Needs a complete gate
#   job of part 1 with the same code copy.
# Phase "runs <part>": the arms of the part (IDEAS_ARMS_<part> of ideas_flags.sh), or
#   the arms named, 12 GB and 24 h each. Refuses without a complete gate job of the same
#   code copy and environment file, while a gate check failed, or for an arm whose run
#   directory holds a record or an argument file. Part 2 also needs BETA_JSON; G-Bc
#   takes beta_c from it.
#
# ENV_FILE: the environment file of the jobs (default: the scratch copy of the path
# study). The runs refuse a file other than the one of their gate job.
set -euo pipefail
CODE=$(cd "$1" && pwd)
PHASE=$2
shift 2
GADI_DIR=$CODE/demos/optimisation/box/prior_campaign/gadi
source "$GADI_DIR/ideas_flags.sh"
IDEAS_BASE=${IDEAS_BASE:-/scratch/q97/sg8812/hessian/next-ideas}
ENV_FILE=${ENV_FILE:-/scratch/nm03/sg8812/hessian/env-scratch/env-hessian.sh}
[ -r "$ENV_FILE" ] || { echo "ENV_FILE $ENV_FILE is not readable" >&2; exit 2; }
echo "### q97 scratch: $(lquota 2>/dev/null | awk '$1 == "q97" && $2 == "scratch"')"

gate_ready() {
    # $1: the gate directory. Exits when the gate job did not pass for this code copy.
    local gates=$1 status=$1/gates.status
    [ -s "$status" ] || { echo "no $status: run the gates first" >&2; exit 1; }
    grep -q '^complete ' "$status" || { echo "the gate job did not finish ($status)" >&2; exit 1; }
    cmp -s "$CODE/CODE_STATE" "$gates/CODE_STATE" \
        || { echo "the gate job ran another code copy than $CODE" >&2; exit 1; }
    local used
    used=$(sed -n 's/^### environment //p' "$gates/pbs.log" 2>/dev/null | head -n 1)
    [ "$used" = "$ENV_FILE" ] \
        || { echo "the gate job used '$used', not ENV_FILE $ENV_FILE" >&2; exit 1; }
    if awk '$2 != 0 {bad = 1} END {exit !bad}' "$status"; then
        echo "a gate check failed:" >&2
        awk '$2 != 0' "$status" >&2
        exit 1
    fi
}

submit_spectrum() {
    # $1: name, $2: dependency (job id or empty), then the -v variables. Prints the id.
    local name=$1 after=$2 vars=$3 out=$IDEAS_BASE/part1/$1
    if [ -e "$out/SUBMITTED" ] || [ -e "$out/second.json" ] || [ -e "$out/first.json" ]; then
        echo "$out holds a spectrum job already" >&2
        return 1
    fi
    mkdir -p "$out"
    local depend=()
    [ -n "$after" ] && depend=(-W "depend=afterok:$after")
    local id
    id=$(qsub "${depend[@]}" -v "CODE=$CODE,OUT=$out,ENV_FILE=$ENV_FILE,$vars" -N "ni-$name" \
        -o "$out/pbs.log" "$GADI_DIR/spectrum.pbs")
    echo "$id" > "$out/SUBMITTED"
    echo "$id"
}

submit_arm() {
    # $1: part, $2: arm. Prints the job id.
    local part=$1 arm=$2 out=$IDEAS_BASE/part$1/$2 args
    if [ -e "$out/record.json" ]; then
        echo "$out/record.json exists; a finished run is never repeated" >&2
        return 1
    fi
    if [ -e "$out/args" ]; then
        echo "$out/args exists: $arm was submitted already" >&2
        return 1
    fi
    args=$(ideas_args "$arm") || return 1
    mkdir -p "$out"
    printf '%s\n' "$args" > "$out/args"
    qsub -v "CODE=$CODE,OUT=$out,ENV_FILE=$ENV_FILE" -N "ni-$arm" -o "$out/pbs.log" \
        "$GADI_DIR/inverse_ideas.pbs"
}

case $PHASE in
part5)
    # Part 5 of the box studies has its own submit script (PLAN-5.md section 12).
    exec bash "$GADI_DIR/submit_part5.sh" "$CODE" "$@"
    ;;
gates)
    PART=${1:?the part (1 to 4)}
    GATES=$IDEAS_BASE/part$PART/gates
    if [ -e "$GATES/SUBMITTED" ] || [ -e "$GATES/gates.status" ]; then
        echo "$GATES holds a gate job already; move it away first" >&2
        exit 1
    fi
    VARS="CODE=$CODE,OUT=$GATES,PART=$PART,ENV_FILE=$ENV_FILE"
    if [ "$PART" = 2 ]; then
        BETA_JSON=${BETA_JSON:-$IDEAS_BASE/part1/beta.json}
        [ -s "$BETA_JSON" ] || { echo "part 2 needs BETA_JSON ($BETA_JSON)" >&2; exit 1; }
        VARS="$VARS,BETA_JSON=$BETA_JSON"
    fi
    mkdir -p "$GATES"
    g=$(qsub -v "$VARS" -o "$GATES/pbs.log" "$GADI_DIR/gates_ideas.pbs")
    echo "$g $CODE $ENV_FILE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$GATES/SUBMITTED"
    echo "gates of part $PART: $g (in $GATES)"
    ;;
spectrum)
    gate_ready "$IDEAS_BASE/part1/gates"
    FIRST=$(submit_spectrum S-first "" "STEP=first,POINT=first-guess")
    echo "S-first: $FIRST"
    for pair in "S-L0 0" "S-L10 0.1" "S-L22 $L22" "S-L50 0.5"; do
        read -r name L <<< "$pair"
        id=$(submit_spectrum "$name" "$FIRST" \
            "STEP=second,FIRST=$IDEAS_BASE/part1/S-first/first.npz,L=$L,HESSIAN=gn")
        echo "$name: $id"
    done
    id=$(submit_spectrum S-full "$FIRST" \
        "STEP=second,FIRST=$IDEAS_BASE/part1/S-first/first.npz,L=$L22,HESSIAN=full")
    echo "S-full: $id"
    TFIRST=$(submit_spectrum S-T-first "" "STEP=first,POINT=truth")
    echo "S-T-first: $TFIRST"
    id=$(submit_spectrum S-T "$TFIRST" \
        "STEP=second,FIRST=$IDEAS_BASE/part1/S-T-first/first.npz,L=$L22,HESSIAN=gn")
    echo "S-T: $id"
    ;;
runs)
    PART=${1:?the part (2 to 4)}
    shift
    gate_ready "$IDEAS_BASE/part$PART/gates"
    if [ "$PART" = 2 ]; then
        BETA_JSON=${BETA_JSON:-$IDEAS_BASE/part1/beta.json}
        [ -s "$BETA_JSON" ] || { echo "part 2 needs BETA_JSON ($BETA_JSON)" >&2; exit 1; }
        BETA_C=$(python3 -c 'import json, sys; print(repr(json.load(open(sys.argv[1]))["beta_c"]))' "$BETA_JSON")
        export BETA_JSON BETA_C
        echo "beta.json $BETA_JSON, beta_c $BETA_C"
    fi
    ARMS=("$@")
    if [ ${#ARMS[@]} -eq 0 ]; then
        list="IDEAS_ARMS_$PART[@]"
        ARMS=("${!list}")
    fi
    for arm in "${ARMS[@]}"; do
        job=$(submit_arm "$PART" "$arm")
        echo "$arm: $job"
    done
    ;;
*)
    echo "unknown phase $PHASE (gates, spectrum or runs)" >&2
    exit 2
    ;;
esac
