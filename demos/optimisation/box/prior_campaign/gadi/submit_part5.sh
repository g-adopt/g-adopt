#!/bin/bash
# Submit part 5 of the box studies on Gadi (project au88, queue normal, serial, 12 GB;
# directories on /scratch/q97/sg8812/hessian/next-ideas/part5). The plan is
# NOTES/team/next-ideas/PLAN-5.md (revision 3) of the reunion worktree, section 12.
#
# Usage (on a Gadi login node, or through submit_ideas.sh <code dir> part5 ...):
#     submit_part5.sh <code dir> gates-tiny            gate job 1
#     submit_part5.sh <code dir> gates                 gate job 2, after gate job 1 passed
#     submit_part5.sh <code dir> replays               P-R-L2 P-N-L10 P-G-L22 P-R-I P-G-TU
#     submit_part5.sh <code dir> probe                 I-truth, I-first, TU-truth (B4a)
#     submit_part5.sh <code dir> spectrum              S-I-T-first, S-I-T, S-I-T-L0, S-T-L0
#     submit_part5.sh <code dir> causes                Q-J, A-20-1, A-025-025
#     submit_part5.sh <code dir> precheck              the R-D1 pre-check, after S-T-L0
#     submit_part5.sh <code dir> runs [<arm> ...]      R-AL N-AL G-AL G-B-T G-CL-T V-RG V-GG H-TU
#     submit_part5.sh <code dir> later <arm>           R-D1 (after the pre-check) or G-L10
#     submit_part5.sh <code dir> resubmit <job dir>    after a node guard or import failure
#
# Every phase prints lquota. Every phase after the gates refuses without a complete,
# passing gate job 2 of the same code copy and the same ENV_FILE. "runs" also needs the
# file part5/PART2_RECORDS_PASS, which the coordinator writes after check_ideas.py
# records --part 2 passed for R-C, G-C, G-CL, R-C-T and G-C-T (PLAN-5.md section 13), and
# BETA_JSON with the md5 of part 2. A directory that holds a record, an argument file or
# a SUBMITTED file is never submitted again; "resubmit" moves a job directory with
# NODE_GUARD (exit 3) or IMPORT_FAILED (exit 4) to <dir>-node-<node>-<jobid> and submits
# it once more; a job that was moved before is refused (a second failure goes to the
# coordinator).
set -euo pipefail
CODE=$(cd "$1" && pwd)
PHASE=$2
shift 2
GADI_DIR=$CODE/demos/optimisation/box/prior_campaign/gadi
source "$GADI_DIR/part5_flags.sh"
IDEAS_BASE=${IDEAS_BASE:-/scratch/q97/sg8812/hessian/next-ideas}
PART5=${PART5_BASE:-$IDEAS_BASE/part5}
ENV_FILE=${ENV_FILE:-/scratch/nm03/sg8812/hessian/env-scratch/env-hessian.sh}
BETA_MD5=db64c90e1e44244a107134f0a639e041
[ -r "$ENV_FILE" ] || { echo "ENV_FILE $ENV_FILE is not readable" >&2; exit 2; }
echo "### lquota:"
lquota 2>/dev/null || true

gate_ready() {
    # $1: a gate directory. Exits unless it passed with this code copy and ENV_FILE.
    local gates=$1 status=$1/gates.status used
    [ -s "$status" ] || { echo "no $status: run that gate job first" >&2; exit 1; }
    grep -q '^complete ' "$status" || { echo "the gate job did not finish ($status)" >&2; exit 1; }
    cmp -s "$CODE/CODE_STATE" "$gates/CODE_STATE" \
        || { echo "the gate job ran another code copy than $CODE" >&2; exit 1; }
    used=$(sed -n 's/^### environment //p' "$gates/pbs.log" 2>/dev/null | head -n 1)
    [ "$used" = "$ENV_FILE" ] \
        || { echo "the gate job used '$used', not ENV_FILE $ENV_FILE" >&2; exit 1; }
    if awk '$2 != 0 {bad = 1} END {exit !bad}' "$status"; then
        echo "a check of $gates failed:" >&2
        awk '$2 != 0' "$status" >&2
        exit 1
    fi
}

submit() {
    # $1: job directory, $2: job name, $3: PBS script, $4: extra -v variables (or "").
    # Writes QSUB (the command, for a resubmission) and SUBMITTED; prints the job id.
    local out=$1 name=$2 script=$3 vars="CODE=$CODE,OUT=$1,ENV_FILE=$ENV_FILE" id
    [ -n "$4" ] && vars="$vars,$4"
    if [ -e "$out/record.json" ] || [ -e "$out/SUBMITTED" ] || [ -e "$out/probe.json" ] \
            || [ -e "$out/second.json" ] || [ -e "$out/first.json" ]; then
        echo "$out holds a job already; a finished job is never repeated" >&2
        return 1
    fi
    mkdir -p "$out"
    printf '%s\n%s\n%s\n' "$script" "$vars" "$name" > "$out/QSUB"
    id=$(qsub -v "$vars" -N "$name" -o "$out/pbs.log" "$script")
    echo "$id $CODE $ENV_FILE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$out/SUBMITTED"
    echo "$id"
}

submit_run() {
    # $1: job directory, $2: arm; writes args from part5_args and submits inverse_part5.pbs.
    local out=$1 arm=$2 args
    if [ -e "$out/args" ]; then
        echo "$out/args exists: $arm was submitted already" >&2
        return 1
    fi
    args=$(part5_args "$arm") || return 1
    mkdir -p "$out"
    printf '%s\n' "$args" > "$out/args"
    submit "$out" "p5-$arm" "$GADI_DIR/inverse_part5.pbs" ""
}

beta_json() {
    BETA_JSON=${BETA_JSON:-$IDEAS_BASE/part1/beta.json}
    [ -s "$BETA_JSON" ] || { echo "BETA_JSON $BETA_JSON is missing" >&2; exit 1; }
    [ "$(md5sum "$BETA_JSON" | cut -d' ' -f1)" = "$BETA_MD5" ] \
        || { echo "BETA_JSON $BETA_JSON is not the beta.json of part 2 ($BETA_MD5)" >&2; exit 1; }
    export BETA_JSON
}

case $PHASE in
gates-tiny)
    submit "$PART5/gates-tiny" p5-gates-tiny "$GADI_DIR/gates_part5_tiny.pbs" ""
    ;;
gates)
    gate_ready "$PART5/gates-tiny"
    submit "$PART5/gates" p5-gates "$GADI_DIR/gates_part5.pbs" ""
    ;;
replays)
    gate_ready "$PART5/gates"
    for replay in "${PART5_REPLAYS[@]}"; do
        echo "$replay: $(submit_run "$PART5/replays/$replay" "$replay")"
    done
    ;;
probe)
    gate_ready "$PART5/gates"
    P1=$IDEAS_BASE/part1
    echo "I-truth: $(submit "$PART5/probe/I-truth" p5-I-truth "$GADI_DIR/probe.pbs" \
        "VECTORS=$P1/S-T/second.npz,COUNT=10,POINT=truth,L=$L22,SURFACE=imposed,ALPHA_U=0")"
    echo "I-first: $(submit "$PART5/probe/I-first" p5-I-first "$GADI_DIR/probe.pbs" \
        "VECTORS=$P1/S-L22/second.npz,COUNT=10,POINT=first-guess,L=$L22,SURFACE=imposed,ALPHA_U=0")"
    echo "TU-truth: $(submit "$PART5/probe/TU-truth" p5-TU-truth "$GADI_DIR/probe.pbs" \
        "VECTORS=$P1/S-T/second.npz,COUNT=10,POINT=truth,L=$L22,SURFACE=free,ALPHA_U=0.1")"
    ;;
spectrum)
    gate_ready "$PART5/gates"
    S=$PART5/spectrum
    FIRST=$(submit "$S/S-I-T-first" p5-S-I-T-first "$GADI_DIR/spectrum_part5.pbs" \
        "STEP=first,POINT=truth,SURFACE=imposed,ALPHA_U=0")
    echo "S-I-T-first: $FIRST"
    for pair_ in "S-I-T $L22" "S-I-T-L0 0"; do
        read -r name L <<< "$pair_"
        [ -e "$S/$name/SUBMITTED" ] && { echo "$S/$name holds a job already" >&2; exit 1; }
        mkdir -p "$S/$name"
        vars="CODE=$CODE,OUT=$S/$name,ENV_FILE=$ENV_FILE,STEP=second,FIRST=$S/S-I-T-first/first.npz,L=$L,HESSIAN=gn,SURFACE=imposed,ALPHA_U=0"
        printf '%s\n%s\n%s\n' "$GADI_DIR/spectrum_part5.pbs" "$vars" "p5-$name" > "$S/$name/QSUB"
        id=$(qsub -W "depend=afterok:$FIRST" -v "$vars" -N "p5-$name" -o "$S/$name/pbs.log" \
            "$GADI_DIR/spectrum_part5.pbs")
        echo "$id $CODE $ENV_FILE $(date -u +%Y-%m-%dT%H:%M:%SZ) after $FIRST" > "$S/$name/SUBMITTED"
        echo "$name: $id"
    done
    echo "S-T-L0: $(submit "$S/S-T-L0" p5-S-T-L0 "$GADI_DIR/spectrum_part5.pbs" \
        "STEP=second,FIRST=$IDEAS_BASE/part1/S-T-first/first.npz,L=0,HESSIAN=gn,SURFACE=free,ALPHA_U=0")"
    ;;
causes)
    gate_ready "$PART5/gates"
    for arm in "${PART5_CAUSES[@]}"; do
        echo "$arm: $(submit_run "$PART5/$arm" "$arm")"
    done
    ;;
precheck)
    gate_ready "$PART5/gates"
    STL0=$PART5/spectrum/S-T-L0
    [ -s "$STL0/second.json" ] || { echo "no $STL0/second.json: S-T-L0 first" >&2; exit 1; }
    RL2_H5=/scratch/nm03/sg8812/hessian/path-study/R-L2/record.h5
    [ -s "$RL2_H5" ] || { echo "no saved control $RL2_H5" >&2; exit 1; }
    echo "precheck-control: $(submit "$PART5/probe/precheck-control" p5-pre-control \
        "$GADI_DIR/probe.pbs" "VECTORS=$STL0/second.npz,COUNT=1,POINT=control,CONTROL_H5=$RL2_H5,L=0,SURFACE=free,ALPHA_U=0,ALLOW_OTHER_POINT=1,DEFLATE_FROM=$STL0")"
    echo "precheck-first: $(submit "$PART5/probe/precheck-first" p5-pre-first \
        "$GADI_DIR/probe.pbs" "VECTORS=$STL0/second.npz,COUNT=1,POINT=first-guess,L=0,SURFACE=free,ALPHA_U=0,ALLOW_OTHER_POINT=1")"
    ;;
runs)
    gate_ready "$PART5/gates"
    [ -e "$PART5/PART2_RECORDS_PASS" ] || { echo "no $PART5/PART2_RECORDS_PASS: the part-2 \
records must pass check_ideas.py records --part 2 first (PLAN-5.md section 13)" >&2; exit 1; }
    beta_json
    ARMS=("$@")
    [ ${#ARMS[@]} -eq 0 ] && ARMS=("${PART5_RUNS[@]}")
    for arm in "${ARMS[@]}"; do
        case " ${PART5_RUNS[*]} " in *" $arm "*) ;; *) echo "$arm is not a run of this phase" >&2; exit 1 ;; esac
        echo "$arm: $(submit_run "$PART5/$arm" "$arm")"
    done
    ;;
later)
    gate_ready "$PART5/gates"
    arm=${1:?R-D1 or G-L10}
    case $arm in
    R-D1)
        PRE=$PART5/probe/precheck-control
        DEFLATE_NPZ=$PRE/deflate.npz
        [ -s "$DEFLATE_NPZ" ] && [ -s "$PRE/probe.json" ] \
            || { echo "no $DEFLATE_NPZ or $PRE/probe.json: run the pre-check first" >&2; exit 1; }
        # The threshold of PLAN-5.md 11.3: below 0.1 lambda_1(S-T-L0) the coordinator
        # reports to Sia first; R_D1_DECIDED=1 records her decision to run it anyway.
        ratio=$(python3 -c 'import json, sys
probe = json.load(open(sys.argv[1])); meta = json.load(open(sys.argv[2]))
print(probe["rayleigh_quotients"][0] / meta["lambda_1"])' "$PRE/probe.json" "$PRE/deflate.json")
        echo "pre-check quotient at the control of R-L2 over lambda_1(S-T-L0): $ratio"
        if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) < 0.1 else 1)" "$ratio" \
                && [ "${R_D1_DECIDED:-0}" != 1 ]; then
            echo "below 0.1: report to Sia before R-D1 is submitted (R_D1_DECIDED=1 after her decision)" >&2
            exit 1
        fi
        export DEFLATE_NPZ ;;
    G-L10) ;;
    *) echo "later takes R-D1 or G-L10" >&2; exit 1 ;;
    esac
    echo "$arm: $(submit_run "$PART5/$arm" "$arm")"
    ;;
resubmit)
    job=${1:?the job directory, relative to $PART5}
    dir=$PART5/$job
    if [ -e "$dir/NODE_GUARD" ]; then marker=NODE_GUARD; elif [ -e "$dir/IMPORT_FAILED" ]; then
        marker=IMPORT_FAILED; else
        echo "$dir holds no NODE_GUARD or IMPORT_FAILED: no resubmission" >&2; exit 1; fi
    if compgen -G "$dir-node-*" > /dev/null; then
        echo "$job was moved and resubmitted before ($(ls -d "$dir"-node-*)); a second failure \
goes to the coordinator" >&2
        exit 1
    fi
    node=$(head -n 1 "$dir/$marker")
    jobid=$(cut -d' ' -f1 "$dir/SUBMITTED" | cut -d. -f1)
    mapfile -t Q < "$dir/QSUB"
    mv "$dir" "$dir-node-$node-$jobid"
    mkdir -p "$dir"
    [ -e "$dir-node-$node-$jobid/args" ] && cp "$dir-node-$node-$jobid/args" "$dir/args"
    printf '%s\n%s\n%s\n' "${Q[0]}" "${Q[1]}" "${Q[2]}" > "$dir/QSUB"
    id=$(qsub -v "${Q[1]}" -N "${Q[2]}" -o "$dir/pbs.log" "${Q[0]}")
    echo "$id $CODE $ENV_FILE $(date -u +%Y-%m-%dT%H:%M:%SZ) resubmitted after $marker on $node" \
        > "$dir/SUBMITTED"
    echo "$job: $id (the old directory is $dir-node-$node-$jobid)"
    ;;
*)
    echo "unknown phase $PHASE" >&2
    exit 2
    ;;
esac
