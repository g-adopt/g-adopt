# The environment block of every job of part 5 of the box studies (PLAN-5.md section 12).
# Each PBS script of part 5 sources this file after it sets CODE and OUT.
#
# Before any work: the node guard (gadi-cpu-clx-1114, the one node with read errors while
# the images were on /scratch, writes NODE_GUARD and exits 3). Then ideas_env.sh (the
# environment file, the flags, CODE_COMMIT) and the import check (firedrake, h5py and ROL
# through the launcher; on failure IMPORT_FAILED with the node and the error, exit 4).
# submit_part5.sh --resubmit moves such a job directory away and submits it once more.

PART5_NODE=$(hostname -s)
if [ "$PART5_NODE" = "gadi-cpu-clx-1114" ]; then
    mkdir -p "$OUT"
    echo "$PART5_NODE" > "$OUT/NODE_GUARD"
    echo "### node guard: $PART5_NODE; no work done"
    exit 3
fi
# shellcheck disable=SC1090
source "$CODE/demos/optimisation/box/prior_campaign/gadi/ideas_env.sh"
# shellcheck disable=SC1090
source "$CODE/demos/optimisation/box/prior_campaign/gadi/part5_flags.sh"
PART5_BASE=${PART5_BASE:-$IDEAS_BASE/part5}
if ! PART5_IMPORT=$(python3 -c "import firedrake, h5py, ROL" 2>&1); then
    mkdir -p "$OUT"
    printf '%s\n%s\n' "$PART5_NODE" "$PART5_IMPORT" > "$OUT/IMPORT_FAILED"
    echo "### import check failed on $PART5_NODE"
    exit 4
fi
echo "### import check passed on $PART5_NODE"
