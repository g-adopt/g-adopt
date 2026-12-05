# The environment block of every job of the second box study on Gadi
# (NOTES/team/next-ideas/PLAN.md, revision 2). Each PBS script of this study sources
# this file after it sets CODE (the code copy of the job).
#
# Compute runs on project au88 and every directory of the study is on /scratch/q97
# (DECISIONS item 33). The reference state, the container images, the environment file
# and the path-study records stay on /scratch/nm03, so every job requests
# "-l storage=gdata/nm03+scratch/nm03+scratch/q97+gdata/fp50".

# The environment file of the path study: the images on /scratch/nm03 (GATES.md).
ENV_FILE=${ENV_FILE:-/scratch/nm03/sg8812/hessian/env-scratch/env-hessian.sh}
IDEAS_BASE=${IDEAS_BASE:-/scratch/q97/sg8812/hessian/next-ideas}
PATH_STUDY=/scratch/nm03/sg8812/hessian/path-study
# The parent code copy for the bitwise check G0(a): the code of the path-study runs.
PARENT_CODE=$PATH_STUDY/code-e6eb0c1e

# shellcheck disable=SC1090
source "$CODE/demos/optimisation/box/prior_campaign/gadi/job_env.sh"
# shellcheck disable=SC1090
source "$CODE/demos/optimisation/box/prior_campaign/gadi/ideas_flags.sh"

# The commit of the code copy goes into every record (inverse.py provenance()).
CODE_COMMIT=$(sed -n 's/.*commit \([0-9a-f]\{40\}\).*/\1/p' "$CODE/CODE_STATE" | head -n 1)
export CODE_COMMIT
echo "### code commit ${CODE_COMMIT:-unknown}"
