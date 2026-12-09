#!/usr/bin/env bash
# Submits one independent Slurm job per dataset, with --time and --mem from slurm/config.sh and the partition,
# account and GPU from slurm/site.sh.
#
# Usage: slurm/submit.sh <bm25|splade|pool|random-noise> [options] [repro args]
#        slurm/submit.sh dense <sbert|gemma|jinav5> [options] [repro args]
#        slurm/submit.sh energy-bench <bm25|splade|dense> [options] [repro args]
# Options:
#   --datasets all|random-noise|ds1,ds2,...   "all": slurm/config.sh's DATASETS (default); "random-noise": its
#                                             RANDOM_NOISE_DATASETS; or a comma-separated list of ir-datasets ids
#   --after <jobid>[,<jobid>...]              start only once these jobs have succeeded (afterok)
# Everything else is passed to the repro command unchanged, e.g. --mode elasticsearch, --corpus-subsampling
# pooled --pool <name>, --corpora full, --model gemma (see `slurm/repro.sh <command> --help`).
set -euo pipefail

REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/site.sh"
source "${REPRO_ROOT}/slurm/config.sh"

usage() {
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
}

if [ "$#" -eq 0 ] || [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    usage
    exit 0
fi

# This exact command line, printed at the top of every job's log (slurm/log_command.sh).
export REPRO_SUBMIT_COMMAND="$0$(printf ' %q' "$@")"

SCRIPT="$1"
shift
MODEL=()
case "${SCRIPT}" in
    bm25 | splade | pool | random-noise) ;;
    dense)
        MODEL=("${1:?Usage: slurm/submit.sh dense <sbert|gemma|jinav5> ...}")
        shift
        ;;
    energy-bench)
        MODEL=("${1:?Usage: slurm/submit.sh energy-bench <bm25|splade|dense> ...}")
        shift
        ;;
    *)
        echo "slurm/submit.sh: unknown script '${SCRIPT}'" >&2
        usage >&2
        exit 1
        ;;
esac

DATASET_LIST="all"
DEPENDENCY=()
ARGS=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --datasets)
            DATASET_LIST="${2:?--datasets needs a value}"
            shift 2
            ;;
        --after)
            DEPENDENCY=(--dependency="afterok:${2//,/:}")
            shift 2
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

case "${DATASET_LIST}" in
    all) SELECTED=("${DATASETS[@]}") ;;
    random-noise) SELECTED=("${RANDOM_NOISE_DATASETS[@]}") ;;
    *) IFS=',' read -r -a SELECTED <<< "${DATASET_LIST}" ;;
esac

# GPU jobs: splade, dense, and energy-bench of splade/dense.
GPU=0
if [ "${SCRIPT}" = "splade" ] || [ "${SCRIPT}" = "dense" ]; then
    GPU=1
elif [ "${SCRIPT}" = "energy-bench" ] && [ "${MODEL[0]}" != "bm25" ]; then
    GPU=1
fi
RESOURCES=()
[ -n "${SLURM_ACCOUNT}" ] && RESOURCES+=(--account="${SLURM_ACCOUNT}")
if [ "${GPU}" -eq 1 ]; then
    [ -n "${GPU_PARTITION}" ] && RESOURCES+=(--partition="${GPU_PARTITION}")
    RESOURCES+=(--gres="${GPU_GRES}")
    [ -n "${GPU_CONSTRAINT}" ] && RESOURCES+=(--constraint="${GPU_CONSTRAINT}")
else
    [ -n "${CPU_PARTITION}" ] && RESOURCES+=(--partition="${CPU_PARTITION}")
fi

cd "${REPRO_ROOT}"
mkdir -p logs
for dataset in "${SELECTED[@]}"; do
    if [ "${SCRIPT}" = "pool" ] && [[ "${dataset}" == core/* ]]; then
        echo "Skipping ${dataset}: CoRE ships its own corpora and can't be pooled"
        continue
    fi
    time_limit="$(time_for "${SCRIPT}" "${dataset}")"
    mem="$(mem_for "${SCRIPT}" "${dataset}")"
    MEM=()
    [ -n "${mem}" ] && MEM=(--mem="${mem}")
    echo "${SCRIPT} ${MODEL[*]:-}${MODEL[*]:+ }${dataset}: --time=${time_limit}${mem:+ --mem=${mem}}"
    sbatch ${DEPENDENCY[@]+"${DEPENDENCY[@]}"} --time="${time_limit}" ${MEM[@]+"${MEM[@]}"} \
        ${RESOURCES[@]+"${RESOURCES[@]}"} "slurm/${SCRIPT}.sbatch" \
        ${MODEL[@]+"${MODEL[@]}"} "${dataset}" ${ARGS[@]+"${ARGS[@]}"}
done
