# Shared environment of every slurm/*.sbatch and slurm/*.interactive.sh: storage locations and repro_exec, which
# runs a command inside the container with them. Source it after setting REPRO_ROOT to the repository root.
# Keeping all of this in one place means a job and its interactive counterpart can't drift apart.

source "${REPRO_ROOT}/slurm/site.sh"

# HF_TOKEN (needed for naver/splade-v3 and google/embeddinggemma-300m, both gated) can be put in a .env file.
if [ -f "${REPRO_ROOT}/.env" ]; then
    set -a
    source "${REPRO_ROOT}/.env"
    set +a
fi

export IR_DATASETS_HOME="${DATA_ROOT}/data/ir_datasets"
export HF_HOME="${DATA_ROOT}/data/hf_cache"
export PYTERRIER_HOME="${DATA_ROOT}/data/pyterrier"
export EMBED_FOLDER="${DATA_ROOT}/embed"
export BULK_STORAGE_PATH="${DATA_ROOT}/bulk/datasets"
export RANDOM_NOISE_FOLDER="${DATA_ROOT}/random_noise"
export RUNS_FOLDER="${DATA_ROOT}/runs"
export RESULTS_FOLDER="${REPRO_ROOT}/results"
export POOLS_FOLDER="${REPRO_ROOT}/pools"
export PERSIST_BULK_STORAGE_PATH=""
# Optional: a checkout of an ir_datasets version that registers CoRE (core/passage, core/document), put on the
# container's PYTHONPATH in front of the installed ir_datasets. Not needed once the installed one has CoRE.
IR_DATASETS_PATH="${IR_DATASETS_PATH:-}"

REPRO_EXEC_BINDS=("${REPRO_ROOT}" "${DATA_ROOT}")

# repro_exec [--nv] <command> [args...]: runs <command> inside the container with the environment above. --nv
# passes the host's GPU driver through.
repro_exec() {
    local nv=()
    if [ "${1:-}" = "--nv" ]; then
        nv=(--nv)
        shift
    fi
    local binds=()
    local dir
    for dir in $(printf '%s\n' "${REPRO_EXEC_BINDS[@]}" | sort -u); do
        binds+=(--bind "${dir}:${dir}")
    done
    local envs="IR_DATASETS_HOME=${IR_DATASETS_HOME},HF_HOME=${HF_HOME},HF_TOKEN=${HF_TOKEN:-}"
    envs+=",PYTERRIER_HOME=${PYTERRIER_HOME},EMBED_FOLDER=${EMBED_FOLDER},BULK_STORAGE_PATH=${BULK_STORAGE_PATH}"
    envs+=",PERSIST_BULK_STORAGE_PATH=${PERSIST_BULK_STORAGE_PATH},RANDOM_NOISE_FOLDER=${RANDOM_NOISE_FOLDER}"
    envs+=",RUNS_FOLDER=${RUNS_FOLDER},RESULTS_FOLDER=${RESULTS_FOLDER},POOLS_FOLDER=${POOLS_FOLDER}"
    envs+=",ENERGY_BENCH_SCRATCH=${ENERGY_BENCH_SCRATCH:-}"
    if [ -n "${IR_DATASETS_PATH}" ]; then
        envs+=",PYTHONPATH=${IR_DATASETS_PATH}"
    fi
    (cd "${REPRO_ROOT}" && apptainer exec ${nv[@]+"${nv[@]}"} "${binds[@]}" --env "${envs}" "${CONTAINER}" "$@")
}

# stage_indexes <index dir>: if LOCAL_SCRATCH is set, builds and reads the indexes under <index dir> (relative
# to bulk/datasets/, e.g. "core_passage/bm25_index") in node-local scratch instead: copies whatever already
# exists there, and has repro copy every index back as soon as it is built (repro.sparse_utils.persist_index).
# unstage_indexes syncs once more and frees the scratch space.
stage_indexes() {
    STAGED_INDEX_DIR="$1"
    if [ -z "${LOCAL_SCRATCH}" ]; then
        return
    fi
    local persistent="${BULK_STORAGE_PATH}"
    local scratch="${LOCAL_SCRATCH}/repro-${SLURM_JOB_ID:-$$}/bulk/datasets"
    mkdir -p "${scratch}/${STAGED_INDEX_DIR}" "${persistent}/${STAGED_INDEX_DIR}"
    echo "Staging ${persistent}/${STAGED_INDEX_DIR} to ${scratch}/${STAGED_INDEX_DIR}..."
    rsync -a --exclude='*.partial' "${persistent}/${STAGED_INDEX_DIR}/" "${scratch}/${STAGED_INDEX_DIR}/"
    export PERSIST_BULK_STORAGE_PATH="${persistent}"
    export BULK_STORAGE_PATH="${scratch}"
    REPRO_EXEC_BINDS+=("${LOCAL_SCRATCH}")
}

unstage_indexes() {
    if [ -z "${LOCAL_SCRATCH}" ] || [ -z "${PERSIST_BULK_STORAGE_PATH}" ]; then
        return
    fi
    echo "Syncing ${BULK_STORAGE_PATH}/${STAGED_INDEX_DIR} back to ${PERSIST_BULK_STORAGE_PATH}/${STAGED_INDEX_DIR}..."
    rsync -a "${BULK_STORAGE_PATH}/${STAGED_INDEX_DIR}/" "${PERSIST_BULK_STORAGE_PATH}/${STAGED_INDEX_DIR}/"
    rm -rf "${BULK_STORAGE_PATH:?}/${STAGED_INDEX_DIR}"
}
