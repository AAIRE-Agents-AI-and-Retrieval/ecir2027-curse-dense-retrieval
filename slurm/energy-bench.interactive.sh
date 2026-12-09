#!/usr/bin/env bash
# `repro energy-bench` for one system on one dataset, in the container (bm25: CPU only; splade, dense: GPU).
# The document sample, its encodings and its index go to node-local scratch (LOCAL_SCRATCH, site.sh) and are
# deleted afterwards. Run it inside an allocation, or submit it with slurm/submit.sh energy-bench.
# Usage: slurm/energy-bench.interactive.sh <bm25|splade|dense> <ir-datasets-id> [repro energy-bench args]
set -euo pipefail
REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/env.sh"
SYSTEM="${1:?Usage: slurm/energy-bench.interactive.sh <bm25|splade|dense> <ir-datasets-id> [args]}"
DATASET="${2:?Usage: slurm/energy-bench.interactive.sh <bm25|splade|dense> <ir-datasets-id> [args]}"
shift 2
NV=(--nv)
if [ "${SYSTEM}" = "bm25" ]; then
    NV=()
fi
export ENERGY_BENCH_SCRATCH="${LOCAL_SCRATCH:-${DATA_ROOT}/bulk}/repro-energy-bench-${SLURM_JOB_ID:-$$}"
mkdir -p "${ENERGY_BENCH_SCRATCH}"
trap 'rm -rf "${ENERGY_BENCH_SCRATCH}"' EXIT
REPRO_EXEC_BINDS+=("${ENERGY_BENCH_SCRATCH}")
repro_exec ${NV[@]+"${NV[@]}"} repro energy-bench "${SYSTEM}" "${DATASET}" "$@"
