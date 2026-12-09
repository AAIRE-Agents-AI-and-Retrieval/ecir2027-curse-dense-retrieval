#!/usr/bin/env bash
# Starts an interactive shell on a compute node, in which the slurm/*.interactive.sh scripts can be run.
# Usage: slurm/interactive.sh [cpu|gpu] [time limit, default 04:00:00] [extra srun args]
set -euo pipefail
REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/site.sh"

KIND="${1:-cpu}"
TIME_LIMIT="${2:-04:00:00}"
shift $(( $# < 2 ? $# : 2 ))

ARGS=(--time="${TIME_LIMIT}" --cpus-per-task=16 --mem=64G)
[ -n "${SLURM_ACCOUNT}" ] && ARGS+=(--account="${SLURM_ACCOUNT}")
if [ "${KIND}" = "gpu" ]; then
    [ -n "${GPU_PARTITION}" ] && ARGS+=(--partition="${GPU_PARTITION}")
    ARGS+=(--gres="${GPU_GRES}")
    [ -n "${GPU_CONSTRAINT}" ] && ARGS+=(--constraint="${GPU_CONSTRAINT}")
else
    [ -n "${CPU_PARTITION}" ] && ARGS+=(--partition="${CPU_PARTITION}")
fi
exec srun --pty "${ARGS[@]}" "$@" bash -i
