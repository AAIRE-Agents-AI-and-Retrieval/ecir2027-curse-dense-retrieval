#!/usr/bin/env bash
# Runs any repro command inside the container, with the storage locations of slurm/env.sh -- for the light
# commands that need no Slurm job (repro table, repro index-sizes), or for anything else inside an allocation.
# Usage: slurm/repro.sh [--nv] <repro subcommand> [args...], e.g. slurm/repro.sh table
set -euo pipefail
REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/env.sh"
NV=()
if [ "${1:-}" = "--nv" ]; then
    NV=(--nv)
    shift
fi
repro_exec ${NV[@]+"${NV[@]}"} repro "$@"
