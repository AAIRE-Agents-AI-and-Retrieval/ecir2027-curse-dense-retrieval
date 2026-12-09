#!/usr/bin/env bash
# `repro pool` on one dataset, in the container: fuses its full-corpus runs into a distractor pool.
# Usage: slurm/pool.interactive.sh <ir-datasets-id> [repro pool args]
set -euo pipefail
REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/env.sh"
DATASET="${1:?Usage: slurm/pool.interactive.sh <ir-datasets-id> [repro pool args]}"
shift
repro_exec repro pool "${DATASET}" "$@"
