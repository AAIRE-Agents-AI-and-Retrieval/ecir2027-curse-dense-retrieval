#!/usr/bin/env bash
# `repro random-noise` for one source dataset, in the container: generates a noise corpus under
# RANDOM_NOISE_FOLDER and registers it as random-noise/<source>/<name>.
# Usage: slurm/random-noise.interactive.sh <source-ir-datasets-id> [repro random-noise args]
set -euo pipefail
REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/env.sh"
DATASET="${1:?Usage: slurm/random-noise.interactive.sh <source-ir-datasets-id> [repro random-noise args]}"
shift
repro_exec repro random-noise "${DATASET}" "$@"
