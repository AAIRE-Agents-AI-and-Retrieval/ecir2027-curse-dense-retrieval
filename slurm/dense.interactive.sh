#!/usr/bin/env bash
# `repro dense` for one model on one dataset, in the container, on the GPU. google/embeddinggemma-300m is gated
# on Hugging Face: set HF_TOKEN (environment or .env). Run it inside an allocation (slurm/interactive.sh gpu), or
# submit it with slurm/submit.sh dense.
# Usage: slurm/dense.interactive.sh <sbert|gemma|jinav5> <ir-datasets-id> [repro dense args]
set -euo pipefail
REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/env.sh"
MODEL="${1:?Usage: slurm/dense.interactive.sh <sbert|gemma|jinav5> <ir-datasets-id> [repro dense args]}"
DATASET="${2:?Usage: slurm/dense.interactive.sh <sbert|gemma|jinav5> <ir-datasets-id> [repro dense args]}"
shift 2
repro_exec --nv repro dense "${MODEL}" "${DATASET}" "$@"
