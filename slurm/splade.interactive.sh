#!/usr/bin/env bash
# `repro splade` on one dataset, in the container, on the GPU; Terrier indexes are built in LOCAL_SCRATCH.
# naver/splade-v3 is gated on Hugging Face: HF_TOKEN (environment or .env) must belong to an account that
# accepted its license. Run it inside an allocation (slurm/interactive.sh gpu), or submit it with
# slurm/submit.sh splade.
# Usage: slurm/splade.interactive.sh <ir-datasets-id> [repro splade args]
set -euo pipefail
REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/env.sh"
: "${HF_TOKEN:?Set HF_TOKEN to a Hugging Face token that has access to naver/splade-v3}"
DATASET="${1:?Usage: slurm/splade.interactive.sh <ir-datasets-id> [repro splade args]}"
shift
stage_indexes "${DATASET//\//_}/splade_index"
repro_exec --nv repro splade "${DATASET}" "$@"
unstage_indexes
