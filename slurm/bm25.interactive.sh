#!/usr/bin/env bash
# `repro bm25` on one dataset, in the container; Terrier/Lucene indexes are built in LOCAL_SCRATCH (site.sh).
# Run it inside an allocation (slurm/interactive.sh cpu), or submit it with slurm/submit.sh bm25.
# Usage: slurm/bm25.interactive.sh <ir-datasets-id> [repro bm25 args, e.g. --mode elasticsearch]
set -euo pipefail
REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/env.sh"
DATASET="${1:?Usage: slurm/bm25.interactive.sh <ir-datasets-id> [repro bm25 args]}"
shift
stage_indexes "${DATASET//\//_}/bm25_index"
repro_exec repro bm25 "${DATASET}" "$@"
unstage_indexes
