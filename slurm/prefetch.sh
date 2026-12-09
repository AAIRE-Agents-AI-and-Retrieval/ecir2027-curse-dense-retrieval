#!/usr/bin/env bash
# Downloads PyTerrier's and Lucene's jars and the given datasets (documents, queries, qrels) into DATA_ROOT, so
# that jobs don't download them concurrently. Usage: slurm/prefetch.sh <ir-datasets-id> [<ir-datasets-id> ...]
set -euo pipefail
REPRO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPRO_ROOT}/slurm/env.sh"
mkdir -p "${IR_DATASETS_HOME}" "${HF_HOME}" "${PYTERRIER_HOME}"

echo "Fetching the Terrier and Lucene jars into ${PYTERRIER_HOME}..."
repro_exec python -c "
import pyterrier as pt
from repro.lucene_bm25 import add_lucene_to_classpath
add_lucene_to_classpath()
pt.java.init()
pt.java.autoclass('org.apache.lucene.analysis.standard.StandardAnalyzer')
print('PyTerrier Java init OK (with Lucene)')
"

for dataset_id in "$@"; do
    echo "Prefetching ${dataset_id} into ${IR_DATASETS_HOME}..."
    repro_exec python -c "
from collections import deque
import ir_datasets
ds = ir_datasets.load('${dataset_id}')
deque(ds.docs_iter(), maxlen=0)
deque(ds.queries_iter(), maxlen=0)
deque(ds.qrels_iter(), maxlen=0)
print('Prefetched ${dataset_id}')
"
done
