import os
from typing import Dict, Iterator, List, Optional, Tuple

import click
import pandas as pd

from repro.config import BULK_STORAGE_PATH, DIMENSIONALITIES, EMBED_FOLDER, RESULTS_FOLDER
from repro.dataset_utils import FULL_CORPUS_DIR
from repro.results_csv import _load_results, locked

INDEX_SIZES_CSV_PATH = os.path.join(RESULTS_FOLDER, "index_sizes.csv")

# Files of a Terrier index (bm25, splade) that retrieval never reads, so they are left out of its
# "retrieval_bytes" (see README.md, "Measuring energy"):
# - data.direct.bf: the direct (forward) index, document -> terms, only needed for pseudo-relevance feedback /
#   query expansion, which neither system here uses.
# - data.meta-0.fsomapfile: the reverse docno -> docid lookup, only needed to look documents up by docno.
# A production BM25 index (e.g. Anserini/Lucene without stored document vectors) wouldn't carry either.
TERRIER_UNUSED_FILES = {"data.direct.bf", "data.meta-0.fsomapfile"}

# Terrier's index prefix: only files starting with it belong to the index. A multi-threaded IterDictIndexer
# that was interrupted while merging leaves its per-thread "data_stream<i>_<j>.*" shards next to it -- not part
# of the index, just garbage (e.g. 283 GB of them next to random-noise-reimers' full-corpus bm25 index).
TERRIER_PREFIX = "data."

# Where each system's full-corpus index lives under BULK_STORAGE_PATH/<dataset>/ (see README.md, "Where results
# and artifacts go"), as (system label, index directory, file name prefix of the index, files retrieval doesn't
# need).
INDEX_LAYOUTS: List[Tuple[str, str, str, set]] = [
    ("bm25 (Terrier)", "bm25_index", TERRIER_PREFIX, TERRIER_UNUSED_FILES),
    ("bm25 (Elasticsearch)", os.path.join("bm25_index", "elasticsearch"), "", set()),
    ("splade", "splade_index", TERRIER_PREFIX, TERRIER_UNUSED_FILES),
]

# Bits per dimension of each dense quantization as searched (repro.compression_registry) -- full precision is
# counted as fp16, as in repro.cli.table's QUANTIZATION_BITS, although repro.eval_utils stores float32 on disk.
DENSE_SEARCHED_BITS = {"none": 16, "binary": 1}


def _dir_bytes(path: str, excluded: set = frozenset(), prefix: str = "") -> Tuple[int, int]:
    """(bytes of every file under path starting with prefix, bytes of those not named in excluded)."""
    total = kept = 0
    for root, _, files in os.walk(path):
        for name in files:
            if not name.startswith(prefix):
                continue
            size = os.path.getsize(os.path.join(root, name))
            total += size
            if name not in excluded:
                kept += size
    return total, kept


def _full_corpus_dirs(path: str) -> Iterator[Tuple[int, str]]:
    """(num_docs, directory) of every full-corpus artifact under path/full/<num_docs>/."""
    full = os.path.join(path, FULL_CORPUS_DIR)
    if os.path.isdir(full):
        for entry in sorted(os.listdir(full)):
            if entry.isdigit() and os.path.isdir(os.path.join(full, entry)):
                yield int(entry), os.path.join(full, entry)


def index_sizes(dataset: str) -> List[Dict[str, object]]:
    """
    One row per system (and, for dense, per searched configuration) with the on-disk size of dataset's full-corpus
    index: total_bytes is everything the index directory holds, retrieval_bytes what retrieval actually needs.
    Dense rows are the embedding store as written (float32, measured) plus, per DIMENSIONALITIES x
    DENSE_SEARCHED_BITS configuration, the analytic num_docs x dim x bits / 8 that configuration searches.
    """
    folder = dataset.replace("/", "_")
    rows = []

    def row(system: str, config: str, num_docs: int, total: int, retrieval: int, measured: bool):
        rows.append({
            "dataset": dataset, "system": system, "config": config, "num_docs": num_docs,
            "total_bytes": total, "retrieval_bytes": retrieval,
            "retrieval_bytes_per_doc": round(retrieval / num_docs, 2), "measured": measured,
        })

    for system, index_dir, prefix, unused in INDEX_LAYOUTS:
        for num_docs, path in _full_corpus_dirs(os.path.join(BULK_STORAGE_PATH, folder, index_dir)):
            total, retrieval = _dir_bytes(path, unused, prefix)
            row(system, "", num_docs, total, retrieval, True)

    for model in sorted(DIMENSIONALITIES):
        for num_docs, path in _full_corpus_dirs(os.path.join(EMBED_FOLDER, model, folder)):
            if not os.path.exists(os.path.join(path, "COMPLETE")):
                continue
            total, embeddings = _dir_bytes(path, {name for name in os.listdir(path) if not name.endswith(".pt")})
            row(f"dense {model}", "stored (fp32, all dims)", num_docs, total, embeddings, True)
            for dim in DIMENSIONALITIES[model]:
                for quantization, bits in DENSE_SEARCHED_BITS.items():
                    size = num_docs * dim * bits // 8
                    row(f"dense {model}", f"d={dim}, {bits} bit", num_docs, size, size, False)
    return rows


def _human(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1000:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1000
    return f"{num_bytes:.1f} TB"


@click.command("index-sizes")
@click.argument("irds_dataset", required=False)
def index_sizes_command(irds_dataset: Optional[str]):
    """
    Measures the on-disk size of every full-corpus index of the given dataset (default: every dataset in
    results.csv) and writes them to results/index_sizes.csv. See README.md, "Measuring energy".
    """
    if irds_dataset:
        datasets = [irds_dataset]
    else:
        with locked():
            datasets = sorted(set(_load_results()["dataset"]))
    rows = [row for dataset in datasets for row in index_sizes(dataset)]
    if not rows:
        raise click.ClickException("No full-corpus indexes found.")
    df = pd.DataFrame(rows)
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    df.to_csv(INDEX_SIZES_CSV_PATH, index=False)
    # Printed: every measured row, and of the analytic dense ones only full dimensionality (the CSV has them all).
    shown = df[df["measured"] | df["config"].str.startswith(f"d={max(max(d) for d in DIMENSIONALITIES.values())},")]
    for dataset, group in shown.groupby("dataset", sort=False):
        click.echo(f"\n{dataset} ({group['num_docs'].max():,} documents)")
        for _, r in group.iterrows():
            label = f"{r['system']}{f' [{r.config}]' if r.config else ''}"
            click.echo(f"  {label:45s} retrieval {_human(r.retrieval_bytes):>10s}   total {_human(r.total_bytes):>10s}"
                       f"   {r.retrieval_bytes_per_doc:8.1f} B/doc{'' if r.measured else '  (analytic)'}")
    click.echo(f"\nWrote {INDEX_SIZES_CSV_PATH}")
