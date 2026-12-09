import json
import os
import shutil
import tempfile
from typing import Any, Dict, Iterator, List, Optional

import click
import ir_datasets
import numpy as np
import pandas as pd
import pyterrier as pt

from repro.cli.bm25 import BM25_MODES, DEFAULT_BM25_MODE, bm25_index_components
from repro.cli.dense import get_model_wrapper
from repro.cli.splade import SPLADE_INDEX_NAME, SPLADE_MODEL, load_splade, splade_indexer, splade_retriever
from repro.compression_registry import CompressionRegistry
from repro.config import BULK_STORAGE_PATH, CORPUS_CHUNK_SIZE, DIMENSIONALITIES, EMBED_FOLDER, RUN_DEPTH
from repro.dataset_utils import (
    FULL_CORPUS_DIR,
    Corpora,
    docs_with_positions,
    load_queries_and_qrels,
    plan_corpora,
    resolve_corpus_subsampling,
)
from repro.energy import ENERGY_CSV_PATH, measure
from repro.eval_utils import EmbeddingStore, search
from repro.eval_utils import _StoreWriter as EmbeddingStoreWriter
from repro.file_lock import locked
from repro.model_wrappers.utils import construct_document
from repro.sparse_encoding_cache import SparseEncodingStore
from repro.sparse_encoding_cache import _StoreWriter as SparseEncodingStoreWriter

# Measures what it costs to make a corpus searchable, and to search it, without re-running an experiment -- see
# README.md, "Measuring energy". The regular bm25/splade/dense runs measure their phases too
# (repro.energy), but only the work they actually do: on CoRE, every encoding and index already existed before
# measuring did. Re-encoding a 100M-passage corpus just to measure it would take a GPU-day or more per model,
# while encoding cost is linear in the number of documents -- so this encodes and indexes a uniform random
# sample instead, writing only to results/energy.csv (never results.csv or a run file), and the full-corpus
# energy is the sample's scaled by num_docs / sample size.
DEFAULT_SAMPLE_DOCS = 1_000_000

SYSTEMS = ["bm25", "splade", "dense"]


def sample_mask(num_docs: int, sample_docs: int, seed: int) -> Optional[np.ndarray]:
    """
    Which docs_iter() positions are in the sample: sample_docs of them, uniformly at random without
    replacement, seeded -- the same documents for every system. None (no sampling) if sample_docs is 0 or at
    least num_docs.
    """
    if sample_docs <= 0 or sample_docs >= num_docs:
        return None
    mask = np.zeros(num_docs, dtype=bool)
    mask[np.random.default_rng(seed).choice(num_docs, sample_docs, replace=False)] = True
    return mask


def materialize_sample(dataset: str, mask: np.ndarray, path: str) -> int:
    """
    Writes the sampled documents ({"docno", "text"} per line, docs_iter() order) to path, so that reading them
    back during the measured phases costs about what streaming a corpus of the sample's size would -- rather than
    a pass over the whole corpus, of which the sample is only a small fraction.

    Returns:
        The number of documents written.
    """
    click.echo(f"Writing {int(mask.sum()):,} sampled documents to {path} (not measured)...")
    written = 0
    with open(path, "w", encoding="utf-8") as f:
        for position, doc_id, fields in docs_with_positions(dataset):
            if mask[position]:
                f.write(json.dumps({"docno": doc_id, "text": construct_document(fields)}) + "\n")
                written += 1
    return written


def docs_iter(dataset: str, sample_path: Optional[str]) -> Iterator[Dict[str, str]]:
    """{"docno", "text"} per document: of the materialized sample, or of the whole corpus if there is none."""
    if sample_path is None:
        for _, doc_id, fields in docs_with_positions(dataset):
            yield {"docno": doc_id, "text": construct_document(fields)}
        return
    with open(sample_path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def full_index_path(dataset: str, index_name: str, num_docs: int) -> str:
    """Where the regular runs put a dataset's full-corpus index (see repro.sparse_utils.evaluate_corpora)."""
    return os.path.join(BULK_STORAGE_PATH, dataset.replace("/", "_"), index_name, FULL_CORPUS_DIR, str(num_docs))


def _echo_extrapolation(key: Dict[str, Any], num_docs: int, sample_docs: int) -> None:
    """Prints each measured phase of `key` scaled from the sample to the full corpus."""
    with locked(ENERGY_CSV_PATH):
        df = pd.read_csv(ENERGY_CSV_PATH, dtype=str, keep_default_na=False)
    for col, value in key.items():
        df = df[df[col] == str(value)]
    for _, row in df.iterrows():
        total_kwh = float(row["total_energy_j"]) / 3.6e6
        click.echo(f"  {row['phase']}: {total_kwh:.4g} kWh for {sample_docs:,} documents -> "
                   f"~{total_kwh * num_docs / sample_docs:.4g} kWh for all {num_docs:,}")


@click.command("energy-bench")
@click.argument("system", type=click.Choice(SYSTEMS))
@click.argument("irds_dataset", type=str)
@click.option("--model", default=None,
              help=f"The dense model (dense only, one of {', '.join(sorted(DIMENSIONALITIES))}).")
@click.option("--mode", type=click.Choice(BM25_MODES), default=DEFAULT_BM25_MODE, show_default=True,
              help="Which BM25 (bm25 only, see `repro bm25 --help`). Both Terrier modes build the same index.")
@click.option("--sample-docs", type=int, default=DEFAULT_SAMPLE_DOCS, show_default=True,
              help="How many documents to encode/index, drawn uniformly at random. 0 for the whole corpus "
                   "(streamed directly, its reading measured too).")
@click.option("--seed", type=int, default=42, show_default=True, help="Seed of the document sample.")
@click.option("--index/--no-index", "do_index", default=True, show_default=True,
              help="Measure encoding and indexing the sample.")
@click.option("--query/--no-query", "do_query", default=False, show_default=True,
              help="Also measure retrieving the dataset's queries from the existing full-corpus index (bm25, "
                   "splade) or embeddings (dense) of the regular runs, which must exist.")
@click.option("--quantizations", default="none", show_default=True,
              help="dense --query only: the quantizations to measure retrieval for (comma-separated), each at full "
                   "dimensionality and in a scan of its own.")
@click.option("--scratch", default=None,
              help="Where the sample, its encodings and its index are written, then deleted. Node-local disk, "
                   "like the regular runs' indexes. [default: $ENERGY_BENCH_SCRATCH, else the system temp dir]")
@click.option("--keep-scratch", is_flag=True, default=False, help="Don't delete the scratch directory afterwards.")
def energy_bench(system: str, irds_dataset: str, model: Optional[str], mode: str, sample_docs: int, seed: int,
                 do_index: bool, do_query: bool, quantizations: str, scratch: Optional[str], keep_scratch: bool):
    """
    Measures the energy of encoding and indexing a document sample of a dataset (and, with --query, of searching
    the existing full-corpus index), writing only to results/energy.csv. See README.md, "Measuring energy".
    """
    if system == "dense" and model not in DIMENSIONALITIES:
        raise click.UsageError(f"dense needs --model, one of {', '.join(sorted(DIMENSIONALITIES))}.")
    model_key = {"bm25": mode, "splade": SPLADE_MODEL, "dense": model}[system]

    num_docs = ir_datasets.load(irds_dataset).docs_count()
    mask = sample_mask(num_docs, sample_docs, seed)
    sampled = int(mask.sum()) if mask is not None else num_docs
    key = {
        "script": system,
        "model": model_key,
        "dataset": irds_dataset,
        # Never "random"/"pooled-..."/"predefined" or "" with a sample: the regular runs' rows stay apart.
        "subsampling": "" if mask is None else f"sample_seed{seed}",
        "corpus_size": sampled,
    }
    click.echo(f"energy-bench {system} ({model_key}) on {irds_dataset}: {sampled:,} of {num_docs:,} documents")

    # Set up before anything starts PyTerrier's JVM (bm25_index_components puts Lucene on its classpath).
    if system == "bm25":
        index_name, make_indexer, make_retriever = bm25_index_components(mode)
    elif system == "splade":
        splade_model, doc_encoder = load_splade()

    if do_index:
        scratch_root = scratch or os.environ.get("ENERGY_BENCH_SCRATCH") or tempfile.gettempdir()
        os.makedirs(scratch_root, exist_ok=True)
        work = tempfile.mkdtemp(prefix=f"energy-bench-{system}-", dir=scratch_root)
        try:
            sample_path = None
            if mask is not None:
                sample_path = os.path.join(work, "sample.jsonl")
                materialize_sample(irds_dataset, mask, sample_path)
            docs = docs_iter(irds_dataset, sample_path)

            if system == "bm25":
                with measure(key, "index", num_docs=sampled):
                    make_indexer(os.path.join(work, "index")).index(docs)
            elif system == "splade":
                store =SparseEncodingStore(os.path.join(work, "encodings"))
                with measure(key, "encode") as counts:
                    writer = SparseEncodingStoreWriter(store, doc_encoder, CORPUS_CHUNK_SIZE)
                    for doc in docs:
                        writer.add(doc["docno"], doc["text"])
                    writer.close()
                    counts["num_docs"] = counts["docs_encoded"] = writer.encoded_docs
                encoded = ({"docno": doc_id, "toks": toks}
                           for doc_ids, chunk in store.chunks() for doc_id, toks in zip(doc_ids, chunk))
                with measure(key, "index", num_docs=sampled):
                    splade_indexer(os.path.join(work, "index")).index(encoded)
            else:
                embed_model, _ = get_model_wrapper(model)
                store = EmbeddingStore(os.path.join(work, "embeddings"))
                with measure(key, "encode") as counts:
                    writer = EmbeddingStoreWriter(store, embed_model, CORPUS_CHUNK_SIZE, {})
                    for doc in docs:
                        writer.add(doc["docno"], doc["text"])
                    writer.close()
                    counts["num_docs"] = counts["docs_encoded"] = writer.encoded_docs
        finally:
            if keep_scratch:
                click.echo(f"Kept scratch directory {work}")
            else:
                shutil.rmtree(work, ignore_errors=True)
        if mask is not None:
            click.echo("Measured, and extrapolated linearly to the full corpus:")
            _echo_extrapolation(key, num_docs, sampled)

    if do_query:
        full_key = {**key, "subsampling": "", "corpus_size": num_docs}
        if system == "dense":
            _query_dense(irds_dataset, model, full_key, quantizations.split(","))
        else:
            if system == "bm25":
                ref = make_indexer(full_index_path(irds_dataset, index_name, num_docs)).path
                load = make_retriever
            else:
                ref =splade_indexer(full_index_path(irds_dataset, SPLADE_INDEX_NAME, num_docs)).path
                load = lambda index_ref: splade_retriever(splade_model, index_ref)
            if not os.path.exists(ref):
                command = f"bm25 --mode {mode}" if system == "bm25" else system
                raise click.ClickException(
                    f"No full-corpus index at {os.path.dirname(ref)}: run `repro {command} --corpora full` first."
                )
            topics = pt.get_dataset(f"irds:{irds_dataset}").get_topics("text")
            with measure(full_key, "load"):
                retriever = load(ref)
            with measure(full_key, "query", num_queries=len(topics)):
                retriever.transform(topics)
    click.echo("Done")


def _query_dense(dataset: str, model: str, key: Dict[str, Any], quantizations: List[str]) -> None:
    """
    Measures exhaustive retrieval over the regular runs' full-corpus embeddings, one scan per quantization at full
    dimensionality, encoding the queries afresh (their cached embeddings would leave the query encoder out).
    """
    CompressionRegistry.add_compressions()
    unknown = set(quantizations) - set(CompressionRegistry.get_compression_methods())
    if unknown:
        raise click.UsageError(f"Unknown quantizations {sorted(unknown)}.")
    plan = plan_corpora(dataset, resolve_corpus_subsampling(dataset, None), Corpora.FULL)
    embed_folder = os.path.join(EMBED_FOLDER, model, dataset.replace("/", "_"))
    if not EmbeddingStore(os.path.join(embed_folder, FULL_CORPUS_DIR, str(plan.num_docs))).complete:
        # search() would otherwise encode the whole corpus first.
        raise click.ClickException(f"No complete full-corpus embeddings under {embed_folder}: run `repro dense` first.")
    embed_model, _ = get_model_wrapper(model)
    queries, _ = load_queries_and_qrels(dataset)
    energy_key = {col: key[col] for col in ("script", "model", "dataset")}
    for quantization in quantizations:
        configs = {(plan.num_docs, max(DIMENSIONALITIES[model]), quantization)}
        for _ in search(embed_model, plan, queries, configs, embed_folder, RUN_DEPTH, CORPUS_CHUNK_SIZE,
                        energy_key=energy_key, reuse_query_embeddings=False):
            pass
