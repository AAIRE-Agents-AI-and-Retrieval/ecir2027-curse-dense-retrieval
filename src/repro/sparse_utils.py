import os
import shutil
from typing import Any, Callable, Dict, Iterator, Optional

import click
import pyterrier as pt

from repro.config import BULK_STORAGE_PATH, EVAL_METRICS, PERSIST_BULK_STORAGE_PATH
from repro.dataset_utils import Corpora, CorpusPlan, CorpusSubsampling, docs_with_positions, plan_corpora
from repro.energy import measure
from repro.model_wrappers.utils import construct_document
from repro.outranking import OUTRANKING_METRICS, outranking_metrics, relevant_pairs
from repro.results_csv import RESULTS_CSV_PATH, result_exists, save_result
from repro.runs import run_path, write_run
from repro.sparse_encoding_cache import SparseEncodingCache


def subsampled_corpus_iter(plan: CorpusPlan, corpus_size: int) -> Iterator[Dict[str, str]]:
    """
    Yields the documents of one (possibly subsampled) corpus of a plan, ready to be indexed.

    Yields:
        One {"docno", "text"} dict per document of this corpus, in docs_iter() order.
    """
    mask = plan.member_mask(corpus_size)
    for position, doc_id, fields in docs_with_positions(plan.dataset_name):
        if mask is not None and not mask[position]:
            continue
        # Only "text" is indexed by the callers below, so fold the title into it (standard BEIR baseline
        # preprocessing) -- otherwise the title is silently dropped and never searchable at all.
        yield {"docno": doc_id, "text": construct_document(fields)}


def persist_index(index_path: str) -> None:
    """
    Copies a built index from BULK_STORAGE_PATH to the same relative path under PERSIST_BULK_STORAGE_PATH,
    unless that is unset or the index is already there. Called right after each corpus' index is built, so that
    a job killed at its time limit -- while indexing a later, larger corpus -- keeps every index it already
    finished instead of losing all of them with the node-local scratch space.

    Copied to a temporary sibling directory and then renamed, so that a job killed mid-copy never leaves a
    half-copied directory that looks like a finished index. Timestamps are preserved so that the slurm scripts'
    own rsync afterwards sees nothing left to transfer.
    """
    if not PERSIST_BULK_STORAGE_PATH:
        return
    destination = os.path.join(PERSIST_BULK_STORAGE_PATH, os.path.relpath(index_path, BULK_STORAGE_PATH))
    if os.path.exists(destination):
        return
    click.echo(f"Persisting index {index_path} to {destination}...")
    partial = f"{destination}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copytree(index_path, partial)
    os.rename(partial, destination)


def evaluate_corpora(
    script: str,
    run_name: str,
    irds_dataset: str,
    corpus_subsampling: CorpusSubsampling,
    corpora: Corpora,
    seed: int,
    pool: Optional[str],
    index_name: str,
    make_indexer: Callable[[str], Any],
    make_retriever: Callable[[Any], pt.Transformer],
    overwrite_results: bool,
    encoding_cache: Optional[SparseEncodingCache] = None,
    result_key_extra: Optional[Dict[str, str]] = None,
    run_file_name: Optional[str] = None,
) -> None:
    """
    Runs one index-based retrieval system over every corpus of a dataset -- the core corpus, each subsampled
    corpus size, and the full corpus -- and upserts one results/results.csv row per corpus. For the full corpus it
    also writes the system's TREC run file (repro.runs.run_path, named after script), the input of `repro pool`.

    Besides repro.config.EVAL_METRICS, every row also gets repro.outranking's OUTRANKING_METRICS (Reimers &
    Gurevych (2021)'s Table 3 metric), computed from the same run; a row missing them counts as not yet done.

    Each corpus gets its own index rather than being carved out of the full-corpus index at retrieval time: a
    smaller corpus has genuinely different collection statistics (IDF, average document length), and reproducing an
    experiment on a subsampled corpus means reproducing those too. The cost is one pass over the dataset's
    documents per corpus size, since the ids to keep can only be applied by filtering the document stream.

    Shared by repro.cli.bm25 and repro.cli.splade (sparse Terrier and Lucene indexes) so that they index and evaluate exactly the same corpora;
    they differ only in the callbacks passed in here.

    Args:
        script: The "script" key column of the results.csv rows this writes, e.g. "bm25" -- also the run file
            name (runs/.../<name>.run.gz), unless run_file_name is given.
        run_name: The system's display name in pt.Experiment's output, e.g. "BM25".
        irds_dataset: The ir-datasets id of the dataset to evaluate.
        corpus_subsampling: The corpus subsampling method to use.
        corpora: Which corpora to evaluate -- all, only the subsampled ones, or only the full corpus.
        seed: The random seed used to draw the filler documents of the subsampled corpora.
        pool: The distractor pool for --corpus-subsampling pooled (see repro.pooling).
        index_name: The per-dataset directory the indexes go under, e.g. "bm25_index".
        make_indexer: Builds this system's indexer for a given index path. Its "path" attribute must only
            exist once the index is fully built, and its index() must return the reference make_retriever
            accepts.
        make_retriever: Builds this system's retrieval pipeline for a given index reference.
        overwrite_results: Recompute and overwrite rows already present in results/results.csv.
        encoding_cache: For systems that encode documents before they are indexed (SPLADE): the cache the
            indexer is fed the encoded documents from, so that no document is encoded twice across corpus
            sizes. Indexes the raw {"docno", "text"} documents by default.
        result_key_extra: Further key columns for this system's results.csv rows, e.g. its model name.
        run_file_name: The run file's name (runs/.../<name>.run.gz), if it should differ from `script` --
            e.g. repro.cli.bm25's --mode, where two modes share the same results.csv "script" ("bm25") via
            result_key_extra's "model" but must not overwrite each other's run file. Defaults to `script`.
    """
    plan = plan_corpora(irds_dataset, corpus_subsampling, corpora, seed=seed, pool=pool)

    # Options: "irds:msmarco-passage-v2/dev1", "irds:beir/scifact/test", "irds:msmarco-passage/dev"
    dataset = pt.get_dataset(f"irds:{irds_dataset}")
    topics = dataset.get_topics("text")
    qrels = dataset.get_qrels("relevance")
    relevant = relevant_pairs(qrels)

    for corpus_size in plan.sizes:
        result_key = {
            **(result_key_extra or {}),
            "script": script,
            "dataset": irds_dataset,
            "subsampling": plan.subsampling_label(corpus_size),
            "corpus_size": corpus_size,
        }
        # The full corpus is only done once its run file exists too, so that re-running `--corpora full` for a
        # result computed before run files existed produces the run without needing --overwrite-results.
        full_run_path = run_path(irds_dataset, run_file_name or script, plan.num_docs) \
            if plan.is_full_corpus(corpus_size) else None
        if not overwrite_results and result_exists(result_key, OUTRANKING_METRICS) and (full_run_path is None or os.path.exists(full_run_path)):
            click.echo(
                f"Result for the corpus of size {corpus_size} already exists in {RESULTS_CSV_PATH}, skipping "
                f"(use --overwrite-results to force)."
            )
            continue

        click.echo(f"Evaluating corpus of size {corpus_size}...")
        index_path = os.path.join(
            BULK_STORAGE_PATH, irds_dataset.replace("/", "_"), index_name, plan.corpus_dir(corpus_size)
        )
        indexer = make_indexer(index_path)

        # indexer.path is the index's data.properties file for Terrier (not its directory, which the indexer's
        # own constructor already created) and a completion marker for Lucene, so this is "has this index been
        # built", not "has it been claimed".
        if not os.path.exists(indexer.path):
            if encoding_cache is not None:
                # Encoded up front (for the plan's largest corpus, which covers every smaller one), so that
                # repro.energy measures encoding and indexing as separate phases.
                encoding_cache.encode(plan, {
                    **result_key, "subsampling": plan.subsampling_label(plan.sizes[-1]),
                    "corpus_size": plan.sizes[-1],
                })
            click.echo(f"Indexing corpus into {index_path}...")
            docs = subsampled_corpus_iter(plan, corpus_size) if encoding_cache is None \
                else encoding_cache.corpus_iter(plan, corpus_size)
            with measure(result_key, "index", num_docs=corpus_size):
                index_ref = indexer.index(docs)
        else:
            click.echo(f"Index already exists at {index_path}, skipping indexing")
            index_ref = indexer.path
        persist_index(index_path)

        # Retrieve once, then both write the run and evaluate that same result frame (pt.Experiment accepts result
        # frames in place of systems).
        with measure(result_key, "load"):
            retriever = make_retriever(index_ref)
        with measure(result_key, "query", num_queries=len(topics)):
            run = retriever.transform(topics)
        if full_run_path is not None:
            write_run(full_run_path, run, tag=run_file_name or script)
            click.echo(f"Wrote full-corpus run to {full_run_path}")

        results = pt.Experiment(
            [run],
            topics,
            qrels,
            eval_metrics=EVAL_METRICS,
            names=[run_name],
        )

        click.echo(f"Experiment results for the corpus of size {corpus_size}:\n{results}")
        metrics = results.drop(columns=["name"]).iloc[0].to_dict()
        metrics.update(outranking_metrics(plan, corpus_size, run, relevant))
        save_result(result_key, metrics)
