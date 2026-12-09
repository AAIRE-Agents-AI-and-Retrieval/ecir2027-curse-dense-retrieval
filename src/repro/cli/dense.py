import os
import time
from typing import List, Optional, Tuple

import click
from pyterrier_dr import BiEncoder

from repro.cli.options import corpus_options
from repro.compression_registry import CompressionRegistry
from repro.config import CORPUS_CHUNK_SIZE, DIMENSIONALITIES, EMBED_FOLDER, RUN_DEPTH
from repro.dataset_utils import (
    Corpora,
    CorpusSubsampling,
    load_queries_and_qrels,
    plan_corpora,
    resolve_corpus_subsampling,
)
from repro.eval_utils import compute_metrics, search
from repro.model_wrappers import (
    SBERTWrapper,
    JinaV5Wrapper,
    EmbeddingGemmaWrapper,
)
from repro.outranking import OUTRANKING_METRICS, outranking_metrics, relevant_pairs_from_dict
from repro.results_csv import RESULTS_CSV_PATH, result_exists, save_result
from repro.runs import run_from_results, run_path, write_run

# The quantization of the full-corpus run file: the uncompressed embeddings (at full dimensionality).
RUN_QUANTIZATION = "none"


def get_model_wrapper(model_name: str) -> Tuple[BiEncoder, int]:
    """
    Attempts to return the model wrapper used to create embeddings to be evaluated and quantized. If the given model is
    unsupported, an error is thrown instead.

    Args:
        model_name: The model to use.

    Returns:
        The model wrapper, if implemented.
    """
    if model_name == "sbert":
        return SBERTWrapper(), 768
    elif model_name == "jinav5":
        return JinaV5Wrapper(), 768
    elif model_name == "gemma":
        return EmbeddingGemmaWrapper(), 768
    else:
        raise NotImplementedError(f"Model {model_name} not supported!")


def run_name(model: str) -> str:
    """
    The run name of a dense model's full-corpus run file, e.g. "dense-sbert" -- what `repro pool --system` expects.
    """
    return f"dense-{model}"


@click.command()
@click.argument("model", type=str)
@click.argument("dataset", type=str)
@corpus_options
@click.option("--dimensionalities", default=None,
              help="Only evaluate these embedding dimensionalities (comma-separated) instead of every one in "
                   "repro.config.DIMENSIONALITIES -- e.g. to measure a single config's query-time energy (see "
                   "README.md, \"Measuring energy\").")
@click.option("--quantizations", default=None,
              help="Only evaluate these quantizations (comma-separated, e.g. \"none\") instead of every registered "
                   "one (repro.compression_registry).")
@click.option("--overwrite-results", is_flag=True, default=False,
              help=f"Recompute and overwrite results already present in {RESULTS_CSV_PATH}.")
def dense(model: str, dataset: str, corpus_subsampling: Optional[str], pool: Optional[str], corpora: str, seed: int,
          dimensionalities: Optional[str], quantizations: Optional[str], overwrite_results: bool):
    """
    Evaluates the dense retrieval performance for the given dataset using different quantization methods.

    Writes one results.csv row per (corpus, dimensionality, quantization), and a TREC run file for the full corpus
    at full dimensionality without quantization (the input of `repro pool`).
    """
    embed_model, max_dim = get_model_wrapper(model)
    click.echo(f"Loaded model: {embed_model.name}")
    if model not in DIMENSIONALITIES:
        raise NotImplementedError(f"No DIMENSIONALITIES configured for model {model}!")
    evaluate_dense(embed_model, model, max_dim, dataset, resolve_corpus_subsampling(dataset, corpus_subsampling), pool,
                   Corpora(corpora), seed, overwrite_results,
                   dimensionalities=[int(d) for d in dimensionalities.split(",")] if dimensionalities else None,
                   quantizations=quantizations.split(",") if quantizations else None)


def evaluate_dense(
    embed_model: BiEncoder,
    model: str,
    max_dim: int,
    dataset: str,
    corpus_subsampling: CorpusSubsampling,
    pool: Optional[str],
    corpora: Corpora,
    seed: int,
    overwrite_results: bool,
    dimensionalities: Optional[List[int]] = None,
    quantizations: Optional[List[str]] = None,
) -> None:
    """
    The body of the dense command, taking the embedding model as an argument (see dense() for the rest).
    dimensionalities/quantizations restrict the evaluated configs (default: every one).
    """
    all_dimensionalities = DIMENSIONALITIES[model]
    CompressionRegistry.add_compressions()
    all_quantizations = list(CompressionRegistry.get_compression_methods())
    for name, wanted, available in (("dimensionalities", dimensionalities, all_dimensionalities),
                                    ("quantizations", quantizations, all_quantizations)):
        unknown = set(wanted or []) - set(available)
        if unknown:
            raise click.UsageError(f"Unknown {name} {sorted(unknown)}, expected some of {available}.")
    dimensionalities = dimensionalities or all_dimensionalities
    quantizations = quantizations or all_quantizations

    click.echo(f"Starting evaluation on dataset {dataset}")
    plan = plan_corpora(dataset, corpus_subsampling, corpora, seed=seed, pool=pool)
    queries, qrels = load_queries_and_qrels(dataset)
    relevant = relevant_pairs_from_dict(qrels)

    def result_key(corpus_size: int, dim: int, quantization: str):
        return {
            "script": "dense",
            "model": model,
            "dataset": dataset,
            "subsampling": plan.subsampling_label(corpus_size),
            "corpus_size": corpus_size,
            "dimensionality": dim,
            "quantization": quantization,
        }

    # Only retrieve for what's missing: rows not yet in results.csv (or lacking repro.outranking's metrics,
    # added after many rows were already written), plus the full-corpus run file.
    configs = {
        (corpus_size, dim, quantization)
        for corpus_size in plan.sizes
        for dim in dimensionalities
        for quantization in quantizations
        if overwrite_results or not result_exists(result_key(corpus_size, dim, quantization), OUTRANKING_METRICS)
    }
    run_config = (plan.num_docs, max(all_dimensionalities), RUN_QUANTIZATION)
    path = run_path(dataset, run_name(model), plan.num_docs)
    if plan.is_full_corpus(plan.sizes[-1]) and (overwrite_results or not os.path.exists(path)) \
            and run_config[1] in dimensionalities and run_config[2] in quantizations:
        configs.add(run_config)
    if not configs:
        click.echo(f"All results already exist in {RESULTS_CSV_PATH} (use --overwrite-results to force).")
        return

    embed_folder = os.path.join(EMBED_FOLDER, model, dataset.replace("/", "_"))
    start = time.time()
    energy_key = {"script": "dense", "model": model, "dataset": dataset}
    for config, results in search(embed_model, plan, queries, configs, embed_folder, RUN_DEPTH, CORPUS_CHUNK_SIZE,
                                  energy_key=energy_key):
        corpus_size, dim, quantization = config
        key = result_key(corpus_size, dim, quantization)
        if overwrite_results or not result_exists(key, OUTRANKING_METRICS):
            metrics = compute_metrics(qrels, results)
            metrics.update(outranking_metrics(plan, corpus_size, run_from_results(results), relevant))
            click.echo(f"Corpus {corpus_size}, dimensionality {dim}, quantization {quantization}: "
                       f"nDCG@10 {metrics['nDCG@10']}")
            save_result(key, metrics)
        if config == run_config:
            write_run(path, run_from_results(results), tag=run_name(model))
            click.echo(f"Wrote full-corpus run to {path}")
    click.echo(f"Time taken: {time.time() - start:.2f} seconds")
