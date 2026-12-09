import os
import tempfile
from typing import Any, Callable, Optional, Tuple

import click
import pyterrier as pt

from repro.cli.options import corpus_options
from repro.dataset_utils import Corpora, resolve_corpus_subsampling
from repro.lucene_bm25 import (
    ELASTICSEARCH_B,
    ELASTICSEARCH_K1,
    LuceneBM25Retriever,
    LuceneIndexer,
    add_lucene_to_classpath,
)
from repro.results_csv import RESULTS_CSV_PATH
from repro.sparse_utils import evaluate_corpora
from repro.utils import indexing_threads

# Lucene's EnglishAnalyzer default stopword list, i.e. what Anserini/Pyserini use, in place of Terrier's own
# much larger default stopword list -- Terrier's larger list strips common words (e.g. "about") that Anserini
# keeps, which otherwise makes BM25 results diverge from published Anserini/Pyserini-based baselines. Porter
# stemming (Terrier's default) is left as-is since it already matches Lucene's EnglishAnalyzer default.
LUCENE_ENGLISH_STOPWORDS = [
    "a", "an", "and", "are", "as", "at", "be", "but", "by",
    "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such",
    "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with",
]

# Anserini/Pyserini's commonly cited default BM25 parameters, vs. Terrier's own defaults (k_1=1.2, b=0.75).
ANSERINI_BM25_CONTROLS = {"bm25.k_1": "0.9", "bm25.b": "0.4"}

# --mode's choices and default -- see BM25_MODE_CONTROLS below. "terrier-anserini" is Terrier (not Anserini) with
# Anserini's default k1/b -- contrast ELASTICSEARCH_MODE below, which really is Lucene. Its full-corpus run file
# keeps the plain name "bm25" (see run_file_name below): that's the system name the pools (repro.pooling) were
# built from.
BM25_MODE_CONTROLS = {"terrier-anserini": ANSERINI_BM25_CONTROLS}
DEFAULT_BM25_MODE = "terrier-anserini"

# Not a Terrier mode at all: BM25 exactly as a default Elasticsearch index computes it, via Lucene itself
# (repro.lucene_bm25) -- Elasticsearch's "standard" analyzer (no stopwords, no stemming, 255-character token
# limit), Lucene's BM25 IDF and length norms, k1=1.2, b=0.75. The faithful reproduction of the paper's BM25.
ELASTICSEARCH_MODE = "elasticsearch"
BM25_MODES = list(BM25_MODE_CONTROLS) + [ELASTICSEARCH_MODE]

# Lucene indexes differ from Terrier's (different analyzer), so they get their own subdirectory -- inside
# bm25_index/ rather than beside it, so slurm/env.sh's staging of bm25_index/ to node-local scratch covers them too.
# Can't collide with Terrier's own corpus directories there ("full", "<strategy>_seed<seed>").
ELASTICSEARCH_INDEX_NAME = os.path.join("bm25_index", ELASTICSEARCH_MODE)


def bm25_index_components(mode: str) -> Tuple[str, Callable[[str], Any], Callable[[Any], pt.Transformer]]:
    """
    How a --mode indexes and retrieves: (index_name, make_indexer, make_retriever), as
    repro.sparse_utils.evaluate_corpora takes them -- shared with `repro energy-bench`, so that it measures exactly
    the index bm25() builds. Sets up what the mode needs first (Lucene on the classpath, Terrier's stopword list),
    so call it before anything else starts PyTerrier's JVM.
    """
    if mode == ELASTICSEARCH_MODE:
        # Before anything below starts PyTerrier's JVM, whose classpath is fixed from then on.
        add_lucene_to_classpath()
        return (
            ELASTICSEARCH_INDEX_NAME,
            lambda index_path: LuceneIndexer(index_path, k1=ELASTICSEARCH_K1, b=ELASTICSEARCH_B),
            lambda index_ref: LuceneBM25Retriever(index_ref, k1=ELASTICSEARCH_K1, b=ELASTICSEARCH_B),
        )

    # Applies to both indexing and retrieval (Terrier reads this property whenever it builds a term pipeline),
    # so this must be set before any indexer/retriever is constructed.
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as stopword_file:
        stopword_file.write("\n".join(LUCENE_ENGLISH_STOPWORDS))
    pt.terrier.set_property("stopwords.filename", stopword_file.name)

    controls = BM25_MODE_CONTROLS[mode]
    # k1/b are retrieval-time-only parameters: the Terrier index itself doesn't depend on them.
    return (
        "bm25_index",
        # threads=1 by default leaves the --cpus-per-task=16 the job was allocated idle during indexing -- see
        # indexing_threads().
        lambda index_path: pt.terrier.IterDictIndexer(
            index_path,
            fields=["text"],
            meta=["docno"],
            threads=indexing_threads(),
        ),
        # pt.rewrite.tokenise() is required since PyTerrier 1.0: raw query text is no longer auto-tokenised
        # before reaching the Terrier retriever, so untokenised punctuation (e.g. a colon) gets parsed as
        # query-language syntax such as a field restriction, breaking retrieval for that one query.
        lambda index_ref: pt.rewrite.tokenise() >> pt.terrier.Retriever(
            index_ref, wmodel="BM25", controls=controls
        ),
    )


@click.command()
@click.argument("irds_dataset", type=str)
@corpus_options
@click.option(
    "--mode",
    type=click.Choice(BM25_MODES),
    default=DEFAULT_BM25_MODE,
    show_default=True,
    help="Which BM25 to run: \"terrier-anserini\" (Terrier with Anserini/Pyserini's k1=0.9, b=0.4, the "
    "paper's BM25 (Terrier)) or "
    "\"elasticsearch\" (Lucene itself, configured exactly like a default Elasticsearch index -- standard "
    "analyzer without stopwords or stemming, Lucene's BM25 with k1=1.2, b=0.75 -- the faithful reproduction of "
    "the original paper's BM25). The Terrier mode uses Lucene's English stopword list and Porter stemming. "
    "Recorded in results.csv's \"model\" column, the same way repro.cli.splade records its model name there.",
)
@click.option("--overwrite-results", is_flag=True, default=False,
              help=f"Recompute and overwrite these results in {RESULTS_CSV_PATH} even if they're already there.")
def bm25(irds_dataset: str, corpus_subsampling: Optional[str], pool: Optional[str], corpora: str, seed: int, mode: str,
         overwrite_results: bool):
    """
    Run the BM25 model.
    """
    click.echo(f"Running BM25 model on dataset: {irds_dataset} (mode: {mode})")

    index_name, make_indexer, make_retriever = bm25_index_components(mode)
    evaluate_corpora(
        script="bm25",
        run_name="BM25",
        irds_dataset=irds_dataset,
        corpus_subsampling=resolve_corpus_subsampling(irds_dataset, corpus_subsampling),
        corpora=Corpora(corpora),
        seed=seed,
        pool=pool,
        index_name=index_name,
        make_indexer=make_indexer,
        make_retriever=make_retriever,
        overwrite_results=overwrite_results,
        result_key_extra={"model": mode},
        # Only the run file needs to differ per mode, so a second mode's run never overwrites the first's:
        # "bm25" for the default mode (the name the existing pools were built from), "bm25-<mode>" otherwise.
        run_file_name="bm25" if mode == DEFAULT_BM25_MODE else f"bm25-{mode}",
    )

    click.echo("Done")
