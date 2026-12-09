import os
from typing import Any, Optional, Tuple

import click
import pyterrier as pt
import pyterrier_splade

from repro.cli.options import corpus_options
from repro.config import EMBED_FOLDER
from repro.dataset_utils import Corpora, resolve_corpus_subsampling
from repro.model_wrappers.utils import gpu_batch_size
from repro.results_csv import RESULTS_CSV_PATH
from repro.sparse_encoding_cache import SparseEncodingCache
from repro.sparse_utils import evaluate_corpora
from repro.utils import indexing_threads

# The current best-performing SPLADE checkpoint (Lassance et al., "SPLADE-v3", 2024): statistically
# significantly stronger than both BM25 and earlier SPLADE++ variants on BEIR.
SPLADE_MODEL = "naver/splade-v3"
# The per-dataset directory SPLADE's Terrier indexes go under (see repro.sparse_utils.evaluate_corpora).
SPLADE_INDEX_NAME = "splade_index"


@click.command()
@click.argument("irds_dataset", type=str)
@corpus_options
@click.option("--overwrite-results", is_flag=True, default=False,
              help=f"Recompute and overwrite these results in {RESULTS_CSV_PATH} even if they're already there.")
def splade(irds_dataset: str, corpus_subsampling: Optional[str], pool: Optional[str], corpora: str, seed: int,
           overwrite_results: bool):
    """
    Run the SPLADE model.
    """
    click.echo(f"Running SPLADE model on dataset: {irds_dataset}")

    model, doc_encoder = load_splade()
    # Every document is encoded once and cached under embed/, next to the dense embeddings, rather than again
    # for every corpus size that gets its own index. Delete this folder if the model, max length, precision
    # (fp16, see load_splade) or scale of the doc encoder changes: the cache doesn't check.
    encoding_cache = SparseEncodingCache(
        doc_encoder, os.path.join(EMBED_FOLDER, SPLADE_MODEL.split("/")[-1], irds_dataset.replace("/", "_"))
    )

    evaluate_corpora(
        script="splade",
        run_name="SPLADE",
        irds_dataset=irds_dataset,
        corpus_subsampling=resolve_corpus_subsampling(irds_dataset, corpus_subsampling),
        corpora=Corpora(corpora),
        seed=seed,
        pool=pool,
        index_name=SPLADE_INDEX_NAME,
        make_indexer=splade_indexer,
        encoding_cache=encoding_cache,
        make_retriever=lambda index_ref: splade_retriever(model, index_ref),
        overwrite_results=overwrite_results,
        result_key_extra={"model": SPLADE_MODEL},
    )

    click.echo("Done")


def load_splade() -> Tuple[pyterrier_splade.Splade, pt.Transformer]:
    """
    The SPLADE model and its document encoder, as splade() uses them -- shared with `repro energy-bench`.
    """
    model = pyterrier_splade.Splade(SPLADE_MODEL)
    if model.device.type == "cuda":
        # fp16 roughly doubles throughput on A100 tensor cores for this MLM forward pass, with negligible
        # effect on SPLADE's (int-rounded, scale=100) term weights and thus the ranking metrics.
        model.model.half()
    # Default batch_size=100 leaves the GPU underused on a corpus this size; bump it well past that, scaled by
    # actual GPU memory (512 was tuned for an 80 GiB A100-SXM -- see gpu_batch_size) so it doesn't OOM on a
    # smaller GPU or stay needlessly small on a bigger one.
    return model, model.doc_encoder(batch_size=gpu_batch_size(512))


def splade_indexer(index_path: str) -> pt.terrier.IterDictIndexer:
    # SPLADE produces a sparse bag of (BERT WordPiece token -> weight) per document rather than free text,
    # so this is a real sparse inverted index (like bm25.py's), not the dense embedding +
    # truncation/quantization pipeline used by dense.py -- pretokenised=True makes Terrier index the
    # "toks" dict (which the encoding cache feeds it) verbatim (Terrier also disables its own stemmer/stopwords
    # for pretokenised indices, since SPLADE's tokens are already final).
    # threads=1 by default leaves the --cpus-per-task=16 the job was allocated idle during indexing
    # (encoding is what uses them, via the HF tokenizer) -- see indexing_threads().
    return pt.terrier.IterDictIndexer(index_path, meta=["docno"], pretokenised=True, threads=indexing_threads())


def splade_retriever(model: pyterrier_splade.Splade, index_ref: Any) -> pt.Transformer:
    # wmodel="Tf" sums the already-learned SPLADE term weights (query weight * indexed document weight)
    # rather than applying a classical weighting model on top of them.
    # memory=["meta"] loads the forward docno lookup (data.meta.zdata + data.meta.idx) into the JVM heap
    # (index.meta.{data,index}-source=fileinmem, for this process only -- data.properties on disk is left
    # alone) instead of Terrier reading it from disk for every retrieved document (Terrier's "SLOW" warning). Not the 150-210 GB data.meta-0.fsomapfile reverse lookup, which retrieval never
    # touches. Terrier's indexer already writes fileinmem itself for small indexes, so in practice this only
    # changes the >=10M-doc ones. This needs heap: ~4.7 GiB for a 100M random-noise index and ~7 GiB for msmarco-passage-v2's
    # 138M, on top of the document index Terrier always holds in memory (1.7/2.35 GB there) -- more than the
    # JVM's default heap (1/4 of --mem) at splade.sbatch's --mem=31G, hence slurm/config.sh's --mem=64G for
    # those datasets.
    return model.query_encoder() >> pt.terrier.Retriever(pt.IndexFactory.of(index_ref, memory=["meta"]), wmodel="Tf")
