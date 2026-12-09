import os
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import click
import ir_measures
import numpy as np
import torch
from pyterrier_dr import BiEncoder

from repro import energy
from repro.compression import BinaryQuantization
from repro.compression_registry import CompressionRegistry
from repro.config import EVAL_METRICS
from repro.dataset_utils import FULL_CORPUS_DIR, CorpusPlan, docs_with_positions
from repro.model_wrappers.utils import construct_document
from repro.utils import cos_sim, hamming_distance, write_file_atomic

# Similarity computation and top-k run on the GPU when there is one. The CPU fallback is slow, but lets the
# pipeline be tested end to end on small datasets on machines without one.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Written into an EmbeddingStore once every one of its documents has been encoded.
STORE_COMPLETE_MARKER = "COMPLETE"

# A (corpus_size, dimensionality, quantization) combination: one results.csv row of the dense evaluation.
Config = Tuple[int, int, str]


class EmbeddingStore:
    """
    A chunked on-disk store of document embeddings. Chunk i is corpus_batch_{i}.pt (one float32 row per document)
    plus corpus_batch_{i}.ids (the document ids of those rows, one per line). STORE_COMPLETE_MARKER only exists
    once every document has been written, so a job that died mid-encoding resumes at the first missing chunk
    instead of evaluating a partial corpus.

    Storing the ids next to the embeddings (rather than relying on a sort order) is what lets a store be scanned
    chunk by chunk without ever holding the corpus' document ids or texts in memory.
    """

    def __init__(self, path: str):
        self.path = path

    def _embeddings_path(self, chunk: int) -> str:
        return os.path.join(self.path, f"corpus_batch_{chunk}.pt")

    def _ids_path(self, chunk: int) -> str:
        return os.path.join(self.path, f"corpus_batch_{chunk}.ids")

    @property
    def complete(self) -> bool:
        return os.path.exists(os.path.join(self.path, STORE_COMPLETE_MARKER))

    def has_chunk(self, chunk: int, doc_ids: List[str]) -> bool:
        return os.path.exists(self._embeddings_path(chunk)) and os.path.exists(self._ids_path(chunk)) \
            and self.read_ids(chunk) == doc_ids

    def write_chunk(self, chunk: int, doc_ids: List[str], embeddings: torch.Tensor) -> None:
        os.makedirs(self.path, exist_ok=True)
        # Embeddings first, ids last: has_chunk() only trusts a chunk whose ids file exists.
        for path, write in (
            (self._embeddings_path(chunk), lambda f: torch.save(embeddings, f)),
            (self._ids_path(chunk), lambda f: f.write("".join(f"{doc_id}\n" for doc_id in doc_ids).encode("utf-8"))),
        ):
            write_file_atomic(path, write)

    def mark_complete(self, num_docs: int) -> None:
        os.makedirs(self.path, exist_ok=True)
        with open(os.path.join(self.path, STORE_COMPLETE_MARKER), "w") as f:
            f.write(f"{num_docs}\n")

    def read_ids(self, chunk: int) -> List[str]:
        with open(self._ids_path(chunk), encoding="utf-8") as f:
            return f.read().splitlines()

    def chunks(self) -> Iterator[Tuple[int, torch.Tensor]]:
        """
        Yields (chunk number, embeddings) for every chunk, in order.
        """
        chunk = 0
        while os.path.exists(self._ids_path(chunk)):
            yield chunk, torch.load(self._embeddings_path(chunk), weights_only=False)
            chunk += 1


class _StoreWriter:
    """
    Buffers the documents of one store while the corpus is streamed, and encodes and writes them one chunk at a
    time -- so at most one chunk of document texts per store is ever held in memory.
    """

    def __init__(self, store: EmbeddingStore, model: BiEncoder, chunk_size: int, encode_kwargs: Dict[str, Any]):
        self.store = store
        self.model = model
        self.chunk_size = chunk_size
        self.encode_kwargs = encode_kwargs
        self.doc_ids: List[str] = []
        self.texts: List[str] = []
        self.chunk = 0
        self.num_docs = 0
        # Documents actually encoded here, rather than resumed from an earlier job's chunks.
        self.encoded_docs = 0

    def add(self, doc_id: str, text: str) -> None:
        self.doc_ids.append(doc_id)
        self.texts.append(text)
        if len(self.doc_ids) == self.chunk_size:
            self._flush()

    def _flush(self) -> None:
        if self.doc_ids:
            if self.store.has_chunk(self.chunk, self.doc_ids):
                click.echo(f"Chunk {self.chunk} of {self.store.path} already encoded, skipping")
            else:
                click.echo(f"Encoding chunk {self.chunk} of {self.store.path} ({len(self.doc_ids)} documents)...")
                with torch.no_grad():
                    embeddings = self.model.encode_docs(self.texts, **self.encode_kwargs)
                self.store.write_chunk(self.chunk, self.doc_ids, torch.as_tensor(embeddings).detach().float().cpu())
                self.encoded_docs += len(self.doc_ids)
            self.num_docs += len(self.doc_ids)
            self.chunk += 1
        self.doc_ids, self.texts = [], []

    def close(self) -> None:
        self._flush()
        self.store.mark_complete(self.num_docs)


def _select_stores(plan: CorpusPlan, embed_folder: str) -> List[Tuple[EmbeddingStore, Optional[int]]]:
    """
    Which embedding stores the corpora of a plan are scanned from.

    - The full-corpus store (every document, in docs_iter() order, so a row's number is its docs_iter() position
      and plan.segments says which corpora it belongs to) whenever the plan includes the full corpus, or an
      earlier run already completed it. Every subsampled corpus is then evaluated from it too, without encoding
      anything twice -- for every strategy, pool and seed.
    - Otherwise (--corpora subsampled, no full-corpus store yet) one store per corpus, holding only the
      documents that corpus adds on top of the next-smaller one, under its CorpusPlan.corpus_dir().

    Returns:
        (store, segment) pairs, in scan order. segment is None for the full-corpus store, otherwise the index (into
        plan.sizes) of the corpus the store's documents first belong to.
    """
    full_store = EmbeddingStore(os.path.join(embed_folder, FULL_CORPUS_DIR, str(plan.num_docs)))
    if full_store.complete or plan.is_full_corpus(plan.sizes[-1]):
        return [(full_store, None)]
    return [
        (EmbeddingStore(os.path.join(embed_folder, plan.corpus_dir(corpus_size))), segment)
        for segment, corpus_size in enumerate(plan.sizes)
    ]


def _encode_stores(
    plan: CorpusPlan,
    stores: List[Tuple[EmbeddingStore, Optional[int]]],
    model: BiEncoder,
    chunk_size: int,
    encode_kwargs: Dict[str, Any],
    energy_key: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Encodes every incomplete store in a single pass over the corpus, routing each document to the store it belongs
    to. Chunks a previous, interrupted run already wrote are verified by their ids and not encoded again. If
    energy_key is given, this pass is measured as repro.energy's "encode" phase.
    """
    writers = {segment: _StoreWriter(store, model, chunk_size, encode_kwargs) for store, segment in stores
               if not store.complete}
    if not writers:
        click.echo("All document embeddings already encoded")
        return

    with energy.measure(energy_key, "encode") as counts:
        for position, doc_id, fields in docs_with_positions(plan.dataset_name):
            segment = None if None in writers else int(plan.segments[position])
            writer = writers.get(segment)
            if writer is not None:
                writer.add(doc_id, construct_document(fields))
        for writer in writers.values():
            writer.close()
        counts["num_docs"] = sum(writer.num_docs for writer in writers.values())
        counts["docs_encoded"] = sum(writer.encoded_docs for writer in writers.values())


def _encode_queries(model: BiEncoder, queries: Dict[str, str], embed_folder: str,
                    encode_kwargs: Dict[str, Any], cache: bool = True) -> Tuple[torch.Tensor, bool]:
    """
    Encodes the queries, or loads them from embed_folder if encoded before for exactly the same query ids.
    Queries don't depend on the corpus, so they are shared by all corpora and strategies. cache=False always
    encodes them and leaves embed_folder alone (`repro energy-bench`, which measures the query encoder's cost).

    Returns:
        The query embeddings, and whether they were encoded now (False: loaded from embed_folder).
    """
    ids_path = os.path.join(embed_folder, "queries.ids")
    embeddings_path = os.path.join(embed_folder, "queries.pt")
    query_ids = list(queries)
    if not cache:
        with torch.no_grad():
            embeddings = model.encode_queries([queries[qid] for qid in query_ids], **encode_kwargs)
        return torch.as_tensor(embeddings).detach().float().cpu(), True
    if os.path.exists(ids_path) and os.path.exists(embeddings_path):
        with open(ids_path, encoding="utf-8") as f:
            if f.read().splitlines() == query_ids:
                click.echo(f"Loaded query embeddings from {embeddings_path}")
                return torch.load(embeddings_path, weights_only=False), False

    with torch.no_grad():
        embeddings = torch.as_tensor(model.encode_queries([queries[qid] for qid in query_ids], **encode_kwargs))
    embeddings = embeddings.detach().float().cpu()
    os.makedirs(embed_folder, exist_ok=True)
    torch.save(embeddings, embeddings_path)
    with open(ids_path, "w", encoding="utf-8") as f:
        f.write("".join(f"{qid}\n" for qid in query_ids))
    return embeddings, True


def _merge_top_k(heap: Optional[Tuple[torch.Tensor, torch.Tensor]], scores: torch.Tensor, rows: torch.Tensor,
                 top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if heap is not None:
        scores = torch.cat((heap[0], scores), dim=1)
        rows = torch.cat((heap[1], rows), dim=1)
    top_scores, top_idx = torch.topk(scores, min(top_k, scores.shape[1]), dim=1, largest=True)
    return top_scores, torch.gather(rows, 1, top_idx)


def search(
    model: BiEncoder,
    plan: CorpusPlan,
    queries: Dict[str, str],
    configs: Set[Config],
    embed_folder: str,
    top_k: int,
    chunk_size: int,
    encode_kwargs: Dict[str, Any] = {},
    energy_key: Optional[Dict[str, Any]] = None,
    reuse_query_embeddings: bool = True,
) -> Iterator[Tuple[Config, Dict[str, List[Tuple[str, float]]]]]:
    """
    Exhaustive dense retrieval of the top-k documents per query, for every requested (corpus size, embedding
    dimensionality, quantization) combination, in a single scan over the stored document embeddings.

    Nothing here grows with the corpus size: documents are streamed and encoded one chunk at a time (_encode_stores),
    and the scan loads one chunk of embeddings at a time. What is kept across chunks is one running top-k list per
    combination -- queries x top_k (score, row number) pairs -- plus, per chunk, which of its rows belong to which
    corpus. Every document is scored exactly once per combination and enters a corpus' top-k list at most once:
    a row is only ever offered to the lists of the corpora it belongs to (plan.segments), so no corpus can see a
    document twice. Document ids are only looked up at the very end, for the rows that made it into a list.

    Args:
        model: The embedding model.
        plan: Which documents make up each corpus.
        queries: Query id -> text.
        configs: The (corpus_size, dimensionality, quantization) combinations to retrieve for.
        embed_folder: Where the query embeddings and the embedding stores of this (model, dataset) live.
        top_k: How many documents to retrieve per query.
        chunk_size: How many documents one embedding store chunk holds.
        encode_kwargs: Passed on to the model's encode functions.
        energy_key: If given, repro.energy measures the document encoding ("encode" phase, keyed to the plan's
            largest corpus, which the stores together make up) and the query encoding plus the scan ("query"
            phase) under these key columns (script, model, dataset). The scan serves every config at once, so
            the "query" row is keyed to the largest corpus scanned, and only carries a dimensionality/quantization
            if every config shares it -- restrict the configs (repro.cli.dense's --dimensionalities and
            --quantizations) to measure a single one.
        reuse_query_embeddings: Load the query embeddings from embed_folder if they were encoded before (the
            default). False always encodes them and leaves embed_folder alone (see _encode_queries).

    Yields:
        One (config, {query id: [(doc id, score), ...] in descending score order}) per requested combination.
    """
    compression_methods = CompressionRegistry.get_compression_methods()
    corpus_indices = sorted({plan.corpus_index(corpus_size) for corpus_size, _, _ in configs})
    dimensionalities = sorted({dim for _, dim, _ in configs}, reverse=True)
    quantizations = [name for name in compression_methods if any(name == quant for _, _, quant in configs)]

    encode_key = query_key = None
    if energy_key is not None:
        largest = max(corpus_size for corpus_size, _, _ in configs)
        encode_key = {**energy_key, "subsampling": plan.subsampling_label(plan.sizes[-1]),
                      "corpus_size": plan.sizes[-1]}
        dims = {dim for _, dim, _ in configs}
        quants = {quant for _, _, quant in configs}
        query_key = {**energy_key, "subsampling": plan.subsampling_label(largest), "corpus_size": largest,
                     "dimensionality": dims.pop() if len(dims) == 1 else "",
                     "quantization": quants.pop() if len(quants) == 1 else ""}

    stores = _select_stores(plan, embed_folder)
    _encode_stores(plan, stores, model, chunk_size, encode_kwargs, encode_key)
    query_ids = list(queries)

    with energy.measure(query_key, "query", num_queries=len(query_ids), configs=len(configs)) as counts:
        query_embeddings, encoded = _encode_queries(model, queries, embed_folder, encode_kwargs,
                                                    cache=reuse_query_embeddings)
        query_embeddings = query_embeddings.to(DEVICE)
        # Loaded from embed_folder rather than encoded: the query phase then lacks the query encoder's cost.
        counts["queries_encoded"] = len(query_ids) if encoded else 0

        heaps: Dict[Config, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {config: None for config in configs}
        chunk_offsets: List[Tuple[EmbeddingStore, int, int, int]] = []  # (store, chunk, first row, number of rows)
        row_offset = 0

        for store, segment in stores:
            for chunk, embeddings in store.chunks():
                num_rows = len(embeddings)
                click.echo(f"Scoring chunk {chunk} of {store.path} ({num_rows} documents)...")
                if segment is None:
                    segments = np.zeros(num_rows, dtype=np.int8) if plan.segments is None \
                        else plan.segments[row_offset:row_offset + num_rows]
                else:
                    segments = np.full(num_rows, segment, dtype=np.int8)

                # Per corpus: None if none of this chunk's rows are in it, "all" if all are, else the row indices.
                selections = {}
                for corpus_index in corpus_indices:
                    in_corpus = segments <= corpus_index
                    if in_corpus.all():
                        selections[corpus_index] = "all"
                    elif in_corpus.any():
                        selections[corpus_index] = torch.from_numpy(np.flatnonzero(in_corpus)).to(DEVICE)
                if not selections:
                    chunk_offsets.append((store, chunk, row_offset, num_rows))
                    row_offset += num_rows
                    continue

                embeddings = embeddings.to(DEVICE)
                for quantization in quantizations:
                    compression = compression_methods[quantization]
                    # Both compressions work per dimension, so compressing at the largest dimensionality once and
                    # truncating afterwards is the same as compressing every truncation separately.
                    corpus_compressed = compression.compress(embeddings[:, :dimensionalities[0]])
                    queries_compressed = compression.compress(query_embeddings[:, :dimensionalities[0]])
                    for dim in dimensionalities:
                        wanted = [c for c in corpus_indices if (plan.sizes[c], dim, quantization) in configs]
                        if not any(c in selections for c in wanted):
                            continue
                        # Cosine similarity for float embeddings, (negative) Hamming distance for binarized ones --
                        # higher is more similar either way.
                        similarity = hamming_distance if isinstance(compression, BinaryQuantization) else cos_sim
                        scores = similarity(queries_compressed[:, :dim], corpus_compressed[:, :dim])
                        assert not torch.isnan(scores).any()
                        for corpus_index in wanted:
                            selection = selections.get(corpus_index)
                            if selection is None:
                                continue
                            corpus_scores = scores if isinstance(selection, str) else scores.index_select(1, selection)
                            top_scores, top_idx = torch.topk(corpus_scores, min(top_k, corpus_scores.shape[1]), dim=1)
                            rows = (top_idx if isinstance(selection, str) else selection[top_idx]) + row_offset
                            config = (plan.sizes[corpus_index], dim, quantization)
                            heaps[config] = _merge_top_k(heaps[config], top_scores, rows, top_k)

                chunk_offsets.append((store, chunk, row_offset, num_rows))
                row_offset += num_rows

        # Resolve row numbers to document ids, reading only the ids files of chunks that contribute a row.
        needed_rows = np.array([], dtype=np.int64)
        for heap in heaps.values():
            if heap is not None:
                needed_rows = np.union1d(needed_rows, np.unique(heap[1].cpu().numpy()))
        row_doc_ids = np.empty(len(needed_rows), dtype=object)
        for store, chunk, first_row, num_rows in chunk_offsets:
            lo, hi = np.searchsorted(needed_rows, [first_row, first_row + num_rows])
            if lo < hi:
                ids = store.read_ids(chunk)
                row_doc_ids[lo:hi] = [ids[row - first_row] for row in needed_rows[lo:hi]]

    for config in sorted(configs):
        heap = heaps.pop(config)
        results: Dict[str, List[Tuple[str, float]]] = {qid: [] for qid in query_ids}
        if heap is not None:
            scores = heap[0].cpu().numpy()
            doc_ids = row_doc_ids[np.searchsorted(needed_rows, heap[1].cpu().numpy())]
            for q, qid in enumerate(query_ids):
                results[qid] = list(zip(doc_ids[q].tolist(), scores[q].tolist()))
        yield config, results


def compute_metrics(qrels: Dict[str, Dict[str, int]],
                    results: Dict[str, List[Tuple[str, float]]]) -> Dict[str, float]:
    """
    Calculates repro.config.EVAL_METRICS for the given results -- the same measures, computed the same way
    (ir_measures.calc_aggregate, which pt.Experiment also uses under the hood), as repro.sparse_utils'
    bm25/splade path, so results.csv columns line up across every script.

    Args:
        qrels: The qrels, keyed by query id and document id, with graded relevance.
        results: The retrieval results per query, as (doc id, score) pairs.

    Returns:
        Metric name (e.g. "nDCG@10") -> value.
    """
    run = {qid: dict(hits) for qid, hits in results.items()}
    return {str(measure): value for measure, value in ir_measures.calc_aggregate(EVAL_METRICS, qrels, run).items()}
