import os
import pickle
from typing import Any, Dict, Iterator, List, Optional, Tuple

import click
import pandas as pd
import pyterrier as pt

from repro.config import CORPUS_CHUNK_SIZE
from repro.dataset_utils import FULL_CORPUS_DIR, CorpusPlan, docs_with_positions
from repro.energy import measure
from repro.model_wrappers.utils import construct_document
from repro.utils import write_file_atomic

# Written into a SparseEncodingStore once every one of its documents has been encoded.
STORE_COMPLETE_MARKER = "COMPLETE"


class SparseEncodingStore:
    """
    A chunked on-disk store of learned-sparse document encodings (SPLADE's term -> weight dicts). Chunk i is
    corpus_batch_{i}.toks (a pickled list with one dict per document) plus corpus_batch_{i}.ids (the document ids
    of those dicts, one per line). The counterpart of repro.eval_utils.EmbeddingStore for sparse encodings:
    STORE_COMPLETE_MARKER only exists once every document has been written, so a job that died mid-encoding
    resumes at the first missing chunk.
    """

    def __init__(self, path: str):
        self.path = path

    def _toks_path(self, chunk: int) -> str:
        return os.path.join(self.path, f"corpus_batch_{chunk}.toks")

    def _ids_path(self, chunk: int) -> str:
        return os.path.join(self.path, f"corpus_batch_{chunk}.ids")

    @property
    def complete(self) -> bool:
        return os.path.exists(os.path.join(self.path, STORE_COMPLETE_MARKER))

    def has_chunk(self, chunk: int, doc_ids: List[str]) -> bool:
        return os.path.exists(self._toks_path(chunk)) and os.path.exists(self._ids_path(chunk)) \
            and self.read_ids(chunk) == doc_ids

    def write_chunk(self, chunk: int, doc_ids: List[str], toks: List[Dict[str, int]]) -> None:
        os.makedirs(self.path, exist_ok=True)
        # Encodings first, ids last: has_chunk() only trusts a chunk whose ids file exists.
        for path, write in (
            (self._toks_path(chunk), lambda f: pickle.dump(toks, f, protocol=pickle.HIGHEST_PROTOCOL)),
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

    def chunks(self) -> Iterator[Tuple[List[str], List[Dict[str, int]]]]:
        """
        Yields (document ids, encodings) for every chunk, in order.
        """
        chunk = 0
        while os.path.exists(self._ids_path(chunk)):
            with open(self._toks_path(chunk), "rb") as f:
                yield self.read_ids(chunk), pickle.load(f)
            chunk += 1


class _StoreWriter:
    """
    Buffers the documents of one store while the corpus is streamed, and encodes and writes them one chunk at a
    time -- so at most one chunk of document texts per store is ever held in memory.
    """

    def __init__(self, store: SparseEncodingStore, doc_encoder: pt.Transformer, chunk_size: int):
        self.store = store
        self.doc_encoder = doc_encoder
        self.chunk_size = chunk_size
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
                encoded = self.doc_encoder.transform(pd.DataFrame({"docno": self.doc_ids, "text": self.texts}))
                self.store.write_chunk(self.chunk, self.doc_ids, encoded["toks"].tolist())
                self.encoded_docs += len(self.doc_ids)
            self.num_docs += len(self.doc_ids)
            self.chunk += 1
        self.doc_ids, self.texts = [], []

    def close(self) -> None:
        self._flush()
        self.store.mark_complete(self.num_docs)


class SparseEncodingCache:
    """
    Encodes each document of a dataset at most once, so that the (expensive) forward pass over the corpus isn't
    repeated for every corpus size that gets its own index -- see repro.sparse_utils.evaluate_corpora. The
    encodings are cached on disk in chunks, so a job that hits its time limit resumes where it stopped instead of
    starting over.

    Same layout as the dense embeddings (repro.eval_utils): whenever the plan includes the full corpus, or an
    earlier run already completed it, every document is encoded once into <folder>/full/<num_docs>/, in
    docs_iter() order, and every subsampled corpus -- of every strategy, pool and seed -- is indexed from that.
    Only `--corpora subsampled` without a completed full-corpus store encodes per corpus instead, under
    <folder>/<CorpusPlan.corpus_dir()>/, each holding only the documents that corpus adds on top of the
    next-smaller one.

    Delete the cache folder if the encoder changes (model, max length, precision or scale): nothing here checks.
    """

    def __init__(self, doc_encoder: pt.Transformer, folder: str, chunk_size: int = CORPUS_CHUNK_SIZE):
        """
        Args:
            doc_encoder: Maps a frame with "docno" and "text" columns to one with an added "toks" column (a
                term -> weight dict per document), e.g. pyterrier_splade.Splade.doc_encoder().
            folder: Where the encodings go, e.g. embed/<model>/<dataset>/.
            chunk_size: How many documents one store chunk holds.
        """
        self.doc_encoder = doc_encoder
        self.folder = folder
        self.chunk_size = chunk_size

    def _select_stores(self, plan: CorpusPlan) -> List[Tuple[SparseEncodingStore, Optional[int]]]:
        """
        Returns (store, segment) pairs in scan order. segment is None for the full-corpus store, otherwise the
        index (into plan.sizes) of the corpus the store's documents first belong to.
        """
        full_store = SparseEncodingStore(os.path.join(self.folder, FULL_CORPUS_DIR, str(plan.num_docs)))
        if full_store.complete or plan.is_full_corpus(plan.sizes[-1]):
            return [(full_store, None)]
        return [
            (SparseEncodingStore(os.path.join(self.folder, plan.corpus_dir(corpus_size))), segment)
            for segment, corpus_size in enumerate(plan.sizes)
        ]

    def encode(self, plan: CorpusPlan, energy_key: Optional[Dict[str, Any]] = None) -> None:
        """
        Encodes whatever the cache doesn't hold yet for this plan -- what corpus_iter() would do first anyway, but
        as a step of its own, so that repro.sparse_utils.evaluate_corpora can measure it (repro.energy's "encode"
        phase, keyed by energy_key) apart from building the index.
        """
        self._encode(plan, self._select_stores(plan), energy_key)

    def _encode(self, plan: CorpusPlan, stores: List[Tuple[SparseEncodingStore, Optional[int]]],
                energy_key: Optional[Dict[str, Any]] = None) -> None:
        """
        Encodes every incomplete store in a single pass over the corpus, routing each document to the store it
        belongs to. Chunks a previous, interrupted run already wrote are verified by their ids and not encoded
        again. If energy_key is given, this pass is measured as repro.energy's "encode" phase.
        """
        writers = {segment: _StoreWriter(store, self.doc_encoder, self.chunk_size) for store, segment in stores
                   if not store.complete}
        if not writers:
            click.echo("All document encodings already cached")
            return

        with measure(energy_key, "encode") as counts:
            for position, doc_id, fields in docs_with_positions(plan.dataset_name):
                segment = None if None in writers else int(plan.segments[position])
                writer = writers.get(segment)
                if writer is not None:
                    writer.add(doc_id, construct_document(fields))
            for writer in writers.values():
                writer.close()
            counts["num_docs"] = sum(writer.num_docs for writer in writers.values())
            counts["docs_encoded"] = sum(writer.encoded_docs for writer in writers.values())

    def corpus_iter(self, plan: CorpusPlan, corpus_size: int) -> Iterator[Dict[str, Any]]:
        """
        Yields the documents of one (possibly subsampled) corpus of a plan, ready to be indexed as pretokenised
        documents, encoding whatever the cache doesn't hold yet first.

        Yields:
            One {"docno", "toks"} dict per document of this corpus.
        """
        stores = self._select_stores(plan)
        self._encode(plan, stores)

        mask = plan.member_mask(corpus_size)
        last_segment = plan.corpus_index(corpus_size)
        for store, segment in stores:
            if segment is not None and segment > last_segment:
                break
            position = 0
            for doc_ids, toks in store.chunks():
                for doc_id, doc_toks in zip(doc_ids, toks):
                    # Only the full-corpus store holds documents outside the corpus, by docs_iter() position.
                    in_corpus = segment is not None or mask is None or mask[position]
                    position += 1
                    if in_corpus:
                        yield {"docno": doc_id, "toks": doc_toks}
