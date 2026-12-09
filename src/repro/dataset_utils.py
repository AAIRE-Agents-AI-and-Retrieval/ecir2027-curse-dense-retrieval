import array
import hashlib
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Set, Tuple

import click
import ir_datasets
import numpy as np

from repro.config import PREDEFINED_CORPORA


class CorpusSubsampling(Enum):
    """
    How the documents of a subsampled corpus are chosen. See README.md ("Corpus subsampling") for what the two mean and why the distinction matters.
    """
    # Core corpus = the relevant documents only; everything on top is a uniform random sample.
    RANDOM = "random"
    # Core corpus = the relevant documents *plus* distractors (non-relevant documents ranked highly by an
    # RRF fusion of several full-corpus system runs, see repro.pooling); everything on top is a uniform random
    # sample.
    POOLED = "pooled"
    # The dataset's own nested corpora, as published (repro.config.PREDEFINED_CORPORA: CoRE) -- nothing is drawn
    # here at all. Their core corpus is also relevant documents plus pooled distractors, but pooled from a diverse
    # set of TREC runs instead of from the systems evaluated here (see README.md, "Pooling bias").
    PREDEFINED = "predefined"


class Corpora(Enum):
    """
    Which corpora of a dataset one run evaluates.
    """
    # The core corpus, every subsampled corpus size, and the full corpus.
    ALL = "all"
    # The core corpus and every subsampled corpus size, but not the full corpus -- for corpora whose full
    # index/embedding is too expensive to (re)build in the same job.
    SUBSAMPLED = "subsampled"
    # Only the full corpus, no subsampling. This is what produces the full-corpus runs that POOLED
    # subsampling is derived from, and it is also what bm25/splade did before subsampling was added.
    FULL = "full"


CORPUS_SIZES = [
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
]

# Directory name used for the (strategy-independent) full corpus, in place of "<strategy>_seed<seed>".
FULL_CORPUS_DIR = "full"

# CorpusPlan.segments value of a document that is in none of the plan's corpora (only with Corpora.SUBSAMPLED).
NOT_IN_ANY_CORPUS = np.iinfo(np.int8).max


@dataclass
class CorpusPlan:
    """
    Which documents make up each corpus a run evaluates, decided once up front so that every system indexes or
    encodes exactly the same documents for a given (dataset, subsampling, pool, seed).

    The corpora are *nested*: the core corpus is contained in the smallest subsampled corpus, which is contained
    in the next one, and so on up to the full corpus. That makes membership a single number per document:
    segments[i] is the index (into sizes) of the smallest corpus containing the i-th document of docs_iter(), and
    a document is in the corpus sizes[c] iff segments[i] <= c. Stored by docs_iter() position as one byte per
    document, rather than as sets of document ids, so that even the 138M-passage msmarco-passage-v2 corpus costs
    ~140MB instead of tens of GB of Python strings.

    Attributes:
        dataset_name: The ir-datasets id these corpora come from.
        corpus_subsampling: The subsampling strategy the sizes below were drawn with.
        seed: The random seed the filler documents were drawn with.
        num_docs: The number of documents in the full corpus.
        sizes: Every corpus size this plan covers, ascending. num_docs (the full corpus) is last, if included.
        segments: Per docs_iter() position, the index into sizes of the smallest corpus containing that document
            (NOT_IN_ANY_CORPUS if none). None if the plan only covers the full corpus.
        pool_name: The distractor pool the core corpus was built from (POOLED only).
        core_doc_ids: The document ids of the core corpus -- the relevant documents, plus the pool's distractors
            for POOLED. None if the plan only covers the full corpus (Corpora.FULL never determines a core, except for
            PREDEFINED, whose core is just its smallest corpus).
    """
    dataset_name: str
    corpus_subsampling: CorpusSubsampling
    seed: int
    num_docs: int
    sizes: List[int]
    segments: Optional[np.ndarray]
    pool_name: Optional[str] = None
    core_doc_ids: Optional[FrozenSet[str]] = None

    @property
    def strategy_label(self) -> str:
        """
        "random", or "pooled-<pool_name>": pools with different systems or depths are different experiments, so
        the pool's name is part of every label and directory derived from it.
        """
        if self.corpus_subsampling == CorpusSubsampling.POOLED:
            return f"{CorpusSubsampling.POOLED.value}-{self.pool_name}"
        return self.corpus_subsampling.value

    def is_full_corpus(self, corpus_size: int) -> bool:
        return corpus_size == self.num_docs

    def corpus_index(self, corpus_size: int) -> int:
        return self.sizes.index(corpus_size)

    def subsampling_label(self, corpus_size: int) -> str:
        """
        The value of the "subsampling" key column in results/results.csv for this corpus. Blank for the full
        corpus: it isn't subsampled at all, so its row is shared between the random and pooled runs (and
        therefore only ever computed once) rather than being duplicated per strategy.
        """
        return "" if self.is_full_corpus(corpus_size) else self.strategy_label

    def corpus_dir(self, corpus_size: int) -> str:
        """
        The (relative) directory holding this corpus' artifacts, e.g. its index. Keyed by strategy (and pool) and
        seed as well as size, since e.g. the random and the pooled corpus of 10,000 documents hold different
        documents and must never share an index. Predefined corpora don't depend on the seed, so it's left out.
        """
        if self.is_full_corpus(corpus_size):
            return os.path.join(FULL_CORPUS_DIR, str(corpus_size))
        if self.corpus_subsampling == CorpusSubsampling.PREDEFINED:
            return os.path.join(self.strategy_label, str(corpus_size))
        return os.path.join(f"{self.strategy_label}_seed{self.seed}", str(corpus_size))

    def member_mask(self, corpus_size: int) -> Optional[np.ndarray]:
        """
        Which docs_iter() positions belong to this corpus. None means every document, i.e. the full corpus --
        callers filtering a document stream should then not filter at all.
        """
        if self.is_full_corpus(corpus_size):
            return None
        return self.segments <= self.corpus_index(corpus_size)

    def fingerprint(self, corpus_size: int) -> str:
        """
        A short hash of which documents are in this corpus, logged by plan_corpora() so that runs of different
        systems can be confirmed after the fact to have evaluated the exact same documents -- they only agree by
        construction (same dataset, strategy, pool and seed), never by sharing a materialized corpus.
        """
        mask = self.member_mask(corpus_size)
        if mask is None:
            return FULL_CORPUS_DIR
        return hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()[:12]


def docs_with_positions(dataset_name: str) -> Iterator[Tuple[int, str, Dict[str, Any]]]:
    """
    Iterates over a dataset's documents in docs_iter() order -- the order CorpusPlan.segments is indexed by.

    Yields:
        (position, doc_id, fields) per document, fields being the document's ir-datasets fields as a dict (e.g.
        "title" and "text", or "body" -- plus "headings" for msmarco-document-v2 -- for msmarco-document),
        ready for repro.model_wrappers.utils.construct_document.
    """
    for position, doc in enumerate(ir_datasets.load(dataset_name).docs_iter()):
        yield position, doc.doc_id, doc._asdict()


def _filler_sort_key(doc_id: str, seed: int) -> int:
    """
    The position document doc_id takes in the (seeded) random permutation of the corpus that the filler
    documents are drawn from -- smaller sorts earlier, i.e. gets picked into smaller corpora.

    A keyed hash rather than a shuffle, so that the permutation is a pure function of (seed, doc_id): it
    doesn't depend on how many documents are drawn, on which corpus sizes a run happens to ask for, or on how
    the core corpus is defined. Adding a corpus size later therefore leaves every already-evaluated corpus
    exactly as it was, and random and pooled corpora of the same seed share almost all of their filler.
    """
    return int.from_bytes(hashlib.sha1(f"{seed}:{doc_id}".encode("utf-8")).digest()[:8], "big")


def _scan_corpus(dataset: ir_datasets.Dataset, core_doc_ids: Set[str], seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    One pass over the corpus: which documents are in the core corpus, and every document's filler sort key.
    Kept in compact typed buffers (1 + 8 bytes per document) rather than Python lists.

    Returns:
        A bool array (per docs_iter() position) of core-corpus membership, and a uint64 array of sort keys.
    """
    is_core = bytearray()
    keys = array.array("Q")
    for doc in dataset.docs_iter():
        is_core.append(doc.doc_id in core_doc_ids)
        keys.append(_filler_sort_key(doc.doc_id, seed))
    return np.frombuffer(bytes(is_core), dtype=np.bool_), np.frombuffer(keys, dtype=np.uint64)


def resolve_corpus_subsampling(dataset_name: str, corpus_subsampling: Optional[str]) -> CorpusSubsampling:
    """
    The --corpus-subsampling of an evaluation command, whose default depends on the dataset: PREDEFINED for the
    datasets with their own corpora (repro.config.PREDEFINED_CORPORA), RANDOM for every other one.
    """
    if corpus_subsampling is not None:
        return CorpusSubsampling(corpus_subsampling)
    if dataset_name in PREDEFINED_CORPORA:
        return CorpusSubsampling.PREDEFINED
    return CorpusSubsampling.RANDOM


def _check_subsampling_options(dataset_name: str, corpus_subsampling: CorpusSubsampling, pool: Optional[str]) -> None:
    predefined = dataset_name in PREDEFINED_CORPORA
    if predefined and corpus_subsampling != CorpusSubsampling.PREDEFINED:
        # Drawing our own subsamples of a dataset that publishes its corpora would silently evaluate other
        # documents than everyone else using it does.
        raise click.UsageError(
            f"{dataset_name} ships its own corpora: use --corpus-subsampling {CorpusSubsampling.PREDEFINED.value} "
            f"(the default for it)."
        )
    if not predefined and corpus_subsampling == CorpusSubsampling.PREDEFINED:
        raise click.UsageError(
            f"--corpus-subsampling {CorpusSubsampling.PREDEFINED.value} only applies to datasets with their own "
            f"corpora ({', '.join(PREDEFINED_CORPORA)}), not {dataset_name}."
        )
    if corpus_subsampling == CorpusSubsampling.POOLED and not pool:
        raise click.UsageError("--corpus-subsampling pooled needs --pool <pool_name> (see `repro pool --help`).")
    if corpus_subsampling != CorpusSubsampling.POOLED and pool:
        raise click.UsageError("--pool only applies to --corpus-subsampling pooled.")


def plan_corpora(
    dataset_name: str,
    corpus_subsampling: CorpusSubsampling = CorpusSubsampling.RANDOM,
    corpora: Corpora = Corpora.ALL,
    corpus_sizes: List[int] = CORPUS_SIZES,
    seed: int = 42,
    pool: Optional[str] = None,
) -> CorpusPlan:
    """
    Decides which documents make up each corpus to evaluate, without materializing any of them -- see
    CorpusPlan. Every system goes through this, so that a given (dataset, subsampling, pool, seed) means the same
    documents for all of them.

    The core corpus is the relevant documents (RANDOM), or the relevant documents plus the distractors of a pool
    built by `repro pool` (POOLED). The corpus of target size s is the core corpus plus the first (s - |core|)
    other documents in the seeded permutation of _filler_sort_key(). Target sizes that aren't strictly between
    the core corpus and the full corpus are skipped: neither is a subsample. A corpus only depends on (dataset,
    strategy, pool, seed) and its size -- never on which other sizes the same run asks for.

    PREDEFINED instead takes the dataset's own corpora as they are (see _plan_predefined_corpora); corpus_sizes
    and seed don't apply to it.

    Args:
        dataset_name: The ir-datasets id of the dataset to plan corpora for.
        corpus_subsampling: The corpus subsampling method to use.
        corpora: Which corpora to cover -- all, only the subsampled ones, or only the full corpus.
        corpus_sizes: The target sizes of the subsampled corpora.
        seed: The random seed of the filler permutation.
        pool: The name of the distractor pool to use; required iff corpus_subsampling is POOLED.

    Returns:
        The corpus plan.
    """
    _check_subsampling_options(dataset_name, corpus_subsampling, pool)
    dataset = ir_datasets.load(dataset_name)

    if corpora == Corpora.FULL:
        # Nothing is subsampled, so the (expensive) pass over the corpus below can be skipped entirely -- and the
        # pool isn't needed either: the full corpus is the same for every strategy.
        # A predefined plan still needs its core (the smallest corpus -- cheap, no pass over the full corpus):
        # repro.outranking keeps it as core at the full corpus too, unlike a random/pooled plan's.
        core_doc_ids = (
            _predefined_core_doc_ids(dataset, dataset_name)
            if corpus_subsampling == CorpusSubsampling.PREDEFINED
            else None
        )
        num_docs = dataset.docs_count()
        click.echo(f"Evaluating only the full corpus of {num_docs} documents")
        return CorpusPlan(dataset_name, corpus_subsampling, seed, num_docs, [num_docs], None, pool, core_doc_ids)

    if corpus_subsampling == CorpusSubsampling.PREDEFINED:
        plan = _plan_predefined_corpora(dataset, dataset_name, corpora, seed)
        _echo_plan(plan)
        return plan

    core_doc_ids = {q.doc_id for q in dataset.qrels_iter() if q.relevance > 0}
    if corpus_subsampling == CorpusSubsampling.POOLED:
        # Imported here: repro.pooling reads runs and qrels, which nothing else in this module needs.
        from repro.pooling import load_pool

        manifest, distractors = load_pool(dataset_name, pool)
        click.echo(
            f"Pool {pool}: {len(distractors)} distractors from {', '.join(manifest['systems'])} at depth "
            f"{manifest['depth']}"
        )
        core_doc_ids |= distractors
    elif corpus_subsampling != CorpusSubsampling.RANDOM:
        raise NotImplementedError(f"Corpus subsampling method {corpus_subsampling} not supported!")

    is_core, keys = _scan_corpus(dataset, core_doc_ids, seed)
    num_docs = len(keys)
    core_size = int(is_core.sum())
    click.echo(f"Core corpus ({corpus_subsampling.value}): {core_size} of {num_docs} documents")

    # Every non-core document in permutation order; stable, so the (astronomically unlikely) key ties are
    # broken by position and the order stays deterministic.
    filler_positions = np.flatnonzero(~is_core)
    filler_positions = filler_positions[np.argsort(keys[filler_positions], kind="stable")]

    segments = np.full(num_docs, NOT_IN_ANY_CORPUS, dtype=np.int8)
    segments[is_core] = 0
    sizes = [core_size]
    num_filler_used = 0
    for corpus_size in sorted(set(corpus_sizes)):
        if corpus_size <= core_size:
            click.echo(
                f"Skipping corpus size {corpus_size}: not larger than the core corpus of {core_size} documents"
            )
            continue
        if corpus_size >= num_docs:
            click.echo(
                f"Skipping corpus size {corpus_size}: not smaller than the full corpus of {num_docs} documents"
            )
            continue
        segments[filler_positions[num_filler_used:corpus_size - core_size]] = len(sizes)
        num_filler_used = corpus_size - core_size
        sizes.append(corpus_size)

    if corpora == Corpora.ALL:
        segments[filler_positions[num_filler_used:]] = len(sizes)
        sizes.append(num_docs)

    plan = CorpusPlan(dataset_name, corpus_subsampling, seed, num_docs, sizes, segments, pool, frozenset(core_doc_ids))
    _echo_plan(plan)
    return plan


def _predefined_core_doc_ids(dataset: ir_datasets.Dataset, dataset_name: str) -> FrozenSet[str]:
    """
    The core corpus of a dataset that ships its own nested corpora (repro.config.PREDEFINED_CORPORA): the doc ids
    of its smallest corpus, which must hold every relevant document.
    """
    core_id = PREDEFINED_CORPORA[dataset_name][0]
    core_doc_ids = frozenset(doc.doc_id for doc in ir_datasets.load(core_id).docs_iter())
    missing = {q.doc_id for q in dataset.qrels_iter() if q.relevance > 0} - core_doc_ids
    if missing:
        raise click.ClickException(
            f"{len(missing)} relevant documents of {dataset_name} are missing from its core corpus {core_id}"
        )
    return core_doc_ids


def _plan_predefined_corpora(
    dataset: ir_datasets.Dataset, dataset_name: str, corpora: Corpora, seed: int
) -> CorpusPlan:
    """
    The CorpusPlan of a dataset that ships its own nested corpora (repro.config.PREDEFINED_CORPORA): each smaller
    corpus is a prefix of the full corpus in docs_iter() order, so segments follows from the corpus sizes alone --
    no pass over the corpus at all. The core corpus is the smallest one.
    """
    subset_ids = PREDEFINED_CORPORA[dataset_name]
    num_docs = dataset.docs_count()
    sizes = [ir_datasets.load(subset_id).docs_count() for subset_id in subset_ids]
    if num_docs is None or None in sizes:
        raise click.ClickException(
            f"No document count for {dataset_name} or one of its corpora ({', '.join(subset_ids)}) -- is the "
            f"ir-datasets fork with CoRE on the PYTHONPATH (see README.md, \"CoRE dataset\")?"
        )
    if sizes != sorted(set(sizes)) or sizes[-1] >= num_docs:
        raise click.ClickException(f"The corpora of {dataset_name} aren't strictly nested: {sizes} of {num_docs}")

    core_doc_ids = _predefined_core_doc_ids(dataset, dataset_name)
    click.echo(f"Core corpus ({CorpusSubsampling.PREDEFINED.value}, {subset_ids[0]}): {sizes[0]} of {num_docs} "
               f"documents; --seed doesn't apply")

    segments = np.full(num_docs, NOT_IN_ANY_CORPUS, dtype=np.int8)
    start = 0
    for index, corpus_size in enumerate(sizes):
        segments[start:corpus_size] = index
        start = corpus_size
    if corpora == Corpora.ALL:
        segments[start:] = len(sizes)
        sizes.append(num_docs)

    return CorpusPlan(dataset_name, CorpusSubsampling.PREDEFINED, seed, num_docs, sizes, segments, None, core_doc_ids)


def _echo_plan(plan: CorpusPlan) -> None:
    seed_note = "" if plan.corpus_subsampling == CorpusSubsampling.PREDEFINED else f", seed {plan.seed}"
    click.echo(f"Corpus plan for {plan.dataset_name} ({plan.strategy_label} subsampling{seed_note}):")
    for corpus_size in plan.sizes:
        click.echo(f"  {corpus_size} documents [{plan.corpus_dir(corpus_size)}, fingerprint {plan.fingerprint(corpus_size)}]")


def load_queries_and_qrels(dataset_name: str) -> Tuple[Dict[str, str], Dict[str, Dict[str, int]]]:
    """
    Loads the queries and qrels of any dataset known to ir-datasets (https://ir-datasets.com).

    Returns:
        The queries (query id -> text), restricted to queries with at least one judgment, and the qrels (query id ->
        document id -> graded relevance).
    """
    dataset = ir_datasets.load(dataset_name)
    qrels: Dict[str, Dict[str, int]] = {}
    for q in dataset.qrels_iter():
        qrels.setdefault(q.query_id, {})[q.doc_id] = q.relevance
    queries = {q.query_id: q.text for q in dataset.queries_iter() if q.query_id in qrels}
    click.echo(f"Loaded {len(queries)} queries")
    return queries, qrels
