from typing import AbstractSet, Dict

import click
import pandas as pd

from repro.dataset_utils import CorpusPlan, CorpusSubsampling

# Reimers & Gurevych (2021), Section 5.2, Table 3: "the percentage of queries for which a random string passage
# is ranked higher than the relevant passage" -- generalized from random strings to any passage *added* on top
# of the core corpus (see added_passage_core below): the generated noise passages of a random-noise dataset,
# the randomly sampled filler passages of a real one. Written as two results.csv columns (fractions of queries,
# like every other metric there), which differ only in which of a query's relevant passages they compare
# against when it has several:
#   - ADDED_ABOVE_BEST_RANKED_REL: its best-ranked one, i.e. some added passage outranks *every* relevant
#     passage. The paper's own reading (Section 3: "If multiple documents are relevant, we consider only the
#     one with the highest cosine similarity") -- this is Table 3's metric.
#   - ADDED_ABOVE_WORST_RANKED_REL: its worst-ranked one, i.e. some added passage outranks *at least one*
#     relevant passage.
# The two coincide for a query with a single relevant passage (almost every MS MARCO dev query).
#
# Computed from a run (repro.sparse_utils.evaluate_corpora for bm25/splade, repro.cli.dense for dense),
# never estimated from other metrics:
#   - By score, strictly: a tie between an added and a relevant passage is not "ranked higher", and comparing
#     scores rather than ranks keeps the result independent of how the retriever breaks ties.
#   - Denominator: every query with at least one relevant (qrels relevance > 0) passage.
#   - A relevant passage missing from the run (no matching term, for bm25/splade; below the run depth, for
#     any system) ranks below everything the run retrieved -- so any retrieved added passage outranks it.
#     That's exact whenever the run holds an added passage for the query. When it holds none, an added passage
#     might still sit between the run depth and that relevant passage; such queries are counted as not
#     outranked, and how many there were is logged (see log line in outranking_metrics) so it can be checked.
ADDED_ABOVE_BEST_RANKED_REL = "AddedAboveBestRankedRel"
ADDED_ABOVE_WORST_RANKED_REL = "AddedAboveWorstRankedRel"
OUTRANKING_METRICS = (ADDED_ABOVE_BEST_RANKED_REL, ADDED_ABOVE_WORST_RANKED_REL)


def relevant_pairs(qrels: pd.DataFrame) -> pd.DataFrame:
    """
    The (qid, docno) pairs with relevance > 0 of a PyTerrier qrels frame (qid, docno, label), as strings.
    """
    return qrels.loc[qrels["label"] > 0, ["qid", "docno"]].astype(str).drop_duplicates()


def relevant_pairs_from_dict(qrels: Dict[str, Dict[str, int]]) -> pd.DataFrame:
    """
    relevant_pairs, for qrels as repro.dataset_utils.load_queries_and_qrels returns them.
    """
    return pd.DataFrame(
        [(qid, doc_id) for qid, docs in qrels.items() for doc_id, relevance in docs.items() if relevance > 0],
        columns=["qid", "docno"],
    ).astype(str).drop_duplicates()


def added_passage_core(plan: CorpusPlan, corpus_size: int, relevant: pd.DataFrame) -> AbstractSet[str]:
    """
    The document ids that are *not* "added" for this corpus -- everything else in it is. That's the plan's core
    corpus (the relevant passages, plus the pool's distractors for pooled subsampling, or the smallest of the
    dataset's own corpora for predefined subsampling), except for the full corpus of a random/pooled plan, whose
    results.csv row is shared between the random and the pooled plans of a dataset (see
    CorpusPlan.subsampling_label) and so must not depend on either's core: there, and for a plan that never
    determined a core (Corpora.FULL of a random/pooled plan), only the relevant passages -- the random plan's core -- count as core. A
    predefined plan (CoRE) keeps its core at the full corpus too: it's the only plan of such a dataset, and
    counting its hard distractors as "added" there alone would make the full-corpus value jump to roughly 1 - P@1.
    """
    shared_full_corpus_row = (
        plan.is_full_corpus(corpus_size) and plan.corpus_subsampling != CorpusSubsampling.PREDEFINED
    )
    if shared_full_corpus_row or plan.core_doc_ids is None:
        return frozenset(relevant["docno"])
    return plan.core_doc_ids


def outranking_metrics(
    plan: CorpusPlan, corpus_size: int, run: pd.DataFrame, relevant: pd.DataFrame
) -> Dict[str, float]:
    """
    ADDED_ABOVE_BEST_RANKED_REL and ADDED_ABOVE_WORST_RANKED_REL (see their comment) for one corpus of a plan,
    from that corpus' run, logging the edge cases they had to decide.

    Args:
        plan: The corpus plan the run's corpus belongs to (decides which passages count as added).
        corpus_size: Which of the plan's corpora the run was retrieved from.
        run: A PyTerrier result frame (qid, docno, score).
        relevant: relevant_pairs() / relevant_pairs_from_dict() of the dataset's qrels.
    """
    core = added_passage_core(plan, corpus_size, relevant)
    run = run[["qid", "docno", "score"]].astype({"qid": str, "docno": str})

    best_added = run[~run["docno"].isin(core)].groupby("qid")["score"].max()
    relevant_hits = run.merge(relevant, on=["qid", "docno"])
    per_query = (
        pd.DataFrame({"num_relevant": relevant.groupby("qid").size()})
        .join(best_added.rename("best_added"))
        .join(relevant_hits.groupby("qid")["score"].max().rename("best_relevant"))
        .join(relevant_hits.groupby("qid")["score"].min().rename("worst_relevant"))
        .join(relevant_hits.groupby("qid").size().rename("num_relevant_retrieved"))
    )
    retrieved = per_query["num_relevant_retrieved"].fillna(0)
    has_added = per_query["best_added"].notna()
    none_retrieved = retrieved == 0
    some_missing = retrieved < per_query["num_relevant"]

    above_best = has_added & (none_retrieved | (per_query["best_added"] > per_query["best_relevant"]))
    above_worst = has_added & (some_missing | (per_query["best_added"] > per_query["worst_relevant"]))
    num_queries = len(per_query)

    ties_best = int((has_added & ~none_retrieved & (per_query["best_added"] == per_query["best_relevant"])).sum())
    ties_worst = int((has_added & ~some_missing & (per_query["best_added"] == per_query["worst_relevant"])).sum())
    click.echo(
        f"Added passages outrank the best-/worst-ranked relevant passage at corpus size {corpus_size}: "
        f"{int(above_best.sum())}/{int(above_worst.sum())} of {num_queries} queries. Decided by a relevant "
        f"passage missing from the run: {int((has_added & none_retrieved).sum())}/"
        f"{int((has_added & some_missing).sum())} counted as outranked; "
        f"{int((~has_added & none_retrieved).sum())}/{int((~has_added & some_missing).sum())} counted as not "
        f"outranked with no added passage in the run to tell (possible undercount). Exact score ties, not "
        f"counted: {ties_best}/{ties_worst}."
    )
    return {
        ADDED_ABOVE_BEST_RANKED_REL: float(above_best.sum()) / num_queries if num_queries else float("nan"),
        ADDED_ABOVE_WORST_RANKED_REL: float(above_worst.sum()) / num_queries if num_queries else float("nan"),
    }
