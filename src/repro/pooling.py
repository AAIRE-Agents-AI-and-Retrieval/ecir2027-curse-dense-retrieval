import gzip
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import click
import ir_datasets
import ir_measures
import pandas as pd

from repro.config import (
    POOL_DEPTHS,
    POOL_RRF_K,
    POOLED_CORE_MAX_SIZE,
    POOLED_CORE_SMALL_QUERY_SET,
    POOLED_CORE_SMALL_TARGET_SIZE,
    POOLS_FOLDER,
    RUN_DEPTH,
    RUNS_FOLDER,
)
from repro.runs import file_sha1, read_run, run_path, write_run

MANIFEST_FILE = "manifest.json"
DISTRACTORS_FILE = "distractors.txt.gz"
# The fused ranking, cut at the pool depth -- what the distractors were read off, kept for inspection.
FUSED_RUN_FILE = "fused.run.gz"

# Pool names end up in directory names and in the "subsampling" column of results.csv.
POOL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._+-]+$")


def pool_dir(irds_dataset: str, pool_name: str) -> str:
    return os.path.join(POOLS_FOLDER, irds_dataset.replace("/", "_"), pool_name)


def default_pool_name(irds_dataset: str, systems: List[str], depth: int, rrf_k: int) -> str:
    """
    A self-describing pool name: "rrf-" plus the sorted run names, e.g. "rrf-bm25+dense-sbert+splade". The depth
    and RRF constant are only appended when they differ from the configured defaults (POOL_DEPTHS, POOL_RRF_K),
    so the everyday pool of a dataset keeps a short name.

    Sorting makes the name a function of the system *set*, which is what makes leave-one-out work without any
    naming scheme of its own: the pool without BM25 is simply the pool of the remaining systems.
    """
    name = "rrf-" + "+".join(sorted(systems))
    if depth != POOL_DEPTHS.get(irds_dataset):
        name += f"-k{depth}"
    if rrf_k != POOL_RRF_K:
        name += f"-rrfk{rrf_k}"
    return name


def rrf_fuse(runs: Dict[str, pd.DataFrame], rrf_k: int, run_depth: int) -> pd.DataFrame:
    """
    Reciprocal Rank Fusion: score(d) = sum over runs of 1 / (rrf_k + rank(d)), 0 for runs that didn't retrieve d.

    Each run is ranked by descending score (ties by docno) and cut at run_depth first, so every run contributes
    to the same depth. The fused ranking is ordered the same way, which makes it fully deterministic.

    Args:
        runs: Run name -> run (as returned by repro.runs.read_run).
        rrf_k: The RRF constant.
        run_depth: How many documents per query of each run are fused.

    Returns:
        The fused run, with "qid", "docno", "score" and "rank" (starting at 1) columns.
    """
    contributions = []
    for run in runs.values():
        run = run.sort_values(["qid", "score", "docno"], ascending=[True, False, True], kind="stable")
        rank = run.groupby("qid", sort=False).cumcount() + 1
        run = run[rank <= run_depth]
        contributions.append(pd.DataFrame({
            "qid": run["qid"],
            "docno": run["docno"],
            "score": 1.0 / (rrf_k + rank[rank <= run_depth]),
        }))

    fused = pd.concat(contributions, ignore_index=True).groupby(["qid", "docno"], as_index=False)["score"].sum()
    fused = fused.sort_values(["qid", "score", "docno"], ascending=[True, False, True], kind="stable")
    fused["rank"] = fused.groupby("qid", sort=False).cumcount() + 1
    return fused.reset_index(drop=True)


def _top_ranks(run: pd.DataFrame, depth: int) -> pd.DataFrame:
    run = run.sort_values(["qid", "score", "docno"], ascending=[True, False, True], kind="stable")
    return run[run.groupby("qid", sort=False).cumcount() < depth]


def _recall_at(run: pd.DataFrame, qrels: List[Any], depth: int) -> float:
    measure = ir_measures.R @ depth
    run = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    return float(ir_measures.calc_aggregate([measure], qrels, run)[measure])


def _run_command_hint(run_name: str, irds_dataset: str) -> str:
    if run_name.startswith("dense-"):
        return f"repro dense {run_name[len('dense-'):]} {irds_dataset} --corpora full"
    # "bm25" itself (the terrier-anserini-mode run) falls through to the plain case below; only a non-default
    # mode's run file (e.g. "bm25-elasticsearch", see repro.cli.bm25's --mode) needs its own hint.
    if run_name.startswith("bm25-"):
        return f"repro bm25 {irds_dataset} --mode {run_name[len('bm25-'):]} --corpora full"
    return f"repro {run_name} {irds_dataset} --corpora full"


def build_pool(irds_dataset: str, systems: List[str], depth: int, rrf_k: int) -> Tuple[Dict[str, Any], Set[str], pd.DataFrame]:
    """
    Builds a distractor pool from the full-corpus runs of the given systems.

    The runs are RRF-fused (rrf_fuse), and every document in the fused top-depth of a query that isn't judged
    relevant to that query -- judged non-relevant (grade <= 0) or not judged at all -- is a distractor. The pool
    is the union over all judged queries. Only full-corpus runs are read (repro.runs.run_path), so a pool never
    depends on a subsampled corpus.

    Fails if the core corpus (relevant documents plus distractors) would reach POOLED_CORE_MAX_SIZE, and warns
    if a small query set's core reaches POOLED_CORE_SMALL_TARGET_SIZE (see POOL_DEPTHS in repro.config).

    Args:
        irds_dataset: The ir-datasets id of the dataset.
        systems: The run names to fuse, e.g. ["bm25", "splade", "dense-sbert"].
        depth: The pool depth: how far down each query's fused ranking distractors are taken from.
        rrf_k: The RRF constant.

    Returns:
        The pool's manifest (without its name), the distractor document ids, and the fused ranking cut at depth.
    """
    dataset = ir_datasets.load(irds_dataset)
    num_docs = dataset.docs_count()
    qrels = list(dataset.qrels_iter())
    grades = {(q.query_id, q.doc_id): q.relevance for q in qrels}
    judged_qids = {q.query_id for q in qrels}
    relevant_doc_ids = {q.doc_id for q in qrels if q.relevance > 0}

    runs: Dict[str, pd.DataFrame] = {}
    run_files: Dict[str, Dict[str, str]] = {}
    for system in systems:
        path = run_path(irds_dataset, system, num_docs)
        if not os.path.exists(path):
            raise click.ClickException(
                f"No full-corpus run for {system} at {path}. Create it first: {_run_command_hint(system, irds_dataset)}"
            )
        run = read_run(path)
        run = run[run["qid"].isin(judged_qids)]
        missing = len(judged_qids) - run["qid"].nunique()
        if missing:
            click.echo(f"Warning: run {system} has no results for {missing} of {len(judged_qids)} judged queries")
        runs[system] = run
        # Relative to RUNS_FOLDER, so a manifest doesn't depend on where the run files are stored.
        run_files[system] = {"path": os.path.relpath(path, RUNS_FOLDER), "sha1": file_sha1(path)}
        click.echo(f"Loaded run {system}: {len(run)} results for {run['qid'].nunique()} queries")

    fused_top = rrf_fuse(runs, rrf_k, RUN_DEPTH)
    fused_top = fused_top[fused_top["rank"] <= depth]

    pair_grades = [grades.get(pair) for pair in zip(fused_top["qid"], fused_top["docno"])]
    is_distractor = pd.Series([grade is None or grade <= 0 for grade in pair_grades], index=fused_top.index)
    distractor_pairs = fused_top[is_distractor]
    distractors = set(distractor_pairs["docno"])
    num_judged_pairs = sum(1 for grade in pair_grades if grade is not None and grade <= 0)

    core_size = len(relevant_doc_ids | distractors)
    num_queries = len(judged_qids)

    # Per system: how many (query, distractor) pairs are in its own top-depth, and how many only in its own --
    # a retrieval-free first look at how much a leave-one-out pool without it would differ.
    pair_sets = {}
    for system, run in runs.items():
        top = _top_ranks(run, depth)
        pair_sets[system] = set(zip(top["qid"], top["docno"]))
    all_distractor_pairs = set(zip(distractor_pairs["qid"], distractor_pairs["docno"]))
    per_system = {}
    for system in systems:
        own = pair_sets[system] & all_distractor_pairs
        others = set().union(*(pair_sets[s] for s in systems if s != system))
        per_system[system] = {
            "distractor_pairs_in_own_top_depth": len(own),
            "distractor_pairs_only_in_own_top_depth": len(own - others),
            f"recall_at_{depth}": _recall_at(runs[system], qrels, depth),
        }

    manifest = {
        "dataset": irds_dataset,
        "num_docs": num_docs,
        "systems": sorted(systems),
        "depth": depth,
        "rrf_k": rrf_k,
        "run_depth": RUN_DEPTH,
        "runs": run_files,
        "num_queries": num_queries,
        "num_relevant_docs": len(relevant_doc_ids),
        "num_distractors": len(distractors),
        "num_distractors_not_relevant_to_any_query": len(distractors - relevant_doc_ids),
        "distractor_pairs": {"judged_non_relevant": num_judged_pairs, "unjudged": len(distractor_pairs) - num_judged_pairs},
        "core_size": core_size,
        f"fused_recall_at_{depth}": _recall_at(fused_top, qrels, depth),
        "per_system": per_system,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    click.echo(
        f"Pool over {', '.join(sorted(systems))} at depth {depth}: {len(distractors)} distractors "
        f"({num_judged_pairs} judged non-relevant / {len(distractor_pairs) - num_judged_pairs} unjudged "
        f"query-document pairs), core corpus {core_size} documents"
    )
    click.echo(f"  fused R@{depth}: {manifest[f'fused_recall_at_{depth}']:.4f}")
    for system, stats in per_system.items():
        click.echo(
            f"  {system}: R@{depth} {stats[f'recall_at_{depth}']:.4f}, "
            f"{stats['distractor_pairs_in_own_top_depth']} distractor pairs in its top {depth}, "
            f"{stats['distractor_pairs_only_in_own_top_depth']} only there"
        )

    if core_size >= POOLED_CORE_MAX_SIZE:
        raise click.ClickException(
            f"The core corpus of {core_size} documents reaches POOLED_CORE_MAX_SIZE ({POOLED_CORE_MAX_SIZE}); "
            f"lower the depth (POOL_DEPTHS in repro/config.py, or --depth)."
        )
    if num_queries < POOLED_CORE_SMALL_QUERY_SET and core_size >= POOLED_CORE_SMALL_TARGET_SIZE:
        click.echo(
            f"Warning: {num_queries} queries, but the core corpus of {core_size} documents is not below "
            f"{POOLED_CORE_SMALL_TARGET_SIZE}"
        )

    return manifest, distractors, fused_top


def write_pool(
    irds_dataset: str,
    pool_name: str,
    manifest: Dict[str, Any],
    distractors: Set[str],
    fused_top: pd.DataFrame,
    overwrite: bool = False,
) -> str:
    """
    Writes a pool to POOLS_FOLDER/<dataset_dir>/<pool_name>/: manifest.json, distractors.txt.gz (one document id
    per line) and fused.run.gz.

    Indexes, embeddings and result rows of pooled corpora are keyed by the pool name, so an existing pool is never
    silently replaced by a different one: if the name is taken by a pool with other distractors or parameters,
    this fails unless overwrite is set. An identical existing pool is left as it is.

    Returns:
        The pool directory.
    """
    if not POOL_NAME_PATTERN.match(pool_name):
        raise click.ClickException(f"Invalid pool name {pool_name!r}: use only letters, digits and . _ + -")

    directory = pool_dir(irds_dataset, pool_name)
    if os.path.exists(os.path.join(directory, MANIFEST_FILE)):
        existing_manifest, existing_distractors = load_pool(irds_dataset, pool_name)
        identical = existing_distractors == distractors and all(
            existing_manifest.get(key) == manifest[key] for key in ("systems", "depth", "rrf_k", "num_docs")
        )
        if identical:
            click.echo(f"Pool {pool_name} already exists at {directory} with identical distractors, keeping it")
            if manifest.get("leave_one_out_pools") and existing_manifest.get("leave_one_out_pools") != manifest["leave_one_out_pools"]:
                existing_manifest["leave_one_out_pools"] = manifest["leave_one_out_pools"]
                _write_json(os.path.join(directory, MANIFEST_FILE), existing_manifest)
            return directory
        if not overwrite:
            raise click.ClickException(
                f"A different pool named {pool_name} already exists at {directory}. Anything evaluated on it would no "
                f"longer match; pick another --name, or pass --overwrite if nothing has used it yet."
            )

    os.makedirs(directory, exist_ok=True)
    write_run(os.path.join(directory, FUSED_RUN_FILE), fused_top, tag=pool_name)
    tmp_path = os.path.join(directory, f"{DISTRACTORS_FILE}.tmp")
    with gzip.open(tmp_path, "wt") as f:
        for doc_id in sorted(distractors):
            f.write(f"{doc_id}\n")
    os.replace(tmp_path, os.path.join(directory, DISTRACTORS_FILE))
    # The manifest goes last: its existence is what marks the pool as complete.
    _write_json(os.path.join(directory, MANIFEST_FILE), {"name": pool_name, **manifest})
    click.echo(f"Wrote pool {pool_name} to {directory}")
    return directory


def _write_json(path: str, data: Dict[str, Any]) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def load_pool(irds_dataset: str, pool_name: str) -> Tuple[Dict[str, Any], Set[str]]:
    """
    Loads a pool written by write_pool().

    Returns:
        The pool's manifest and its distractor document ids.
    """
    directory = pool_dir(irds_dataset, pool_name)
    manifest_path = os.path.join(directory, MANIFEST_FILE)
    if not os.path.exists(manifest_path):
        raise click.ClickException(
            f"No pool {pool_name} for {irds_dataset} at {directory}. Build it first with `repro pool {irds_dataset}` "
            f"(see `repro pool --help`); it needs the full-corpus run of every system in the pool."
        )
    with open(manifest_path) as f:
        manifest = json.load(f)
    if manifest["dataset"] != irds_dataset:
        raise click.ClickException(f"Pool at {directory} is for {manifest['dataset']}, not {irds_dataset}")
    with gzip.open(os.path.join(directory, DISTRACTORS_FILE), "rt") as f:
        distractors = {line.rstrip("\n") for line in f if line.strip()}
    return manifest, distractors
