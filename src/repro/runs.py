import gzip
import hashlib
import os
from typing import Dict, Iterable, List, Tuple

import pandas as pd

from repro.config import RUNS_FOLDER

# The columns read_run() returns, and the ones write_run() needs.
RUN_COLUMNS = ["qid", "docno", "rank", "score"]


def run_path(irds_dataset: str, run_name: str, num_docs: int) -> str:
    """
    The path of one system's full-corpus run file on a dataset.

    Only full-corpus runs are ever written: pooling (repro.pooling) is their only consumer, and a pool must not
    depend on a subsampled corpus -- that is the random draw it replaces. num_docs is part of the path so that a
    run can never be mistaken for one on a different version of the corpus.

    Args:
        irds_dataset: The ir-datasets id of the dataset.
        run_name: The system's run name: its script name (e.g. "bm25"), or "dense-<model>" for dense.
        num_docs: The number of documents in the full corpus.

    Returns:
        The run file path, RUNS_FOLDER/<dataset_dir>/full/<num_docs>/<run_name>.run.gz.
    """
    return os.path.join(RUNS_FOLDER, irds_dataset.replace("/", "_"), "full", str(num_docs), f"{run_name}.run.gz")


def write_run(path: str, run: pd.DataFrame, tag: str) -> None:
    """
    Writes a run as a gzipped TREC run file (qid Q0 docno rank score tag).

    Ranks are recomputed here rather than taken from the input: descending score per query, ties broken by docno,
    starting at 1. Tie order is otherwise whatever the retriever happened to produce, and RRF fusion
    (repro.pooling) only looks at ranks, so this is what keeps a pool deterministic.

    Args:
        path: The file to write; its directory is created if needed. Written atomically (to a temporary file,
            then renamed), so a job that dies mid-write never leaves a truncated run behind.
        run: One row per retrieved document, with "qid", "docno" and "score" columns.
        tag: The run tag (last column), e.g. the run name.
    """
    run = run[["qid", "docno", "score"]].astype({"qid": str, "docno": str, "score": float})
    run = run.sort_values(["qid", "score", "docno"], ascending=[True, False, True], kind="stable")
    ranks = run.groupby("qid", sort=False).cumcount() + 1

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp"
    with gzip.open(tmp_path, "wt") as f:
        for qid, docno, rank, score in zip(run["qid"], run["docno"], ranks, run["score"]):
            f.write(f"{qid} Q0 {docno} {rank} {score:.6f} {tag}\n")
    os.replace(tmp_path, path)


def run_from_results(results: Dict[str, Iterable[Tuple[str, float]]]) -> pd.DataFrame:
    """
    Converts {qid: [(docno, score), ...]} into the DataFrame write_run() expects.
    """
    rows: List[Tuple[str, str, float]] = [
        (qid, docno, score) for qid, hits in results.items() for docno, score in hits
    ]
    return pd.DataFrame(rows, columns=["qid", "docno", "score"])


def read_run(path: str) -> pd.DataFrame:
    """
    Reads a TREC run file (gzipped or not).

    Returns:
        One row per retrieved document, with RUN_COLUMNS ("qid", "docno", "rank", "score"); qid and docno as str.
    """
    run = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["qid", "q0", "docno", "rank", "score", "tag"],
        dtype={"qid": str, "q0": str, "docno": str, "rank": int, "score": float, "tag": str},
        compression="infer",
    )
    return run[RUN_COLUMNS]


def file_sha1(path: str) -> str:
    """
    The sha1 of a file's contents, recorded in pool manifests so a pool can be traced back to the exact runs.
    """
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
