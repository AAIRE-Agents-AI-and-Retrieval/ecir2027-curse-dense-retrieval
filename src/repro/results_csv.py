import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Sequence

import pandas as pd

from repro.config import RESULTS_FOLDER
from repro.file_lock import locked as _locked_path

RESULTS_CSV_PATH = os.path.join(RESULTS_FOLDER, "results.csv")


@contextmanager
def locked() -> Iterator[None]:
    """
    Exclusive advisory lock (repro.file_lock.locked) on results.csv, held for one read and/or
    read-modify-write of it.

    Needed because every bm25/splade/dense Slurm job (slurm/submit.sh sweeps many of them
    concurrently) calls result_exists()/save_result() on the same shared results.csv, and save_result() is a
    plain read-then-overwrite of the whole file rather than an atomic append: two concurrent writers can each
    read a stale snapshot and the second write silently discards whatever the first one added, and a
    concurrent reader (e.g. `repro table`) can see a half-written file.

    Anything that reads or writes results.csv, here or elsewhere (e.g. repro.cli.table's own _load_results),
    should do so inside this.
    """
    with _locked_path(RESULTS_CSV_PATH):
        yield


# Columns that jointly identify a single result row; everything else in a row is a metric value. Scripts that
# have no notion of one of these (e.g. bm25 has no dimensionality/quantization) leave it as "". "subsampling"
# is blank for the full corpus specifically, which isn't subsampled at all -- so the full-corpus row of a
# script is shared between its random and its pooled runs instead of being computed twice (see
# CorpusPlan.subsampling_label).
RESULT_KEY_COLUMNS = ["script", "model", "dataset", "subsampling", "corpus_size", "dimensionality", "quantization"]


def _normalize_key(key: Dict[str, Any]) -> Dict[str, str]:
    return {col: "" if key.get(col) is None else str(key.get(col)) for col in RESULT_KEY_COLUMNS}


def _load_results() -> pd.DataFrame:
    if os.path.exists(RESULTS_CSV_PATH):
        return pd.read_csv(RESULTS_CSV_PATH, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=RESULT_KEY_COLUMNS)


def _key_mask(df: pd.DataFrame, key: Dict[str, str]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col, value in key.items():
        if col not in df.columns:
            return pd.Series(False, index=df.index)
        mask &= df[col] == value
    return mask


def result_exists(key: Dict[str, Any], required_metrics: Sequence[str] = ()) -> bool:
    """
    Returns whether a result row for the given key already exists in results/results.csv -- and, if
    required_metrics are given, has a value for each of them.

    required_metrics is how a metric added to a script after some of its rows were already written gets
    backfilled: those older rows have no such column (or, once some other row has it, a blank cell), so they
    don't count as existing, and the next run of that script recomputes them -- a plain resubmit, no
    --overwrite-results needed (which would recompute every row, not just the incomplete ones).

    Args:
        key: Identifying columns for the row -- script, model, dataset, subsampling, corpus_size,
             dimensionality, quantization. Any not applicable to the caller can be omitted (treated as "").
        required_metrics: Metric columns the row must have a non-blank value for.

    Returns:
        True if a matching, complete row is already present.
    """
    with locked():
        df = _load_results()
    if df.empty:
        return False
    rows = df[_key_mask(df, _normalize_key(key))]
    if rows.empty:
        return False
    return all(metric in rows.columns and (rows[metric] != "").all() for metric in required_metrics)


def _sort_results(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sorts result rows by the key columns. corpus_size and dimensionality are sorted numerically (blank values,
    e.g. for scripts without a notion of one of these, sort first), the remaining key columns lexicographically.
    """
    sort_columns = []
    for col in RESULT_KEY_COLUMNS:
        if col in ("corpus_size", "dimensionality"):
            sort_col = f"_{col}_numeric"
            df[sort_col] = pd.to_numeric(df[col], errors="coerce")
            sort_columns.append(sort_col)
        else:
            sort_columns.append(col)

    df = df.sort_values(by=sort_columns, kind="stable", na_position="first")
    df = df.drop(columns=[f"_{col}_numeric" for col in ("corpus_size", "dimensionality")])
    return df.reset_index(drop=True)


def save_result(key: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    """
    Upserts a result row into results/results.csv: replaces any existing row with the same key columns, or
    appends a new one. New metric columns are added as needed; existing rows that lack them are left blank. The
    file is kept sorted by the key columns (script, model, dataset, subsampling, corpus_size, dimensionality,
    quantization).

    Args:
        key: Identifying columns for the row -- script, model, dataset, subsampling, corpus_size,
             dimensionality, quantization. Any not applicable to the caller can be omitted (treated as "").
        metrics: The metric name -> value columns for this row.
    """
    normalized_key = _normalize_key(key)
    row = {**normalized_key, **metrics}

    os.makedirs(os.path.dirname(RESULTS_CSV_PATH) or ".", exist_ok=True)
    with locked():
        df = _load_results()
        if not df.empty:
            df = df[~_key_mask(df, normalized_key)]

        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df = _sort_results(df)

        # Written to a temp file and swapped in via os.replace (atomic on the same filesystem) rather than
        # overwritten in place, so a reader that isn't using `locked()` (there shouldn't be one, but this
        # costs nothing) never sees a truncated or partially written file.
        tmp_path = f"{RESULTS_CSV_PATH}.tmp"
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, RESULTS_CSV_PATH)
