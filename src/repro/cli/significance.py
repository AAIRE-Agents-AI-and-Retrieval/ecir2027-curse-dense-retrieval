import os
from typing import Dict, List, Optional, Tuple

import click
import ir_measures
import numpy as np
import pandas as pd
from scipy import stats

from repro.config import RESULTS_FOLDER, RUNS_FOLDER
from repro.dataset_utils import load_queries_and_qrels
from repro.runs import read_run, run_path

# Per-query significance tests of the full-corpus runs against a baseline, written by `repro significance` and
# read by `repro table` to mark the full-corpus columns of the combined CoRE table (see
# repro.cli.table.build_combined_full_table). Overwritten on every run.
SIGNIFICANCE_CSV_PATH = os.path.join(RESULTS_FOLDER, "significance.csv")

# Only full-corpus runs are ever written (repro.runs.run_path), so only the full corpus can be tested: every system
# at the config its run was written at -- the dense models at full dimensionality and precision (repro.cli.dense).
# Rows as (script, model, dimensionality, quantization, run name), keyed like results.csv.
SIGNIFICANCE_SYSTEMS: List[Tuple[str, str, str, str, str]] = [
    ("bm25", "terrier-anserini", "", "", "bm25"),
    ("bm25", "elasticsearch", "", "", "bm25-elasticsearch"),
    ("splade", "naver/splade-v3", "", "", "splade"),
    ("dense", "sbert", "768", "none", "dense-sbert"),
    ("dense", "gemma", "768", "none", "dense-gemma"),
    ("dense", "jinav5", "768", "none", "dense-jinav5"),
]

# The system every other one is compared to: BM25 (Terrier), the stronger of the two BM25 configurations.
SIGNIFICANCE_BASELINE = ("bm25", "terrier-anserini", "", "")

SIGNIFICANCE_DATASETS = ["core/passage", "core/document"]
SIGNIFICANCE_METRICS = ["nDCG@10", "R@100", "R@1000"]

# Significance level, applied to the Holm-corrected p-values (over all systems compared to the baseline, per dataset
# and metric).
SIGNIFICANCE_ALPHA = 0.05


def _full_corpus_size(dataset: str) -> int:
    """The number of documents of the dataset's full corpus: the one RUNS_FOLDER/<dataset>/full/<num_docs> there is."""
    folder = os.path.join(RUNS_FOLDER, dataset.replace("/", "_"), "full")
    sizes = [int(name) for name in os.listdir(folder) if name.isdigit()]
    if len(sizes) != 1:
        raise click.UsageError(f"Expected exactly one full-corpus run folder in {folder}, found {sizes}.")
    return sizes[0]


def _per_query(qrels: Dict[str, Dict[str, int]], run: pd.DataFrame, metric: str, qids: List[str]) -> np.ndarray:
    """metric per query, in qids order, computed like repro.eval_utils.compute_metrics; 0 for a query without results."""
    run_dict: Dict[str, Dict[str, float]] = {}
    for qid, docno, score in zip(run["qid"], run["docno"], run["score"]):
        run_dict.setdefault(qid, {})[docno] = score
    measure = ir_measures.parse_measure(metric)
    values = {m.query_id: m.value for m in ir_measures.iter_calc([measure], qrels, run_dict)}
    return np.array([values.get(qid, 0.0) for qid in qids])


def _holm(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def significance_rows(dataset: str) -> List[Dict[str, object]]:
    """
    One row per (system, metric) of SIGNIFICANCE_SYSTEMS but the baseline on the dataset's full corpus: the mean of
    both, and the p-value of a two-sided paired t-test over all judged queries, raw and Holm-corrected.
    """
    _, qrels = load_queries_and_qrels(dataset)
    qids = sorted(qrels)
    num_docs = _full_corpus_size(dataset)
    per_system: Dict[Tuple[str, str, str, str], Dict[str, np.ndarray]] = {}
    for script, model, dim, quantization, name in SIGNIFICANCE_SYSTEMS:
        path = run_path(dataset, name, num_docs)
        if not os.path.exists(path):
            click.echo(f"Skipping {name} on {dataset}: no run file at {path}")
            continue
        run = read_run(path)
        per_system[(script, model, dim, quantization)] = {
            metric: _per_query(qrels, run, metric, qids) for metric in SIGNIFICANCE_METRICS
        }
    if SIGNIFICANCE_BASELINE not in per_system:
        raise click.UsageError(f"No run of the baseline {SIGNIFICANCE_BASELINE} on {dataset}.")

    rows = []
    baseline = per_system[SIGNIFICANCE_BASELINE]
    others = [system for system in per_system if system != SIGNIFICANCE_BASELINE]
    for metric in SIGNIFICANCE_METRICS:
        p_values = [float(stats.ttest_rel(per_system[s][metric], baseline[metric]).pvalue) for s in others]
        for system, p_value, p_holm in zip(others, p_values, _holm(p_values)):
            script, model, dim, quantization = system
            rows.append({
                "script": script, "model": model, "dataset": dataset, "corpus_size": num_docs,
                "dimensionality": dim, "quantization": quantization, "metric": metric,
                "baseline": "/".join(part for part in SIGNIFICANCE_BASELINE if part),
                "n_queries": len(qids),
                "mean": float(per_system[system][metric].mean()), "baseline_mean": float(baseline[metric].mean()),
                "p_value": p_value, "p_holm": p_holm,
            })
    return rows


def load_significance() -> Optional[pd.DataFrame]:
    """SIGNIFICANCE_CSV_PATH as written by `repro significance`, or None if it hasn't been run yet."""
    if not os.path.exists(SIGNIFICANCE_CSV_PATH):
        return None
    return pd.read_csv(SIGNIFICANCE_CSV_PATH, dtype={"dimensionality": str, "quantization": str},
                       keep_default_na=False)


@click.command("significance")
def significance():
    """
    Tests every full-corpus run of SIGNIFICANCE_SYSTEMS on SIGNIFICANCE_DATASETS against BM25 (Terrier): a two-sided
    paired t-test per metric (SIGNIFICANCE_METRICS) over all judged queries, Holm-corrected over the systems, written
    to results/significance.csv (overwritten). `repro table` reads it to mark the full-corpus columns of the combined
    CoRE table.
    """
    rows = [row for dataset in SIGNIFICANCE_DATASETS for row in significance_rows(dataset)]
    pd.DataFrame(rows).to_csv(SIGNIFICANCE_CSV_PATH, index=False)
    for row in rows:
        mark = "*" if row["p_holm"] < SIGNIFICANCE_ALPHA else " "
        click.echo(f"{row['dataset']:14s} {row['metric']:8s} {row['script']}/{row['model']:22s} "
                   f"{100 * row['mean']:5.1f} vs {100 * row['baseline_mean']:5.1f}  p_holm={row['p_holm']:.4f} {mark}")
    click.echo(f"Wrote {len(rows)} rows to {SIGNIFICANCE_CSV_PATH}")
