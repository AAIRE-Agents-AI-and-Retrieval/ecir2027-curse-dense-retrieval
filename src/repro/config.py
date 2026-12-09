import os

from ir_measures import parse_measure

# All of these are read from the environment so a Slurm job script can point them at persistent shared storage
# (see slurm/env.sh); the defaults keep working for local, non-cluster runs.
EMBED_FOLDER = os.environ.get("EMBED_FOLDER", "embed")
RESULTS_FOLDER = os.environ.get("RESULTS_FOLDER", "results")
BULK_STORAGE_PATH = os.environ.get("BULK_STORAGE_PATH", "bulk/datasets")
# Where indexes built under BULK_STORAGE_PATH (fast node-local scratch, for Terrier) are persisted to as soon as
# each is built, instead of only when the whole job ends -- see repro.sparse_utils.persist_index. Unset (the
# default) means BULK_STORAGE_PATH is already persistent, so there is nothing to copy.
PERSIST_BULK_STORAGE_PATH = os.environ.get("PERSIST_BULK_STORAGE_PATH")
# Full-corpus TREC run files (repro.runs), the input of `repro pool`.
RUNS_FOLDER = os.environ.get("RUNS_FOLDER", "runs")
# Distractor pools written by `repro pool` (repro.pooling), the input of pooled corpus subsampling.
POOLS_FOLDER = os.environ.get("POOLS_FOLDER", "pools")
# Materialized random-noise datasets written by `repro random-noise` (repro.random_noise): each is registered
# with ir_datasets and can then be evaluated by bm25/splade/dense like any other dataset.
RANDOM_NOISE_FOLDER = os.environ.get("RANDOM_NOISE_FOLDER", "random_noise")

# Embedding vector lengths to evaluate, keyed by model name (repro.cli.dense.get_model_wrapper), since each
# model's maximum dimensionality differs. Each list halves from the model's max dimensionality down to 1/8th
# of it (4 steps), trading finer-grained coverage for evaluation cost -- one full extra pass (quantization x
# similarity x top-k) per dimensionality, per corpus size.
DIMENSIONALITIES = {
    "sbert": [768, 512, 256, 128],
    "jinav5": [768, 512, 256, 128],
    "gemma": [768, 512, 256, 128],
}
CORPUS_CHUNK_SIZE = 50_000
K_VALUES = [1, 3, 5, 10, 20, 100, 200, 300, 500, 1000]
# How many documents per query every system retrieves, and so how deep the run files `repro pool` fuses are.
RUN_DEPTH = max(K_VALUES)

# The metrics every evaluation script (bm25, splade via repro.sparse_utils.evaluate_corpora; dense via
# repro.eval_utils.compute_metrics) reports, as ir_measures Measure objects rather than plain strings -- pandas
# columns in results.csv end up named str(measure) (e.g. "nDCG@10", "AP@10"), so using the same measures in
# both places is what keeps results.csv columns identical across scripts and directly comparable. Uncut "AP"
# is added on top of the K_VALUES cutoffs since that -- together with nDCG@10 and RR@10/R@1000 -- is what
# https://castorini.github.io/pyserini/2cr/msmarco-v1-passage.html reports.
EVAL_METRICS = [parse_measure("AP")] + [
    parse_measure(f"{measure}@{k}")
    for k in K_VALUES
    for measure in ("nDCG", "AP", "R", "P", "RR")
]

# Pooled corpus subsampling (see README.md, "Corpus subsampling"): the core corpus is the relevant documents plus every non-relevant
# document (judged or unjudged) in the top POOL_DEPTHS[dataset] of the RRF-fused full-corpus runs, per query.
# Keyed by exact ir-datasets id rather than by corpus, since the pool depends on the queries of the split.
#
# Each depth is picked so that the worst-case core size |relevant| + k * |queries| stays below
# POOLED_CORE_MAX_SIZE, so the 100k corpus size is always a shared comparison point between random and pooled
# subsampling. For query sets under 100 queries it also aims for below 10k, keeping the 10k point too.
# The real core is smaller, since relevant documents in the top k aren't added again and per-query pools
# overlap. The bound is used instead of the real core size so that k doesn't depend on which systems are in
# the pool: leave-one-out pools, or a different system set, reuse the same depth.
#
#   dataset                                  |queries|  |relevant|   k    worst-case core
#   beir/msmarco/dev                           6,980      7,433      10    77,233  (k <= 13 stays under 100k)
#
# A dataset needs an entry here before it can be pooled -- except the
# PREDEFINED_CORPORA datasets below (CoRE), which can't be pooled at all: their core corpus is fixed by
# construction.
POOLED_CORE_MAX_SIZE = 100_000
# The softer target for query sets smaller than POOLED_CORE_SMALL_QUERY_SET: `repro pool` warns above it.
POOLED_CORE_SMALL_QUERY_SET = 100
POOLED_CORE_SMALL_TARGET_SIZE = 10_000
POOL_DEPTHS = {
    "beir/msmarco/dev": 10,
}

# The runs `repro pool` fuses when no --system is given: one lexical, one learned-sparse and one dense system.
# Names are run names (repro.runs.run_path): the script name, or "dense-<model>" for repro.cli.dense. Pool members
# face their own hardest negatives, which biases pooled results against them (see README.md, "Pooling bias").
POOL_SYSTEMS = ["bm25", "splade", "dense-gemma"]
# The constant of Reciprocal Rank Fusion, score(d) = sum over runs of 1 / (POOL_RRF_K + rank(d)).
POOL_RRF_K = 60

# Datasets that ship their own nested corpus sizes instead of being subsampled by this project: CoRE
# (https://huggingface.co/datasets/PaDaS-Lab/CoRE, registered by our ir-datasets fork, see README.md "CoRE
# dataset"). Evaluated with --corpus-subsampling predefined (their default, and the only strategy they allow):
# see repro.dataset_utils.plan_corpora. Each maps the ir-datasets id of the full corpus to the ids of its smaller
# corpora, smallest (the core corpus: relevant documents plus distractors) first -- each one's documents are a
# prefix of the next one's in docs_iter() order, and of the full corpus'.
#
# CoRE's distractors were pooled from a diverse set of TREC 2023 Deep Learning track runs, none of them one of
# the systems evaluated here -- unlike our own pools (POOL_SYSTEMS), whose members are then favored by pooled
# subsampling (see README.md, "Pooling bias").
PREDEFINED_CORPORA = {
    "core/passage": [
        "core/passage/core",
        "core/passage/10k",
        "core/passage/100k",
        "core/passage/1M",
        "core/passage/10M",
    ],
    "core/document": [
        "core/document/core",
        "core/document/10k",
        "core/document/100k",
        "core/document/1M",
    ],
}
