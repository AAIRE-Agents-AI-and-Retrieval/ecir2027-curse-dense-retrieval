# Datasets, models and the --time/--mem budget of every (script, dataset) combination. slurm/submit.sh is the only
# user of time_for/mem_for: no slurm/*.sbatch carries its own --time. Budgets are what the paper's runs needed on
# 16 cores (AMD EPYC) and one A100-80GB, with some headroom.

# The datasets of the paper, besides the random-noise ones (RANDOM_NOISE_DATASETS below). Prefetch each before
# use: slurm/prefetch.sh <ir-datasets-id>
DATASETS=(
    "beir/msmarco/dev"  # MS MARCO v1 passage, dev queries: ablation (Sec. 4.2) and source of the noise corpora
    "core/passage"      # CoRE Passage (Sec. 4.1)
    "core/document"     # CoRE Document (Sec. 4.1)
)

# The noise corpora of the Random Noise experiment (Sec. 3), as `repro random-noise` names them: seeds 42 (no
# suffix), 43 and 44. "random-noise-reimers" is the unfiltered variant reported in the text.
RANDOM_NOISE_DATASETS=(
    "random-noise/beir_msmarco_dev/random-noise-reimers-no-query-words"
    "random-noise/beir_msmarco_dev/random-noise-reimers-no-query-words-43"
    "random-noise/beir_msmarco_dev/random-noise-reimers-no-query-words-44"
    "random-noise/beir_msmarco_dev/random-noise-faker"
    "random-noise/beir_msmarco_dev/random-noise-faker-43"
    "random-noise/beir_msmarco_dev/random-noise-faker-44"
    "random-noise/beir_msmarco_dev/random-noise-reimers"
)

DENSE_MODELS=("sbert" "gemma" "jinav5")

# time_for <script> <dataset>: the --time budget. Every evaluation run indexes or encodes every corpus size
# of the dataset (see README.md, "Corpus subsampling"), not just the full corpus.
time_for() {
    local script="$1" dataset="$2"
    case "${script}:${dataset}" in
        bm25:beir/msmarco/*) echo "04:00:00" ;;
        bm25:core/document) echo "12:00:00" ;;
        bm25:core/passage | bm25:random-noise/*) echo "24:00:00" ;;
        splade:beir/msmarco/*) echo "24:00:00" ;;
        splade:*) echo "48:00:00" ;;
        dense:beir/msmarco/*) echo "04:00:00" ;;
        dense:*) echo "48:00:00" ;;
        pool:*) echo "01:00:00" ;;
        random-noise:*) echo "04:00:00" ;;
        energy-bench:beir/msmarco/*) echo "06:00:00" ;;
        energy-bench:*) echo "12:00:00" ;;
        *) echo "04:00:00" ;;
    esac
}

# mem_for <script> <dataset>: a --mem override for the datasets that need more than the job script's default
# (empty: none). Terrier's indexer and the 100M-document corpora are the memory-hungry cases.
mem_for() {
    local script="$1" dataset="$2"
    case "${script}:${dataset}" in
        bm25:core/passage | bm25:random-noise/*) echo "124G" ;;
        splade:random-noise/* | splade:core/passage) echo "64G" ;;
        *) echo "" ;;
    esac
}
