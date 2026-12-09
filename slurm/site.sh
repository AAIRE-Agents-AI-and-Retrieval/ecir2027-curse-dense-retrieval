# Site-specific settings -- the only file you should need to edit to run this repository's Slurm jobs on your
# cluster. Sourced by slurm/env.sh (every job and interactive script) and slurm/submit.sh.

# Slurm account to charge (sbatch --account). Empty: none is passed.
SLURM_ACCOUNT="${SLURM_ACCOUNT:-}"
# Partitions for CPU-only jobs (bm25, pool, random-noise, energy-bench bm25) and for GPU jobs (splade, dense,
# energy-bench splade/dense). Empty: the cluster's default partition.
CPU_PARTITION="${CPU_PARTITION:-}"
GPU_PARTITION="${GPU_PARTITION:-}"
# GPU request of GPU jobs (sbatch --gres), and an optional --constraint to land on a suitable GPU. Batch sizes
# are tuned for an 80 GB A100 and scaled to the GPU's actual memory (repro.model_wrappers.utils.gpu_batch_size);
# the paper's energy measurements were all taken on an A100-SXM4-80GB.
GPU_GRES="${GPU_GRES:-gpu:1}"
GPU_CONSTRAINT="${GPU_CONSTRAINT:-}"

# Where the large artifacts go: datasets (data/), embeddings (embed/), indexes (bulk/), generated noise corpora
# (random_noise/) and full-corpus run files (runs/). Several TB for the full set of experiments -- see README.md,
# "Disk space". Defaults to the repository root.
DATA_ROOT="${DATA_ROOT:-${REPRO_ROOT}}"

# Node-local scratch directory for building Terrier and Lucene indexes (bm25, splade). Terrier writes many small
# files concurrently, which can fail or crawl on network filesystems; an index built here is copied to
# ${DATA_ROOT}/bulk/ right after it is complete. Empty: build indexes in ${DATA_ROOT}/bulk/ directly.
LOCAL_SCRATCH="${LOCAL_SCRATCH-${TMPDIR:-/tmp}}"

# The Apptainer image built by container/build.sh.
CONTAINER="${CONTAINER:-${REPRO_ROOT}/container/repro.sif}"
