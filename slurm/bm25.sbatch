#!/usr/bin/env bash
#SBATCH --job-name=repro-bm25
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=31G
#SBATCH --output=logs/%x-%j.out
# Runs `repro bm25` on one dataset (CPU only).
# Submit it with `slurm/submit.sh bm25 ...`, which sets --time (slurm/config.sh) and the partition, account and
# GPU (slurm/site.sh); it runs slurm/bm25.interactive.sh, which can also be run directly inside an allocation.
# Usage: sbatch [--time=...] slurm/bm25.sbatch <ir-datasets-id> [repro bm25 args, e.g. --mode elasticsearch]
set -euo pipefail
REPRO_ROOT="${SLURM_SUBMIT_DIR}"
source "${REPRO_ROOT}/slurm/log_command.sh"
log_job_command bm25.sbatch "$@"
"${REPRO_ROOT}/slurm/bm25.interactive.sh" "$@"
