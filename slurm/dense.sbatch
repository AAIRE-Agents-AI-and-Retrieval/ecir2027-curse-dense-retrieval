#!/usr/bin/env bash
#SBATCH --job-name=repro-dense
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=31G
#SBATCH --output=logs/%x-%j.out
# Runs `repro dense` for one model on one dataset (one GPU).
# Submit it with `slurm/submit.sh dense ...`, which sets --time (slurm/config.sh) and the partition, account and
# GPU (slurm/site.sh); it runs slurm/dense.interactive.sh, which can also be run directly inside an allocation.
# Usage: sbatch [--time=...] slurm/dense.sbatch <sbert|gemma|jinav5> <ir-datasets-id> [repro dense args]
set -euo pipefail
REPRO_ROOT="${SLURM_SUBMIT_DIR}"
source "${REPRO_ROOT}/slurm/log_command.sh"
log_job_command dense.sbatch "$@"
"${REPRO_ROOT}/slurm/dense.interactive.sh" "$@"
