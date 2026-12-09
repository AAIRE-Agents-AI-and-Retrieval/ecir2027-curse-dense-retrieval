#!/usr/bin/env bash
#SBATCH --job-name=repro-pool
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --output=logs/%x-%j.out
# Runs `repro pool` on one dataset (CPU only).
# Submit it with `slurm/submit.sh pool ...`, which sets --time (slurm/config.sh) and the partition, account and
# GPU (slurm/site.sh); it runs slurm/pool.interactive.sh, which can also be run directly inside an allocation.
# Usage: sbatch [--time=...] slurm/pool.sbatch <ir-datasets-id> [repro pool args]
set -euo pipefail
REPRO_ROOT="${SLURM_SUBMIT_DIR}"
source "${REPRO_ROOT}/slurm/log_command.sh"
log_job_command pool.sbatch "$@"
"${REPRO_ROOT}/slurm/pool.interactive.sh" "$@"
