#!/usr/bin/env bash
#SBATCH --job-name=repro-random-noise
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --output=logs/%x-%j.out
# Runs `repro random-noise` for one source dataset (CPU only).
# Submit it with `slurm/submit.sh random-noise ...`, which sets --time (slurm/config.sh) and the partition, account and
# GPU (slurm/site.sh); it runs slurm/random-noise.interactive.sh, which can also be run directly inside an allocation.
# Usage: sbatch [--time=...] slurm/random-noise.sbatch <source-ir-datasets-id> [repro random-noise args]
set -euo pipefail
REPRO_ROOT="${SLURM_SUBMIT_DIR}"
source "${REPRO_ROOT}/slurm/log_command.sh"
log_job_command random-noise.sbatch "$@"
"${REPRO_ROOT}/slurm/random-noise.interactive.sh" "$@"
