#!/usr/bin/env bash
#SBATCH --job-name=repro-energy-bench
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
# Runs `repro energy-bench` for one system on one dataset (bm25: CPU only; splade, dense: one GPU).
# Submit it with `slurm/submit.sh energy-bench ...`, which sets --time (slurm/config.sh) and the partition, account and
# GPU (slurm/site.sh); it runs slurm/energy-bench.interactive.sh, which can also be run directly inside an allocation.
# Usage: sbatch [--time=...] slurm/energy-bench.sbatch <bm25|splade|dense> <ir-datasets-id> [repro energy-bench args]
set -euo pipefail
REPRO_ROOT="${SLURM_SUBMIT_DIR}"
source "${REPRO_ROOT}/slurm/log_command.sh"
log_job_command energy-bench.sbatch "$@"
"${REPRO_ROOT}/slurm/energy-bench.interactive.sh" "$@"
