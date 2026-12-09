# log_job_command <script name> [args...]: prints the exact command a job was started with at the top of its log.
# Every slurm/*.sbatch calls it as its very first action.
log_job_command() {
    local script_name="$1"
    shift
    echo "================================================================================"
    if [ -n "${REPRO_SUBMIT_COMMAND:-}" ]; then
        echo "Submitted with: ${REPRO_SUBMIT_COMMAND}"
    fi
    echo "Job script:     slurm/${script_name}$( [ "$#" -gt 0 ] && printf ' %q' "$@" )"
    echo "Job ${SLURM_JOB_ID:-?} on $(hostname), started $(date '+%Y-%m-%d %H:%M:%S')"
    echo "================================================================================"
}
