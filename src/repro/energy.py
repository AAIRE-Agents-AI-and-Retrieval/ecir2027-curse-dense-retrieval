import os
import platform
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

import click
import pandas as pd
import psutil

from repro.config import RESULTS_FOLDER
from repro.file_lock import locked

# Energy and resource measurements of every bm25/splade/dense run, one row per (system, corpus, phase)
# that actually did work -- see README.md, "Measuring energy". Kept apart from results.csv:
# a results.csv row is recomputed identically on any node, while these depend on the hardware and on what was
# cached, so they are only ever overwritten by a new measurement of the same work.
ENERGY_CSV_PATH = os.path.join(RESULTS_FOLDER, "energy.csv")

# results.csv's key columns (repro.results_csv.RESULT_KEY_COLUMNS) plus the phase:
# - "encode": the document encoder's forward passes (dense embedding stores, SPLADE's encoding cache), for the
#   largest corpus of the run -- which the other corpora are then evaluated from without encoding anything again.
# - "index": building one corpus' index (Terrier or Lucene). Dense retrieval has no index to
#   build: its "index" is the "encode" phase's embeddings, searched exhaustively.
# - "load": opening one corpus' index for retrieval (bm25/splade).
# - "query": encoding the queries and retrieving the top RUN_DEPTH for all of them -- for one corpus
#   (bm25/splade), or for every (corpus, dimensionality, quantization) config of one dense scan at once
#   (see repro.eval_utils.search: "dimensionality"/"quantization" are then only set if the scan had a single one).
ENERGY_KEY_COLUMNS = ["script", "model", "dataset", "subsampling", "corpus_size", "dimensionality", "quantization",
                      "phase"]

# Estimates for what can't be measured from inside a job: Slurm's own energy accounting here
# (AcctGatherEnergyType=acct_gather_energy/rapl) reads the RAPL counters of the whole node -- every job sharing
# it, and no GPU -- and /sys/class/powercap isn't readable by users, so CPU and memory energy are estimated the
# Green Algorithms way (Lannelongue et al., 2021): CPU time x power per core, and memory x time x power per GB.
# Both are recorded as raw cpu_s/peak_rss_gb/wall_s too, so they can be recomputed with better constants (e.g. the
# TDP per core of the cpu_model a row ran on).
CPU_WATTS_PER_CORE = float(os.environ.get("REPRO_CPU_WATTS_PER_CORE", "12.0"))
MEMORY_WATTS_PER_GB = 0.3725

# How often peak memory (process RSS) is sampled while a phase runs.
SAMPLE_INTERVAL_S = 1.0


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


class _GpuCounters:
    """
    NVML's cumulative energy counters (nvmlDeviceGetTotalEnergyConsumption, in mJ; Volta or newer) of the GPUs this
    process can see -- only those, by UUID, not every GPU of the node, which NVML would enumerate. Slurm allocates
    GPUs exclusively, so a GPU's energy is this job's. An allocated GPU's idle draw counts too (e.g. while SPLADE's
    Terrier indexing runs on the CPU): the job holds it either way.
    """

    def __init__(self):
        self.handles: List[Any] = []
        self.names: List[str] = []
        try:
            import pynvml
            import torch
        except ImportError as e:
            click.echo(f"GPU energy not measured: {e} (nvidia-ml-py is a dependency, rebuild the container)")
            return
        if not torch.cuda.is_available():
            return
        try:
            pynvml.nvmlInit()
            for i in range(torch.cuda.device_count()):
                uuid = str(torch.cuda.get_device_properties(i).uuid)
                handle = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")
                pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)  # raises if unsupported
                self.handles.append(handle)
                self.names.append(pynvml.nvmlDeviceGetName(handle))
        except Exception as e:  # pynvml.NVMLError, or an older torch without .uuid
            click.echo(f"GPU energy not measured: {e}")
            self.handles, self.names = [], []

    def read_mj(self) -> Optional[int]:
        if not self.handles:
            return None
        import pynvml

        return sum(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) for handle in self.handles)


_gpu_counters: Optional[_GpuCounters] = None


def _gpus() -> _GpuCounters:
    global _gpu_counters
    if _gpu_counters is None:
        _gpu_counters = _GpuCounters()
    return _gpu_counters


def _cpu_seconds(process: psutil.Process) -> float:
    # Terrier's and Lucene's threads all run inside this process (PyTerrier's JVM is embedded via
    # jnius), so its own CPU time covers them; children are counted too, for anything that forks.
    times = process.cpu_times()
    return times.user + times.system + times.children_user + times.children_system


class _PeakMemory(threading.Thread):
    """Samples this process' RSS every SAMPLE_INTERVAL_S until stopped, keeping the maximum."""

    def __init__(self, process: psutil.Process):
        super().__init__(daemon=True)
        self.process = process
        self.peak = process.memory_info().rss
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.wait(SAMPLE_INTERVAL_S):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def stop(self) -> int:
        self._stop_event.set()
        self.join()
        return max(self.peak, self.process.memory_info().rss)


@contextmanager
def measure(key: Optional[Dict[str, Any]], phase: str, **counts: int) -> Iterator[Dict[str, int]]:
    """
    Measures one phase of a run and upserts its row into ENERGY_CSV_PATH -- only once the block completes; a
    phase that raises (or a job killed at its time limit) leaves no row, rather than a misleadingly cheap one.

    Recorded: wall time, CPU time, GPU energy (NVML, all of this process' GPUs), peak process RSS and peak GPU
    memory allocated by torch, the estimated CPU and memory energy (see CPU_WATTS_PER_CORE), plus the hardware
    it ran on and the Slurm job id.

    Args:
        key: results.csv-style key columns of the row (script, model, dataset, subsampling, corpus_size, and
            dimensionality/quantization where they apply). None measures nothing, for callers that only
            measure some of their invocations.
        phase: See ENERGY_KEY_COLUMNS.
        counts: Work done in this phase, to normalize by -- num_docs (documents indexed/encoded), num_queries.

    Yields:
        The counts dict, for counts only known once the phase is done (e.g. how many documents actually needed
        encoding, rather than being resumed from an earlier job's chunks).
    """
    if key is None:
        yield counts
        return
    process = psutil.Process()
    gpus = _gpus()
    torch = None
    if gpus.handles:
        import torch

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    memory = _PeakMemory(process)
    memory.start()
    gpu_start = gpus.read_mj()
    cpu_start = _cpu_seconds(process)
    wall_start = time.monotonic()
    try:
        yield counts
    finally:
        # Stop sampling either way; only a completed phase gets a row (see below).
        peak_rss = memory.stop()
    if torch is not None:
        torch.cuda.synchronize()
    wall_s = time.monotonic() - wall_start
    cpu_s = _cpu_seconds(process) - cpu_start
    gpu_end = gpus.read_mj()
    gpu_energy_j = None if gpu_start is None else (gpu_end - gpu_start) / 1000
    cpu_energy_j = cpu_s * CPU_WATTS_PER_CORE
    peak_rss_gb = peak_rss / 1e9
    memory_energy_j = peak_rss_gb * MEMORY_WATTS_PER_GB * wall_s

    row = {
        **{col: "" if key.get(col) is None else str(key.get(col)) for col in ENERGY_KEY_COLUMNS},
        "phase": phase,
        **counts,
        "wall_s": round(wall_s, 3),
        "cpu_s": round(cpu_s, 3),
        "gpu_energy_j": "" if gpu_energy_j is None else round(gpu_energy_j, 3),
        "cpu_energy_j_est": round(cpu_energy_j, 3),
        "memory_energy_j_est": round(memory_energy_j, 3),
        "total_energy_j": round((gpu_energy_j or 0) + cpu_energy_j + memory_energy_j, 3),
        "peak_rss_gb": round(peak_rss_gb, 3),
        "peak_gpu_memory_gb": "" if torch is None else round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "cpu_model": _cpu_model(),
        "gpus": ";".join(gpus.names),
        "cpu_watts_per_core": CPU_WATTS_PER_CORE,
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    click.echo(
        f"[energy] {phase}: {wall_s:.1f}s wall, {cpu_s:.1f}s CPU, "
        f"GPU {'n/a' if gpu_energy_j is None else f'{gpu_energy_j / 3600:.2f} Wh'}, "
        f"total ~{row['total_energy_j'] / 3600:.2f} Wh"
    )
    _save(row)


def _save(row: Dict[str, Any]) -> None:
    """Upserts one row into ENERGY_CSV_PATH by its ENERGY_KEY_COLUMNS (see repro.results_csv.save_result)."""
    os.makedirs(os.path.dirname(ENERGY_CSV_PATH) or ".", exist_ok=True)
    with locked(ENERGY_CSV_PATH):
        df = pd.read_csv(ENERGY_CSV_PATH, dtype=str, keep_default_na=False) if os.path.exists(ENERGY_CSV_PATH) \
            else pd.DataFrame(columns=ENERGY_KEY_COLUMNS)
        if not df.empty:
            same = pd.Series(True, index=df.index)
            for col in ENERGY_KEY_COLUMNS:
                same &= df[col] == row[col]
            df = df[~same]
        df = pd.concat([df, pd.DataFrame([{k: str(v) for k, v in row.items()}])], ignore_index=True)
        df = df.sort_values(by=ENERGY_KEY_COLUMNS, kind="stable").reset_index(drop=True)
        tmp_path = f"{ENERGY_CSV_PATH}.tmp"
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, ENERGY_CSV_PATH)
