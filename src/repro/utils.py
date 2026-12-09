import os
import time
from typing import BinaryIO, Callable

import click
import torch


def write_file_atomic(path: str, write: Callable[[BinaryIO], None], attempts: int = 10, wait: float = 30.0) -> None:
    """
    Writes `path` via `write(file)` into `<path>.tmp`, then renames it into place -- retrying the whole write if
    the filesystem answers with a transient EAGAIN (BlockingIOError). A shared CephFS mount did that
    occasionally and killed SPLADE jobs many hours into encoding; a failed attempt is simply restarted, since
    open(..., "wb") truncates the partial .tmp file. Any other error is raised immediately.
    """
    for attempt in range(1, attempts + 1):
        try:
            with open(f"{path}.tmp", "wb") as f:
                write(f)
            os.replace(f"{path}.tmp", path)
            return
        except BlockingIOError as e:
            if attempt == attempts:
                raise
            click.echo(f"Writing {path} failed ({e}), retrying in {wait:.0f}s (attempt {attempt} of {attempts})...")
            time.sleep(wait)


def count_lines(filepath):
    with open(filepath, "r") as f:
        return sum(1 for _ in f)


def indexing_threads() -> int:
    """
    How many threads pt.terrier.IterDictIndexer (bm25.py, splade.py) should index with: the number of CPUs
    actually usable by this process, matching --cpus-per-task in slurm/{bm25,splade}.sbatch, rather than the
    default threads=1 that leaves the rest of that allocation idle during indexing (and made full-corpus
    builds time out).

    Uses sched_getaffinity (the cgroup-restricted core count) rather than os.cpu_count() (the whole node's),
    since only the former reflects what Slurm actually allocated. Falls back to 1 -- IterDictIndexer's own
    default -- on platforms without sched_getaffinity (e.g. local, macOS testing).

    Note: threads > 1 makes the on-disk document ordering non-deterministic (pyterrier's own warning); ranking
    metrics are unaffected since every document is still indexed with the same terms/weights either way.
    """
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return 1


def cos_sim(a, b):
    """
    Computes the cosine similarity cos_sim(a[i], b[j]) for all i and j.

    Return:
        Matrix with res[i][j]  = cos_sim(a[i], b[j])
    """
    if not isinstance(a, torch.Tensor):
        a = torch.tensor(a).float()

    if not isinstance(b, torch.Tensor):
        b = torch.tensor(b).float()

    if len(a.shape) == 1:
        a = a.unsqueeze(0)

    if len(b.shape) == 1:
        b = b.unsqueeze(0)

    a_norm = torch.nn.functional.normalize(a, p=2, dim=1)
    b_norm = torch.nn.functional.normalize(b, p=2, dim=1)
    return torch.mm(a_norm, b_norm.transpose(0, 1))


def dot_score(a: torch.Tensor, b: torch.Tensor):
    """
    Computes the dot-product dot_prod(a[i], b[j]) for all i and j.

    Return:
        Matrix with res[i][j]  = dot_prod(a[i], b[j])
    """
    if not isinstance(a, torch.Tensor):
        a = torch.tensor(a)

    if not isinstance(b, torch.Tensor):
        b = torch.tensor(b)

    if len(a.shape) == 1:
        a = a.unsqueeze(0)

    if len(b.shape) == 1:
        b = b.unsqueeze(0)

    return torch.mm(a, b.transpose(0, 1))


def hamming_distance(a: torch.Tensor, b: torch.Tensor):
    """
    Computes the negative hamming distance between two batches of binary (0/1-valued) vectors -- negative so
    that, like cos_sim, a higher value means "more similar" (fewer differing bits), which is what callers doing
    a largest-k search expect.

    For 0/1-valued a, b, hamming_distance(a[i], b[j]) == sum(a[i]) + sum(b[j]) - 2 * dot(a[i], b[j]): a and b
    agree on a bit iff a_i * b_i == 1 (both 1) or (1 - a_i) * (1 - b_i) == 1 (both 0); summing the disagreement
    a_i + b_i - 2 * a_i * b_i over all bits gives the Hamming distance directly. This lets the whole pairwise
    distance matrix be computed with a single matmul (GEMM, fast) plus a row/column sum, instead of
    torch.cdist(a, b, p=1) (mathematically equivalent for 0/1 inputs, but not GEMM-optimized and much slower for
    large batches). Only valid for 0/1-valued input -- callers must binarize first.

    Return:
        Matrix with res[i][j] = -hamming_distance(a[i], b[j])
    """
    if not isinstance(a, torch.Tensor):
        a = torch.tensor(a).float()

    if not isinstance(b, torch.Tensor):
        b = torch.tensor(b).float()

    if len(a.shape) == 1:
        a = a.unsqueeze(0)

    if len(b.shape) == 1:
        b = b.unsqueeze(0)

    a_sum = a.sum(dim=1)
    b_sum = b.sum(dim=1)
    dot = torch.mm(a, b.transpose(0, 1))
    return 2 * dot - a_sum.unsqueeze(1) - b_sum.unsqueeze(0)
