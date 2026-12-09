import fcntl
import os
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def locked(path: str) -> Iterator[None]:
    """
    Exclusive advisory lock (fcntl.flock) on "<path>.lock", held for the duration of the block -- guards one
    read and/or read-modify-write of the CSV at `path` against concurrent readers/writers (see
    repro.results_csv, which does a plain read-then-overwrite of its whole file rather than an atomic append: two concurrent writers can each read a stale snapshot and the
    second write silently discards whatever the first one added, and a concurrent reader can see a
    half-written file).

    Blocks until any other holder -- in this process, or another process on any node, as long as results/ lives
    on a filesystem that supports flock() across clients (e.g. CephFS) -- releases it.

    A dedicated "<path>.lock" file rather than locking `path` itself, so a caller's atomic replace of `path`
    (write to a temp file, then os.replace) is free to swap out its underlying inode without ever touching --
    or needing to re-open -- the lock.
    """
    lock_path = f"{path}.lock"
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
