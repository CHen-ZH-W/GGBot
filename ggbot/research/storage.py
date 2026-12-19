"""Durable file-set commits for the JSONL research stores.

The journal is the commit point. Readers take the same file lock and replay a
committed journal before loading either member, so a crash between replacements
cannot expose mismatched snapshots through the stores. Legacy JSONL paths remain
available for inspection and offline editing.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def synchronized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def sync_directory(path: Path) -> None:
    # Windows does not expose POSIX directory fsync. File contents are still
    # flushed before atomic replacement; the journal is replayed on next open.
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class StoreLock:
    """Reentrant thread/process lock with refresh at each outer transaction."""

    def __init__(self, path: Path, refresh: Callable[[], None]) -> None:
        self.path = path
        self.refresh = refresh
        self._thread_lock = threading.RLock()
        self._depth = 0
        self._handle: Any = None

    def __enter__(self) -> StoreLock:
        self._thread_lock.acquire()
        if self._depth:
            self._depth += 1
            return self
        try:
            self._handle = self.path.open("a+b")
            if os.name == "nt":
                if self.path.stat().st_size == 0:
                    self._handle.write(b"\0")
                    self._handle.flush()
                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
            self._depth = 1
            self.refresh()
        except BaseException:
            self._depth = 0
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            self._thread_lock.release()
            raise
        return self

    def __exit__(self, *args: Any) -> None:
        self._depth -= 1
        if not self._depth:
            self._handle.close()
            self._handle = None
        self._thread_lock.release()


class AtomicFileSet:
    """Commit a small set of snapshots using a durable redo journal."""

    def __init__(self, directory: Path, names: tuple[str, ...]) -> None:
        self.directory = directory
        self.names = names
        self.journal = directory / ".snapshot-transaction.json"

    def recover(self) -> None:
        if not self.journal.exists():
            return
        data = json.loads(self.journal.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) != set(self.names):
            raise ValueError(f"Invalid research store transaction: {self.journal}")
        if any(not isinstance(content, str) for content in data.values()):
            raise ValueError(f"Invalid research store transaction content: {self.journal}")
        for name in self.names:
            atomic_write(self.directory / name, data[name])
        self.journal.unlink()
        sync_directory(self.directory)

    def write(self, snapshots: dict[str, str]) -> None:
        if set(snapshots) != set(self.names):
            raise ValueError("A transaction must include every file in the store")
        atomic_write(self.journal, json.dumps(snapshots, ensure_ascii=False))
        self.recover()
