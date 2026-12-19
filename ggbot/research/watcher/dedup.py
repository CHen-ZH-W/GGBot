"""Watcher deduplication — fingerprint-based duplicate detection.

Prevents the same paper from being surfaced multiple times across
different sources or runs.  Seen fingerprints are persisted to
``workspace/research/watcher/seen.jsonl``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ggbot.research.storage import StoreLock, atomic_write, synchronized
from ggbot.research.watcher.sources import WatchItem


class WatcherDedup:
    """Duplicate detector for research watcher items."""

    def __init__(self, workspace: Path) -> None:
        self._workspace = workspace
        self._dir = workspace / "research" / "watcher"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "seen.jsonl"
        self._seen: set[str] = set()
        self._lock = StoreLock(self._dir / ".seen.lock", self._load)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @synchronized
    def is_duplicate(self, item: WatchItem) -> bool:
        """Check whether an item has already been seen."""
        return self._fingerprint(item) in self._seen

    @synchronized
    def deduplicate(self, items: list[WatchItem]) -> list[WatchItem]:
        """Return a new list with duplicates removed."""
        result: list[WatchItem] = []
        seen = set(self._seen)
        for item in items:
            fingerprint = self._fingerprint(item)
            if fingerprint not in seen:
                result.append(item)
                seen.add(fingerprint)
        return result

    def mark_seen(self, item: WatchItem) -> None:
        """Record an item as seen so it won't appear again."""
        self.mark_many_seen([item])

    @synchronized
    def mark_many_seen(self, items: list[WatchItem]) -> None:
        seen = self._seen.union(self._fingerprint(item) for item in items)
        if seen != self._seen:
            atomic_write(self._path, "\n".join(sorted(seen)) + "\n")
            self._seen = seen

    @contextmanager
    def batch(self, items: list[WatchItem]) -> Iterator[list[WatchItem]]:
        """Commit fingerprints only after the caller saves the items and daily digest."""
        with self._lock:
            fresh = self.deduplicate(items)
            yield fresh
            self.mark_many_seen(fresh)

    # ------------------------------------------------------------------
    # Fingerprinting
    # ------------------------------------------------------------------

    @staticmethod
    def _fingerprint(item: WatchItem) -> str:
        """Compute a stable fingerprint for deduplication.

        Priority: doi > arxiv_id > url > title_slug
        """
        if item.doi:
            return f"doi:{item.doi.lower().strip()}"
        if item.arxiv_id:
            return f"arxiv:{item.arxiv_id.lower().strip()}"
        if item.url:
            return f"url:{item.url.lower().strip()}"
        # Title slug — lowercase, remove punctuation, collapse whitespace
        slug = unicodedata.normalize("NFKC", item.title).casefold().strip()
        slug = re.sub(r"[^\w\s]", "", slug)
        slug = re.sub(r"\s+", " ", slug).strip()
        return f"title:{slug}" if slug else f"id:{item.item_id}"

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        try:
            self._seen = set(filter(None, self._path.read_text(encoding="utf-8").splitlines()))
        except FileNotFoundError:
            self._seen.clear()
