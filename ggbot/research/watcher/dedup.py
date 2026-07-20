"""Watcher deduplication — fingerprint-based duplicate detection.

Prevents the same paper from being surfaced multiple times across
different sources or runs.  Seen fingerprints are persisted to
``workspace/research/watcher/seen.jsonl``.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from ggbot.research.watcher.sources import WatchItem

logger = logging.getLogger(__name__)


class WatcherDedup:
    """Duplicate detector for research watcher items."""

    def __init__(self, workspace: Path) -> None:
        self._workspace = workspace
        self._dir = workspace / "research" / "watcher"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "seen.jsonl"
        self._seen: set[str] = set()
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_duplicate(self, item: WatchItem) -> bool:
        """Check whether an item has already been seen."""
        return self._fingerprint(item) in self._seen

    def deduplicate(self, items: list[WatchItem]) -> list[WatchItem]:
        """Return a new list with duplicates removed."""
        result: list[WatchItem] = []
        for item in items:
            if not self.is_duplicate(item):
                result.append(item)
        return result

    def mark_seen(self, item: WatchItem) -> None:
        """Record an item as seen so it won't appear again."""
        fp = self._fingerprint(item)
        if fp not in self._seen:
            self._seen.add(fp)
            self._save(fp)

    def mark_many_seen(self, items: list[WatchItem]) -> None:
        for item in items:
            self.mark_seen(item)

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
        slug = item.title.lower().strip()
        slug = re.sub(r"[^a-z0-9\s]", "", slug)
        slug = re.sub(r"\s+", " ", slug).strip()
        return f"title:{slug}"

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            with open(self._path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self._seen.add(line)
        except OSError:
            logger.exception("Failed to load seen fingerprints")

    def _save(self, fingerprint: str) -> None:
        try:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(fingerprint + "\n")
        except OSError:
            logger.exception("Failed to persist seen fingerprint")
