"""Watcher item store — manages watch-list items and user interactions.

Items are persisted to ``workspace/research/watcher/items.jsonl``
along with their status (new / accepted / dismissed / ingested).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ggbot.research.watcher.sources import WatchItem

logger = logging.getLogger(__name__)


class WatcherStore:
    """Store for watcher items with accept / dismiss / ingest tracking."""

    def __init__(self, workspace: Path, paper_store: Any = None) -> None:
        self._workspace = workspace
        self._paper_store = paper_store
        self._dir = workspace / "research" / "watcher"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "items.jsonl"
        self._items: dict[str, WatchItem] = {}
        self._statuses: dict[str, str] = {}  # item_id -> status
        self._dismiss_reasons: dict[str, str] = {}
        self._load()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add_items(self, items: list[WatchItem]) -> int:
        """Add new items, skipping those that already exist.  Returns count added."""
        added = 0
        for item in items:
            if item.item_id not in self._items:
                self._items[item.item_id] = item
                self._statuses[item.item_id] = "new"
                added += 1
        if added:
            self._save()
        return added

    def get_items(self, status: str | None = None) -> list[WatchItem]:
        """Return items, optionally filtered by status."""
        result: list[WatchItem] = []
        for item_id, item in self._items.items():
            st = self._statuses.get(item_id, "new")
            if status is None or st == status:
                result.append(item)
        return result

    def get_status(self, item_id: str) -> str:
        return self._statuses.get(item_id, "new")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def accept(self, item_id: str) -> bool:
        """Mark an item as accepted."""
        if item_id not in self._items:
            return False
        self._statuses[item_id] = "accepted"
        self._save()
        return True

    def dismiss(self, item_id: str, reason: str = "") -> bool:
        """Mark an item as dismissed."""
        if item_id not in self._items:
            return False
        self._statuses[item_id] = "dismissed"
        self._dismiss_reasons[item_id] = reason
        self._save()
        return True

    def ingest(
        self,
        item_id: str,
        collection: str = "",
        collection_id: str = "",
    ) -> bool:
        """Mark as ingested and optionally add it to an existing paper collection."""
        if item_id not in self._items:
            return False

        # Auto-create a Paper in the paper store if available
        if self._paper_store is not None:
            try:
                from ggbot.research.papers import Paper
                item = self._items[item_id]
                existing = self._paper_store.find_duplicate(
                    arxiv_id=item.arxiv_id,
                    doi=item.doi,
                    source_url=item.url,
                    title=item.title,
                )
                if existing is not None:
                    self._statuses[item_id] = "duplicate"
                    self._save()
                    return True
                paper = Paper(
                    paper_id=item.item_id.replace(":", "_")[:64],
                    title=item.title,
                    authors=item.authors,
                    source_url=item.url,
                    collection=collection,
                    collection_id=collection_id,
                    arxiv_id=item.arxiv_id or "",
                    doi=item.doi or "",
                    extra={"source": item.source, "published_at": item.published_at},
                )
                self._paper_store.add(paper)
            except Exception:
                logger.exception("Failed to ingest item %s into paper store", item_id)
                return False
        self._statuses[item_id] = "ingested"
        self._save()
        return True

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
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        item_data = data.get("item", {})
                        item = WatchItem(
                            item_id=item_data.get("item_id", ""),
                            title=item_data.get("title", ""),
                            url=item_data.get("url", ""),
                            authors=item_data.get("authors", []),
                            abstract=item_data.get("abstract", ""),
                            source=item_data.get("source", ""),
                            published_at=item_data.get("published_at", ""),
                            doi=item_data.get("doi"),
                            arxiv_id=item_data.get("arxiv_id"),
                            extra=item_data.get("extra", {}),
                        )
                        self._items[item.item_id] = item
                        self._statuses[item.item_id] = data.get("status", "new")
                        if data.get("dismiss_reason"):
                            self._dismiss_reasons[item.item_id] = data["dismiss_reason"]
                    except Exception:
                        logger.warning("Skipping invalid watcher item line")
        except OSError:
            logger.exception("Failed to load watcher items")

    def _save(self) -> None:
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                for item_id, item in self._items.items():
                    record: dict[str, Any] = {
                        "item": {
                            "item_id": item.item_id,
                            "title": item.title,
                            "url": item.url,
                            "authors": item.authors,
                            "abstract": item.abstract,
                            "source": item.source,
                            "published_at": item.published_at,
                            "doi": item.doi,
                            "arxiv_id": item.arxiv_id,
                            "extra": item.extra,
                        },
                        "status": self._statuses.get(item_id, "new"),
                    }
                    if item_id in self._dismiss_reasons:
                        record["dismiss_reason"] = self._dismiss_reasons[item_id]
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.exception("Failed to save watcher items")
