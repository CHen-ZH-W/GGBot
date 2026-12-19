"""Watcher item store — manages watch-list items and user interactions.

Items are persisted to ``workspace/research/watcher/items.jsonl``
along with their status (new / accepted / dismissed / ingested).
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from ggbot.research.papers import Paper
from ggbot.research.storage import StoreLock, atomic_write, synchronized
from ggbot.research.watcher.sources import WatchItem

logger = logging.getLogger(__name__)


class WatcherStore:
    """Store for watcher items with accept / dismiss / ingest tracking."""

    def __init__(self, workspace: Path, paper_store: Any = None, *, rag_client: Any = None,
                 metadata_enricher: Any = None, memory_store: Any = None) -> None:
        self._workspace = workspace
        self._paper_store = paper_store
        self._rag = rag_client
        self._metadata_enricher = metadata_enricher
        self._memory_store = memory_store
        self._dir = workspace / "research" / "watcher"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "items.jsonl"
        self._items: dict[str, WatchItem] = {}
        self._statuses: dict[str, str] = {}  # item_id -> status
        self._discovered: dict[str, str] = {}
        self._dismiss_reasons: dict[str, str] = {}
        self._signature = None
        self._lock = StoreLock(self._dir / ".items.lock", self._refresh)

    def _refresh(self) -> None:
        try:
            stat = self._path.stat()
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except FileNotFoundError:
            signature = None
        if self._signature != signature:
            self._load()
            self._signature = signature

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    @synchronized
    def add_items(self, items: list[WatchItem], *, discovered_on: str | None = None) -> int:
        """Add new items, skipping those that already exist.  Returns count added."""
        added = 0
        day = discovered_on or datetime.now(UTC).date().isoformat()
        for item in items:
            if item.item_id not in self._items:
                self._items[item.item_id] = item
                self._statuses[item.item_id] = "new"
                self._discovered[item.item_id] = day
                added += 1
        if added:
            self._save()
        return added

    @synchronized
    def get_items(self, status: str | None = None) -> list[WatchItem]:
        """Return items, optionally filtered by status."""
        result: list[WatchItem] = []
        for item_id, item in self._items.items():
            if status is None or self.get_status(item_id) == status:
                result.append(item)
        return result

    @synchronized
    def digest_items(self, day: str, previous: str) -> list[WatchItem]:
        # Older records have no discovery date. Their published digest is the dated record.
        legacy = set(re.findall(r"^### (.+)\n- \*\*Score\*\*: .*\n- \*\*Source\*\*: .*\n- \*\*URL\*\*: (.*)$",
                                previous, re.MULTILINE))
        return [item for key, item in self._items.items() if self._discovered.get(key) == day or
                (not self._discovered.get(key) and (item.title, item.url) in legacy)]

    @synchronized
    def get_status(self, item_id: str) -> str:
        status = self._statuses.get(item_id, "new")
        if status in {"metadata_only", "ingested"} and self._paper_store is not None:
            item = self._items[item_id]
            paper = self._paper_store.find_duplicate(title=item.title, doi=item.doi,
                                                     arxiv_id=item.arxiv_id, source_url=item.url)
            if paper is not None:
                return "ingested" if paper.pdf_path else "metadata_only"
        return status

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    @synchronized
    def review(self, item_id: str, action: str, reason: str = "") -> bool:
        """Persist a decision without fetching or importing the source."""
        if action not in {"accept", "dismiss"} or (action == "accept" and reason):
            raise ValueError("Use accept or dismiss. Only dismiss takes a reason.")
        if item_id not in self._items:
            return False
        if action == "accept":
            self._statuses[item_id] = "accepted"
            self._dismiss_reasons.pop(item_id, None)
        else:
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
        """Catalogue a discovered item without fetching its full text."""
        return self._catalogue(item_id, collection, collection_id) is not None

    @synchronized
    def _catalogue(self, item_id: str, collection: str, collection_id: str) -> tuple[WatchItem, Paper] | None:
        item = self._items.get(item_id)
        if item is None or self._paper_store is None:
            return None
        candidate = Paper(
            paper_id=uuid.uuid4().hex[:12], title=item.title, authors=item.authors, source_url=item.url,
            collection=collection, collection_id=collection_id, arxiv_id=item.arxiv_id or "", doi=item.doi or "",
            extra={"source": item.source, "published_at": item.published_at, "source_kind": "metadata"},
        )
        try:
            paper, reason = self._paper_store.admit_import(candidate)
        except ValueError:
            logger.exception("Could not catalogue watcher item %s", item_id)
            return None
        self._statuses[item_id] = "duplicate" if reason else "metadata_only"
        self._save()
        return item, paper

    async def ingest_source(self, item_id: str, collection: str, collection_id: str) -> dict | None:
        """Catalogue the item first, then retrieve its source through normal paper admission."""
        from ggbot.research.papers.ingest import index_paper_for_rag, ingest_paper

        catalogued = self._catalogue(item_id, collection, collection_id)
        if catalogued is None:
            return None
        item, paper = catalogued
        rag_status = paper.extra.get("rag_status") or {}
        result = {"paper_id": paper.paper_id, "indexed": bool(rag_status.get("indexed"))}
        status = "duplicate" if paper.pdf_path else "metadata_only"
        if item.url and not paper.pdf_path:
            try:
                imported = await ingest_paper(
                    store=self._paper_store, rag_client=self._rag, workspace=self._workspace,
                    metadata_enricher=self._metadata_enricher, memory_store=self._memory_store,
                    title=item.title, authors=item.authors, arxiv_id=item.arxiv_id, doi=item.doi,
                    source_url=item.url, published_at=item.published_at,
                )
                rag = imported.paper.extra.get("rag_status", {}) if imported.duplicate else imported.rag
                result.update(paper_id=imported.paper.paper_id, indexed=bool(rag.get("indexed")))
                status = "duplicate" if imported.duplicate else "ingested"
                if rag.get("error"):
                    result["error"] = str(rag["error"])
            except (OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
                result["error"] = str(exc)
        elif paper.pdf_path and self._rag is not None and not result["indexed"] and not rag_status.get("indexing"):
            rag = await index_paper_for_rag(store=self._paper_store, rag_client=self._rag, paper=paper,
                                           source_path=paper.pdf_path, parsed_text_path=paper.extra.get("parsed_text_path", ""),
                                           memory_store=self._memory_store)
            result["indexed"] = bool(rag.get("indexed"))
            if rag.get("error"):
                result["error"] = str(rag["error"])
        with self._lock:
            self._statuses[item_id] = status
            self._save()
        return dict(result, status=status)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        self._items.clear()
        self._statuses.clear()
        self._dismiss_reasons.clear()
        self._discovered.clear()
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
                        self._discovered[item.item_id] = data.get("discovered_on", "")
                        if data.get("dismiss_reason"):
                            self._dismiss_reasons[item.item_id] = data["dismiss_reason"]
                    except Exception:
                        logger.warning("Skipping invalid watcher item line")
        except OSError:
            logger.exception("Failed to load watcher items")
            raise

    def _save(self) -> None:
        records = []
        for item_id, item in self._items.items():
            record = {"item": asdict(item), "status": self._statuses.get(item_id, "new")}
            if self._discovered.get(item_id):
                record["discovered_on"] = self._discovered[item_id]
            if item_id in self._dismiss_reasons:
                record["dismiss_reason"] = self._dismiss_reasons[item_id]
            records.append(json.dumps(record, ensure_ascii=False))
        try:
            atomic_write(self._path, "\n".join(records) + "\n")
        except OSError:
            self._load()
            raise
