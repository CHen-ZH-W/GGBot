"""Batch paper ingestion orchestration.

The batch layer keeps large multi-paper imports out of the agent
conversation.  Each item still goes through the shared single-paper
ingest path, but the conversation/API only needs to carry a small
batch id and status summary.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ggbot.research.papers.ingest import (
    PaperMetadataEnricher,
    index_paper_for_rag,
    ingest_paper,
)
from ggbot.research.papers.store import PaperStore

logger = logging.getLogger(__name__)

_BATCHES_FILE = "import_batches.jsonl"
_DEFAULT_BATCH_PREVIEW_CHARS = 2500


class PaperBatchIngestStore:
    """JSONL-backed status store for paper import batches."""

    def __init__(self, workspace: Path) -> None:
        self._dir = workspace / "research" / "papers"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / _BATCHES_FILE
        self._jobs: dict[str, dict[str, Any]] = {}
        self._load()

    def create(self, items: list[dict[str, Any]], options: dict[str, Any] | None = None) -> dict[str, Any]:
        now = _now()
        batch_id = f"batch_{uuid.uuid4().hex[:12]}"
        job_items = []
        for index, item in enumerate(items, 1):
            clean = dict(item)
            clean["item_id"] = clean.get("item_id") or f"item_{index}"
            clean["status"] = "queued"
            clean["paper_id"] = ""
            clean["duplicate"] = False
            clean["error"] = ""
            clean["rag"] = {}
            job_items.append(clean)
        job = {
            "batch_id": batch_id,
            "status": "queued",
            "created_at": now,
            "updated_at": now,
            "options": dict(options or {}),
            "items": job_items,
            "summary": _summarise_items(job_items),
        }
        self._jobs[batch_id] = job
        self._save()
        return self.get(batch_id) or job

    def get(self, batch_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(batch_id)
        return json.loads(json.dumps(job)) if job is not None else None

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        jobs = sorted(
            self._jobs.values(),
            key=lambda job: str(job.get("updated_at", "")),
            reverse=True,
        )
        return [self._public_job(job, include_items=False) for job in jobs[: max(1, limit)]]

    def set_status(self, batch_id: str, status: str) -> dict[str, Any] | None:
        job = self._jobs.get(batch_id)
        if job is None:
            return None
        job["status"] = status
        job["updated_at"] = _now()
        job["summary"] = _summarise_items(job.get("items", []))
        self._save()
        return self.get(batch_id)

    def update_item(self, batch_id: str, item_id: str, **changes: Any) -> dict[str, Any] | None:
        job = self._jobs.get(batch_id)
        if job is None:
            return None
        for item in job.get("items", []):
            if item.get("item_id") == item_id:
                item.update(changes)
                break
        job["updated_at"] = _now()
        job["summary"] = _summarise_items(job.get("items", []))
        self._save()
        return self.get(batch_id)

    def public_job(self, batch_id: str, *, include_items: bool = True) -> dict[str, Any] | None:
        job = self._jobs.get(batch_id)
        if job is None:
            return None
        return self._public_job(job, include_items=include_items)

    def _public_job(self, job: dict[str, Any], *, include_items: bool) -> dict[str, Any]:
        public = {
            "batch_id": job.get("batch_id", ""),
            "status": job.get("status", ""),
            "created_at": job.get("created_at", ""),
            "updated_at": job.get("updated_at", ""),
            "summary": job.get("summary", _summarise_items(job.get("items", []))),
            "options": job.get("options", {}),
        }
        if include_items:
            public["items"] = [_public_item(item) for item in job.get("items", [])]
        return public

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
                        job = json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning("Skipping invalid paper batch line: %s", line[:80])
                        continue
                    batch_id = str(job.get("batch_id", ""))
                    if batch_id:
                        job["summary"] = _summarise_items(job.get("items", []))
                        self._jobs[batch_id] = job
        except OSError:
            logger.exception("Failed to load paper batch import store")

    def _save(self) -> None:
        tmp = self._path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for job in self._jobs.values():
                f.write(json.dumps(job, ensure_ascii=False) + "\n")
        tmp.replace(self._path)


class PaperBatchIngestService:
    """Run paper imports as resumable item-level jobs."""

    def __init__(
        self,
        *,
        workspace: Path,
        paper_store: PaperStore,
        rag_client: Any = None,
        memory_store: Any = None,
        metadata_enricher: Any = None,
        batch_store: PaperBatchIngestStore | None = None,
    ) -> None:
        self.workspace = workspace
        self.paper_store = paper_store
        self.rag_client = rag_client
        self.memory_store = memory_store
        self.metadata_enricher = metadata_enricher
        self.store = batch_store or PaperBatchIngestStore(workspace)
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    def create_batch(
        self,
        items: list[dict[str, Any]],
        *,
        options: dict[str, Any] | None = None,
        start: bool = True,
    ) -> dict[str, Any]:
        if not items:
            raise ValueError("at least one paper source is required")
        job = self.store.create(items, options or {})
        if start:
            self.start(job["batch_id"])
        public = self.store.public_job(job["batch_id"])
        return public or job

    def start(self, batch_id: str) -> None:
        task = self._tasks.get(batch_id)
        if task is not None and not task.done():
            return
        self._tasks[batch_id] = asyncio.create_task(self.run_batch(batch_id))

    async def run_batch(self, batch_id: str) -> dict[str, Any] | None:
        job = self.store.get(batch_id)
        if job is None:
            return None
        self.store.set_status(batch_id, "running")
        for item in job.get("items", []):
            if item.get("status") not in {"queued", "failed"}:
                continue
            await self._run_item(batch_id, item, job.get("options", {}))
        final_job = self.store.get(batch_id)
        if final_job is None:
            return None
        summary = final_job.get("summary", {})
        if summary.get("failed") == summary.get("total"):
            status = "failed"
        elif summary.get("failed", 0) > 0:
            status = "completed_with_errors"
        else:
            status = "completed"
        self.store.set_status(batch_id, status)
        return self.store.public_job(batch_id)

    def get_status(self, batch_id: str) -> dict[str, Any] | None:
        return self.store.public_job(batch_id)

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.store.list_recent(limit=limit)

    async def _run_item(self, batch_id: str, item: dict[str, Any], options: dict[str, Any]) -> None:
        item_id = str(item.get("item_id", ""))
        self.store.update_item(batch_id, item_id, status="running", error="")
        try:
            enricher = _budgeted_metadata_enricher(
                self.metadata_enricher,
                enabled=_bool_option(options, "metadata_model", True),
                pdf_text_correction=_bool_option(options, "pdf_text_correction", False),
                max_preview_chars=int(options.get("metadata_preview_chars") or _DEFAULT_BATCH_PREVIEW_CHARS),
            )
            result = await ingest_paper(
                store=self.paper_store,
                rag_client=self.rag_client,
                title=_string_value(item, options, "title"),
                authors=_list_value(item, options, "authors"),
                venue=_string_value(item, options, "venue"),
                year=_int_or_none(item.get("year", options.get("year"))),
                arxiv_id=_optional_string_value(item, options, "arxiv_id"),
                doi=_optional_string_value(item, options, "doi"),
                source_path=item.get("pdf_path") or item.get("source_path"),
                source_url=_string_value(item, options, "source_url"),
                source_filename=_string_value(item, options, "source_filename"),
                collection=_string_value(item, options, "collection"),
                tags=_list_value(item, options, "tags"),
                source_type=_string_value(item, options, "source_type"),
                evidence_type=_string_value(item, options, "evidence_type"),
                authority_level=_string_value(item, options, "authority_level"),
                organization=_string_value(item, options, "organization"),
                version=_string_value(item, options, "version"),
                published_at=_string_value(item, options, "published_at"),
                implementation_status=_string_value(item, options, "implementation_status"),
                topic_tags=_list_value(item, options, "topic_tags"),
                tech_stack=_list_value(item, options, "tech_stack"),
                image_paths=_list_value(item, options, "image_paths"),
                workspace=self.workspace,
                memory_store=self.memory_store,
                metadata_enricher=enricher,
                index_rag=False,
            )
            rag_status = result.rag
            if (
                _bool_option(options, "index_rag", True)
                and self.rag_client is not None
                and result.paper.pdf_path
                and not result.duplicate
                and result.rag.get("indexing")
            ):
                self.store.update_item(
                    batch_id,
                    item_id,
                    status="indexing",
                    paper_id=result.paper.paper_id,
                    duplicate=False,
                    rag=result.rag,
                )
                rag_status = await index_paper_for_rag(
                    store=self.paper_store,
                    rag_client=self.rag_client,
                    paper=result.paper,
                    source_path=result.paper.pdf_path,
                    parsed_text_path=str(result.paper.extra.get("parsed_text_path", "")),
                    evidence_metadata=_rag_metadata_from_extra(result.paper.extra),
                    memory_store=self.memory_store,
                )
            status = "duplicate" if result.duplicate else "imported"
            self.store.update_item(
                batch_id,
                item_id,
                status=status,
                paper_id=result.paper.paper_id,
                title=result.paper.title,
                duplicate=result.duplicate,
                rag=rag_status,
                error="",
            )
        except Exception as exc:
            logger.exception("Batch paper import item failed")
            self.store.update_item(
                batch_id,
                item_id,
                status="failed",
                error=str(exc)[:500],
            )


def _public_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": item.get("item_id", ""),
        "status": item.get("status", ""),
        "paper_id": item.get("paper_id", ""),
        "title": item.get("title", ""),
        "source_filename": item.get("source_filename", ""),
        "duplicate": bool(item.get("duplicate", False)),
        "error": item.get("error", ""),
        "rag": item.get("rag", {}),
    }


def _summarise_items(items: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "total": len(items),
        "queued": 0,
        "running": 0,
        "indexing": 0,
        "imported": 0,
        "duplicates": 0,
        "failed": 0,
    }
    for item in items:
        status = item.get("status")
        if status == "queued":
            counts["queued"] += 1
        elif status == "running":
            counts["running"] += 1
        elif status == "indexing":
            counts["indexing"] += 1
        elif status == "duplicate":
            counts["duplicates"] += 1
        elif status == "failed":
            counts["failed"] += 1
        elif status == "imported":
            counts["imported"] += 1
    return counts


def _budgeted_metadata_enricher(
    metadata_enricher: Any,
    *,
    enabled: bool,
    pdf_text_correction: bool,
    max_preview_chars: int,
) -> Any:
    if not enabled or metadata_enricher is None:
        return None
    if isinstance(metadata_enricher, PaperMetadataEnricher):
        return PaperMetadataEnricher(
            metadata_enricher.provider,
            model=metadata_enricher.model,
            max_preview_chars=max(500, max_preview_chars),
            pdf_parse_enabled=pdf_text_correction,
            max_pdf_parse_chars=min(
                int(getattr(metadata_enricher, "max_pdf_parse_chars", 60000) or 60000),
                12000,
            ),
        )
    return metadata_enricher


def _rag_metadata_from_extra(extra: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in extra.items()
        if key not in {"rag_status", "source_kind"}
    }


def _string_value(item: dict[str, Any], options: dict[str, Any], key: str) -> str:
    value = item.get(key)
    if value in (None, "", []):
        value = options.get(key, "")
    return str(value or "").strip()


def _optional_string_value(item: dict[str, Any], options: dict[str, Any], key: str) -> str | None:
    value = _string_value(item, options, key)
    return value or None


def _list_value(item: dict[str, Any], options: dict[str, Any], key: str) -> list[str]:
    value = item.get(key)
    if value in (None, "", []):
        value = options.get(key, [])
    if isinstance(value, list):
        return [str(part).strip() for part in value if str(part).strip()]
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def _int_or_none(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _bool_option(options: dict[str, Any], key: str, default: bool) -> bool:
    value = options.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _now() -> str:
    return datetime.now(UTC).isoformat()
