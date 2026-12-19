"""Batch paper ingestion orchestration.

The batch layer keeps large multi-paper imports out of the agent
conversation.  Each item still goes through the shared single-paper
ingest path, but the conversation/API only needs to carry a small
batch id and status summary.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

from ggbot.research.papers.ingest import (
    PaperIngestResult,
    PaperMetadataEnricher,
    index_paper_for_rag,
    ingest_paper,
)
from ggbot.research.papers.store import PaperStore
from ggbot.research.storage import atomic_write

logger = logging.getLogger(__name__)

_BATCHES_FILE = "import_batches.jsonl"
_DEFAULT_BATCH_PREVIEW_CHARS = 2500
_BATCH_ITEM_RETRY_DELAY_SECONDS = 1.0
_TERMINAL_ITEM_STATUSES = {"imported", "duplicate", "failed"}
BatchCompletionCallback = Callable[[dict[str, Any]], Awaitable[bool | None] | bool | None]


class PaperBatchIngestStore:
    """JSONL-backed status store for paper import batches."""

    def __init__(self, workspace: Path) -> None:
        self._dir = workspace / "research" / "papers"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / _BATCHES_FILE
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._load()

    def create(
        self,
        items: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
        *,
        origin: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            now = _now()
            batch_id = f"batch_{uuid.uuid4().hex[:12]}"
            job_items = []
            for index, item in enumerate(items, 1):
                clean = dict(item)
                clean["item_id"] = clean.get("item_id") or f"item_{index}"
                clean["status"] = "queued"
                clean["paper_id"] = ""
                clean["duplicate"] = False
                clean["duplicate_reason"] = ""
                clean["attempts"] = 0
                clean["error"] = ""
                clean["rag"] = {}
                job_items.append(clean)
            job = {
                "batch_id": batch_id,
                "status": "queued",
                "created_at": now,
                "updated_at": now,
                "options": dict(options or {}),
                "origin": dict(origin or {}),
                "items": job_items,
                "summary": _summarise_items(job_items),
            }
            self._jobs[batch_id] = job
            self._save()
            return self.get(batch_id) or job

    def get(self, batch_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(batch_id)
            return json.loads(json.dumps(job)) if job is not None else None

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(
                self._jobs.values(),
                key=lambda job: str(job.get("updated_at", "")),
                reverse=True,
            )
            return [self._public_job(job, include_items=False) for job in jobs[: max(1, limit)]]

    def set_status(self, batch_id: str, status: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(batch_id)
            if job is None:
                return None
            job["status"] = status
            job["updated_at"] = _now()
            job["summary"] = _summarise_items(job.get("items", []))
            self._save()
            return self.get(batch_id)

    def update_item(self, batch_id: str, item_id: str, **changes: Any) -> dict[str, Any] | None:
        with self._lock:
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

    def mark_completion_notified(self, batch_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(batch_id)
            if job is None:
                return None
            origin = job.setdefault("origin", {})
            origin["completion_notified_at"] = _now()
            job["updated_at"] = _now()
            self._save()
            return self.get(batch_id)

    def public_job(self, batch_id: str, *, include_items: bool = True) -> dict[str, Any] | None:
        with self._lock:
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
        atomic_write(self._path, "".join(
            json.dumps(job, ensure_ascii=False) + "\n" for job in self._jobs.values()
        ))

    def unfinished_ids(self) -> list[str]:
        with self._lock:
            return [
                batch_id for batch_id, job in self._jobs.items()
                if any(item.get("status") not in _TERMINAL_ITEM_STATUSES for item in job.get("items", []))
            ]

    def reset_interrupted(self, batch_id: str) -> None:
        with self._lock:
            job = self._jobs.get(batch_id)
            if job is None:
                return
            changed = False
            for item in job.get("items", []):
                if item.get("status") not in _TERMINAL_ITEM_STATUSES | {"queued"}:
                    item.update(status="queued", recovered=True, error="Interrupted import resumed")
                    changed = True
            if changed:
                job["status"] = "queued"
                job["summary"] = _summarise_items(job.get("items", []))
                self._save()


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
        completion_callback: BatchCompletionCallback | None = None,
        prepare_concurrency: int = 4,
        metadata_concurrency: int = 1,
        index_concurrency: int = 1,
    ) -> None:
        self.workspace = workspace
        self.paper_store = paper_store
        self.rag_client = rag_client
        self.memory_store = memory_store
        self.metadata_enricher = metadata_enricher
        self.store = batch_store or PaperBatchIngestStore(workspace)
        self.completion_callback = completion_callback
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._closing = False
        self._prepare_semaphore = asyncio.Semaphore(_positive_int(prepare_concurrency, 4))
        self._metadata_semaphore = asyncio.Semaphore(_positive_int(metadata_concurrency, 1))
        self._index_semaphore = asyncio.Semaphore(_positive_int(index_concurrency, 1))

    def create_batch(
        self,
        items: list[dict[str, Any]],
        *,
        options: dict[str, Any] | None = None,
        origin: dict[str, Any] | None = None,
        start: bool = True,
    ) -> dict[str, Any]:
        if not items:
            raise ValueError("at least one paper source is required")
        job = self.store.create(items, options or {}, origin=origin)
        if start:
            self.start(job["batch_id"])
        public = self.store.public_job(job["batch_id"])
        return public or job

    def start(self, batch_id: str) -> None:
        if self._closing:
            return
        task = self._tasks.get(batch_id)
        if task is not None and not task.done():
            return
        task = asyncio.create_task(self.run_batch(batch_id), name=f"paper-import:{batch_id}")
        self._tasks[batch_id] = task
        task.add_done_callback(lambda completed: self._task_finished(batch_id, completed))

    def _task_finished(self, batch_id: str, task: asyncio.Task[Any]) -> None:
        if self._tasks.get(batch_id) is task:
            self._tasks.pop(batch_id, None)
        if not task.cancelled() and task.exception() is not None:
            logger.error("Paper batch %s stopped: %s", batch_id, task.exception())

    async def recover_pending(self) -> int:
        """Resume unfinished item checkpoints after the gateway is ready."""
        self._closing = False
        pending = self.store.unfinished_ids()
        for batch_id in pending:
            self.start(batch_id)
        return len(pending)

    async def shutdown(self) -> None:
        # Stop accepting dispatches before the first await. Requests arriving
        # while channels drain may still persist jobs for the next startup.
        self._closing = True
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def run_batch(self, batch_id: str) -> dict[str, Any] | None:
        self.store.reset_interrupted(batch_id)
        job = self.store.get(batch_id)
        if job is None:
            return None
        self.store.set_status(batch_id, "running")
        runnable_items = []
        for item in job.get("items", []):
            if item.get("status") not in {"queued", "failed"}:
                continue
            runnable_items.append(item)
        if runnable_items:
            try:
                await asyncio.gather(*(
                    self._run_item_guarded(batch_id, item, job.get("options", {}))
                    for item in runnable_items
                ))
            except asyncio.CancelledError:
                self.store.reset_interrupted(batch_id)
                raise
        final_job = self.store.get(batch_id)
        if final_job is None:
            return None
        summary = final_job.get("summary", {})
        unfinished = any(
            item.get("status") not in _TERMINAL_ITEM_STATUSES
            for item in final_job.get("items", [])
        )
        if unfinished:
            status = "queued"
        elif summary.get("failed") == summary.get("total"):
            status = "failed"
        elif summary.get("failed", 0) > 0:
            status = "completed_with_errors"
        else:
            status = "completed"
        completed_job = self.store.set_status(batch_id, status)
        if completed_job is not None and not unfinished:
            await self._notify_completion(completed_job)
        return self.store.public_job(batch_id)

    def get_status(self, batch_id: str) -> dict[str, Any] | None:
        return self.store.public_job(batch_id)

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.store.list_recent(limit=limit)

    async def _notify_completion(self, job: dict[str, Any]) -> None:
        origin = job.get("origin", {})
        if (
            self.completion_callback is None
            or origin.get("notify_on_completion") is False
            or not origin.get("session_key")
            or origin.get("completion_notified_at")
        ):
            return
        try:
            result = self.completion_callback(job)
            delivered = await result if inspect.isawaitable(result) else result
            if delivered is not False:
                self.store.mark_completion_notified(str(job.get("batch_id", "")))
        except Exception:
            logger.exception(
                "Paper batch completion notification failed for %s",
                job.get("batch_id", ""),
            )

    async def index_paper(self, paper: Any) -> dict[str, Any]:
        async with self._index_semaphore:
            return await index_paper_for_rag(
                store=self.paper_store,
                rag_client=self.rag_client,
                paper=paper,
                source_path=paper.pdf_path,
                parsed_text_path=str(paper.extra.get("parsed_text_path", "")),
                evidence_metadata=_rag_metadata_from_extra(paper.extra),
                memory_store=self.memory_store,
            )

    async def _run_item_guarded(self, batch_id: str, item: dict[str, Any], options: dict[str, Any]) -> None:
        async with self._prepare_semaphore:
            await self._run_item(batch_id, item, options)

    async def _run_item(self, batch_id: str, item: dict[str, Any], options: dict[str, Any]) -> None:
        item_id = str(item.get("item_id", ""))
        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            current = self.store.get(batch_id) or {}
            item = next(
                (row for row in current.get("items", []) if row.get("item_id") == item_id),
                item,
            )
            self.store.update_item(
                batch_id,
                item_id,
                status="preparing" if attempt == 1 else "retrying",
                attempts=attempt,
                error="",
            )
            try:
                await self._ingest_item(batch_id, item, options)
                return
            except Exception as exc:
                error = _exception_summary(exc)
                source = _item_source(item)
                if attempt < max_attempts:
                    logger.warning(
                        "Batch paper import item %s (%s) attempt %d/%d failed; "
                        "retrying in %.1fs: %s",
                        item_id,
                        source,
                        attempt,
                        max_attempts,
                        _BATCH_ITEM_RETRY_DELAY_SECONDS,
                        error,
                    )
                    self.store.update_item(
                        batch_id,
                        item_id,
                        status="retrying",
                        attempts=attempt,
                        error=error[:500],
                    )
                    await asyncio.sleep(_BATCH_ITEM_RETRY_DELAY_SECONDS)
                    continue
                logger.exception(
                    "Batch paper import item %s (%s) failed after %d attempts: %s",
                    item_id,
                    source,
                    max_attempts,
                    error,
                )
                self.store.update_item(
                    batch_id,
                    item_id,
                    status="failed",
                    attempts=attempt,
                    error=error[:500],
                )

    async def _ingest_item(
        self,
        batch_id: str,
        item: dict[str, Any],
        options: dict[str, Any],
    ) -> None:
        item_id = str(item.get("item_id", ""))
        try:
            existing = self.paper_store.get(str(item.get("paper_id", "")))
            if existing is not None:
                result = PaperIngestResult(
                    paper=existing,
                    rag=dict(existing.extra.get("rag_status", {})),
                )
                await self._finish_ingest_item(batch_id, item, options, result)
                return
            enricher = _budgeted_metadata_enricher(
                self.metadata_enricher,
                enabled=_bool_option(options, "metadata_model", True),
                pdf_text_correction=_bool_option(options, "pdf_text_correction", False),
                max_preview_chars=int(options.get("metadata_preview_chars") or _DEFAULT_BATCH_PREVIEW_CHARS),
                semaphore=self._metadata_semaphore,
                status_callback=lambda status: self.store.update_item(batch_id, item_id, status=status),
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
                collection_id=_string_value(item, options, "collection_id"),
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
            await self._finish_ingest_item(batch_id, item, options, result)
        except Exception:
            raise

    async def _finish_ingest_item(
        self, batch_id: str, item: dict[str, Any], options: dict[str, Any], result: PaperIngestResult,
    ) -> None:
        item_id = str(item.get("item_id", ""))
        rag_status = result.rag
        persisted_rag = result.paper.extra.get("rag_status", {})
        if item.get("recovered") and result.duplicate and persisted_rag.get("indexed"):
            rag_status = {**result.rag, **persisted_rag}
        needs_index = not persisted_rag.get("indexed")
        if (
            _bool_option(options, "index_rag", True)
            and self.rag_client is not None
            and result.paper.pdf_path
            and needs_index
            and (not result.duplicate or item.get("recovered"))
        ):
            self.store.update_item(
                batch_id,
                item_id,
                status="indexing",
                paper_id=result.paper.paper_id,
                duplicate=False,
                rag=result.rag,
            )
            rag_status = await self.index_paper(result.paper)
            if not rag_status.get("indexed"):
                self.store.update_item(batch_id, item_id, rag=rag_status)
                raise RuntimeError(str(rag_status.get("error") or "RAG indexing did not complete"))
        status = "duplicate" if result.duplicate else "imported"
        self.store.update_item(
            batch_id,
            item_id,
            status=status,
            paper_id=result.paper.paper_id,
            title=result.paper.title,
            duplicate=result.duplicate,
            duplicate_reason=str(result.rag.get("duplicate_reason", "")),
            rag=rag_status,
            error="",
        )


def format_batch_completion_message(
    job: dict[str, Any],
    *,
    language: str = "en",
) -> str:
    """Build a compact user-facing completion summary for the origin session."""
    summary = job.get("summary", {})
    total = int(summary.get("total", 0) or 0)
    imported = int(summary.get("imported", 0) or 0)
    duplicates = int(summary.get("duplicates", 0) or 0)
    failed = int(summary.get("failed", 0) or 0)
    status = str(job.get("status", "completed") or "completed")
    use_chinese = language.lower().startswith("zh")
    if use_chinese and status == "failed":
        heading = "原批次执行已结束，存在待处理项目。"
    elif use_chinese and status == "completed_with_errors":
        heading = "原批次执行已结束，存在待处理项目。"
    elif use_chinese:
        heading = "文章批量导入已完成。"
    elif status == "failed":
        heading = "Original batch run finished with items requiring attention."
    elif status == "completed_with_errors":
        heading = "Original batch run finished with items requiring attention."
    else:
        heading = "Paper batch import completed."

    if use_chinese:
        lines = [
            heading,
            f"- 批次 ID：{job.get('batch_id', '')}",
            f"- 总数：{total}",
            f"- 已导入：{imported}",
            f"- 重复：{duplicates}",
            f"- 失败：{failed}",
        ]
    else:
        lines = [
            heading,
            f"- Batch ID: {job.get('batch_id', '')}",
            f"- Total: {total}",
            f"- Imported: {imported}",
            f"- Duplicates: {duplicates}",
            f"- Failed: {failed}",
        ]
    indexed = 0
    index_failed = 0
    failures: list[str] = []
    for item in job.get("items", []):
        rag = item.get("rag", {})
        if rag.get("indexed"):
            indexed += 1
        elif rag.get("status") == "failed" or rag.get("error"):
            index_failed += 1
        if item.get("status") == "failed" and len(failures) < 3:
            source = _item_source(item)
            error = str(item.get("error") or "unknown error")[:240]
            failures.append(f"- {source}: {error}")
    if indexed or index_failed:
        lines.append(
            f"- RAG 已索引：{indexed}"
            if use_chinese
            else f"- RAG indexed: {indexed}"
        )
        if index_failed:
            lines.append(
                f"- RAG 索引失败：{index_failed}"
                if use_chinese
                else f"- RAG indexing failed: {index_failed}"
            )
    if failures:
        lines.extend(["", "失败项目：" if use_chinese else "Failed items:", *failures])
    return "\n".join(lines)


def _public_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": item.get("item_id", ""),
        "status": item.get("status", ""),
        "paper_id": item.get("paper_id", ""),
        "title": item.get("title", ""),
        "source_filename": item.get("source_filename", ""),
        "source_path": item.get("source_path", "") or item.get("pdf_path", ""),
        "source_url": item.get("source_url", ""),
        "duplicate": bool(item.get("duplicate", False)),
        "duplicate_reason": item.get("duplicate_reason", ""),
        "attempts": int(item.get("attempts", 0) or 0),
        "error": item.get("error", ""),
        "rag": item.get("rag", {}),
    }


def _item_source(item: dict[str, Any]) -> str:
    return str(
        item.get("source_filename")
        or item.get("source_url")
        or item.get("source_path")
        or item.get("pdf_path")
        or item.get("item_id")
        or "unknown source"
    )


def _exception_summary(exc: BaseException) -> str:
    message = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {message}" if message else name


def _summarise_items(items: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "total": len(items),
        "queued": 0,
        "preparing": 0,
        "retrying": 0,
        "metadata": 0,
        "text_correction": 0,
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
        elif status == "preparing":
            counts["preparing"] += 1
        elif status == "retrying":
            counts["retrying"] += 1
        elif status == "metadata":
            counts["metadata"] += 1
        elif status == "text_correction":
            counts["text_correction"] += 1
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
    semaphore: asyncio.Semaphore | None = None,
    status_callback: Any = None,
) -> Any:
    if not enabled or metadata_enricher is None:
        return None
    if isinstance(metadata_enricher, PaperMetadataEnricher):
        metadata_enricher = PaperMetadataEnricher(
            metadata_enricher.provider,
            model=metadata_enricher.model,
            max_preview_chars=max(500, max_preview_chars),
            pdf_parse_enabled=pdf_text_correction,
            max_pdf_parse_chars=min(
                int(getattr(metadata_enricher, "max_pdf_parse_chars", 60000) or 60000),
                12000,
            ),
        )
    if semaphore is None:
        return metadata_enricher
    return _SemaphoreMetadataEnricher(metadata_enricher, semaphore, status_callback=status_callback)


class _SemaphoreMetadataEnricher:
    def __init__(self, inner: Any, semaphore: asyncio.Semaphore, *, status_callback: Any = None) -> None:
        self.inner = inner
        self.semaphore = semaphore
        self.status_callback = status_callback
        self.max_preview_chars = getattr(inner, "max_preview_chars", _DEFAULT_BATCH_PREVIEW_CHARS)

    async def enrich(self, *args: Any, **kwargs: Any) -> Any:
        await self._set_status("metadata")
        async with self.semaphore:
            return await self.inner.enrich(*args, **kwargs)

    async def correct_pdf_text(self, *args: Any, **kwargs: Any) -> str:
        corrector = getattr(self.inner, "correct_pdf_text", None)
        if not callable(corrector):
            return ""
        await self._set_status("text_correction")
        async with self.semaphore:
            result = corrector(*args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return str(result or "")

    async def _set_status(self, status: str) -> None:
        if self.status_callback is None:
            return
        with contextlib.suppress(Exception):
            result = self.status_callback(status)
            if inspect.isawaitable(result):
                await result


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


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, parsed)


def _now() -> str:
    return datetime.now(UTC).isoformat()
