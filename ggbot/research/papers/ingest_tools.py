"""Ingest, replace and batch-import paper sources."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.papers.article_assets import article_directory
from ggbot.research.papers.article_download import download_result
from ggbot.research.papers.batch import PaperBatchIngestService
from ggbot.research.papers.ingest import ingest_paper, replace_paper_source
from ggbot.research.papers.library_tools import source_fields
from ggbot.research.papers.store import PaperStore
from ggbot.tools.base import Tool, ToolContext


class _PaperBatchTool(Tool):
    """Use the same persistent batch service for submission and status."""

    def __init__(
        self,
        store: PaperStore,
        rag_client: Any = None,
        memory_store: Any = None,
        metadata_enricher: Any = None,
        batch_service: PaperBatchIngestService | None = None,
    ) -> None:
        self._store = store
        self._rag = rag_client
        self._memory = memory_store
        self._metadata_enricher = metadata_enricher
        self._batch_service = batch_service

    def _service(self, ctx: ToolContext) -> PaperBatchIngestService:
        if self._batch_service is None:
            self._batch_service = PaperBatchIngestService(
                workspace=ctx.workspace,
                paper_store=self._store,
                rag_client=self._rag,
                memory_store=self._memory,
                metadata_enricher=self._metadata_enricher,
            )
        return self._batch_service


class PaperIngestTool(_PaperBatchTool):
    """Single-paper imports finish in this call. Batches have a durable job ID."""

    name = "paper_ingest"
    description = (
        "Import one paper by title, local PDF/Markdown path or public URL. A path with "
        "source_url denotes a temporary conversation capture removed after indexing. "
        "For a background batch use sources instead of single-paper fields, then check "
        "paper_batch_status. Classify each source independently using an existing ID "
        "from paper_list(scope=collections) only for clear matches. Never set shared batch tags."
    )
    managed_description = (
        "Import one discovery by source_url or title. Use an existing collection_id from "
        "paper_list(scope=collections) only for a clear match."
    )

    @staticmethod
    def _single_fields() -> dict[str, Any]:
        return {
            "title": {"type": "string"},
            "authors": {"type": "array", "items": {"type": "string"}},
            "venue": {"type": "string"},
            "year": {"type": "integer"},
            "arxiv_id": {"type": "string"},
            "doi": {"type": "string"},
            "pdf_path": {"type": "string", "pattern": r"\S", "description": "Local PDF, Markdown or text."},
            "source_path": {"type": "string", "pattern": r"\S", "description": "Alias for pdf_path."},
            "temporary_source": {
                "type": "boolean", "default": False,
                "description": "Delete a chat-created workspace copy after indexing. Never use for a user's file.",
            },
            "source_url": {"type": "string", "pattern": r"\S", "description": "Public URL for full article or PDF."},
            "image_paths": {"type": "array", "items": {"type": "string"}},
            "collection_id": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "published_at": {"type": "string"},
            **source_fields(importing=True),
        }

    @classmethod
    def _batch_fields(cls) -> dict[str, Any]:
        single = cls._single_fields()
        item = {k: single[k] for k in (
            "pdf_path", "source_path", "source_url", "title", "authors", "doi", "arxiv_id", "collection_id",
        )}
        item["source_filename"] = {"type": "string"}
        return {
            "sources": {
                "type": "array", "minItems": 1,
                "items": {
                    "type": "object", "properties": item, "additionalProperties": False,
                    "anyOf": [{"required": [k]} for k in ("pdf_path", "source_path", "source_url")],
                    "not": {"required": ["pdf_path", "source_path"]},
                },
            },
            "notify_on_completion": {"type": "boolean", "default": True},
            "metadata_model": {"type": "boolean", "default": True},
            "metadata_preview_chars": {"type": "integer", "minimum": 1, "default": 2500},
            "pdf_text_correction": {"type": "boolean", "default": False},
        }

    @property
    def parameters(self) -> dict[str, Any]:
        return self.parameters_for(managed=False)

    def parameters_for(self, *, managed: bool) -> dict[str, Any]:
        single = self._single_fields()
        if managed:
            # A monitor can import a discovery, never select or remove a workspace file.
            for key in ("pdf_path", "source_path", "temporary_source", "image_paths"):
                single.pop(key)
            return {
                "type": "object", "properties": single, "additionalProperties": False,
                "anyOf": [{"required": ["title"]}, {"required": ["source_url"]}],
            }
        batch = self._batch_fields()
        return {
            "type": "object", "properties": {**single, **batch}, "additionalProperties": False,
            "if": {"required": ["sources"]},
            "then": {"propertyNames": {"enum": list(batch)}},
            "else": {
                "propertyNames": {"enum": list(single)},
                "anyOf": [{"required": [k]} for k in ("title", "pdf_path", "source_path", "source_url")],
                "not": {"required": ["pdf_path", "source_path"]},
            },
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.managed_run and arguments.keys() - self.parameters_for(managed=True)["properties"].keys():
            return ToolResult("", self.name, "Managed imports accept one URL or metadata only.", is_error=True)
        if "sources" in arguments:
            return await self._queue_batch(arguments, ctx)
        if arguments.keys() & self._batch_fields().keys():
            return ToolResult("", self.name, "Batch options require sources.", is_error=True)
        title = str(arguments.get("title", "")).strip()
        if not title and not (arguments.get("pdf_path") or arguments.get("source_path") or arguments.get("source_url")):
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="Paper title is required when no PDF or Markdown source is provided.",
                is_error=True,
            )

        try:
            result = await ingest_paper(
                store=self._store,
                rag_client=self._rag,
                title=title,
                authors=arguments.get("authors", []),
                venue=str(arguments.get("venue", "")),
                year=arguments.get("year"),
                arxiv_id=arguments.get("arxiv_id"),
                doi=arguments.get("doi"),
                source_path=arguments.get("pdf_path") or arguments.get("source_path"),
                source_url=str(arguments.get("source_url", "")),
                collection=str(arguments.get("collection", "")),
                collection_id=str(arguments.get("collection_id", "")),
                tags=arguments.get("tags"),
                source_type=str(arguments.get("source_type", "")),
                evidence_type=str(arguments.get("evidence_type", "")),
                authority_level=str(arguments.get("authority_level", "")),
                organization=str(arguments.get("organization", "")),
                version=str(arguments.get("version", "")),
                published_at=str(arguments.get("published_at", "")),
                implementation_status=str(arguments.get("implementation_status", "")),
                topic_tags=arguments.get("topic_tags"),
                tech_stack=arguments.get("tech_stack"),
                image_paths=arguments.get("image_paths", []),
                workspace=ctx.workspace,
                memory_store=self._memory,
                metadata_enricher=self._metadata_enricher,
            )
        except (OSError, ValueError) as exc:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=str(exc),
                is_error=True,
            )

        rag = result.rag
        source_deleted = False
        conversation_web_capture = bool(
            (arguments.get("pdf_path") or arguments.get("source_path"))
            and str(arguments.get("source_url", "")).strip()
        )
        if (
            arguments.get("temporary_source") is True or conversation_web_capture
        ) and (rag.get("indexed") or result.duplicate):
            source_deleted = _delete_temporary_source(
                arguments.get("pdf_path") or arguments.get("source_path"),
                workspace=ctx.workspace,
                library_path=result.paper.pdf_path,
            )
        if result.duplicate:
            cleanup_line = "\nTemporary conversation source deleted." if source_deleted else ""
            reason = str(rag.get("duplicate_reason", "")).strip()
            reason_line = f" Matched by: {reason}." if reason else ""
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    f"Duplicate skipped: **{result.paper.title}** already exists "
                    f"(ID: {result.paper.paper_id}).{reason_line} "
                    "No new library or RAG entry was created."
                    f"{cleanup_line}"
                ),
            )

        rag_line = ""
        if rag.get("indexed"):
            rag_line = (
                f"\nRAG indexed: {rag.get('chunk_count', 0)} chunk(s) "
                f"in collection '{result.paper.collection}'."
            )
        elif rag.get("error"):
            rag_line = f"\nRAG indexing failed: {rag['error']}"

        article_line = ""
        source = Path(result.paper.pdf_path) if result.paper.pdf_path else None
        if source and article_directory(source):
            details = download_result(source, ctx.workspace, result.paper.source_url)
            saved = len(details["image_paths"])
            total = saved + len(details["missing_images"])
            article_line = (
                f"\nFull article: {details['document_path']}\nImages saved: {saved}/{total}"
                f"\nSource manifest: {details['manifest_path']}"
            )
            if details["warnings"]:
                article_line += "\n" + "\n".join(details["warnings"])
        cleanup_line = "\nTemporary conversation source deleted." if source_deleted else ""
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=(
                f"Paper ingested: **{result.paper.title}** "
                f"(ID: {result.paper.paper_id}){article_line}{rag_line}{cleanup_line}"
            ),
        )

    async def _queue_batch(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw_sources = arguments.get("sources", [])
        if not isinstance(raw_sources, list) or not raw_sources:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="At least one paper source is required.",
                is_error=True,
            )
        if arguments.get("collection_id") or arguments.get("collection"):
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    "Batch-level collection binding is not supported. Call "
                    "paper_list(scope=collections) and set collection_id independently on each source "
                    "only when that paper clearly matches an existing collection."
                ),
                is_error=True,
            )
        if arguments.get("tags"):
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    "Batch-level tags are not supported because each paper must be "
                    "classified from its own content. Omit tags and let the per-paper "
                    "metadata pass derive them independently."
                ),
                is_error=True,
            )
        if arguments.keys() - self._batch_fields().keys():
            return ToolResult("", self.name, "Do not mix single-paper and batch fields.", is_error=True)
        items = []
        for index, source in enumerate(raw_sources, 1):
            if not isinstance(source, dict):
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output=f"Source {index} must be an object.",
                    is_error=True,
                )
            if not (source.get("pdf_path") or source.get("source_path") or source.get("source_url")):
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output=f"Source {index} needs pdf_path, source_path, or source_url.",
                    is_error=True,
                )
            item = dict(source)
            try:
                target = self._store.resolve_collection(
                    collection_id=str(item.get("collection_id", "")),
                    collection=str(item.get("collection", "")),
                )
            except ValueError as exc:
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output=f"Source {index}: {exc}",
                    is_error=True,
                )
            if target is not None:
                item["collection_id"] = target.collection_id
                item["collection"] = self._store.collection_path(target.collection_id)
            items.append(item)
        options = {
            "metadata_model": arguments.get("metadata_model", True),
            "metadata_preview_chars": arguments.get("metadata_preview_chars", 2500),
            "pdf_text_correction": arguments.get("pdf_text_correction", False),
            "index_rag": True,
        }
        try:
            service = self._service(ctx)
            origin = {"session_key": ctx.session_key, "channel": ctx.channel}
            if arguments.get("notify_on_completion") is False:
                origin["notify_on_completion"] = False
            job = service.create_batch(
                items,
                options=options,
                origin=origin,
                start=True,
            )
            await asyncio.sleep(0)
        except ValueError as exc:
            return ToolResult(tool_call_id="", name=self.name, output=str(exc), is_error=True)
        summary = job.get("summary", {})
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=(
                f"Paper batch queued: {summary.get('total', len(items))} item(s). "
                f"Batch ID: {job.get('batch_id')}. "
                "Import is continuing in the background. "
                + ("A completion summary will be posted here automatically. "
                   if arguments.get("notify_on_completion", True) else "Silent completion selected. ")
                + "Use paper_batch_status with this ID for on-demand progress."
            ),
        )


class PaperReplaceSourceTool(Tool):
    """Replace an existing paper source and synchronise its RAG document."""

    def __init__(self, store: PaperStore, rag_client: Any = None) -> None:
        self._store = store
        self._rag = rag_client

    @property
    def name(self) -> str:
        return "paper_replace_source"

    @property
    def description(self) -> str:
        return (
            "Replace the PDF or Markdown source of an existing paper without creating a "
            "duplicate. This is the required tool when a paper was indexed from the wrong "
            "file or URL: it keeps the paper_id and metadata, updates the live PaperStore, "
            "rebuilds that paper's LocalRAG chunks and Chroma vectors from the new source, "
            "then removes the old managed file. Do not edit papers.jsonl or paper files "
            "directly."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "string",
                    "description": "Existing paper ID whose source should be replaced.",
                },
                "pdf_path": {
                    "type": "string",
                    "description": "Local PDF or Markdown path to use as the new source.",
                },
                "source_url": {
                    "type": "string",
                    "description": (
                        "Optional HTTP(S) PDF/Markdown/HTML source URL. When pdf_path is "
                        "omitted, the URL is downloaded into the managed paper library."
                    ),
                },
            },
            "required": ["paper_id"],
        }

    @property
    def read_only(self) -> bool:
        return False

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        paper_id = str(arguments.get("paper_id", "")).strip()
        source_path = arguments.get("pdf_path") or arguments.get("source_path")
        source_url = arguments.get("source_url")
        if not paper_id:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="paper_id is required.",
                is_error=True,
            )
        if not source_path and not str(source_url or "").strip():
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="pdf_path or source_url is required.",
                is_error=True,
            )
        try:
            result = await replace_paper_source(
                store=self._store,
                rag_client=self._rag,
                paper_id=paper_id,
                source_path=source_path,
                source_url=(str(source_url).strip() if source_url is not None else None),
                workspace=ctx.workspace,
            )
        except (OSError, ValueError) as exc:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"Paper source replacement failed: {exc}",
                is_error=True,
            )
        cleanup = " Old managed source deleted." if result.old_file_deleted else ""
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=(
                f"Paper source replaced: **{result.paper.title}** "
                f"(ID: {result.paper.paper_id}). RAG indexed "
                f"{result.rag.get('chunk_count', 0)} chunk(s) from "
                f"{result.paper.pdf_path}.{cleanup}"
            ),
        )


class PaperBatchStatusTool(_PaperBatchTool):
    """Read compact status for a paper import batch."""

    @property
    def name(self) -> str:
        return "paper_batch_status"

    @property
    def description(self) -> str:
        return (
            "Check a compact status summary for a queued paper batch import. "
            "If items failed, the result includes their source and error so they can be "
            "retried with paper_ingest or an alternate source URL instead of being abandoned."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "batch_id": {"type": "string", "description": "Batch ID returned by paper_ingest."},
            },
            "required": ["batch_id"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        batch_id = str(arguments.get("batch_id", "")).strip()
        if not batch_id:
            return ToolResult(tool_call_id="", name=self.name, output="batch_id is required.", is_error=True)
        service = self._service(ctx)
        job = service.get_status(batch_id)
        if job is None:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"Paper batch '{batch_id}' not found.",
                is_error=True,
            )
        summary = job.get("summary", {})
        failures = [
            item
            for item in job.get("items", [])
            if item.get("status") == "failed"
        ]
        duplicates = [
            item
            for item in job.get("items", [])
            if item.get("status") == "duplicate"
        ]
        failure_lines = []
        for item in failures[:5]:
            source = (
                item.get("source_filename")
                or item.get("source_url")
                or item.get("source_path")
                or item.get("item_id")
                or "unknown source"
            )
            failure_lines.append(
                f"- {source}: {str(item.get('error') or 'unknown error')[:240]}"
            )
        failure_detail = (
            "\nFailed items (retry these with paper_ingest or an alternate URL):\n"
            + "\n".join(failure_lines)
            if failure_lines
            else ""
        )
        duplicate_lines = []
        for item in duplicates[:5]:
            source = (
                item.get("source_filename")
                or item.get("source_url")
                or item.get("source_path")
                or item.get("item_id")
                or "unknown source"
            )
            reason = str(item.get("duplicate_reason") or "unknown").strip()
            duplicate_lines.append(
                f"- {source}: matched existing '{item.get('title') or item.get('paper_id')}' by {reason}"
            )
        duplicate_detail = (
            "\nDuplicate items:\n" + "\n".join(duplicate_lines)
            if duplicate_lines
            else ""
        )
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=(
                f"Paper batch {batch_id}: {job.get('status')} | "
                f"total={summary.get('total', 0)}, "
                f"queued={summary.get('queued', 0)}, "
                f"preparing={summary.get('preparing', 0)}, "
                f"retrying={summary.get('retrying', 0)}, "
                f"metadata={summary.get('metadata', 0)}, "
                f"text_correction={summary.get('text_correction', 0)}, "
                f"running={summary.get('running', 0)}, "
                f"indexing={summary.get('indexing', 0)}, "
                f"imported={summary.get('imported', 0)}, "
                f"duplicates={summary.get('duplicates', 0)}, "
                f"failed={summary.get('failed', 0)}."
                f"{duplicate_detail}"
                f"{failure_detail}"
            ),
        )


def _delete_temporary_source(
    source_path: str | Path | None,
    *,
    workspace: Path,
    library_path: str | Path,
) -> bool:
    """Delete only a conversation-created source safely contained in workspace."""
    if not source_path:
        return False
    try:
        workspace = workspace.resolve()
        source = Path(source_path).expanduser()
        if not source.is_absolute():
            source = workspace / source
        source = source.resolve()
        source.relative_to(workspace)

        library_dir = (workspace / "research" / "papers" / "files").resolve()
        try:
            source.relative_to(library_dir)
            return False
        except ValueError:
            pass

        if source == Path(library_path).expanduser().resolve():
            return False
        if article_directory(source):
            return False
        if not source.is_file():
            return False
        source.unlink()
        return True
    except (OSError, ValueError):
        return False
