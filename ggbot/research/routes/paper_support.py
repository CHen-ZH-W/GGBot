"""Paper request validation, staging and background indexing."""

from __future__ import annotations

import contextlib
import logging
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException, UploadFile

from ggbot.channels.uploads import save_upload

logger = logging.getLogger(__name__)


def _rag_metadata_from_paper_extra(extra: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in extra.items()
        if key not in {"rag_status", "source_kind"}
    }


def _paper_batch_service(
    *,
    gateway: Any,
    paper_store: Any,
    rag_client: Any,
    memory_store: Any,
) -> Any:
    service = getattr(gateway, "_paper_batch_ingest_service", None)
    if service is not None:
        return service
    from ggbot.research.papers.batch import PaperBatchIngestService

    research = getattr(getattr(getattr(gateway, "agent_loop", None), "config", None), "research", None)
    service = PaperBatchIngestService(
        workspace=_research_workspace(gateway),
        paper_store=paper_store,
        rag_client=rag_client,
        memory_store=memory_store,
        metadata_enricher=getattr(gateway, "_paper_metadata_enricher", None),
        prepare_concurrency=getattr(research, "paper_batch_prepare_concurrency", 4),
        metadata_concurrency=getattr(research, "paper_batch_metadata_concurrency", 1),
        index_concurrency=getattr(research, "paper_batch_index_concurrency", 1),
    )
    gateway._paper_batch_ingest_service = service
    return service


async def _index_imported_paper_background(
    *,
    paper_store: Any,
    rag_client: Any,
    memory_store: Any,
    paper: Any,
    batch_service: Any = None,
) -> None:
    try:
        if batch_service is not None and hasattr(batch_service, "index_paper"):
            await batch_service.index_paper(paper)
        else:
            from ggbot.research.papers.ingest import index_paper_for_rag

            await index_paper_for_rag(
                store=paper_store,
                rag_client=rag_client,
                paper=paper,
                source_path=paper.pdf_path,
                parsed_text_path=str(paper.extra.get("parsed_text_path", "")),
                evidence_metadata=_rag_metadata_from_paper_extra(paper.extra),
                memory_store=memory_store,
            )
    except Exception as exc:
        logger.exception("Background RAG indexing failed for paper %s", getattr(paper, "paper_id", ""))
        try:
            paper_store.update_metadata(
                paper.paper_id,
                extra={
                    "rag_status": {
                        "indexed": False,
                        "indexing": False,
                        "status": "failed",
                        "error": str(exc),
                    }
                },
            )
        except Exception:
            logger.exception("Failed to persist background RAG failure for paper %s", getattr(paper, "paper_id", ""))


def _research_workspace(gateway: Any) -> Path:
    try:
        return gateway.agent_loop.config.workspace_path
    except AttributeError:
        paper_store = getattr(gateway, "_paper_store", None)
        paper_dir = getattr(paper_store, "_dir", None)
        if paper_dir is not None:
            return Path(paper_dir).parents[1]
    return Path.home() / ".ggbot" / "workspace"


def _http_source_path(path: Any, workspace: Path) -> str | None:
    """HTTP callers may import workspace files; trusted tools retain their own API."""
    if not path:
        return None
    try:
        source = Path(str(path)).expanduser()
        source = (source if source.is_absolute() else workspace / source).resolve()
        source.relative_to(workspace.resolve())
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=403, detail="Source file must be inside the workspace; upload external files") from exc
    return str(source)


def _delete_library_file(path: str, workspace: Path) -> bool:
    if not path:
        return False
    from ggbot.research.papers.sources import _delete_managed_paper_file

    return _delete_managed_paper_file(path, workspace)


def _safe_upload_stem(filename: str) -> str:
    stem = Path(filename or "paper").stem
    safe = "".join(
        char if char.isascii() and (char.isalnum() or char in {"-", "_"}) else "-"
        for char in stem
    ).strip("-_")
    while "--" in safe:
        safe = safe.replace("--", "-")
    return (safe or "paper")[:80]


async def _stage_paper_upload(upload: UploadFile, dest_dir: Path, suffix: str) -> dict[str, Any]:
    filename = upload.filename or "paper"
    safe_stem = _safe_upload_stem(filename)
    dest = dest_dir / f"upload-{uuid.uuid4().hex[:12]}-{safe_stem}{suffix}"
    await save_upload(upload, dest)
    return {
        "source_path": str(dest),
        "source_filename": filename,
    }


def _cleanup_staged_paper_items(items: list[dict[str, Any]]) -> None:
    for item in items:
        path = Path(str(item.get("source_path", "")))
        with contextlib.suppress(OSError):
            if path.exists() and path.is_file():
                path.unlink()


def _read_markdown_library_file(path: str, workspace: Path) -> str:
    """Read an imported Markdown paper from the managed library."""
    if not path:
        return ""
    try:
        target = Path(path).expanduser().resolve()
        library_dir = (workspace / "research" / "papers" / "files").resolve()
        target.relative_to(library_dir)
    except (OSError, ValueError):
        return ""
    if target.suffix.lower() not in {".md", ".markdown"}:
        return ""
    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
    except OSError:
        return ""


def _resolve_research_source_path(path: str, workspace: Path) -> Path | None:
    if not str(path or "").strip():
        return None
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = workspace / source
    try:
        return source.resolve()
    except OSError:
        return source


def _same_research_source(left: str, right: str, workspace: Path) -> bool:
    left_path = _resolve_research_source_path(left, workspace)
    right_path = _resolve_research_source_path(right, workspace)
    return left_path is not None and right_path is not None and left_path == right_path


def _collection_path_from_request(
    paper_store: Any,
    *,
    collection: str = "",
    collection_id: str = "",
) -> str:
    """Resolve a stable collection id to the legacy path accepted by ingestion."""
    clean_id = collection_id.strip()
    clean_collection = collection.strip()
    if not clean_id and not clean_collection:
        return ""
    node = (
        paper_store.get_collection(clean_id)
        if clean_id
        else paper_store.find_collection(clean_collection)
    )
    if node is None:
        raise HTTPException(
            status_code=400,
            detail="collection not found; choose an existing collection_id or leave it empty",
        )
    return paper_store.collection_path(node.collection_id)


def _body_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _evidence_update_from_body(body: dict[str, Any], current_extra: dict[str, Any]) -> dict[str, Any] | None:
    evidence_keys = {
        "source_type",
        "evidence_type",
        "authority_level",
        "organization",
        "version",
        "published_at",
        "implementation_status",
        "topic_tags",
        "tech_stack",
    }
    if not evidence_keys.intersection(body):
        return None
    from ggbot.research.papers.metadata import _normalise_evidence_metadata

    return _normalise_evidence_metadata(
        source_type=str(body.get("source_type", current_extra.get("source_type", "paper"))),
        evidence_type=str(body.get("evidence_type", current_extra.get("evidence_type", ""))),
        authority_level=str(body.get("authority_level", current_extra.get("authority_level", ""))),
        organization=str(body.get("organization", current_extra.get("organization", ""))),
        version=str(body.get("version", current_extra.get("version", ""))),
        published_at=str(body.get("published_at", current_extra.get("published_at", ""))),
        implementation_status=str(body.get(
            "implementation_status",
            current_extra.get("implementation_status", ""),
        )),
        topic_tags=_body_list(body.get("topic_tags", current_extra.get("topic_tags", []))),
        tech_stack=_body_list(body.get("tech_stack", current_extra.get("tech_stack", []))),
    )


def _paper_extra_matches_filters(extra: dict[str, Any], filters: dict[str, Any]) -> bool:
    for key, expected in filters.items():
        actual = extra.get(key)
        if isinstance(expected, list):
            actual_values = actual if isinstance(actual, list) else []
            if not {str(item).casefold() for item in actual_values}.intersection(
                str(item).casefold() for item in expected
            ):
                return False
        elif key == "organization":
            if str(expected).casefold() not in str(actual or "").casefold():
                return False
        elif str(actual or "").casefold() != str(expected).casefold():
            return False
    return True
