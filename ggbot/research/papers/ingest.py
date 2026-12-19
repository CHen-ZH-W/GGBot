"""Shared paper ingestion helpers for WebUI, API, and agent tools."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ggbot.research.papers import Paper
from ggbot.research.papers.store import PaperStore

from .enrichment import (
    PDF_PARSE_SEGMENT_CHARS,
    PaperMetadataEnricher,
    _correct_pdf_text_for_index,
    _enrich_metadata,
    _text_preview,
)
from .metadata import (
    MAX_AUTO_TAGS,
    ExtractedPaperMetadata,
    _infer_date,
    _match_arxiv,
    _merge_metadata,
    _metadata_has_values,
    _normalise_evidence_metadata,
    _normalise_tags,
    _parse_year,
    _year_from_arxiv_id,
    _year_from_named_context,
    extract_paper_metadata,
)
from .sources import (
    ALLOWED_PAPER_EXTENSIONS,
    PaperSourceDownloadError,
    _copy_into_paper_library,
    _delete_duplicate_managed_source,
    _delete_managed_paper_file,
    _resolve_source_path,
    download_paper_source,
    extract_paper_text,
    validate_paper_path,
)

__all__ = [
    "ALLOWED_PAPER_EXTENSIONS",
    "ExtractedPaperMetadata",
    "MAX_AUTO_TAGS",
    "PDF_PARSE_SEGMENT_CHARS",
    "PaperIngestResult",
    "PaperMetadataEnricher",
    "PaperSourceDownloadError",
    "PaperSourceReplaceResult",
    "download_paper_source",
    "extract_paper_metadata",
    "extract_paper_text",
    "index_paper_for_rag",
    "ingest_paper",
    "paper_index_source_path",
    "paper_rag_metadata",
    "queued_rag_status",
    "replace_paper_source",
    "validate_paper_path",
]

logger = logging.getLogger(__name__)


@dataclass
class PaperIngestResult:
    paper: Paper
    rag: dict[str, Any]
    duplicate: bool = False

    @classmethod
    def skipped(cls, paper: Paper, reason: str) -> PaperIngestResult:
        return cls(paper, {"indexed": False, "duplicate": True, "existing_paper_id": paper.paper_id,
                           "duplicate_reason": reason}, duplicate=True)


@dataclass
class PaperSourceReplaceResult:
    paper: Paper
    rag: dict[str, Any]
    previous_source_path: str
    old_file_deleted: bool = False


def _discard_duplicate_source(store: PaperStore, path: str | Path | None, workspace: Path | None,
                              *, created_by_import: bool = False) -> None:
    if path and workspace and not store.uses_source(Path(path)):
        if created_by_import:
            _delete_managed_paper_file(Path(path), workspace)
        else:
            _delete_duplicate_managed_source(path, workspace)


def queued_rag_status() -> dict[str, Any]:
    return {
        "indexed": False,
        "indexing": True,
        "status": "queued",
    }


def _completed_rag_status(status: dict[str, Any]) -> dict[str, Any]:
    completed = dict(status)
    completed["indexing"] = False
    completed.setdefault("status", "indexed" if completed.get("indexed") else "failed")
    return completed


def source_revision(path: Path) -> str:
    """Fingerprint the managed source independently of parser and index revisions."""
    from ggbot.research.rag.multimodal import file_sha256

    return file_sha256(path)


def mark_indexed(store: PaperStore, paper_id: str, item: dict[str, Any]) -> None:
    """Update the catalogue after successful indexing from either API or agent."""
    extra = {"rag_status": _completed_rag_status({
        "indexed": True, "doc_id": paper_id, "chunk_count": item.get("chunk_count", 0),
    })}
    if item.get("source_revision"):
        extra["source_revision"] = item["source_revision"]
    store.update_metadata(paper_id, extra=extra)


async def reindex_paper(store: PaperStore, rag_client: Any, paper: Paper,
                        collection: str | None = None) -> dict[str, Any]:
    """Re-index one existing source through the configured parser."""
    if collection is not None and collection != paper.collection:
        return {"indexed": False, "error": "Move the paper to the target collection before reindexing"}
    path = paper_index_source_path(paper)
    metadata = paper_rag_metadata(paper)
    revision = source_revision(Path(path)) if path and Path(path).is_file() else None
    if revision:
        metadata["source_revision"] = revision
    result = await rag_client.reindex_document(
        paper.paper_id, collection=paper.collection, source_path=path,
        title=paper.title, metadata=metadata,
    )
    if result.get("indexed"):
        mark_indexed(store, paper.paper_id, {**result, "source_revision": revision})
    return result


def paper_index_source_path(paper: Paper) -> str:
    """Return the source path that should back this paper's RAG document."""
    if paper.extra.get("pdf_index_parser") == "mineru" and paper.pdf_path:
        return str(paper.pdf_path)
    parsed = str(paper.extra.get("parsed_text_path", "") or "")
    if parsed and Path(parsed).expanduser().is_file():
        return parsed
    return str(paper.pdf_path or parsed or "")


def paper_rag_metadata(paper: Paper, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the canonical metadata attached to a paper's RAG document."""
    return {
        "paper_id": paper.paper_id,
        "authors": paper.authors,
        "venue": paper.venue,
        "year": paper.year,
        "arxiv_id": paper.arxiv_id,
        "doi": paper.doi,
        "tags": paper.tags,
        "source_url": paper.source_url,
        "collection_id": paper.collection_id,
        **(extra if extra is not None else paper.extra),
    }


async def ingest_paper(
    *,
    store: PaperStore,
    rag_client: Any,
    title: str,
    authors: list[str] | None = None,
    venue: str = "",
    year: int | None = None,
    arxiv_id: str | None = None,
    doi: str | None = None,
    source_path: str | Path | None = None,
    source_url: str = "",
    source_filename: str = "",
    collection: str = "",
    collection_id: str = "",
    tags: list[str] | None = None,
    source_type: str = "",
    evidence_type: str = "",
    authority_level: str = "",
    organization: str = "",
    version: str = "",
    published_at: str = "",
    implementation_status: str = "",
    topic_tags: list[str] | None = None,
    tech_stack: list[str] | None = None,
    image_paths: list[str | Path] | None = None,
    workspace: Path | None = None,
    memory_store: Any = None,
    metadata_enricher: Any = None,
    index_rag: bool = True,
) -> PaperIngestResult:
    target_collection = store.resolve_collection(
        collection=collection,
        collection_id=collection_id,
    )
    clean_collection = (
        store.collection_path(target_collection.collection_id)
        if target_collection is not None
        else ""
    )
    clean_collection_id = target_collection.collection_id if target_collection is not None else ""
    duplicate_match = store.find_duplicate_match(
        arxiv_id=arxiv_id,
        doi=doi,
        source_url=source_url,
        title=title,
    )
    if duplicate_match is not None and (duplicate_match.paper.pdf_path or not (source_path or source_url)):
        existing = duplicate_match.paper
        _discard_duplicate_source(store, source_path, workspace)
        return PaperIngestResult.skipped(existing, duplicate_match.matched_by)

    resolved_source = _resolve_source_path(source_path, workspace) if source_path else None
    downloaded_source = False
    if source_url and resolved_source is None:
        if workspace is None:
            raise ValueError("workspace is required when importing from source_url")
        resolved_source = await download_paper_source(
            source_url, workspace / "research" / "papers" / "files",
            research=getattr(rag_client, "research", None),
        )
        downloaded_source = True
    if resolved_source is not None:
        resolved_source = validate_paper_path(resolved_source)

    is_pdf_source = resolved_source is not None and resolved_source.suffix.lower() == ".pdf"
    structured_pdf = bool(is_pdf_source and getattr(rag_client, "uses_structured_pdf", lambda _: False)(resolved_source))
    extracted = extract_paper_metadata(resolved_source) if resolved_source is not None else ExtractedPaperMetadata()
    text_preview = _text_preview(
        resolved_source,
        max_chars=int(getattr(metadata_enricher, "max_preview_chars", 8000) or 8000),
    )
    corrected_pdf_text, corrected_pdf_error = await _correct_pdf_text_for_index(
        metadata_enricher=metadata_enricher,
        title=title or extracted.title,
        source_path=resolved_source,
        enabled=is_pdf_source and not structured_pdf,
    )
    model_metadata, model_error = await _enrich_metadata(
        metadata_enricher=metadata_enricher,
        title=title,
        authors=authors,
        venue=venue,
        year=year,
        arxiv_id=arxiv_id,
        doi=doi,
        source_url=source_url,
        source_filename=source_filename,
        source_path=resolved_source,
        extracted=extracted,
        text_preview=text_preview,
    )
    bibliographic_metadata = _merge_metadata(model_metadata, extracted)
    structured_metadata = _merge_metadata(model_metadata, extracted)

    clean_source_filename = Path(source_filename).name.strip() if source_filename else ""
    filename_title = Path(clean_source_filename).stem if clean_source_filename else ""
    explicit_title = title.strip()
    if explicit_title:
        clean_title = explicit_title
        title_source = "manual"
    elif source_url and extracted.title:
        # For downloaded web articles, the page heading is stronger title evidence
        # than a generative rewrite and avoids cross-item model contamination.
        clean_title = extracted.title
        title_source = "parsed"
    elif bibliographic_metadata.title:
        clean_title = bibliographic_metadata.title
        title_source = "model" if model_metadata.title else "parsed"
    elif filename_title:
        clean_title = filename_title
        title_source = "filename"
    else:
        clean_title = resolved_source.stem if resolved_source else ""
        title_source = "filename" if clean_title else ""
    if not clean_title:
        raise ValueError("title is required when no paper file is available for metadata extraction")
    clean_authors = authors or bibliographic_metadata.authors or []
    clean_venue = venue or bibliographic_metadata.venue
    clean_arxiv_id = arxiv_id or model_metadata.arxiv_id or extracted.arxiv_id or _match_arxiv(source_url)
    clean_doi = doi or model_metadata.doi or extracted.doi
    year_from_published_at = _parse_year(
        published_at
        or model_metadata.published_at
        or extracted.published_at
        or _infer_date(source_url)
    )
    year_from_arxiv_id = _year_from_arxiv_id(clean_arxiv_id)
    context_year, context_year_source = _year_from_named_context(
        title=clean_title,
        venue=clean_venue,
        source_filename=clean_source_filename,
        source_url=source_url,
        source_path=resolved_source,
    )
    clean_year = None
    year_source = ""
    if year is not None:
        clean_year = year
        year_source = "manual"
    elif model_metadata.year is not None:
        clean_year = model_metadata.year
        year_source = "model"
    elif extracted.year is not None:
        clean_year = extracted.year
        year_source = "parsed"
    elif year_from_published_at is not None:
        clean_year = year_from_published_at
        year_source = "published_at"
    elif year_from_arxiv_id is not None:
        clean_year = year_from_arxiv_id
        year_source = "arxiv_id"
    elif context_year is not None:
        clean_year = context_year
        year_source = context_year_source
    evidence_metadata = _normalise_evidence_metadata(
        source_type=source_type,
        evidence_type=evidence_type,
        authority_level=authority_level,
        organization=organization,
        version=version,
        published_at=published_at,
        implementation_status=implementation_status,
        topic_tags=topic_tags,
        tech_stack=tech_stack,
        extracted=structured_metadata,
        source_url=source_url,
        source_path=resolved_source,
        title=clean_title,
        venue=clean_venue,
        arxiv_id=clean_arxiv_id,
        doi=clean_doi,
        text_preview=text_preview,
    )
    if metadata_enricher is not None:
        evidence_metadata["metadata_parse_method"] = "model" if _metadata_has_values(model_metadata) else "heuristic"
        if model_error:
            evidence_metadata["metadata_model_error"] = model_error[:300]
    if clean_source_filename:
        evidence_metadata["source_filename"] = clean_source_filename
    if title_source:
        evidence_metadata["title_source"] = title_source
    if year_source:
        evidence_metadata["year_source"] = year_source
    else:
        evidence_metadata["year_status"] = "needs_review"
    clean_tags = _normalise_tags(
        explicit_tags=tags,
        extracted_tags=structured_metadata.tags,
        evidence_metadata=evidence_metadata,
    )

    dedup_title = explicit_title or extracted.title or clean_title
    parsed_match = store.find_duplicate_match(arxiv_id=clean_arxiv_id, doi=clean_doi,
                                              source_url=source_url, title=dedup_title)
    if parsed_match and parsed_match.paper.pdf_path:
        _discard_duplicate_source(store, resolved_source, workspace, created_by_import=downloaded_source)
        return PaperIngestResult.skipped(parsed_match.paper, parsed_match.matched_by)
    original_source = resolved_source
    if resolved_source is not None and workspace is not None:
        resolved_source = _copy_into_paper_library(resolved_source, workspace)

    parsed_text_path = ""
    if structured_pdf:
        evidence_metadata["pdf_index_parser"] = "mineru"
        evidence_metadata["text_parse_method"] = "mineru"
    elif corrected_pdf_text and resolved_source is not None and workspace is not None:
        parsed_text_path = _write_corrected_pdf_text(resolved_source, corrected_pdf_text)
        evidence_metadata["text_parse_method"] = "model_corrected"
        evidence_metadata["parsed_text_path"] = parsed_text_path
        evidence_metadata["original_pdf_path"] = str(resolved_source)
    elif is_pdf_source:
        evidence_metadata["text_parse_method"] = "heuristic"
        if corrected_pdf_error:
            evidence_metadata["text_parse_model_error"] = corrected_pdf_error[:300]

    paper_id = str(uuid.uuid4())[:12]
    paper = Paper(
        paper_id=paper_id,
        title=clean_title,
        authors=clean_authors,
        venue=clean_venue,
        year=clean_year,
        arxiv_id=clean_arxiv_id,
        doi=clean_doi,
        source_url=source_url,
        pdf_path=str(resolved_source or ""),
        collection=clean_collection,
        collection_id=clean_collection_id,
        tags=clean_tags,
        extra={
            "source_kind": "url" if source_url else "file" if resolved_source else "metadata",
            **evidence_metadata,
        },
    )
    if resolved_source is not None:
        paper.extra["source_revision"] = source_revision(resolved_source)
    if not index_rag and rag_client is not None and resolved_source is not None:
        paper.extra["rag_status"] = queued_rag_status()
    paper, duplicate_reason = store.admit_import(paper, matched_title=dedup_title, previous_match=duplicate_match)
    if duplicate_reason:
        _discard_duplicate_source(store, resolved_source, workspace,
                                  created_by_import=downloaded_source or resolved_source != original_source)
        _discard_duplicate_source(store, parsed_text_path, workspace, created_by_import=True)
        return PaperIngestResult.skipped(paper, duplicate_reason)

    if index_rag:
        rag_status = await index_paper_for_rag(
            store=store,
            rag_client=rag_client,
            paper=paper,
            source_path=resolved_source,
            parsed_text_path=parsed_text_path,
            image_paths=image_paths,
            memory_store=memory_store,
        )
    else:
        rag_status = paper.extra.get("rag_status", {"indexed": False})
        if rag_client is None or resolved_source is None:
            rag_status = _completed_rag_status(rag_status)
            store.update_metadata(paper.paper_id, extra={"rag_status": rag_status})
    result = PaperIngestResult(paper=paper, rag=rag_status)
    return result


async def replace_paper_source(
    *,
    store: PaperStore,
    rag_client: Any,
    paper_id: str,
    source_path: str | Path | None = None,
    source_url: str | None = None,
    workspace: Path | None = None,
) -> PaperSourceReplaceResult:
    """Replace one paper's source while keeping PaperStore and RAG aligned."""
    paper = store.get(paper_id)
    if paper is None:
        raise ValueError(f"paper not found: {paper_id}")
    if rag_client is None:
        raise ValueError("RAG client is not available")
    if source_path is None and not str(source_url or "").strip():
        raise ValueError("source_path or source_url is required")

    resolved_source = _resolve_source_path(source_path, workspace) if source_path else None
    downloaded_source = False
    if resolved_source is None:
        if workspace is None:
            raise ValueError("workspace is required when importing from source_url")
        resolved_source = await download_paper_source(
            str(source_url or "").strip(),
            workspace / "research" / "papers" / "files",
            research=getattr(rag_client, "research", None),
        )
        downloaded_source = True
    resolved_source = validate_paper_path(resolved_source)

    managed_source = resolved_source
    copied_source = False
    if workspace is not None:
        managed_source = _copy_into_paper_library(resolved_source, workspace)
        copied_source = managed_source.resolve() != resolved_source.resolve()

    previous_source_path = str(paper.pdf_path or "")
    previous_parsed_path = str(paper.extra.get("parsed_text_path", "") or "")
    effective_source_url = (
        str(source_url).strip() if source_url is not None else paper.source_url
    )
    next_extra = dict(paper.extra)
    next_extra["source_revision"] = source_revision(managed_source)
    source_fields = {"parsed_text_path", "original_pdf_path", "text_parse_model_error",
                     "pdf_index_parser", "text_parse_method"}
    for key in source_fields:
        next_extra.pop(key, None)
    next_extra["source_kind"] = "url" if effective_source_url else "file"
    if getattr(rag_client, "uses_structured_pdf", lambda _: False)(managed_source):
        next_extra.update(pdf_index_parser="mineru", text_parse_method="mineru")
    elif managed_source.suffix.lower() == ".pdf":
        next_extra["text_parse_method"] = "heuristic"

    paper_for_index = Paper.from_dict(paper.to_dict())
    paper_for_index.pdf_path = str(managed_source)
    paper_for_index.source_url = effective_source_url
    paper_for_index.extra = next_extra
    def discard_failed_copy() -> None:
        if ((downloaded_source or copied_source) and str(managed_source) != previous_source_path
                and not store.uses_source(managed_source)):
            _delete_managed_paper_file(managed_source, workspace)

    try:
        result = await rag_client.reindex_document(
            paper.paper_id,
            collection=paper.collection,
            source_path=managed_source,
            title=paper.title,
            metadata=paper_rag_metadata(paper_for_index),
        )
    except BaseException:
        discard_failed_copy()
        raise
    if not result.get("indexed"):
        discard_failed_copy()
        raise ValueError(result.get("error", "source reindex failed"))

    rag_status = _completed_rag_status({
        "indexed": True,
        "doc_id": paper.paper_id,
        "chunk_count": int(result.get("chunk_count", 0) or 0),
    })
    updated = store.update_source(
        paper.paper_id,
        pdf_path=str(managed_source),
        source_url=effective_source_url,
        extra={
            **next_extra,
            "rag_status": rag_status,
        },
        extra_remove=source_fields,
    )
    if updated is None:
        raise ValueError(f"paper disappeared while replacing source: {paper.paper_id}")

    old_file_deleted = False
    for old_path in dict.fromkeys((previous_source_path, previous_parsed_path)):
        if not old_path:
            continue
        try:
            previous = Path(old_path).expanduser().resolve()
            current = managed_source.expanduser().resolve()
        except OSError:
            previous = Path(old_path).expanduser()
            current = managed_source.expanduser()
        if previous != current and not store.uses_source(previous):
            old_file_deleted = (
                _delete_managed_paper_file(previous, workspace) or old_file_deleted
            )
    return PaperSourceReplaceResult(
        paper=updated,
        rag=rag_status,
        previous_source_path=previous_source_path,
        old_file_deleted=old_file_deleted,
    )


async def index_paper_for_rag(
    *,
    store: PaperStore,
    rag_client: Any,
    paper: Paper,
    source_path: str | Path | None,
    parsed_text_path: str = "",
    evidence_metadata: dict[str, Any] | None = None,
    image_paths: list[str | Path] | None = None,
    memory_store: Any = None,
) -> dict[str, Any]:
    rag_status: dict[str, Any] = {"indexed": False}
    resolved_source = Path(source_path) if source_path else None
    if rag_client is not None and resolved_source is not None:
        try:
            use_pdf = getattr(rag_client, "uses_structured_pdf", lambda _: False)(resolved_source)
            rag_source = Path(parsed_text_path) if parsed_text_path and not use_pdf else resolved_source
            if evidence_metadata is None:
                evidence_metadata = {key: value for key, value in paper.extra.items()
                                     if key not in {"rag_status", "source_kind"}}
            doc = await rag_client.ingest_path(
                rag_source,
                collection=paper.collection,
                document_id=paper.paper_id,
                title=paper.title,
                metadata=paper_rag_metadata(paper, extra=evidence_metadata),
                image_paths=image_paths or [],
            )
            summary = await rag_client.get_document_summary(doc.doc_id, collection=paper.collection)
            rag_status = {
                "indexed": True,
                "doc_id": doc.doc_id,
                "chunk_count": summary.chunk_count if summary is not None else 0,
            }
        except Exception as exc:
            rag_status = {"indexed": False, "error": str(exc)}
    rag_status = _completed_rag_status(rag_status)
    store.update_metadata(paper.paper_id, extra={"rag_status": rag_status})
    return rag_status


def _write_corrected_pdf_text(source_path: Path, corrected_text: str) -> str:
    target = source_path.with_name(f"{source_path.stem}.parsed.md")
    target.write_text(corrected_text.strip() + "\n", encoding="utf-8")
    return str(target)
