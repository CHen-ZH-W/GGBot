"""Shared paper ingestion helpers for WebUI, API, and agent tools."""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import shutil
import socket
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.research.papers import Paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.pdf import PDFDependencyError, extract_pdf

logger = logging.getLogger(__name__)

ALLOWED_PAPER_EXTENSIONS = frozenset({".pdf", ".md", ".markdown"})
MAX_AUTO_TAGS = 5
PDF_PARSE_SEGMENT_CHARS = 6000
_SOURCE_TYPE_ALIASES = {
    "paper": "paper",
    "academic_paper": "paper",
    "tech_report": "tech_report",
    "technical_report": "tech_report",
    "report": "tech_report",
    "company_blog": "company_blog",
    "official_blog": "company_blog",
    "personal_blog": "personal_blog",
    "developer_blog": "personal_blog",
    "dev_blog": "personal_blog",
    "blog": "personal_blog",
}
_PAPER_HOSTS = {
    "arxiv.org",
    "openreview.net",
    "doi.org",
    "aclanthology.org",
    "dl.acm.org",
    "ieeexplore.ieee.org",
    "proceedings.neurips.cc",
    "papers.nips.cc",
}
_COMPANY_HOST_ORGS = {
    "openai.com": "OpenAI",
    "anthropic.com": "Anthropic",
    "deepmind.google": "Google DeepMind",
    "research.google": "Google Research",
    "ai.googleblog.com": "Google AI",
    "engineering.fb.com": "Meta Engineering",
    "ai.meta.com": "Meta AI",
    "microsoft.com": "Microsoft",
    "netflixtechblog.com": "Netflix",
    "blog.cloudflare.com": "Cloudflare",
    "aws.amazon.com": "AWS",
    "developer.nvidia.com": "NVIDIA",
    "nvidia.com": "NVIDIA",
    "huggingface.co": "Hugging Face",
}
_PERSONAL_HOST_SUFFIXES = (
    ".github.io",
    ".gitlab.io",
    ".substack.com",
    ".hashnode.dev",
)
_PERSONAL_HOSTS = {
    "medium.com",
    "dev.to",
}
_GENERIC_TAGS = {
    "ai",
    "approach",
    "method",
    "methods",
    "model",
    "models",
    "paper",
    "research",
    "study",
    "system",
    "systems",
}
_PUBLICATION_YEAR_CUES = (
    "arxiv",
    "preprint",
    "published",
    "publication",
    "accepted",
    "proceedings",
    "conference",
    "journal",
    "neurips",
    "nips",
    "icml",
    "iclr",
    "acl",
    "emnlp",
    "naacl",
    "cvpr",
    "iccv",
    "eccv",
    "aaai",
    "kdd",
    "sigir",
    "www",
)
_PUBLICATION_YEAR_CUE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(cue) for cue in _PUBLICATION_YEAR_CUES) + r")\b",
    re.IGNORECASE,
)

_BLOCKED_HOST_PATTERNS = [
    re.compile(r"^localhost$", re.I),
    re.compile(r"^127\."),
    re.compile(r"^10\."),
    re.compile(r"^172\.(1[6-9]|2[0-9]|3[01])\."),
    re.compile(r"^192\.168\."),
    re.compile(r"^169\.254\."),
    re.compile(r"^0\."),
    re.compile(r"^::1$"),
    re.compile(r"^fc00:"),
    re.compile(r"^fe80:"),
]


@dataclass
class PaperIngestResult:
    paper: Paper
    rag: dict[str, Any]
    duplicate: bool = False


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


@dataclass
class ExtractedPaperMetadata:
    title: str = ""
    authors: list[str] | None = None
    venue: str = ""
    year: int | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    tags: list[str] | None = None
    source_type: str = ""
    evidence_type: str = ""
    authority_level: str = ""
    organization: str = ""
    version: str = ""
    published_at: str = ""
    implementation_status: str = ""
    topic_tags: list[str] | None = None
    tech_stack: list[str] | None = None


class PaperMetadataEnricher:
    """Use the configured chat model to extract paper-library metadata."""

    def __init__(
        self,
        provider: Any,
        *,
        model: str | None = None,
        max_preview_chars: int = 4000,
        pdf_parse_enabled: bool = False,
        max_pdf_parse_chars: int = 60000,
    ) -> None:
        self.provider = provider
        self.model = model
        self.max_preview_chars = max_preview_chars
        self.pdf_parse_enabled = pdf_parse_enabled
        self.max_pdf_parse_chars = max_pdf_parse_chars

    async def enrich(
        self,
        *,
        title: str = "",
        authors: list[str] | None = None,
        venue: str = "",
        year: int | None = None,
        arxiv_id: str | None = None,
        doi: str | None = None,
        source_url: str = "",
        source_filename: str = "",
        source_path: Path | None = None,
        extracted: ExtractedPaperMetadata | None = None,
        text_preview: str = "",
    ) -> ExtractedPaperMetadata:
        extracted = extracted or ExtractedPaperMetadata()
        payload = {
            "user_supplied": {
                "title": title,
                "authors": authors or [],
                "venue": venue,
                "year": year,
                "arxiv_id": arxiv_id,
                "doi": doi,
                "source_url": source_url,
                "source_filename": source_filename,
                "source_path": str(source_path or ""),
            },
            "deterministic_parse": _metadata_to_dict(extracted),
            "text_preview": text_preview[: self.max_preview_chars],
        }
        messages = [
            AgentMessage(
                role=MessageRole.SYSTEM,
                content=(
                    "You extract metadata for a local research-paper library. "
                    "Call the set_paper_metadata tool with supported fields when tools are available. "
                    "Return exactly one valid JSON object and nothing else. "
                    "Start with { and end with }. Do not use Markdown, prose, bullets, or tables. "
                    "Do not invent DOI, arXiv IDs, organizations, dates, versions, or authors; "
                    "leave a field empty when it is not supported by the title, URL, metadata, or text. "
                    "Treat deterministic_parse as fallible parser output, not as authoritative truth. "
                    "Fill title, authors, venue, year, arxiv_id, doi, and published_at only from "
                    "explicit bibliographic metadata, the title block, source URL, source filename, "
                    "DOI/arXiv clues, or visible publication/date text. A new-style arXiv ID YYMM.xxxxx implies "
                    "publication year 20YY. If a parsed year is only an incidental year in the body, "
                    "references, copyright, or model names, leave year empty unless visible "
                    "publication metadata supports it. "
                    "Use source_type only from: paper, tech_report, company_blog, personal_blog. "
                    "Use evidence_type as a short role such as theory, benchmark, production, practice, or reference. "
                    "Use authority_level as peer_reviewed, official, practitioner, or unknown. "
                    "Tags must be 3-5 concise lowercase topical tags useful in a paper library. "
                    "Prefer methods, tasks, datasets, systems, and technical themes; avoid generic "
                    "tags such as paper, research, ai, model, method, or study."
                ),
            ),
            AgentMessage(
                role=MessageRole.USER,
                content=(
                    "Extract these JSON fields: title, authors, venue, year, arxiv_id, doi, "
                    "tags, source_type, evidence_type, authority_level, organization, version, "
                    "published_at, implementation_status, topic_tags, tech_stack.\n\n"
                    f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
                ),
            ),
        ]
        response = await self.provider.chat(
            messages,
            tools=[_metadata_tool_schema()],
            model=self.model,
            temperature=0.0,
            max_tokens=900,
        )
        for tool_call in response.tool_calls:
            if tool_call.name == "set_paper_metadata":
                return _metadata_from_dict(tool_call.arguments)
        return _metadata_from_model_response(response.content or "")

    async def correct_pdf_text(
        self,
        *,
        title: str = "",
        source_path: Path | None = None,
        extracted_text: str = "",
    ) -> str:
        """Repair noisy PDF-to-text output for RAG indexing."""
        if not self.pdf_parse_enabled or not extracted_text.strip():
            return ""
        segments = _split_pdf_parse_segments(
            extracted_text,
            max_chars=max(1000, self.max_pdf_parse_chars),
        )
        corrected: list[str] = []
        for index, segment in enumerate(segments, 1):
            messages = [
                AgentMessage(
                    role=MessageRole.SYSTEM,
                    content=(
                        "You repair noisy PDF-to-text extraction for a local paper RAG index. "
                        "Return only corrected Markdown text, with no commentary and no code fence. "
                        "Preserve factual content, equations, claims, citations, and section order. "
                        "Do not summarize, translate, add new facts, or remove uncertain text. "
                        "Fix broken line wraps, hyphenation, repeated headers/footers, obvious OCR spacing, "
                        "and heading/list/table structure. If unsure, keep the original wording."
                    ),
                ),
                AgentMessage(
                    role=MessageRole.USER,
                    content=(
                        f"Paper title: {title or 'unknown'}\n"
                        f"Source path: {source_path or ''}\n"
                        f"Segment: {index}/{len(segments)}\n\n"
                        "Noisy extracted text:\n"
                        f"{segment}"
                    ),
                ),
            ]
            response = await self.provider.chat(
                messages,
                tools=None,
                model=self.model,
                temperature=0.0,
                max_tokens=5000,
            )
            cleaned = _clean_model_markdown(response.content or "")
            if not _valid_corrected_pdf_text(segment, cleaned):
                raise ValueError("metadata model returned an invalid PDF text correction")
            corrected.append(cleaned)
        tail = extracted_text[: max(1000, self.max_pdf_parse_chars)]
        if len(extracted_text) > len(tail):
            corrected.append(extracted_text[len(tail):].strip())
        return "\n\n".join(part.strip() for part in corrected if part.strip()).strip()


def validate_paper_path(path: str | Path) -> Path:
    source = Path(path).expanduser()
    if source.suffix.lower() not in ALLOWED_PAPER_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_PAPER_EXTENSIONS))
        raise ValueError(f"Only PDF and Markdown papers can be imported ({allowed})")
    if not source.exists():
        raise FileNotFoundError(f"Paper file not found: {source}")
    if not source.is_file():
        raise ValueError(f"Paper path is not a file: {source}")
    return source


def extract_paper_metadata(path: str | Path) -> ExtractedPaperMetadata:
    source = validate_paper_path(path)
    if source.suffix.lower() == ".pdf":
        return _extract_pdf_metadata(source)
    return _extract_markdown_metadata(source)


def extract_paper_text(path: str | Path) -> str:
    source = validate_paper_path(path)
    if source.suffix.lower() != ".pdf":
        return source.read_text(encoding="utf-8", errors="replace")
    try:
        return extract_pdf(source).text
    except PDFDependencyError:
        raise


async def download_paper_source(url: str, destination_dir: Path) -> Path:
    if not url.startswith(("http://", "https://")):
        raise ValueError("source_url must start with http:// or https://")
    if _is_blocked_host(url):
        raise ValueError("source_url points to a blocked internal address")

    parsed = httpx.URL(url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix not in ALLOWED_PAPER_EXTENSIONS:
        raise ValueError("source_url must point to a .pdf, .md, or .markdown file")

    destination_dir.mkdir(parents=True, exist_ok=True)
    dest = destination_dir / f"remote-{uuid.uuid4().hex[:12]}{suffix}"
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as client:
        resp = await client.get(url, headers={"User-Agent": "ggbot/0.1"})
        redirects = 0
        while resp.is_redirect and redirects < 5:
            location = resp.headers.get("location")
            if not location:
                break
            next_url = str(resp.request.url.join(location))
            if _is_blocked_host(next_url):
                raise ValueError("Redirect blocked: target is an internal address")
            resp = await client.send(resp.next_request())
            redirects += 1
        if resp.is_redirect:
            raise ValueError("Too many redirects while downloading paper")
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return dest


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
    clean_collection = collection.strip()
    existing = store.find_duplicate(
        arxiv_id=arxiv_id,
        doi=doi,
        source_url=source_url,
        title=title,
    )
    if existing is not None:
        _delete_duplicate_managed_source(source_path, workspace)
        return PaperIngestResult(
            paper=existing,
            rag={
                "indexed": False,
                "duplicate": True,
                "existing_paper_id": existing.paper_id,
            },
            duplicate=True,
        )

    resolved_source = _resolve_source_path(source_path, workspace) if source_path else None
    downloaded_source = False
    if source_url and resolved_source is None:
        if workspace is None:
            raise ValueError("workspace is required when importing from source_url")
        resolved_source = await download_paper_source(source_url, workspace / "research" / "papers" / "files")
        downloaded_source = True
    if resolved_source is not None:
        resolved_source = validate_paper_path(resolved_source)

    is_pdf_source = resolved_source is not None and resolved_source.suffix.lower() == ".pdf"
    extracted = extract_paper_metadata(resolved_source) if resolved_source is not None else ExtractedPaperMetadata()
    text_preview = _text_preview(
        resolved_source,
        max_chars=int(getattr(metadata_enricher, "max_preview_chars", 8000) or 8000),
    )
    corrected_pdf_text, corrected_pdf_error = await _correct_pdf_text_for_index(
        metadata_enricher=metadata_enricher,
        title=title or extracted.title,
        source_path=resolved_source,
        enabled=is_pdf_source,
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
    clean_title = (
        title.strip()
        or bibliographic_metadata.title
        or filename_title
        or (resolved_source.stem if resolved_source else "")
    )
    if not clean_title:
        raise ValueError("title is required when no paper file is available for metadata extraction")
    clean_authors = authors or bibliographic_metadata.authors or []
    clean_venue = venue or bibliographic_metadata.venue
    clean_arxiv_id = arxiv_id or model_metadata.arxiv_id or extracted.arxiv_id or _match_arxiv(source_url)
    clean_doi = doi or model_metadata.doi or extracted.doi
    year_from_published_at = _parse_year(model_metadata.published_at or extracted.published_at)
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
    if year_source:
        evidence_metadata["year_source"] = year_source
    else:
        evidence_metadata["year_status"] = "needs_review"
    clean_tags = _normalise_tags(
        explicit_tags=tags,
        extracted_tags=structured_metadata.tags,
        evidence_metadata=evidence_metadata,
    )

    existing = store.find_duplicate(
        arxiv_id=clean_arxiv_id,
        doi=clean_doi,
        source_url=source_url,
        title=clean_title,
    )
    if existing is not None:
        if downloaded_source:
            _delete_duplicate_managed_source(resolved_source, workspace)
        else:
            _delete_duplicate_managed_source(source_path, workspace)
        return PaperIngestResult(
            paper=existing,
            rag={
                "indexed": False,
                "duplicate": True,
                "existing_paper_id": existing.paper_id,
            },
            duplicate=True,
        )

    if resolved_source is not None and workspace is not None:
        resolved_source = _copy_into_paper_library(resolved_source, workspace)

    parsed_text_path = ""
    if corrected_pdf_text and resolved_source is not None and workspace is not None:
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
        tags=clean_tags,
        extra={
            "source_kind": "url" if source_url else "file" if resolved_source else "metadata",
            **evidence_metadata,
        },
    )
    if not index_rag and rag_client is not None and resolved_source is not None:
        paper.extra["rag_status"] = queued_rag_status()
    store.add(paper)

    if index_rag:
        rag_status = await index_paper_for_rag(
            store=store,
            rag_client=rag_client,
            paper=paper,
            source_path=resolved_source,
            parsed_text_path=parsed_text_path,
            evidence_metadata=evidence_metadata,
            image_paths=image_paths,
            memory_store=memory_store,
        )
    else:
        rag_status = paper.extra.get("rag_status", {"indexed": False})
        if rag_client is None or resolved_source is None:
            rag_status = _completed_rag_status(rag_status)
            store.update_metadata(paper.paper_id, extra={"rag_status": rag_status})
            if memory_store is not None:
                try:
                    memory_store.sediment_paper_ingest(paper, rag_status)
                except Exception:
                    pass
    result = PaperIngestResult(paper=paper, rag=rag_status)
    return result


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
            rag_source = Path(parsed_text_path) if parsed_text_path else resolved_source
            doc = await rag_client.ingest_path(
                rag_source,
                collection=paper.collection,
                document_id=paper.paper_id,
                title=paper.title,
                metadata={
                    "paper_id": paper.paper_id,
                    "authors": paper.authors,
                    "venue": paper.venue,
                    "year": paper.year,
                    "arxiv_id": paper.arxiv_id,
                    "doi": paper.doi,
                    "tags": paper.tags,
                    "source_url": paper.source_url,
                    "collection_id": paper.collection_id,
                    **(evidence_metadata or {}),
                },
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
    if memory_store is not None:
        try:
            memory_store.sediment_paper_ingest(paper, rag_status)
        except Exception:
            pass
    return rag_status


def _normalise_evidence_metadata(
    *,
    source_type: str = "",
    evidence_type: str = "",
    authority_level: str = "",
    organization: str = "",
    version: str = "",
    published_at: str = "",
    implementation_status: str = "",
    topic_tags: list[str] | None = None,
    tech_stack: list[str] | None = None,
    extracted: ExtractedPaperMetadata | None = None,
    source_url: str = "",
    source_path: Path | None = None,
    title: str = "",
    venue: str = "",
    arxiv_id: str | None = None,
    doi: str | None = None,
    text_preview: str = "",
) -> dict[str, Any]:
    extracted = extracted or ExtractedPaperMetadata()
    seed = _metadata_seed(
        title=title,
        venue=venue,
        source_url=source_url,
        source_path=source_path,
        text_preview=text_preview,
    )
    clean_source = (
        _clean_source_type(source_type)
        or _clean_source_type(extracted.source_type)
        or _infer_source_type(
            source_url=source_url,
            source_path=source_path,
            title=title,
            venue=venue,
            arxiv_id=arxiv_id,
            doi=doi,
            seed=seed,
        )
    )
    clean_topic_tags = (
        _clean_list(topic_tags)
        or _clean_list(extracted.topic_tags)
    )
    clean_tech_stack = (
        _clean_list(tech_stack)
        or _clean_list(extracted.tech_stack)
    )
    clean_organization = (
        organization.strip()
        or extracted.organization.strip()
        or _infer_organization(source_url)
    )
    clean_published_at = (
        published_at.strip()
        or extracted.published_at.strip()
        or _infer_date(source_url)
    )
    clean_version = (
        version.strip()
        or extracted.version.strip()
    )
    clean_implementation_status = (
        implementation_status.strip()
        or extracted.implementation_status.strip()
    )
    return {
        "source_type": clean_source,
        "evidence_type": (
            evidence_type
            or extracted.evidence_type
        ).strip(),
        "authority_level": (
            authority_level
            or extracted.authority_level
        ).strip(),
        "organization": clean_organization,
        "version": clean_version,
        "published_at": clean_published_at,
        "implementation_status": clean_implementation_status,
        "topic_tags": clean_topic_tags,
        "tech_stack": clean_tech_stack,
    }


def _normalise_tags(
    *,
    explicit_tags: list[str] | str | None,
    extracted_tags: list[str] | str | None,
    evidence_metadata: dict[str, Any],
) -> list[str]:
    explicit = _clean_tags(explicit_tags, filter_generic=False)
    if explicit:
        return explicit[:MAX_AUTO_TAGS]
    provided = _clean_tags(extracted_tags, filter_generic=True)
    return provided[:MAX_AUTO_TAGS]


async def _enrich_metadata(
    *,
    metadata_enricher: Any,
    title: str,
    authors: list[str] | None,
    venue: str,
    year: int | None,
    arxiv_id: str | None,
    doi: str | None,
    source_url: str,
    source_filename: str,
    source_path: Path | None,
    extracted: ExtractedPaperMetadata,
    text_preview: str,
) -> tuple[ExtractedPaperMetadata, str]:
    if metadata_enricher is None:
        return ExtractedPaperMetadata(), ""
    try:
        metadata = await metadata_enricher.enrich(
            title=title,
            authors=authors,
            venue=venue,
            year=year,
            arxiv_id=arxiv_id,
            doi=doi,
            source_url=source_url,
            source_filename=source_filename,
            source_path=source_path,
            extracted=extracted,
            text_preview=text_preview,
        )
        if isinstance(metadata, dict):
            metadata = _metadata_from_dict(metadata)
        if isinstance(metadata, ExtractedPaperMetadata):
            return metadata, ""
        return ExtractedPaperMetadata(), "metadata enricher returned an unsupported result"
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("metadata model"):
            message = "metadata model returned unusable structured output"
            logger.info("Paper metadata model enrichment skipped: %s", message)
            return ExtractedPaperMetadata(), message
        logger.warning("Paper metadata model enrichment failed: %s", exc)
        return ExtractedPaperMetadata(), str(exc)


async def _correct_pdf_text_for_index(
    *,
    metadata_enricher: Any,
    title: str,
    source_path: Path | None,
    enabled: bool,
) -> tuple[str, str]:
    if not enabled or metadata_enricher is None or source_path is None:
        return "", ""
    corrector = getattr(metadata_enricher, "correct_pdf_text", None)
    if not callable(corrector):
        return "", ""
    try:
        extracted_text = extract_paper_text(source_path)
        if not extracted_text.strip():
            return "", ""
        corrected = await corrector(
            title=title,
            source_path=source_path,
            extracted_text=extracted_text,
        )
        return corrected.strip(), ""
    except Exception as exc:
        logger.warning("Paper PDF text model correction failed: %s", exc)
        return "", str(exc)


def _merge_metadata(primary: ExtractedPaperMetadata, fallback: ExtractedPaperMetadata) -> ExtractedPaperMetadata:
    return ExtractedPaperMetadata(
        title=primary.title or fallback.title,
        authors=primary.authors or fallback.authors,
        venue=primary.venue or fallback.venue,
        year=primary.year if primary.year is not None else fallback.year,
        arxiv_id=primary.arxiv_id or fallback.arxiv_id,
        doi=primary.doi or fallback.doi,
        tags=primary.tags or fallback.tags,
        source_type=primary.source_type or fallback.source_type,
        evidence_type=primary.evidence_type or fallback.evidence_type,
        authority_level=primary.authority_level or fallback.authority_level,
        organization=primary.organization or fallback.organization,
        version=primary.version or fallback.version,
        published_at=primary.published_at or fallback.published_at,
        implementation_status=primary.implementation_status or fallback.implementation_status,
        topic_tags=primary.topic_tags or fallback.topic_tags,
        tech_stack=primary.tech_stack or fallback.tech_stack,
    )


def _write_corrected_pdf_text(source_path: Path, corrected_text: str) -> str:
    target = source_path.with_name(f"{source_path.stem}.parsed.md")
    target.write_text(corrected_text.strip() + "\n", encoding="utf-8")
    return str(target)


def _metadata_has_values(metadata: ExtractedPaperMetadata) -> bool:
    return any(
        bool(value)
        for value in (
            metadata.title,
            metadata.authors,
            metadata.venue,
            metadata.year,
            metadata.arxiv_id,
            metadata.doi,
            metadata.tags,
            metadata.source_type,
            metadata.evidence_type,
            metadata.authority_level,
            metadata.organization,
            metadata.version,
            metadata.published_at,
            metadata.implementation_status,
            metadata.topic_tags,
            metadata.tech_stack,
        )
    )


def _metadata_to_dict(metadata: ExtractedPaperMetadata) -> dict[str, Any]:
    return {
        "title": metadata.title,
        "authors": metadata.authors or [],
        "venue": metadata.venue,
        "year": metadata.year,
        "arxiv_id": metadata.arxiv_id,
        "doi": metadata.doi,
        "tags": metadata.tags or [],
        "source_type": metadata.source_type,
        "evidence_type": metadata.evidence_type,
        "authority_level": metadata.authority_level,
        "organization": metadata.organization,
        "version": metadata.version,
        "published_at": metadata.published_at,
        "implementation_status": metadata.implementation_status,
        "topic_tags": metadata.topic_tags or [],
        "tech_stack": metadata.tech_stack or [],
    }


def _metadata_tool_schema() -> dict[str, Any]:
    return {
        "name": "set_paper_metadata",
        "description": "Return conservative metadata extracted from a research paper.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "title": {"type": "string"},
                "authors": {"type": "array", "items": {"type": "string"}},
                "venue": {"type": "string"},
                "year": {"type": "integer"},
                "arxiv_id": {"type": "string"},
                "doi": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "source_type": {
                    "type": "string",
                    "enum": ["", "paper", "tech_report", "company_blog", "personal_blog"],
                },
                "evidence_type": {"type": "string"},
                "authority_level": {
                    "type": "string",
                    "enum": ["", "peer_reviewed", "official", "practitioner", "unknown"],
                },
                "organization": {"type": "string"},
                "version": {"type": "string"},
                "published_at": {"type": "string"},
                "implementation_status": {"type": "string"},
                "topic_tags": {"type": "array", "items": {"type": "string"}},
                "tech_stack": {"type": "array", "items": {"type": "string"}},
            },
        },
    }


def _metadata_from_model_response(raw: str) -> ExtractedPaperMetadata:
    data = _extract_model_json(raw)
    if not isinstance(data, dict):
        raise ValueError("metadata model did not return a JSON object")
    return _metadata_from_dict(data)


def _split_pdf_parse_segments(text: str, *, max_chars: int) -> list[str]:
    limited = text[:max_chars]
    paragraphs = re.split(r"\n{2,}", limited)
    segments: list[str] = []
    current: list[str] = []
    current_len = 0
    for paragraph in paragraphs:
        item = paragraph.strip()
        if not item:
            continue
        if current and current_len + len(item) + 2 > PDF_PARSE_SEGMENT_CHARS:
            segments.append("\n\n".join(current))
            current = []
            current_len = 0
        if len(item) > PDF_PARSE_SEGMENT_CHARS:
            if current:
                segments.append("\n\n".join(current))
                current = []
                current_len = 0
            for start in range(0, len(item), PDF_PARSE_SEGMENT_CHARS):
                segments.append(item[start:start + PDF_PARSE_SEGMENT_CHARS])
            continue
        current.append(item)
        current_len += len(item) + 2
    if current:
        segments.append("\n\n".join(current))
    return segments or [limited.strip()]


def _clean_model_markdown(raw: str) -> str:
    text = raw.strip()
    fence = re.match(r"^```(?:markdown|md)?\s*\n([\s\S]*?)\n```\s*$", text, re.I)
    if fence:
        return fence.group(1).strip()
    return text


def _valid_corrected_pdf_text(original: str, corrected: str) -> bool:
    clean = corrected.strip()
    if not clean:
        return False
    original_clean = original.strip()
    if len(original_clean) < 1000:
        return True
    return len(clean) >= max(300, int(len(original_clean) * 0.25))


def _metadata_from_dict(data: dict[str, Any]) -> ExtractedPaperMetadata:
    raw_source_type = _clean_source_type(_model_str(data.get("source_type")))
    if raw_source_type not in {"paper", "tech_report", "company_blog", "personal_blog"}:
        raw_source_type = ""
    return ExtractedPaperMetadata(
        title=_model_str(data.get("title")),
        authors=_model_authors(data.get("authors")),
        venue=_model_str(data.get("venue")),
        year=_model_year(data.get("year")),
        arxiv_id=_model_arxiv_id(data.get("arxiv_id")),
        doi=_model_doi(data.get("doi")),
        tags=_clean_tags(data.get("tags"), filter_generic=True),
        source_type=raw_source_type,
        evidence_type=_model_str(data.get("evidence_type")),
        authority_level=_model_str(data.get("authority_level")),
        organization=_model_str(data.get("organization")),
        version=_model_str(data.get("version")),
        published_at=_model_str(data.get("published_at")),
        implementation_status=_model_str(data.get("implementation_status")),
        topic_tags=_clean_tags(data.get("topic_tags"), filter_generic=True),
        tech_stack=_clean_list(data.get("tech_stack")),
    )


def _extract_model_json(raw: str) -> Any:
    text = raw.strip()
    decoder = json.JSONDecoder()
    for fence in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE):
        candidate = fence.group(1).strip()
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    for match in re.finditer(r"\{", text):
        try:
            data, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    fallback = _metadata_from_loose_text(text)
    if fallback:
        return fallback
    raise ValueError("metadata model response did not contain JSON")


_MODEL_FIELD_ALIASES = {
    "title": "title",
    "paper_title": "title",
    "authors": "authors",
    "author": "authors",
    "venue": "venue",
    "conference": "venue",
    "journal": "venue",
    "year": "year",
    "arxiv": "arxiv_id",
    "arxiv_id": "arxiv_id",
    "doi": "doi",
    "tags": "tags",
    "source_type": "source_type",
    "evidence_type": "evidence_type",
    "authority_level": "authority_level",
    "organization": "organization",
    "version": "version",
    "published_at": "published_at",
    "publication_date": "published_at",
    "date": "published_at",
    "implementation_status": "implementation_status",
    "topic_tags": "topic_tags",
    "tech_stack": "tech_stack",
}


def _metadata_from_loose_text(text: str) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        parsed = _loose_table_field(clean) or _loose_colon_field(clean)
        if parsed is None:
            continue
        key, value = parsed
        normalised = _MODEL_FIELD_ALIASES.get(_normalise_model_field_key(key))
        if normalised and value:
            fields[normalised] = _clean_loose_model_value(value)
    return fields


def _loose_table_field(line: str) -> tuple[str, str] | None:
    if not (line.startswith("|") and line.endswith("|")):
        return None
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    if len(cells) < 2:
        return None
    if all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells[:2]):
        return None
    left = cells[0]
    right = cells[1]
    if _normalise_model_field_key(left) in {"field", "key", "metadata"}:
        return None
    return left, right


def _loose_colon_field(line: str) -> tuple[str, str] | None:
    match = re.match(
        r"^\s*(?:[-*]\s*)?(?:\d+[.)]\s*)?([A-Za-z][A-Za-z0-9 _/-]{1,40})\s*[:：]\s*(.+?)\s*$",
        line,
    )
    if not match:
        return None
    return match.group(1), match.group(2)


def _normalise_model_field_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")


def _clean_loose_model_value(value: str) -> str:
    cleaned = value.strip().strip("`").strip()
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (cleaned.startswith("'") and cleaned.endswith("'")):
        cleaned = cleaned[1:-1].strip()
    if cleaned.casefold() in {"", "unknown", "none", "n/a", "null"}:
        return ""
    return cleaned


def _model_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return ""
    return str(value).strip()


def _model_authors(value: Any) -> list[str]:
    if isinstance(value, list):
        return _clean_list(value)
    return _split_authors(_model_str(value))


def _model_year(value: Any) -> int | None:
    if isinstance(value, int):
        return value if 1000 <= value <= 2999 else None
    return _parse_year(_model_str(value))


def _model_arxiv_id(value: Any) -> str | None:
    raw = _model_str(value)
    return _match_arxiv(raw) or None


def _model_doi(value: Any) -> str | None:
    raw = _model_str(value)
    return _match_doi(raw) or None


def _clean_tags(values: list[str] | str | None, *, filter_generic: bool = False) -> list[str]:
    tags: list[str] = []
    seen: set[str] = set()
    for value in _clean_list(values):
        tag = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
        if filter_generic and tag in _GENERIC_TAGS:
            continue
        if not tag or tag in seen:
            continue
        tags.append(tag)
        seen.add(tag)
    return tags


def _clean_list(values: list[str] | str | None) -> list[str]:
    if not values:
        return []
    if isinstance(values, str):
        return [item.strip() for item in values.split(",") if item.strip()]
    return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


def _clean_source_type(value: str | None) -> str:
    raw = (value or "").strip()
    if not raw or raw.casefold() == "auto":
        return ""
    return _SOURCE_TYPE_ALIASES.get(raw.casefold(), raw)


def _metadata_seed(
    *,
    title: str,
    venue: str,
    source_url: str,
    source_path: Path | None,
    text_preview: str,
) -> str:
    parts = [title, venue, source_url]
    if source_path is not None:
        parts.extend([source_path.name, str(source_path)])
    parts.append(text_preview)
    return "\n".join(part for part in parts if part)


def _infer_source_type(
    *,
    source_url: str,
    source_path: Path | None,
    title: str,
    venue: str,
    arxiv_id: str | None,
    doi: str | None,
    seed: str,
) -> str:
    host = _url_host(source_url)
    if arxiv_id or doi or _host_matches(host, _PAPER_HOSTS):
        return "paper"
    if _infer_organization(source_url):
        return "company_blog"
    if _host_matches(host, _PERSONAL_HOSTS) or any(host.endswith(suffix) for suffix in _PERSONAL_HOST_SUFFIXES):
        return "personal_blog"
    venue_text = venue.casefold()
    if any(marker in venue_text for marker in ("journal", "conference", "proceedings", "arxiv", "neurips", "icml", "iclr", "acl")):
        return "paper"
    haystack = seed.casefold()
    title_text = title.casefold()
    path_name = source_path.name.casefold() if source_path is not None else ""
    if any(marker in haystack for marker in ("technical report", "tech report", "whitepaper", "white paper")):
        return "tech_report"
    if "report" in title_text or "report" in path_name:
        return "tech_report"
    if any(marker in haystack for marker in ("/blog/", "/posts/", " blog ", "developer blog", "engineering blog")):
        return "personal_blog"
    return ""


def _infer_organization(source_url: str) -> str:
    host = _url_host(source_url)
    for known_host, organization in _COMPANY_HOST_ORGS.items():
        if host == known_host or host.endswith(f".{known_host}"):
            return organization
    return ""


def _url_host(url: str) -> str:
    if not url:
        return ""
    try:
        return (urlparse(url).hostname or "").casefold()
    except Exception:
        return ""


def _host_matches(host: str, known_hosts: set[str]) -> bool:
    return any(host == known_host or host.endswith(f".{known_host}") for known_host in known_hosts)


def _infer_date(seed: str) -> str:
    for pattern in (
        r"\b(20\d{2})[-_/](0[1-9]|1[0-2])[-_/](0[1-9]|[12]\d|3[01])\b",
        r"/(20\d{2})/(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])(?:/|$)",
    ):
        match = re.search(pattern, seed)
        if match:
            year, month, day = match.group(1), int(match.group(2)), int(match.group(3))
            return f"{year}-{month:02d}-{day:02d}"
    return ""


def _year_from_named_context(
    *,
    title: str,
    venue: str,
    source_filename: str,
    source_url: str,
    source_path: Path | None,
) -> tuple[int | None, str]:
    title_year = _match_publication_year("\n".join(part for part in (title, venue) if part))
    if title_year is not None:
        return title_year, "title"

    filename_candidates = [source_filename]
    if source_url:
        try:
            filename_candidates.append(Path(unquote(urlparse(source_url).path)).name)
        except Exception:
            pass
    if source_path is not None:
        filename_candidates.append(source_path.name)

    for candidate in filename_candidates:
        year = _year_from_filename(candidate)
        if year is not None:
            return year, "filename"
    return None, ""


def _year_from_filename(filename: str) -> int | None:
    name = Path(filename or "").name
    if not name:
        return None
    stem = Path(name).stem
    if not stem:
        return None
    return _parse_year(stem)


def _text_preview(path: Path | None, max_chars: int = 8000) -> str:
    if path is None:
        return ""
    try:
        return extract_paper_text(path)[:max_chars]
    except Exception:
        return ""


def _resolve_source_path(path: str | Path | None, workspace: Path | None) -> Path | None:
    if path is None:
        return None
    source = Path(path).expanduser()
    if source.is_absolute() or workspace is None:
        return source
    return (workspace / source).resolve()


def _copy_into_paper_library(source: Path, workspace: Path) -> Path:
    source = source.resolve()
    destination_dir = workspace / "research" / "papers" / "files"
    destination_dir.mkdir(parents=True, exist_ok=True)
    try:
        source.relative_to(destination_dir.resolve())
        return source
    except ValueError:
        pass
    dest = destination_dir / f"paper-{uuid.uuid4().hex[:12]}{source.suffix.lower()}"
    shutil.copy2(source, dest)
    return dest


def _delete_duplicate_managed_source(
    source_path: str | Path | None,
    workspace: Path | None,
) -> bool:
    """Delete only transient upload/download files already inside the managed library."""
    if source_path is None or workspace is None:
        return False
    try:
        source = Path(source_path).expanduser().resolve()
        library = (workspace / "research" / "papers" / "files").resolve()
        source.relative_to(library)
    except (OSError, ValueError):
        return False
    if not source.name.startswith(("upload-", "remote-")):
        return False
    try:
        source.unlink()
        return True
    except OSError:
        return False


def _extract_markdown_metadata(path: Path) -> ExtractedPaperMetadata:
    text = path.read_text(encoding="utf-8", errors="replace")
    frontmatter: dict[str, str] = {}
    body = text
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end > 0:
            raw = text[4:end]
            body = text[end + 4:]
            frontmatter = _parse_simple_frontmatter(raw)

    title = frontmatter.get("title", "")
    if not title:
        match = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
        if match:
            title = match.group(1).strip()

    authors = _split_authors(frontmatter.get("authors", ""))
    if not authors:
        authors = _match_authors(body)

    return ExtractedPaperMetadata(
        title=title,
        authors=authors,
        venue=frontmatter.get("venue", "") or _match_field(body, "venue"),
        year=_parse_year(frontmatter.get("year", "") or _match_field(body, "year")),
        arxiv_id=frontmatter.get("arxiv_id", "") or _match_arxiv(body),
        doi=frontmatter.get("doi", "") or _match_doi(body),
        tags=_split_csv(frontmatter.get("tags", "")),
        source_type=frontmatter.get("source_type", ""),
        evidence_type=frontmatter.get("evidence_type", ""),
        authority_level=frontmatter.get("authority_level", ""),
        organization=frontmatter.get("organization", ""),
        version=frontmatter.get("version", ""),
        published_at=frontmatter.get("published_at", "") or frontmatter.get("date", ""),
        implementation_status=frontmatter.get("implementation_status", ""),
        topic_tags=_split_csv(frontmatter.get("topic_tags", "")),
        tech_stack=_split_csv(frontmatter.get("tech_stack", "")),
    )


def _extract_pdf_metadata(path: Path) -> ExtractedPaperMetadata:
    try:
        extracted = extract_pdf(path)
    except PDFDependencyError:
        return ExtractedPaperMetadata(title=path.stem)
    except Exception:
        return ExtractedPaperMetadata(title=path.stem)

    title = extracted.title
    authors = extracted.authors or []
    first_page = extracted.first_page_text
    if not title:
        title = _guess_title_from_text(first_page) or path.stem
    if not authors:
        authors = _match_authors(first_page)

    arxiv_id = _match_arxiv(first_page)
    published_at = _match_publication_date(first_page)
    return ExtractedPaperMetadata(
        title=title,
        authors=authors,
        venue=_match_field(first_page, "venue"),
        year=(
            _parse_year(_match_field(first_page, "year"))
            or _parse_year(published_at)
            or _year_from_arxiv_id(arxiv_id)
            or _match_publication_year(first_page)
        ),
        arxiv_id=arxiv_id,
        doi=_match_doi(first_page),
        published_at=published_at,
    )


def _parse_simple_frontmatter(raw: str) -> dict[str, str]:
    data: dict[str, str] = {}
    current_key = ""
    list_items: list[str] = []
    for line in raw.splitlines():
        if line.startswith("  - ") and current_key:
            list_items.append(line[4:].strip().strip("\"'"))
            data[current_key] = ", ".join(list_items)
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        current_key = key.strip().lower().replace("-", "_")
        list_items = []
        data[current_key] = value.strip().strip("\"'")
    return data


def _split_csv(value: str) -> list[str]:
    value = value.strip().strip("[]")
    if not value:
        return []
    return [item.strip().strip("\"'") for item in value.split(",") if item.strip()]


def _split_authors(value: str) -> list[str]:
    value = value.strip().strip("[]")
    if not value:
        return []
    if " and " in value:
        return [item.strip().strip("\"'") for item in value.split(" and ") if item.strip()]
    return [item.strip().strip("\"'") for item in re.split(r",|;", value) if item.strip()]


def _match_field(text: str, field: str) -> str:
    pattern = re.compile(rf"^\s*{re.escape(field)}\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def _match_authors(text: str) -> list[str]:
    return _split_authors(_match_field(text, "authors") or _match_field(text, "author"))


def _match_doi(text: str) -> str:
    match = re.search(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", text)
    return match.group(0).rstrip(".,)") if match else ""


def _match_arxiv(text: str) -> str:
    match = re.search(r"\b(?:arXiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)\b", text, re.IGNORECASE)
    return match.group(1) if match else ""


def _parse_year(value: str) -> int | None:
    match = re.search(r"\b(19|20)\d{2}\b", value)
    return int(match.group(0)) if match else None


def _match_publication_date(text: str) -> str:
    lines = "\n".join(text.splitlines()[:40])
    return _infer_date(lines)


def _match_publication_year(text: str) -> int | None:
    candidates = text.splitlines()[:40]
    for line in candidates:
        clean = line.casefold()
        if any(marker in clean for marker in ("prior", "older", "related work", "mentions", "does not", "not declare")):
            continue
        compact = re.sub(r"[^a-z0-9]+", "", clean)
        if not _PUBLICATION_YEAR_CUE_PATTERN.search(line) and not any(cue in compact for cue in _PUBLICATION_YEAR_CUES):
            continue
        year = _parse_year(line)
        if year is not None:
            return year
    return None


def _year_from_arxiv_id(arxiv_id: str | None) -> int | None:
    match = re.match(r"^(\d{2})(\d{2})\.\d{4,5}", str(arxiv_id or ""))
    if not match:
        return None
    month = int(match.group(2))
    if not 1 <= month <= 12:
        return None
    return 2000 + int(match.group(1))


def _guess_title_from_text(text: str) -> str:
    for line in text.splitlines()[:12]:
        clean = line.strip()
        if len(clean) >= 8 and not clean.lower().startswith(("abstract", "authors", "author")):
            return clean
    return ""


def _is_blocked_host(url: str) -> bool:
    try:
        parsed = httpx.URL(url)
        host = parsed.host
    except Exception:
        return True
    if host is None:
        return True
    for pattern in _BLOCKED_HOST_PATTERNS:
        if pattern.search(host):
            return True
    try:
        addr_info = socket.getaddrinfo(host, None)
        for _family, _socktype, _proto, _canonname, sockaddr in addr_info:
            try:
                ip_obj = ipaddress.ip_address(sockaddr[0])
            except ValueError:
                continue
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                return True
    except Exception:
        return True
    return False
