"""Shared paper ingestion helpers for WebUI, API, and agent tools."""

from __future__ import annotations

import asyncio
import html
import ipaddress
import json
import logging
import re
import shutil
import socket
import uuid
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

import httpx

from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.research.papers import Paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.pdf import PDFDependencyError, extract_pdf

logger = logging.getLogger(__name__)

ALLOWED_PAPER_EXTENSIONS = frozenset({".pdf", ".md", ".markdown"})
MAX_AUTO_TAGS = 5
PDF_PARSE_SEGMENT_CHARS = 6000
_PAPER_DOWNLOAD_RETRY_DELAYS = (0.5, 1.5)
_PAPER_DOWNLOAD_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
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


@dataclass
class PaperSourceReplaceResult:
    paper: Paper
    rag: dict[str, Any]
    previous_source_path: str
    old_file_deleted: bool = False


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


def paper_index_source_path(paper: Paper) -> str:
    """Return the source path that should back this paper's RAG document."""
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
        json_template = {
            "title": "",
            "authors": [],
            "venue": "",
            "year": None,
            "arxiv_id": "",
            "doi": "",
            "tags": [],
            "source_type": "",
            "evidence_type": "",
            "authority_level": "",
            "organization": "",
            "version": "",
            "published_at": "",
            "implementation_status": "",
            "topic_tags": [],
            "tech_stack": [],
        }
        messages = [
            AgentMessage(
                role=MessageRole.SYSTEM,
                content=(
                    "You extract metadata for a local research-paper library. "
                    "Return exactly one valid JSON object and nothing else. "
                    "Start with { and end with }. Do not use Markdown, prose, bullets, or tables. "
                    "Use every key from the supplied JSON template exactly once. "
                    "Use JSON strings for scalar text, arrays of strings for list fields, "
                    "and an integer or null for year. Use empty strings, empty arrays, or null "
                    "when evidence is unavailable. Never leave JSON unfinished. "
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
                    "tags is the primary 3-5 item list shown and filtered in the paper library. "
                    "topic_tags is a secondary list of narrower retrieval facets; it may overlap with tags "
                    "but must not replace tags. When the text provides enough evidence, do not leave tags empty "
                    "merely because topic_tags is populated. "
                    "Tags must be concise lowercase topical labels. "
                    "Prefer methods, tasks, datasets, systems, and technical themes; avoid generic "
                    "tags such as paper, research, ai, model, method, or study."
                ),
            ),
            AgentMessage(
                role=MessageRole.USER,
                content=(
                    "Fill this exact JSON template:\n"
                    f"{json.dumps(json_template, ensure_ascii=False)}\n\n"
                    f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
                ),
            ),
        ]
        response = await self.provider.chat(
            messages,
            tools=None,
            model=self.model,
            temperature=0.0,
            max_tokens=None,
        )
        raw = response.content or ""
        try:
            return _metadata_from_model_response(raw)
        except ValueError:
            repair_messages = [
                *messages,
                AgentMessage(
                    role=MessageRole.ASSISTANT,
                    content=raw or "(empty response)",
                ),
                AgentMessage(
                    role=MessageRole.USER,
                    content=(
                        "The previous response was not one complete valid JSON object. "
                        "Return the corrected complete JSON object now. Preserve supported "
                        "values, fill missing template keys with empty values, and output "
                        "nothing except JSON."
                    ),
                ),
            ]
            repaired = await self.provider.chat(
                repair_messages,
                tools=None,
                model=self.model,
                temperature=0.0,
                max_tokens=None,
            )
            try:
                return _metadata_from_model_response(repaired.content or "")
            except ValueError as exc:
                raise ValueError(
                    "metadata model returned unusable structured output after one repair"
                ) from exc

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


class PaperSourceDownloadError(OSError):
    """A paper URL could not be downloaded after transport retries."""


async def download_paper_source(url: str, destination_dir: Path) -> Path:
    if not url.startswith(("http://", "https://")):
        raise ValueError("source_url must start with http:// or https://")
    if _is_blocked_host(url):
        raise ValueError("source_url points to a blocked internal address")

    parsed = httpx.URL(url)
    suffix = Path(parsed.path).suffix.lower()
    destination_dir.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=_PAPER_DOWNLOAD_TIMEOUT, follow_redirects=False) as client:
        resp = await _download_response_with_retries(client, url)
        if resp.is_redirect:
            raise ValueError("Too many redirects while downloading paper")
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()
        resolved_suffix = _remote_source_suffix(suffix, content_type)
        if not resolved_suffix:
            raise ValueError("source_url must point to a PDF, Markdown, or HTML article page")
        dest = destination_dir / f"remote-{uuid.uuid4().hex[:12]}{resolved_suffix}"
        if ("html" in content_type or suffix in {".htm", ".html"}) and resolved_suffix == ".md":
            dest.write_text(
                _html_to_markdown_document(resp.text, source_url=str(resp.request.url)),
                encoding="utf-8",
            )
        else:
            dest.write_bytes(resp.content)
    return dest


async def _download_response_with_retries(
    client: httpx.AsyncClient,
    url: str,
) -> httpx.Response:
    attempts = len(_PAPER_DOWNLOAD_RETRY_DELAYS) + 1
    for attempt in range(1, attempts + 1):
        try:
            return await _download_response_once(client, url)
        except httpx.TransportError as exc:
            detail = _exception_summary(exc)
            if attempt >= attempts:
                raise PaperSourceDownloadError(
                    f"Could not download paper source {url} after {attempts} attempts: "
                    f"{detail}. Check network and HTTPS proxy settings."
                ) from exc
            delay = _PAPER_DOWNLOAD_RETRY_DELAYS[attempt - 1]
            logger.warning(
                "Paper source download attempt %d/%d failed for %s; "
                "retrying in %.1fs: %s",
                attempt,
                attempts,
                url,
                delay,
                detail,
            )
            await asyncio.sleep(delay)
    raise AssertionError("paper download retry loop exited unexpectedly")


async def _download_response_once(
    client: httpx.AsyncClient,
    url: str,
) -> httpx.Response:
    resp = await client.get(url, headers={"User-Agent": "ggbot/0.1"})
    redirects = 0
    while resp.is_redirect and redirects < 5:
        location = resp.headers.get("location")
        if not location:
            break
        next_url = str(resp.request.url.join(location))
        if _is_blocked_host(next_url):
            raise ValueError("Redirect blocked: target is an internal address")
        next_request = resp.next_request
        if next_request is None:
            raise ValueError("Redirect target is missing")
        resp = await client.send(next_request)
        redirects += 1
    return resp


def _exception_summary(exc: BaseException) -> str:
    message = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {message}" if message else name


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
    if duplicate_match is not None:
        existing = duplicate_match.paper
        _delete_duplicate_managed_source(source_path, workspace)
        return PaperIngestResult(
            paper=existing,
            rag={
                "indexed": False,
                "duplicate": True,
                "existing_paper_id": existing.paper_id,
                "duplicate_reason": duplicate_match.matched_by,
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
    duplicate_match = store.find_duplicate_match(
        arxiv_id=clean_arxiv_id,
        doi=clean_doi,
        source_url=source_url,
        title=dedup_title,
    )
    if duplicate_match is not None:
        existing = duplicate_match.paper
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
                "duplicate_reason": duplicate_match.matched_by,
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
        collection_id=clean_collection_id,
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
    for key in (
        "parsed_text_path",
        "original_pdf_path",
        "text_parse_model_error",
    ):
        next_extra.pop(key, None)
    next_extra["source_kind"] = "url" if effective_source_url else "file"
    if managed_source.suffix.lower() == ".pdf":
        next_extra["text_parse_method"] = "heuristic"
    else:
        next_extra.pop("text_parse_method", None)

    paper_for_index = Paper.from_dict(paper.to_dict())
    paper_for_index.pdf_path = str(managed_source)
    paper_for_index.source_url = effective_source_url
    paper_for_index.extra = next_extra
    result = await rag_client.reindex_document(
        paper.paper_id,
        collection=paper.collection,
        source_path=managed_source,
        title=paper.title,
        metadata=paper_rag_metadata(paper_for_index),
    )
    if not result.get("indexed"):
        if downloaded_source or copied_source:
            _delete_managed_paper_file(managed_source, workspace)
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
        extra_remove={
            "parsed_text_path",
            "original_pdf_path",
            "text_parse_model_error",
        },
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
        if previous != current:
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
            rag_source = Path(parsed_text_path) if parsed_text_path else resolved_source
            doc = await rag_client.ingest_path(
                rag_source,
                collection=paper.collection,
                document_id=paper.paper_id,
                title=paper.title,
                metadata=paper_rag_metadata(paper, extra=evidence_metadata or {}),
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
        evidence_metadata["tags_source"] = "manual"
        return explicit[:MAX_AUTO_TAGS]
    provided = _clean_tags(extracted_tags, filter_generic=True)
    if provided:
        evidence_metadata["tags_source"] = "tags"
        return provided[:MAX_AUTO_TAGS]
    topic_tags = _clean_tags(evidence_metadata.get("topic_tags"), filter_generic=True)
    if topic_tags:
        evidence_metadata["tags_source"] = "topic_tags"
        return topic_tags[:MAX_AUTO_TAGS]
    evidence_metadata["tags_source"] = "empty"
    return []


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
            message = str(exc)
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
    "published": "published_at",
    "published_on": "published_at",
    "publication_date": "published_at",
    "date": "published_at",
    "date_published": "published_at",
    "datepublished": "published_at",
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
    return _clean_metadata_scalar(value.strip().strip("`").strip())


def _clean_metadata_scalar(value: str) -> str:
    cleaned = value.strip().strip("\"'").strip()
    if cleaned.casefold() in {
        "",
        "-",
        "unknown",
        "none",
        "n/a",
        "na",
        "null",
        "not available",
        "not specified",
        "unspecified",
    }:
        return ""
    return cleaned


def _model_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return ""
    return _clean_metadata_scalar(str(value))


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


def _remote_source_suffix(path_suffix: str, content_type: str) -> str:
    suffix = path_suffix.lower()
    if suffix in ALLOWED_PAPER_EXTENSIONS:
        return suffix
    if suffix in {".htm", ".html"}:
        return ".md"
    content_type = content_type.lower()
    if "pdf" in content_type:
        return ".pdf"
    if "markdown" in content_type or "text/plain" in content_type:
        return ".md"
    if "html" in content_type:
        return ".md"
    return ""


def _html_to_markdown_document(html_text: str, *, source_url: str) -> str:
    title = _html_document_title(html_text)
    text = _html_to_markdown(html_text, source_url=source_url)
    if title:
        title_line = f"# {title.strip()}"
        text = _remove_duplicate_markdown_title(text, title)
    else:
        path_title = Path(unquote(urlparse(source_url).path)).stem.replace("-", " ").strip()
        title_line = f"# {path_title or 'Imported Web Article'}"
    parts = [title_line, f"Source: [{source_url}]({source_url})"]
    if text:
        parts.append(text)
    return "\n\n".join(parts).strip() + "\n"


def _html_document_title(html_text: str) -> str:
    for pattern in (
        r"<h1[^>]*>([\s\S]*?)</h1>",
        r"<title[^>]*>([\s\S]*?)</title>",
    ):
        match = re.search(pattern, html_text, flags=re.I)
        if match:
            title = _html_inline_text(match.group(1))
            if title:
                return title
    return ""


def _html_inline_text(html_text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html_text)
    text = re.sub(r"\s+", " ", text)
    return _normalise_markdown_text(html.unescape(text)).strip()


class _HTMLRootProbe(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.roots: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"article", "main", "body"}:
            self.roots.add(tag.lower())


class _HTMLMarkdownRenderer(HTMLParser):
    _VOID_TAGS = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
    _SKIP_TAGS = {
        "script",
        "style",
        "noscript",
        "svg",
        "canvas",
        "head",
        "template",
        "nav",
        "footer",
        "aside",
        "form",
        "button",
        "select",
        "textarea",
    }
    _NOISE_TOKENS = {
        "advertisement",
        "breadcrumbs",
        "cookie",
        "comments",
        "newsletter",
        "related",
        "share",
        "sharing",
        "sidebar",
        "social",
    }

    def __init__(self, *, source_url: str, root_tag: str | None) -> None:
        super().__init__(convert_charrefs=True)
        self.source_url = source_url
        self.root_tag = root_tag
        self.parts: list[str] = []
        self.active = root_tag is None
        self.root_seen = False
        self.root_depth = 0
        self.skip_depth = 0
        self.heading_depth = 0
        self.list_stack: list[dict[str, int | str]] = []
        self.link_stack: list[str] = []
        self.pre_buffer: list[str] | None = None
        self.pre_language = ""
        self.blockquote_starts: list[int] = []
        self.table_rows: list[list[tuple[str, bool]]] | None = None
        self.table_row: list[tuple[str, bool]] | None = None
        self.table_cell: list[str] | None = None
        self.table_cell_header = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attributes = {key.lower(): value or "" for key, value in attrs}
        if not self.active:
            if not self.root_seen and tag == self.root_tag:
                self.active = True
                self.root_seen = True
                self.root_depth = 1
            return
        if self.root_tag and tag == self.root_tag:
            self.root_depth += 1

        if self.skip_depth:
            if tag not in self._VOID_TAGS:
                self.skip_depth += 1
            return
        if self._is_noise_element(tag, attributes):
            if tag not in self._VOID_TAGS:
                self.skip_depth = 1
            return
        if self.pre_buffer is not None:
            if tag == "br":
                self.pre_buffer.append("\n")
            elif tag == "code" and not self.pre_language:
                self.pre_language = self._code_language(attributes)
            return
        if self.table_rows is not None:
            self._start_table_tag(tag)
            return

        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._block_break()
            self.parts.append("#" * int(tag[1]) + " ")
            self.heading_depth += 1
        elif tag in {"p", "div", "section", "figure", "details"}:
            if not self.heading_depth:
                self._block_break()
        elif tag == "br":
            if self.heading_depth:
                self._space()
            else:
                self._line_break()
        elif tag == "hr":
            self._block_break()
            self.parts.append("---")
            self._block_break()
        elif tag in {"ul", "ol"}:
            if self.list_stack:
                self._line_break()
            else:
                self._block_break()
            start = int(attributes.get("start", "1")) if attributes.get("start", "").isdigit() else 1
            self.list_stack.append({"tag": tag, "index": start})
        elif tag == "li":
            self._line_break()
            depth = max(len(self.list_stack) - 1, 0)
            current = self.list_stack[-1] if self.list_stack else {"tag": "ul", "index": 1}
            if current["tag"] == "ol":
                prefix = f"{current['index']}. "
                current["index"] = int(current["index"]) + 1
            else:
                prefix = "- "
            self.parts.append("  " * depth + prefix)
        elif tag == "blockquote":
            self._block_break()
            self.blockquote_starts.append(len(self.parts))
        elif tag == "pre":
            self._block_break()
            self.pre_buffer = []
            self.pre_language = self._code_language(attributes)
        elif tag == "code":
            self.parts.append("`")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag in {"del", "s", "strike"}:
            self.parts.append("~~")
        elif tag == "a":
            href = _normalise_article_url(attributes.get("href", ""), self.source_url)
            self.link_stack.append(href)
            if href:
                self.parts.append("[")
        elif tag == "img":
            src = (
                attributes.get("src", "")
                or attributes.get("data-src", "")
                or attributes.get("data-original", "")
            )
            src = _normalise_article_url(src, self.source_url)
            if src:
                alt = _escape_markdown_label(attributes.get("alt", "").strip())
                self.parts.append(f"![{alt}]({src})")
        elif tag == "table":
            self._block_break()
            self.table_rows = []
        elif tag == "summary":
            self._block_break()
            self.parts.append("**")
        elif tag == "dt":
            self._block_break()
            self.parts.append("**")
        elif tag == "dd":
            self._line_break()
            self.parts.append(": ")
        elif tag == "figcaption":
            self._line_break()
            self.parts.append("*")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() not in self._VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if not self.active:
            return
        if self.skip_depth:
            if tag not in self._VOID_TAGS:
                self.skip_depth -= 1
            return
        if self.pre_buffer is not None:
            if tag == "pre":
                self._finish_pre()
            return
        if self.table_rows is not None:
            self._end_table_tag(tag)
            return

        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.heading_depth = max(self.heading_depth - 1, 0)
            self._block_break()
        elif tag in {"p", "div", "section", "figure", "details"}:
            if not self.heading_depth:
                self._block_break()
        elif tag == "li":
            self._line_break()
        elif tag in {"ul", "ol"}:
            if self.list_stack:
                self.list_stack.pop()
            if self.list_stack:
                self._line_break()
            else:
                self._block_break()
        elif tag == "blockquote":
            self._finish_blockquote()
        elif tag == "code":
            self.parts.append("`")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag in {"del", "s", "strike"}:
            self.parts.append("~~")
        elif tag == "a":
            href = self.link_stack.pop() if self.link_stack else ""
            if href:
                self.parts.append(f"]({href})")
        elif tag in {"summary", "dt"}:
            self.parts.append("**")
            self._block_break()
        elif tag == "dd":
            self._block_break()
        elif tag == "figcaption":
            self.parts.append("*")
            self._block_break()

        if self.root_tag and tag == self.root_tag:
            self.root_depth -= 1
            if self.root_depth <= 0:
                self.active = False

    def handle_data(self, data: str) -> None:
        if not self.active or self.skip_depth:
            return
        data = _normalise_markdown_text(data)
        if self.pre_buffer is not None:
            self.pre_buffer.append(data)
            return
        if self.table_cell is not None:
            self.table_cell.append(data)
            return
        self._append_text(data)

    def markdown(self) -> str:
        if self.pre_buffer is not None:
            self._finish_pre()
        if self.table_rows is not None:
            self._finish_table()
        return _normalise_generated_markdown("".join(self.parts))

    def _is_noise_element(self, tag: str, attrs: dict[str, str]) -> bool:
        if tag in self._SKIP_TAGS:
            return True
        role = attrs.get("role", "").casefold()
        if role in {"banner", "complementary", "contentinfo", "navigation"}:
            return True
        labels = f"{attrs.get('id', '')} {attrs.get('class', '')}".casefold()
        return any(token in labels for token in self._NOISE_TOKENS)

    def _append_text(self, value: str) -> None:
        collapsed = re.sub(r"\s+", " ", value)
        if not collapsed:
            return
        leading_space = collapsed[0].isspace()
        trailing_space = collapsed[-1].isspace()
        text = collapsed.strip()
        if leading_space:
            self._space()
        if text:
            self.parts.append(text)
        if trailing_space:
            self._space()

    def _space(self) -> None:
        if self.parts and not self.parts[-1].endswith((" ", "\n")):
            self.parts.append(" ")

    def _line_break(self) -> None:
        if not self.parts:
            return
        current = "".join(self.parts)
        trailing_newlines = len(current) - len(current.rstrip("\n"))
        if trailing_newlines < 1:
            self.parts.append("\n")

    def _block_break(self) -> None:
        if not self.parts:
            return
        current = "".join(self.parts)
        trailing_newlines = len(current) - len(current.rstrip("\n"))
        if trailing_newlines < 2:
            self.parts.append("\n" * (2 - trailing_newlines))

    def _code_language(self, attrs: dict[str, str]) -> str:
        explicit = attrs.get("data-language", "").strip()
        if explicit:
            return explicit
        for label in attrs.get("class", "").split():
            match = re.match(r"^(?:language-|lang-)([A-Za-z0-9_+#.-]+)$", label)
            if match:
                return match.group(1)
        return ""

    def _finish_pre(self) -> None:
        code = "".join(self.pre_buffer or []).strip("\n")
        language = re.sub(r"[^A-Za-z0-9_+#.-]", "", self.pre_language)
        self.pre_buffer = None
        self.pre_language = ""
        self.parts.append(f"```{language}\n{code}\n```")
        self._block_break()

    def _finish_blockquote(self) -> None:
        if not self.blockquote_starts:
            return
        start = self.blockquote_starts.pop()
        content = _normalise_generated_markdown("".join(self.parts[start:])).strip()
        del self.parts[start:]
        if content:
            self.parts.append(
                "\n".join("> " + line if line else ">" for line in content.splitlines())
            )
        self._block_break()

    def _start_table_tag(self, tag: str) -> None:
        if tag == "tr":
            self.table_row = []
        elif tag in {"th", "td"}:
            self.table_cell = []
            self.table_cell_header = tag == "th"
        elif tag == "br" and self.table_cell is not None:
            self.table_cell.append("\n")

    def _end_table_tag(self, tag: str) -> None:
        if tag in {"th", "td"} and self.table_cell is not None:
            text = re.sub(r"\s+", " ", "".join(self.table_cell)).strip()
            if self.table_row is None:
                self.table_row = []
            self.table_row.append((text, self.table_cell_header))
            self.table_cell = None
            self.table_cell_header = False
        elif tag == "tr" and self.table_row is not None:
            if any(cell[0] for cell in self.table_row):
                self.table_rows.append(self.table_row)
            self.table_row = None
        elif tag == "table":
            self._finish_table()

    def _finish_table(self) -> None:
        rows = self.table_rows or []
        self.table_rows = None
        if not rows:
            return
        width = max(len(row) for row in rows)
        padded = [row + [("", False)] * (width - len(row)) for row in rows]
        first_is_header = any(is_header for _, is_header in padded[0])
        if first_is_header:
            header = padded[0]
            body = padded[1:]
        else:
            header = [("", True)] * width
            body = padded
        self.parts.append(_markdown_table_row(header))
        self.parts.append("\n")
        self.parts.append("| " + " | ".join("---" for _ in range(width)) + " |")
        for row in body:
            self.parts.append("\n")
            self.parts.append(_markdown_table_row(row))
        self._block_break()


def _html_to_markdown(html_text: str, *, source_url: str) -> str:
    probe = _HTMLRootProbe()
    probe.feed(html_text)
    root_tag = next((tag for tag in ("main", "article", "body") if tag in probe.roots), None)
    renderer = _HTMLMarkdownRenderer(source_url=source_url, root_tag=root_tag)
    renderer.feed(html_text)
    renderer.close()
    return renderer.markdown()


def _remove_duplicate_markdown_title(markdown: str, title: str) -> str:
    lines = markdown.lstrip().splitlines()
    if not lines:
        return ""
    for index, line in enumerate(lines[:20]):
        match = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if match and _normalise_title_for_match(match.group(1)) == _normalise_title_for_match(title):
            del lines[index]
            return _normalise_generated_markdown("\n".join(lines))
    return markdown


def _normalise_title_for_match(value: str) -> str:
    value = re.sub(r"[*_`~]", "", value)
    return re.sub(r"\s+", " ", value).strip().casefold()


def _normalise_article_url(value: str, source_url: str) -> str:
    value = html.unescape(value.strip())
    if not value or value.casefold().startswith(("javascript:", "mailto:", "tel:")):
        return ""
    resolved = urljoin(source_url, value)
    if urlparse(resolved).scheme not in {"http", "https"}:
        return ""
    return resolved


def _escape_markdown_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def _markdown_table_row(row: list[tuple[str, bool]]) -> str:
    cells = [text.replace("|", "\\|").replace("\n", "<br>") for text, _ in row]
    return "| " + " | ".join(cells) + " |"


def _normalise_generated_markdown(value: str) -> str:
    lines = value.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    result: list[str] = []
    blank = False
    in_fence = False
    for line in lines:
        if line.startswith("```"):
            in_fence = not in_fence
            result.append(line.rstrip())
            blank = False
            continue
        if in_fence:
            result.append(line)
            continue
        clean = line.rstrip()
        if not clean:
            if result and not blank:
                result.append("")
            blank = True
            continue
        result.append(clean)
        blank = False
    return "\n".join(result).strip()


def _normalise_markdown_text(text: str) -> str:
    return text.replace("\u200b", "").replace("\xa0", " ")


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


def _delete_managed_paper_file(source_path: str | Path, workspace: Path | None) -> bool:
    """Delete a replaced source only when it belongs to the managed paper library."""
    if workspace is None:
        return False
    try:
        source = Path(source_path).expanduser().resolve()
        library = (workspace / "research" / "papers" / "files").resolve()
        source.relative_to(library)
        if not source.is_file():
            return False
        source.unlink()
        return True
    except (OSError, ValueError):
        return False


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
    parse_text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff\n")
    frontmatter: dict[str, str] = {}
    body = parse_text
    if parse_text.startswith("---\n"):
        end = parse_text.find("\n---", 4)
        if end > 0:
            raw = parse_text[4:end]
            body = parse_text[end + 4:]
            frontmatter = _parse_simple_frontmatter(raw)

    title = frontmatter.get("title", "")
    if not title:
        match = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
        if match:
            title = match.group(1).strip()

    authors = _split_authors(frontmatter.get("authors", ""))
    if not authors:
        authors = _match_authors(body) or _match_author_byline(body)

    published_at = _frontmatter_first(
        frontmatter,
        "published_at",
        "date",
        "published",
        "published_on",
        "publication_date",
        "date_published",
        "datepublished",
    ) or _match_markdown_date(body)

    return ExtractedPaperMetadata(
        title=title,
        authors=authors,
        venue=frontmatter.get("venue", "") or _match_field(body, "venue"),
        year=_parse_year(frontmatter.get("year", "") or _match_field(body, "year") or published_at),
        arxiv_id=frontmatter.get("arxiv_id", "") or _match_arxiv(body),
        doi=frontmatter.get("doi", "") or _match_doi(body),
        tags=_split_csv(frontmatter.get("tags", "")),
        source_type=frontmatter.get("source_type", ""),
        evidence_type=frontmatter.get("evidence_type", ""),
        authority_level=frontmatter.get("authority_level", ""),
        organization=frontmatter.get("organization", ""),
        version=frontmatter.get("version", ""),
        published_at=published_at,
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
        data[current_key] = _clean_metadata_scalar(value)
    return data


def _frontmatter_first(frontmatter: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = frontmatter.get(key, "")
        if value:
            return value
    return ""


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


def _match_author_byline(text: str) -> list[str]:
    for line in text.splitlines()[:40]:
        clean = _strip_markdown_label(line)
        match = re.match(r"^(?:by|written by)\s+(.+?)\s*$", clean, re.IGNORECASE)
        if match:
            authors = _split_authors(match.group(1))
            if authors:
                return authors
    return []


def _match_markdown_date(text: str) -> str:
    for line in text.splitlines()[:60]:
        clean = _strip_markdown_label(line)
        field = _match_date_label(clean)
        if field:
            return field
        prose = re.match(
            r"^(?:published|published on|posted|posted on|updated|updated on)\s+(.+?)\s*$",
            clean,
            re.IGNORECASE,
        )
        if prose:
            return _clean_metadata_scalar(prose.group(1))
    return ""


def _match_date_label(line: str) -> str:
    match = re.match(
        r"^(?:date|published|published at|published on|publication date|date published|datepublished|posted|posted on|updated|updated on)\s*[:：]\s*(.+?)\s*$",
        line,
        re.IGNORECASE,
    )
    return _clean_metadata_scalar(match.group(1)) if match else ""


def _strip_markdown_label(line: str) -> str:
    clean = line.strip()
    clean = re.sub(r"^\s*(?:[-*+]\s+|>\s*)", "", clean)
    clean = re.sub(r"^\*\*([^*]+)\*\*", r"\1", clean)
    clean = re.sub(r"^__([^_]+)__", r"\1", clean)
    clean = clean.strip().strip("*_`").strip()
    return clean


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
