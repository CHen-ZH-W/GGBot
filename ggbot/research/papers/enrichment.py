"""Enrich extracted paper metadata with model responses."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from ggbot.bus.events import AgentMessage, MessageRole

from .metadata import (
    ExtractedPaperMetadata,
    _clean_list,
    _clean_metadata_scalar,
    _clean_source_type,
    _clean_tags,
    _match_arxiv,
    _match_doi,
    _metadata_to_dict,
    _parse_year,
    _split_authors,
)
from .sources import extract_paper_text

logger = logging.getLogger(__name__)


PDF_PARSE_SEGMENT_CHARS = 6000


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


def _text_preview(path: Path | None, max_chars: int = 8000) -> str:
    if path is None:
        return ""
    try:
        return extract_paper_text(path)[:max_chars]
    except Exception:
        return ""
