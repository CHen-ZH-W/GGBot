"""Extract and normalize bibliographic and evidence metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ggbot.research.pdf import PDFDependencyError, extract_pdf

from .sources import validate_paper_path

MAX_AUTO_TAGS = 5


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


def extract_paper_metadata(path: str | Path) -> ExtractedPaperMetadata:
    source = validate_paper_path(path)
    if source.suffix.lower() == ".pdf":
        return _extract_pdf_metadata(source)
    return _extract_markdown_metadata(source)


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
