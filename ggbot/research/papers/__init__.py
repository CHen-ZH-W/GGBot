"""Paper data models for the ggbot research assistant.

Defines the canonical paper entity and its supporting types used
across the paper store, tools, and API layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


_REMOVED_PAPER_FIELDS = {
    "topic_tags", "source_type", "evidence_type", "authority_level",
    "organization", "version", "implementation_status", "tech_stack",
}


def without_legacy_paper_fields(metadata: dict[str, Any]) -> dict[str, Any]:
    """Drop obsolete top-level fields from catalogue, import and index records."""
    cleaned = {key: value for key, value in metadata.items() if key not in _REMOVED_PAPER_FIELDS}
    if cleaned.get("tags_source") == "topic_tags":
        del cleaned["tags_source"]
    return cleaned


class ReadingStatus(str, Enum):
    UNREAD = "unread"
    SKIMMING = "skimming"
    READ = "read"
    IMPORTANT = "important"
    ARCHIVED = "archived"


@dataclass
class PaperChunkRef:
    """Reference to a chunk within an ingested paper."""

    chunk_id: str
    paper_id: str
    page: int | None = None
    section: str | None = None
    text_snippet: str = ""


@dataclass
class Citation:
    """BibTeX-style citation extracted from a paper."""

    key: str
    title: str = ""
    authors: str = ""
    venue: str = ""
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None


@dataclass
class Paper:
    """Canonical paper entity stored in the local paper library.

    Only metadata is stored here.  Full-text chunks belong to the
    ggbot local RAG knowledge base.
    """

    paper_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    venue: str = ""
    year: int | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    source_url: str = ""
    pdf_path: str = ""
    collection: str = ""
    collection_id: str = ""

    tags: list[str] = field(default_factory=list)
    reading_status: ReadingStatus = ReadingStatus.UNREAD
    notes_summary: str = ""

    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    # Extra metadata the user or tools may attach
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.extra = without_legacy_paper_fields(self.extra)

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": self.authors,
            "venue": self.venue,
            "year": self.year,
            "arxiv_id": self.arxiv_id,
            "doi": self.doi,
            "source_url": self.source_url,
            "pdf_path": self.pdf_path,
            "collection": self.collection,
            "collection_id": self.collection_id,
            "tags": self.tags,
            "reading_status": self.reading_status.value,
            "notes_summary": self.notes_summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Paper:
        status = data.get("reading_status", "unread")
        if isinstance(status, str):
            status = ReadingStatus(status)
        return cls(
            paper_id=str(data.get("paper_id", "")),
            title=str(data.get("title", "")),
            authors=data.get("authors", []),
            venue=str(data.get("venue", "")),
            year=data.get("year"),
            arxiv_id=data.get("arxiv_id"),
            doi=data.get("doi"),
            source_url=str(data.get("source_url", "")),
            pdf_path=str(data.get("pdf_path", "")),
            collection=str(data.get("collection", "")),
            collection_id=str(data.get("collection_id", "")),
            tags=data.get("tags", []),
            reading_status=status,
            notes_summary=str(data.get("notes_summary", "")),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            extra=data.get("extra") or {},
        )
