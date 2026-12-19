"""Query preprocessing for ggbot's embedded RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


_FILTER_RE = re.compile(r"(?<!\S)(\w+):([^\s]+)")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "which",
    "with",
    "的",
    "了",
    "在",
    "和",
    "与",
    "或",
    "是",
    "什么",
    "如何",
    "怎么",
}


@dataclass
class ProcessedQuery:
    """Structured query data used by retrieval and diagnostics."""

    original_query: str
    search_query: str
    keywords: list[str] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)


class QueryProcessor:
    """Lightweight query processor inspired by the Modular RAG query layer."""

    def process(self, query: str) -> ProcessedQuery:
        original = query or ""
        normalized = " ".join(original.split())
        filters, search_query = self._extract_filters(normalized)
        keywords = self._keywords(search_query)
        return ProcessedQuery(
            original_query=original,
            search_query=search_query or normalized,
            keywords=keywords,
            filters=filters,
        )

    def _extract_filters(self, query: str) -> tuple[dict[str, Any], str]:
        filters: dict[str, Any] = {}

        def extract(match: re.Match[str]) -> str:
            key, value = match.groups()
            key = key.lower()
            if key in {"collection", "col", "c"}:
                filters["collection"] = value
            elif key in {"tag", "tags"}:
                tags = [item.strip() for item in value.split(",") if item.strip()]
                if tags:
                    filters.setdefault("tags", []).extend(tags)
            elif key in {"type", "doc_type"}:
                filters["doc_type"] = value
            elif key in {"source", "src"}:
                filters["source_path"] = value
            elif key in {"source_type", "kind"}:
                filters["source_type"] = value
            elif key in {"evidence", "evidence_type"}:
                filters["evidence_type"] = value
            elif key in {"authority", "authority_level"}:
                filters["authority_level"] = value
            elif key in {"org", "organization"}:
                filters["organization"] = value
            elif key in {"topic", "topics", "topic_tag", "topic_tags"}:
                topic_tags = [item.strip() for item in value.split(",") if item.strip()]
                if topic_tags:
                    filters.setdefault("topic_tags", []).extend(topic_tags)
            elif key in {"tech", "stack", "tech_stack"}:
                tech_stack = [item.strip() for item in value.split(",") if item.strip()]
                if tech_stack:
                    filters.setdefault("tech_stack", []).extend(tech_stack)
            elif key in {"status", "implementation_status"}:
                filters["implementation_status"] = value
            elif key == "version":
                filters["version"] = value
            else:
                return match.group(0)
            return ""

        stripped = _FILTER_RE.sub(extract, query)
        return filters, " ".join(stripped.split())

    def _keywords(self, query: str) -> list[str]:
        seen: set[str] = set()
        keywords: list[str] = []
        for token in _TOKEN_RE.findall(query):
            normalized = token.lower()
            if normalized in seen or normalized in _STOPWORDS or token in _STOPWORDS:
                continue
            seen.add(normalized)
            keywords.append(token)
            if len(keywords) >= 20:
                break
        return keywords
