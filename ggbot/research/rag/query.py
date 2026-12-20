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

    def process(self, query: str, *, filters: dict[str, Any] | None = None) -> ProcessedQuery:
        original = query or ""
        normalized = " ".join(original.split())
        active_filters, search_query = self._extract_filters(normalized)
        for key, value in (filters or {}).items():
            if key in {"collection", "tags", "doc_type", "source_path"} and value not in (None, "", []):
                active_filters[key] = value
        keywords = self._keywords(search_query)
        return ProcessedQuery(
            original_query=original,
            search_query=search_query or normalized,
            keywords=keywords,
            filters=active_filters,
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
