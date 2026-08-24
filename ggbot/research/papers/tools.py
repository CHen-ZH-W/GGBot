"""Paper tools — ggbot Tool implementations for the research assistant.

Exposes paper and RAG tools:

- ``paper_search`` — search the knowledge base
- ``paper_list`` — list local paper library
- ``paper_read`` — read a paper's chunks / summary
- ``paper_cite`` — generate a citation reference
- ``paper_ingest`` — ingest a paper into the library
- ``paper_replace_source`` — replace one paper's source and synchronise its RAG document
- ``paper_rag_status`` — inspect local RAG index health
- ``paper_rag_cleanup`` — remove unused derived Chroma collections only
- ``paper_rag_reindex`` — rebuild local RAG chunks/embeddings
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.papers.batch import PaperBatchIngestService
from ggbot.research.papers.ingest import (
    ingest_paper,
    paper_index_source_path,
    paper_rag_metadata,
    replace_paper_source,
)
from ggbot.research.papers.store import PaperStore
from ggbot.tools.base import Tool, ToolContext


# ---------------------------------------------------------------------------
# paper_collection_list
# ---------------------------------------------------------------------------


class PaperCollectionListTool(Tool):
    """List the existing paper collections available for classification."""

    def __init__(self, store: PaperStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "paper_collection_list"

    @property
    def description(self) -> str:
        return (
            "List existing paper collections and their stable collection_id values. "
            "Call this immediately before paper ingestion when classification is needed. "
            "Choose an existing collection_id only for a clear semantic match; otherwise "
            "leave the paper unclassified. This tool never creates collections."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        collections = self._store.list_collections()
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=json.dumps(
                {
                    "collections": collections,
                    "count": len(collections),
                    "classification_rule": (
                        "Use an existing collection_id only for a clear match; "
                        "otherwise omit collection_id."
                    ),
                },
                ensure_ascii=False,
            ),
        )


# ---------------------------------------------------------------------------
# paper_search
# ---------------------------------------------------------------------------


class PaperSearchTool(Tool):
    """Search the knowledge base for papers matching a query."""

    _DEFAULT_TOP_K = 5
    _MAX_TOP_K = 10
    _EXPLICIT_LIBRARY_RE = re.compile(
        r"(?:本地|我的|我们)?\s*(?:论文|文献|资料)\s*(?:库|library)|"
        r"\b(?:local\s+)?(?:paper|literature)\s+library\b|"
        r"\b(?:rag|knowledge\s+base)\b|知识库",
        re.IGNORECASE,
    )
    _PAPER_REFERENCE_RE = re.compile(
        r"论文|文献|\b(?:paper|papers|arxiv|doi|citation)\b",
        re.IGNORECASE,
    )
    _RESEARCH_QUESTION_RE = re.compile(
        r"[?？]|什么|哪些|怎么|如何|为何|为什么|是否|介绍|总结|概括|分析|"
        r"比较|对比|讲了|内容|方法|实验|结果|结论|贡献|不足|局限|相关|方向|"
        r"进展|趋势|现状|综述|作者|年份|引用|证据|研究|工作|"
        r"\b(?:what|which|how|why|explain|summari[sz]e|analy[sz]e|compare|"
        r"method|experiment|result|conclusion|contribution|limitation|related|"
        r"direction|progress|trend|survey|review|author|year|citation|evidence|"
        r"research)\b",
        re.IGNORECASE,
    )
    _MANAGEMENT_ONLY_RE = re.compile(
        r"导入|入库|上传|删除|移除|移动|重命名|分类|标记|下载|重新索引|重建索引|"
        r"\b(?:ingest|upload|delete|remove|move|rename|classify|download|reindex)\b",
        re.IGNORECASE,
    )
    _LATIN_TOKEN_RE = re.compile(r"[a-z][a-z0-9_.+\-/]{2,}", re.IGNORECASE)
    _LATIN_STOPWORDS = {
        "about", "after", "before", "could", "from", "have", "into", "paper",
        "papers", "research", "that", "their", "these", "this", "what", "which",
        "with", "方向", "研究",
    }

    def __init__(self, store: PaperStore, rag_client: Any = None, memory_store: Any = None) -> None:
        self._store = store
        self._rag = rag_client
        self._memory = memory_store

    @property
    def name(self) -> str:
        return "paper_search"

    @property
    def description(self) -> str:
        return (
            "Search the local paper knowledge base for papers matching a query. "
            "Uses hybrid search (semantic + keyword) to find relevant documents. "
            "Returns one best chunk per paper, with citations and relevance scores. "
            "Start with the default 5 papers and reuse a known collection filter; expand "
            "only for an explicitly broad survey. After choosing papers, use paper_read "
            "with query for bounded evidence instead of reading full pages."
        )

    def should_auto_search(self, query: str) -> bool:
        """Cheaply decide whether this turn should consult the local paper RAG.

        Explicit library/paper questions are routed directly. Other research-style
        questions are routed only when their text overlaps the local library's
        metadata, avoiding an embedding call for unrelated ordinary conversations.
        """
        text = str(query or "").strip()
        if not text:
            return False
        if self._EXPLICIT_LIBRARY_RE.search(text):
            return not self._is_management_only(text)
        if self._PAPER_REFERENCE_RE.search(text) and self._RESEARCH_QUESTION_RE.search(text):
            return not self._is_management_only(text)
        if not self._RESEARCH_QUESTION_RE.search(text):
            return False
        return any(self._paper_metadata_matches(text, paper) for paper in self._store.list())

    @classmethod
    def _is_management_only(cls, text: str) -> bool:
        if not cls._MANAGEMENT_ONLY_RE.search(text):
            return False
        detail_markers = re.compile(
            r"方法|实验|结果|结论|贡献|不足|局限|内容|讲了|总结|分析|比较|对比|"
            r"\b(?:method|experiment|result|conclusion|contribution|limitation|"
            r"summari[sz]e|analy[sz]e|compare)\b",
            re.IGNORECASE,
        )
        return not detail_markers.search(text)

    @classmethod
    def _paper_metadata_matches(cls, query: str, paper: Any) -> bool:
        query_normalised = cls._normalise_match_text(query)
        if not query_normalised:
            return False

        extra = getattr(paper, "extra", {}) or {}
        values: list[str] = [
            str(getattr(paper, "title", "") or ""),
            str(getattr(paper, "collection", "") or ""),
            str(getattr(paper, "arxiv_id", "") or ""),
            str(getattr(paper, "doi", "") or ""),
            *(str(value) for value in (getattr(paper, "authors", []) or [])),
            *(str(value) for value in (getattr(paper, "tags", []) or [])),
        ]
        for key in ("topic_tags", "tech_stack", "keywords"):
            raw = extra.get(key, [])
            if isinstance(raw, list):
                values.extend(str(value) for value in raw)
            elif raw:
                values.append(str(raw))

        for value in values:
            candidate = cls._normalise_match_text(value)
            min_length = 2 if any("\u3400" <= char <= "\u9fff" for char in candidate) else 4
            if len(candidate) >= min_length and candidate in query_normalised:
                return True

        query_tokens = cls._latin_tokens(query)
        metadata_tokens = cls._latin_tokens(" ".join(values))
        overlap = query_tokens & metadata_tokens
        return len(overlap) >= 2 or any(len(token) >= 6 for token in overlap)

    @staticmethod
    def _normalise_match_text(value: str) -> str:
        return re.sub(r"[^a-z0-9\u3400-\u9fff]+", "", value.casefold())

    @classmethod
    def _latin_tokens(cls, value: str) -> set[str]:
        return {
            token.casefold()
            for token in cls._LATIN_TOKEN_RE.findall(value)
            if token.casefold() not in cls._LATIN_STOPWORDS
        }

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query or question.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum distinct papers (default 5, max 10).",
                    "default": self._DEFAULT_TOP_K,
                    "minimum": 1,
                    "maximum": self._MAX_TOP_K,
                },
                "collection": {
                    "type": "string",
                    "description": "Limit search to a specific collection.",
                },
                "source_type": {
                    "type": "string",
                    "enum": ["paper", "tech_report", "company_blog", "personal_blog"],
                    "description": "Limit search by evidence source type.",
                },
                "evidence_type": {
                    "type": "string",
                    "description": "Limit search by evidence type, e.g. theory, benchmark, production, practice.",
                },
                "authority_level": {
                    "type": "string",
                    "description": "Limit search by authority level, e.g. peer_reviewed, official, practitioner.",
                },
                "topic_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Limit search to documents tagged with one or more technical topics.",
                },
                "tech_stack": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Limit search to documents tagged with one or more technologies.",
                },
            },
            "required": ["query"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(arguments.get("query", ""))
        try:
            top_k = int(arguments.get("top_k", self._DEFAULT_TOP_K))
        except (TypeError, ValueError):
            top_k = 0
        if not 1 <= top_k <= self._MAX_TOP_K:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"top_k must be between 1 and {self._MAX_TOP_K}.",
                is_error=True,
            )
        collection = arguments.get("collection") or None
        evidence_filters = _evidence_filters_from_args(arguments)
        if self._rag is None:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="Full-text RAG is unavailable; automatic metadata/BM25 fallback is disabled.",
                is_error=True,
            )
        try:
            results = await self._rag.search(
                query=query,
                top_k=min(top_k * 3, self._MAX_TOP_K * 3),
                collection=collection,
                filters=evidence_filters,
            )
        except Exception as exc:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    f"Full-text RAG query failed ({type(exc).__name__}: {exc}). "
                    "No BM25, local-vector, or metadata fallback was used. "
                    "Run paper_rag_status and repair/rebuild the configured Chroma index."
                ),
                is_error=True,
            )
        if not results:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"No configured full-text RAG results found for '{query}'.",
            )

        distinct_results = []
        seen_documents: set[str] = set()
        for result in results:
            if result.document_id in seen_documents:
                continue
            seen_documents.add(result.document_id)
            distinct_results.append(result)
            if len(distinct_results) >= top_k:
                break

        lines: list[str] = [f"# Paper Search Results: {query}\n"]
        for i, r in enumerate(distinct_results, 1):
            lines.append(f"## {i}. {r.document_id}")
            lines.append(
                f"**Score**: {r.score:.3f} "
                f"(BM25={r.bm25_score:.3f}, Dense={r.dense_score:.3f}, RRF={r.rrf_score:.3f})"
            )
            citation = r.metadata.get("citation")
            if citation:
                lines.append(f"**Citation**: {citation}")
            evidence = _format_evidence_summary(r.metadata)
            if evidence:
                lines.append(f"**Evidence**: {evidence}")
            topics = _format_list_field(r.metadata.get("topic_tags"))
            tech = _format_list_field(r.metadata.get("tech_stack"))
            if topics or tech:
                lines.append(
                    "**Technical Layer**: "
                    + " | ".join(
                        item for item in (
                            f"topics={topics}" if topics else "",
                            f"tech={tech}" if tech else "",
                        )
                        if item
                    )
                )
            if r.page is not None:
                lines.append(f"**Page**: {r.page}")
            lines.append(f"```\n{r.text[:500]}\n```")
            lines.append("")
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output="\n".join(lines),
        )


# ---------------------------------------------------------------------------
# paper_list
# ---------------------------------------------------------------------------


class PaperListTool(Tool):
    """List papers in the local library."""

    def __init__(self, store: PaperStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "paper_list"

    @property
    def description(self) -> str:
        return (
            "List papers in your local paper library. "
            "Filter by collection, reading status, or tag."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "collection": {"type": "string", "description": "Filter by collection name."},
                "status": {
                    "type": "string",
                    "enum": ["unread", "skimming", "read", "important", "archived"],
                    "description": "Filter by reading status.",
                },
                "tag": {"type": "string", "description": "Filter by tag."},
            },
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        collection = arguments.get("collection") or None
        status = arguments.get("status") or None
        tag = arguments.get("tag") or None

        papers = self._store.list(collection=collection, status=status, tag=tag)
        if not papers:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="No papers match the given filters.",
            )

        lines = [f"# Paper Library ({len(papers)} papers)\n"]
        lines.append("| # | Title | Year | Status | Tags |")
        lines.append("|---|-------|------|--------|------|")
        for i, p in enumerate(papers, 1):
            tags = ", ".join(p.tags) if p.tags else "-"
            lines.append(f"| {i} | {p.title[:60]} | {p.year or '-'} | {p.reading_status.value} | {tags} |")
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output="\n".join(lines),
        )


# ---------------------------------------------------------------------------
# paper_read
# ---------------------------------------------------------------------------


class PaperReadTool(Tool):
    """Read a paper's metadata and a deterministic page of its full text."""

    _DEFAULT_PAGE_SIZE = 12000
    _MIN_PAGE_SIZE = 100
    _MAX_PAGE_SIZE = 50000
    _DEFAULT_RELEVANT_CHUNKS = 5
    _MAX_RELEVANT_CHUNKS = 8
    _MAX_RELEVANT_CHARS = 12000
    _MAX_RETRIEVAL_ASPECTS = 4
    _MAX_EXCLUDED_CHUNKS = 64
    _QUERY_CANDIDATES_PER_ASPECT = 48

    def __init__(self, store: PaperStore, rag_client: Any = None) -> None:
        self._store = store
        self._rag_client = rag_client

    @property
    def name(self) -> str:
        return "paper_read"

    @property
    def description(self) -> str:
        return (
            "Read evidence from one paper. Prefer providing query for methods, formulas, "
            "experiments, or comparisons: it performs document-scoped hybrid RAG and "
            "returns one bounded batch of relevant chunks. For broad questions provide "
            "aspects; if has_more is true and coverage is incomplete, continue with "
            "next_cursor. Use exclude_chunk_ids to avoid repeated evidence. Omit query "
            "only when exact continuous full text is necessary; full text uses character "
            "pages. When continuing a page read, keep the exact page_size shown by Next "
            "Page so ranges do not overlap."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "paper_id": {"type": "string", "description": "The paper ID to read."},
                "query": {
                    "type": "string",
                    "description": (
                        "Preferred question or evidence target for document-scoped RAG, "
                        "for example 'main formulas and ablation results'."
                    ),
                },
                "top_k": {
                    "type": "integer",
                    "description": "Relevant chunks to return when query is set (default 5, max 8).",
                    "default": self._DEFAULT_RELEVANT_CHUNKS,
                    "minimum": 1,
                    "maximum": self._MAX_RELEVANT_CHUNKS,
                },
                "aspects": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional evidence dimensions for multi-query fusion, such as "
                        "method, formulas, experiments, and limitations (max 4)."
                    ),
                    "maxItems": self._MAX_RETRIEVAL_ASPECTS,
                },
                "cursor": {
                    "type": "integer",
                    "description": "Rank cursor returned by next_cursor (default 0).",
                    "default": 0,
                    "minimum": 0,
                },
                "exclude_chunk_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Previously returned core chunk IDs to suppress (max 64).",
                    "maxItems": self._MAX_EXCLUDED_CHUNKS,
                },
                "include_neighbors": {
                    "type": "boolean",
                    "description": "Include bounded adjacent context around core hits (default true).",
                    "default": True,
                },
                "page": {
                    "type": "integer",
                    "description": "1-based full-body page; used only when query is omitted.",
                    "default": 1,
                    "minimum": 1,
                },
                "page_size": {
                    "type": "integer",
                    "description": (
                        "Characters per full-body page when query is omitted "
                        "(default 12000, min 100, max 50000). Keep it unchanged across pages."
                    ),
                    "default": self._DEFAULT_PAGE_SIZE,
                    "minimum": self._MIN_PAGE_SIZE,
                    "maximum": self._MAX_PAGE_SIZE,
                },
            },
            "required": ["paper_id"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        paper_id = str(arguments.get("paper_id", ""))
        query = str(arguments.get("query", "")).strip()
        try:
            page = int(arguments.get("page", 1))
            page_size = int(arguments.get("page_size", self._DEFAULT_PAGE_SIZE))
            top_k = int(arguments.get("top_k", self._DEFAULT_RELEVANT_CHUNKS))
            cursor = int(arguments.get("cursor", 0))
        except (TypeError, ValueError) as exc:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"Invalid pagination value: {type(exc).__name__}: {str(exc) or 'invalid integer'}",
                is_error=True,
            )
        if not 1 <= top_k <= self._MAX_RELEVANT_CHUNKS:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"top_k must be between 1 and {self._MAX_RELEVANT_CHUNKS}.",
                is_error=True,
            )
        if cursor < 0:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="cursor must be a non-negative integer.",
                is_error=True,
            )
        if page < 1:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="page must be a 1-based positive integer.",
                is_error=True,
            )
        if not self._MIN_PAGE_SIZE <= page_size <= self._MAX_PAGE_SIZE:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    f"page_size must be between {self._MIN_PAGE_SIZE} and "
                    f"{self._MAX_PAGE_SIZE} characters."
                ),
                is_error=True,
            )
        paper = self._store.get(paper_id)
        if paper is None:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"Paper '{paper_id}' not found in local library.",
                is_error=True,
            )

        raw_aspects = arguments.get("aspects", []) or []
        raw_excluded = arguments.get("exclude_chunk_ids", []) or []
        if not isinstance(raw_aspects, list) or len(raw_aspects) > self._MAX_RETRIEVAL_ASPECTS:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"aspects must be an array with at most {self._MAX_RETRIEVAL_ASPECTS} items.",
                is_error=True,
            )
        if not isinstance(raw_excluded, list) or len(raw_excluded) > self._MAX_EXCLUDED_CHUNKS:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    "exclude_chunk_ids must be an array with at most "
                    f"{self._MAX_EXCLUDED_CHUNKS} items."
                ),
                is_error=True,
            )
        aspects = [str(item).strip() for item in raw_aspects if str(item).strip()]
        excluded_chunk_ids = {
            str(item).strip() for item in raw_excluded if str(item).strip()
        }
        if not query and aspects:
            query = "; ".join(aspects)
        if query:
            return await self._read_relevant_chunks(
                paper,
                query=query,
                top_k=top_k,
                aspects=aspects,
                cursor=cursor,
                excluded_chunk_ids=excluded_chunk_ids,
                include_neighbors=arguments.get("include_neighbors", True) is not False,
            )

        body, content_source, indexed_source_path, warning = await self._read_body(paper)
        lines = [
            f"# {paper.title}",
            f"**ID**: {paper.paper_id}",
            f"**Authors**: {', '.join(paper.authors) if paper.authors else 'Unknown'}",
            f"**Venue**: {paper.venue or 'Unknown'} ({paper.year or 'n.d.'})",
        ]
        if paper.arxiv_id:
            lines.append(f"**arXiv**: {paper.arxiv_id}")
        if paper.doi:
            lines.append(f"**DOI**: {paper.doi}")
        lines.append(f"**Status**: {paper.reading_status.value}")
        lines.append(f"**Tags**: {', '.join(paper.tags) if paper.tags else 'none'}")
        lines.append(f"**Collection**: {paper.collection or 'Unclassified'}")
        lines.append(f"**Source Path**: {paper.pdf_path or 'Unavailable'}")
        if paper.source_url:
            lines.append(f"**Source URL**: {paper.source_url}")
        if indexed_source_path and indexed_source_path != paper.pdf_path:
            lines.append(f"**Indexed Source Path**: {indexed_source_path}")
        lines.append(f"**Content Source**: {content_source}")
        if paper.notes_summary:
            lines.append(f"\n## Notes\n{paper.notes_summary}")

        if not body:
            lines.append("\n## Body\nFull text is unavailable for this paper.")
            if warning:
                lines.append(f"\n**Read Warning**: {warning}")
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="\n".join(lines),
            )

        total_chars = len(body)
        total_pages = max(1, (total_chars + page_size - 1) // page_size)
        if page > total_pages:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    f"Body page {page} is out of range for paper '{paper.paper_id}'. "
                    f"Valid pages: 1-{total_pages} (page_size={page_size}, "
                    f"total_chars={total_chars}). Source path: "
                    f"{paper.pdf_path or indexed_source_path or 'Unavailable'}"
                ),
                is_error=True,
            )

        start = (page - 1) * page_size
        end = min(total_chars, start + page_size)
        lines.append(
            f"**Body Page**: {page}/{total_pages} "
            f"(characters {start + 1}-{end} of {total_chars}; page_size={page_size})"
        )
        if page < total_pages:
            lines.append(
                "**Next Page**: call paper_read with "
                f"page={page + 1}, page_size={page_size}; do not change page_size"
            )
        lines.append(f"\n## Body\n{body[start:end]}")
        if warning:
            lines.append(f"\n**Read Warning**: {warning}")

        return ToolResult(
            tool_call_id="",
            name=self.name,
            output="\n".join(lines),
        )

    async def _read_relevant_chunks(
        self,
        paper: Any,
        *,
        query: str,
        top_k: int,
        aspects: list[str],
        cursor: int,
        excluded_chunk_ids: set[str],
        include_neighbors: bool,
    ) -> ToolResult:
        """Return one resumable, bounded evidence batch from an indexed paper."""
        if self._rag_client is None:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="Document-scoped RAG is unavailable for this paper reader.",
                is_error=True,
            )

        queries = []
        seen_queries: set[str] = set()
        for item in [query, *aspects]:
            normalized = item.strip()
            key = normalized.casefold()
            if normalized and key not in seen_queries:
                seen_queries.add(key)
                queries.append(normalized)

        try:
            summary = await self._rag_client.get_document_summary(
                paper.paper_id,
                collection=paper.collection,
            )
            indexed_source_path = str(getattr(summary, "source_path", "") or "")
            expected_source_path = paper_index_source_path(paper)
            if (
                summary is not None
                and expected_source_path
                and indexed_source_path
                and not self._source_paths_match(expected_source_path, indexed_source_path)
            ):
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output=(
                        f"Paper source is out of sync for '{paper.paper_id}': PaperStore "
                        f"points to {expected_source_path}, while LocalRAG points to "
                        f"{indexed_source_path}. Reindex from the current PaperStore source "
                        "before reading indexed chunks."
                    ),
                    is_error=True,
                )
            chunk_count = int(getattr(summary, "chunk_count", 0) or 0)
            candidate_limit = (
                max(top_k, chunk_count)
                if chunk_count
                else self._QUERY_CANDIDATES_PER_ASPECT
            )
            result_batches = []
            for retrieval_query in queries:
                result_batches.append(await self._rag_client.search(
                    query=retrieval_query,
                    top_k=candidate_limit,
                    collection=paper.collection,
                    document_id=paper.paper_id,
                ))
            ordered_chunks = (
                await self._rag_client.get_document_chunks(
                    paper.paper_id,
                    collection=paper.collection,
                )
                if include_neighbors
                else []
            )
        except Exception as exc:
            detail = str(exc).strip() or type(exc).__name__
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    f"Document-scoped RAG failed for paper '{paper.paper_id}' "
                    f"({type(exc).__name__}: {detail})."
                ),
                is_error=True,
            )

        fused: dict[str, dict[str, Any]] = {}
        for retrieval_query, batch in zip(queries, result_batches):
            for rank, result in enumerate(batch, 1):
                if result.document_id != paper.paper_id:
                    continue
                entry = fused.setdefault(result.chunk_id, {
                    "result": result,
                    "fusion_score": 0.0,
                    "queries": [],
                })
                entry["fusion_score"] += 1.0 / (60 + rank)
                entry["queries"].append(retrieval_query)
                if result.score > entry["result"].score:
                    entry["result"] = result

        ranked = sorted(
            fused.values(),
            key=lambda entry: (
                -entry["fusion_score"],
                -entry["result"].score,
                entry["result"].chunk_id,
            ),
        )
        ranked = self._diversify_relevant_sections(ranked, window=max(top_k * 4, 16))
        if not ranked:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    f"No indexed chunks in paper '{paper.paper_id}' matched '{query}'. "
                    "Refine query or omit query for an exact full-text page."
                ),
            )

        selected = []
        position = min(cursor, len(ranked))
        while position < len(ranked) and len(selected) < top_k:
            entry = ranked[position]
            position += 1
            if entry["result"].chunk_id in excluded_chunk_ids:
                continue
            selected.append(entry)
        has_more = any(
            entry["result"].chunk_id not in excluded_chunk_ids
            for entry in ranked[position:]
        )
        if not selected:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    f"No remaining indexed chunks for paper '{paper.paper_id}' at cursor={cursor}. "
                    f"candidate_count={len(ranked)}; has_more=false."
                ),
            )

        lines = [
            f"# {paper.title}",
            f"**ID**: {paper.paper_id}",
            f"**Collection**: {paper.collection or 'Unclassified'}",
            f"**Content Source**: document-scoped RAG relevant chunks",
            f"**Retrieval Queries**: {' | '.join(queries)}",
            f"**Indexed Chunks**: {chunk_count or 'unknown'}",
            f"**Candidate Chunks**: {len(ranked)}",
            f"**Batch Cursor**: {cursor}",
            f"**Core Chunks**: {len(selected)}/{top_k}",
        ]
        indexed_source_path = str(getattr(summary, "source_path", "") or "")
        if indexed_source_path:
            lines.append(f"**Indexed Source Path**: {indexed_source_path}")

        remaining = self._MAX_RELEVANT_CHARS
        core_chunk_ids: list[str] = []
        context_chunk_ids: list[str] = []
        returned_sections: set[str] = set()
        core_excerpt_limit = max(800, 9000 // len(selected))
        for index, entry in enumerate(selected, 1):
            result = entry["result"]
            text = str(result.text or "").strip()
            excerpt = text[:min(remaining, core_excerpt_limit)]
            remaining -= len(excerpt)
            metadata = result.metadata or {}
            citation = str(metadata.get("citation") or result.chunk_id)
            section = str(metadata.get("section") or "").strip()
            if section:
                returned_sections.add(section)
            start = metadata.get("start_offset")
            end = metadata.get("end_offset")
            location = []
            if section:
                location.append(f"section={section}")
            if isinstance(start, int) and isinstance(end, int):
                location.append(f"characters={start + 1}-{end}")
            if result.page is not None:
                location.append(f"page={result.page}")
            lines.append(f"\n## Relevant Chunk {index}: {citation}")
            lines.append(f"**Chunk ID**: {result.chunk_id}")
            lines.append(f"**Matched Queries**: {' | '.join(entry['queries'])}")
            lines.append(
                f"**Score**: fused={entry['fusion_score']:.4f}; source={result.score:.3f} "
                f"(BM25={result.bm25_score:.3f}, Dense={result.dense_score:.3f}, "
                f"RRF={result.rrf_score:.3f})"
            )
            if location:
                lines.append(f"**Location**: {', '.join(location)}")
            lines.append(excerpt)
            if len(excerpt) < len(text):
                lines.append("\n... core chunk excerpt truncated to preserve batch coverage")
            core_chunk_ids.append(result.chunk_id)

        if include_neighbors and remaining > 0:
            chunk_positions = {
                chunk.chunk_id: index for index, chunk in enumerate(ordered_chunks)
            }
            neighbor_ids: set[str] = set(core_chunk_ids)
            neighbors = []
            for entry in selected:
                core_id = entry["result"].chunk_id
                core_position = chunk_positions.get(core_id)
                if core_position is None:
                    continue
                for neighbor_position in (core_position - 1, core_position + 1):
                    if not 0 <= neighbor_position < len(ordered_chunks):
                        continue
                    neighbor = ordered_chunks[neighbor_position]
                    if (
                        neighbor.chunk_id in neighbor_ids
                        or neighbor.chunk_id in excluded_chunk_ids
                    ):
                        continue
                    neighbor_ids.add(neighbor.chunk_id)
                    neighbors.append(neighbor)

            for neighbor in neighbors:
                if remaining <= 0:
                    break
                excerpt = str(neighbor.text or "").strip()[:min(750, remaining)]
                if not excerpt:
                    continue
                remaining -= len(excerpt)
                metadata = neighbor.metadata or {}
                citation = str(metadata.get("citation") or neighbor.chunk_id)
                section = str(metadata.get("section") or "").strip()
                if section:
                    returned_sections.add(section)
                lines.append(f"\n### Adjacent Context: {citation}")
                lines.append(f"**Chunk ID**: {neighbor.chunk_id}")
                lines.append(excerpt)
                context_chunk_ids.append(neighbor.chunk_id)

        lines.append("\n## Retrieval Coverage")
        lines.append(
            f"**Sections Covered**: {', '.join(sorted(returned_sections)) or 'unlabeled'}"
        )
        lines.append(f"**Core Chunk IDs**: {', '.join(core_chunk_ids)}")
        if context_chunk_ids:
            lines.append(f"**Adjacent Context IDs**: {', '.join(context_chunk_ids)}")
        lines.append(f"**Has More**: {'true' if has_more else 'false'}")
        if has_more:
            lines.append(f"**Next Cursor**: {position}")
            lines.append(
                "**Next Retrieval**: call paper_read with the same query/aspects, "
                f"cursor={position}, and exclude_chunk_ids containing prior core IDs; "
                "continue only if requested evidence dimensions remain uncovered."
            )
        elif chunk_count and len(ranked) < chunk_count:
            lines.append(
                "**Coverage Note**: ranked candidates cover only part of the indexed paper; "
                "add or refine aspects if an evidence dimension is still missing."
            )

        return ToolResult(
            tool_call_id="",
            name=self.name,
            output="\n".join(lines),
        )

    @staticmethod
    def _diversify_relevant_sections(
        ranked: list[dict[str, Any]],
        *,
        window: int,
    ) -> list[dict[str, Any]]:
        """Promote distinct sections inside a fixed ranking window."""
        head = ranked[:window]
        tail = ranked[window:]
        diverse = []
        deferred = []
        seen_sections: set[str] = set()
        for entry in head:
            metadata = entry["result"].metadata or {}
            section = str(metadata.get("section") or "").strip().casefold()
            if section and section not in seen_sections:
                seen_sections.add(section)
                diverse.append(entry)
            else:
                deferred.append(entry)
        return [*diverse, *deferred, *tail]

    async def _read_body(self, paper: Any) -> tuple[str, str, str, str]:
        """Load faithful source text first and return RAG text as a fallback."""
        warnings: list[str] = []
        parsed_path = str(paper.extra.get("parsed_text_path", "")).strip()
        original_path = str(paper.pdf_path or "").strip()

        if parsed_path:
            text, error = self._read_source_file(parsed_path)
            if text:
                return text, "parsed text file", parsed_path, ""
            if error:
                warnings.append(f"parsed text: {error}")

        if original_path and Path(original_path).suffix.lower() in {".md", ".markdown"}:
            text, error = self._read_source_file(original_path)
            if text:
                return text, "original Markdown file", original_path, ""
            if error:
                warnings.append(f"original Markdown: {error}")

        indexed_source_path = ""
        if self._rag_client is not None:
            try:
                summary = await self._rag_client.get_document_summary(
                    paper.paper_id,
                    collection=paper.collection,
                )
                if summary is not None:
                    indexed_source_path = str(getattr(summary, "source_path", "") or "")
                expected_source_path = paper_index_source_path(paper)
                if (
                    summary is not None
                    and expected_source_path
                    and indexed_source_path
                    and not self._source_paths_match(expected_source_path, indexed_source_path)
                ):
                    warnings.append(
                        "PaperStore and LocalRAG source paths differ; stale indexed text was not used"
                    )
                else:
                    text = await self._rag_client.get_document_text(
                        paper.paper_id,
                        collection=paper.collection,
                        max_chars=0,
                    )
                    if text.strip():
                        return (
                            text.strip(),
                            "RAG indexed text",
                            indexed_source_path,
                            "; ".join(warnings),
                        )
            except Exception as exc:
                detail = str(exc).strip() or type(exc).__name__
                warnings.append(f"RAG: {type(exc).__name__}: {detail}")

        if original_path:
            text, error = self._read_source_file(original_path)
            if text:
                return (
                    text,
                    "direct source extraction",
                    indexed_source_path or original_path,
                    "; ".join(warnings),
                )
            if error:
                warnings.append(f"source extraction: {error}")

        return "", "unavailable", indexed_source_path, "; ".join(warnings)

    @staticmethod
    def _source_paths_match(expected: str, indexed: str) -> bool:
        expected_path = Path(expected).expanduser()
        indexed_path = Path(indexed).expanduser()
        try:
            return expected_path.resolve() == indexed_path.resolve()
        except OSError:
            return expected_path == indexed_path

    @staticmethod
    def _read_source_file(path: str) -> tuple[str, str]:
        try:
            from ggbot.research.papers.ingest import extract_paper_text

            text = extract_paper_text(path)
            return text.strip(), ""
        except Exception as exc:
            detail = str(exc).strip() or type(exc).__name__
            return "", f"{type(exc).__name__}: {detail}"


# ---------------------------------------------------------------------------
# paper_cite
# ---------------------------------------------------------------------------


class PaperCiteTool(Tool):
    """Generate a citation reference."""

    def __init__(self, store: PaperStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "paper_cite"

    @property
    def description(self) -> str:
        return (
            "Generate a citation reference for a paper. "
            "Provide paper_id to get a formatted BibTeX citation."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "paper_id": {"type": "string", "description": "The paper ID to cite."},
            },
            "required": ["paper_id"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        paper_id = str(arguments.get("paper_id", ""))
        paper = self._store.get(paper_id)
        if paper is None:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"Paper '{paper_id}' not found. Available IDs: {', '.join(self._store.list()[:10])}",
                is_error=True,
            )

        first_author = paper.authors[0].split()[-1] if paper.authors else "unknown"
        cite_key = f"{first_author}{paper.year or '0000'}"
        bibtex = f"@article{{{cite_key},\n"
        bibtex += f"  title = {{{paper.title}}},\n"
        bibtex += f"  author = {{{' and '.join(paper.authors) if paper.authors else 'Unknown'}}},\n"
        bibtex += f"  year = {{{paper.year or 'n.d.'}}},\n"
        if paper.venue:
            bibtex += f"  journal = {{{paper.venue}}},\n"
        if paper.doi:
            bibtex += f"  doi = {{{paper.doi}}},\n"
        bibtex += "}"

        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=bibtex,
        )


# ---------------------------------------------------------------------------
# paper_ingest
# ---------------------------------------------------------------------------


class PaperIngestTool(Tool):
    """Ingest a paper into the local library."""

    def __init__(
        self,
        store: PaperStore,
        rag_client: Any = None,
        memory_store: Any = None,
        metadata_enricher: Any = None,
    ) -> None:
        self._store = store
        self._rag = rag_client
        self._memory = memory_store
        self._metadata_enricher = metadata_enricher

    @property
    def name(self) -> str:
        return "paper_ingest"

    @property
    def description(self) -> str:
        return (
            "Add a paper to your local library and, when pdf_path points to a "
            "local text/PDF/Markdown file, ingest its full text into ggbot's "
            "embedded RAG index. When both pdf_path and source_url are provided, "
            "pdf_path is treated as a conversation-created webpage capture and "
            "is removed after successful indexing; the managed library copy is kept. "
            "Provide at minimum a title; optionally provide authors, venue, "
            "year, tags, and a local PDF/text path. Before classifying, call "
            "paper_collection_list and use an existing collection_id only for a "
            "clear match; omit it to keep the paper unclassified. Ingestion never "
            "creates collections."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Paper title."},
                "authors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of author names.",
                },
                "venue": {"type": "string", "description": "Publication venue."},
                "year": {"type": "integer", "description": "Publication year."},
                "arxiv_id": {"type": "string", "description": "arXiv identifier."},
                "doi": {"type": "string", "description": "DOI."},
                "pdf_path": {"type": "string", "description": "Path to the PDF file."},
                "temporary_source": {
                    "type": "boolean",
                    "description": (
                        "Set true only when pdf_path is a temporary Markdown/PDF "
                        "created in the workspace during this conversation. After "
                        "the file is copied into the managed paper library and RAG "
                        "indexing succeeds, the temporary source is deleted. Never "
                        "set this for a user-provided local file."
                    ),
                    "default": False,
                },
                "source_url": {
                    "type": "string",
                    "description": "HTTP(S) URL of a PDF, Markdown file, or HTML article page to download and ingest.",
                },
                "image_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional local image paths to caption and stitch into the RAG chunks.",
                },
                "collection_id": {
                    "type": "string",
                    "description": (
                        "Stable ID of an existing collection returned by paper_collection_list. "
                        "Omit when no existing collection clearly matches."
                    ),
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tags for categorisation.",
                },
                "source_type": {
                    "type": "string",
                    "enum": ["auto", "paper", "tech_report", "company_blog", "personal_blog"],
                    "description": (
                        "Evidence source type. Use paper for academic papers, tech_report for "
                        "technical reports, company_blog for official engineering posts, and "
                        "personal_blog for developer writeups. Use auto to infer from source metadata."
                    ),
                    "default": "auto",
                },
                "evidence_type": {
                    "type": "string",
                    "description": "Evidence role, e.g. theory, benchmark, production, practice.",
                },
                "authority_level": {
                    "type": "string",
                    "description": "Evidence authority, e.g. peer_reviewed, official, practitioner.",
                },
                "organization": {
                    "type": "string",
                    "description": "Publishing organization or author group.",
                },
                "version": {
                    "type": "string",
                    "description": "Version or release context for technical reports/blog posts.",
                },
                "published_at": {
                    "type": "string",
                    "description": "Publication date for recency-sensitive engineering evidence.",
                },
                "implementation_status": {
                    "type": "string",
                    "description": "Implementation context, e.g. prototype, production, deprecated.",
                },
                "topic_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Technical topics represented by this source.",
                },
                "tech_stack": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Technologies/frameworks discussed by this source.",
                },
            },
        }

    @property
    def read_only(self) -> bool:
        return False

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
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

        cleanup_line = "\nTemporary conversation source deleted." if source_deleted else ""
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=(
                f"Paper ingested: **{result.paper.title}** "
                f"(ID: {result.paper.paper_id}){rag_line}{cleanup_line}"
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


class PaperBatchIngestTool(Tool):
    """Queue multiple papers without expanding the conversation context."""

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

    @property
    def name(self) -> str:
        return "paper_batch_ingest"

    @property
    def description(self) -> str:
        return (
            "Queue multiple local PDF/Markdown files, HTML article URLs, or paper file URLs for import. "
            "Use this instead of repeated paper_ingest calls when importing several "
            "papers; it returns only a compact batch summary and keeps per-paper "
            "details in the batch status store. The import continues in the background "
            "and posts a completion summary back to the originating conversation; tell "
            "the user this immediately instead of repeatedly polling in the same turn. "
            "Call paper_collection_list first and "
            "classify each source independently with an existing collection_id only "
            "when there is a clear match; otherwise omit it. Tags are extracted "
            "independently from each paper's own content during metadata enrichment; "
            "do not assign one shared tag list to the batch."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "sources": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "pdf_path": {"type": "string", "description": "Local PDF/Markdown path."},
                            "source_path": {"type": "string", "description": "Alias for pdf_path."},
                            "source_url": {
                                "type": "string",
                                "description": "HTTP(S) PDF, Markdown, or HTML article URL.",
                            },
                            "title": {"type": "string", "description": "Optional title for this source."},
                            "authors": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Optional authors for this source.",
                            },
                            "doi": {"type": "string", "description": "Optional DOI."},
                            "arxiv_id": {"type": "string", "description": "Optional arXiv ID."},
                            "source_filename": {"type": "string", "description": "Original filename."},
                            "collection_id": {
                                "type": "string",
                                "description": "Existing collection ID for this item.",
                            },
                        },
                    },
                    "description": "Paper sources to import. Do not include full paper text here.",
                },
                "metadata_model": {
                    "type": "boolean",
                    "description": "Use a short, budgeted model pass for metadata extraction.",
                    "default": True,
                },
                "metadata_preview_chars": {
                    "type": "integer",
                    "description": "Maximum per-paper text preview characters sent to metadata extraction.",
                    "default": 2500,
                },
                "pdf_text_correction": {
                    "type": "boolean",
                    "description": "Enable expensive model PDF text correction during the batch.",
                    "default": False,
                },
            },
            "required": ["sources"],
        }

    @property
    def read_only(self) -> bool:
        return False

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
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
                    "paper_collection_list and set collection_id independently on each source "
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
            job = service.create_batch(
                items,
                options=options,
                origin={
                    "session_key": ctx.session_key,
                    "channel": ctx.channel,
                },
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
                "Import is continuing in the background. The user can keep using "
                "this conversation, and a completion summary will be posted here "
                "automatically. Use paper_batch_status with this ID for on-demand progress."
            ),
        )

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


class PaperBatchStatusTool(Tool):
    """Read compact status for a paper import batch."""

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
                "batch_id": {"type": "string", "description": "Batch ID returned by paper_batch_ingest."},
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


class PaperRAGStatusTool(Tool):
    """Inspect the local paper RAG index."""

    def __init__(self, rag_client: Any = None, store: PaperStore | None = None) -> None:
        self._rag = rag_client
        self._store = store

    @property
    def name(self) -> str:
        return "paper_rag_status"

    @property
    def description(self) -> str:
        return (
            "Inspect ggbot's local paper RAG index health, including document count, "
            "chunk count, embedding coverage, missing/stale sources, Chroma counts, "
            "and a real ANN probe that reads each HNSW collection."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "collection": {
                    "type": "string",
                    "description": "Optional collection to inspect.",
                },
            },
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if self._rag is None:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="RAG client is not available.",
                is_error=True,
            )
        stats = await self._rag.stats(collection=arguments.get("collection") or None)
        lines = [
            "# Paper RAG Status",
            f"Documents: {stats['document_count']}",
            f"Chunks: {stats['chunk_count']}",
            f"Embedded chunks: {stats['embedded_chunk_count']}",
            f"Embedding coverage: {stats['embedding_coverage']:.1%}",
            f"Embedding provider: {stats.get('embedding_provider', 'unknown')}",
            f"Vector store: {stats.get('vector_store_provider', 'unknown')}",
            f"Retrieval mode: {stats.get('retrieval_mode', 'unknown')}",
            f"Rerank method: {stats.get('rerank_method', 'unknown')}",
            f"Chunking: {stats.get('chunk_size', 'unknown')} chars / {stats.get('chunk_overlap', 'unknown')} overlap",
        ]
        vector_operation = (stats.get("vector_store") or {}).get("last_operation") or {}
        vector_health = (stats.get("vector_store") or {}).get("health") or {}
        redundant: list[str] = []
        if vector_health:
            lines.append(
                f"Chroma health: {'healthy' if vector_health.get('healthy') else 'unhealthy'}"
            )
            for item in vector_health.get("collections", []):
                if item.get("healthy"):
                    continue
                lines.append(
                    f"- {item.get('collection', 'unknown')}: "
                    f"{item.get('error', 'health probe failed')}"
                )
            redundant = list(vector_health.get("redundant_collections") or [])
        if vector_operation:
            vector_line = (
                f"{vector_operation.get('operation', 'vector')} "
                f"{vector_operation.get('status', 'unknown')} "
                f"for {vector_operation.get('doc_id', 'unknown')}"
            )
            if vector_operation.get("error"):
                vector_line += f": {vector_operation['error']}"
            lines.append(f"Last vector operation: {vector_line}")
        missing_sources = list(stats.get("missing_sources") or [])
        if missing_sources:
            lines.append(f"\n## Missing Sources ({len(missing_sources)}; path not found)")
            for item in missing_sources[:20]:
                lines.append(f"- {item['doc_id']}: {item['source_path']}")
            if len(missing_sources) > 20:
                lines.append(f"- ... {len(missing_sources) - 20} more not shown")
        stale_sources = list(stats.get("stale_sources") or [])
        if stale_sources:
            lines.append(
                f"\n## Stale Sources ({len(stale_sources)}; path exists, source fingerprint changed)"
            )
            for item in stale_sources[:20]:
                lines.append(f"- {item['doc_id']}: {item['source_path']}")
            if len(stale_sources) > 20:
                lines.append(f"- ... {len(stale_sources) - 20} more not shown")
        source_mismatches: list[dict[str, str]] = []
        if self._store is not None:
            workspace = getattr(ctx, "workspace", Path.cwd())
            for paper in self._store.list(collection=arguments.get("collection") or None):
                summary = await self._rag.get_document_summary(
                    paper.paper_id,
                    collection=paper.collection,
                )
                expected = paper_index_source_path(paper)
                indexed = str(getattr(summary, "source_path", "") or "")
                if summary is None or not expected or not indexed:
                    continue
                expected_path = Path(expected).expanduser()
                indexed_path = Path(indexed).expanduser()
                if not expected_path.is_absolute():
                    expected_path = workspace / expected_path
                if not indexed_path.is_absolute():
                    indexed_path = workspace / indexed_path
                try:
                    matches = expected_path.resolve() == indexed_path.resolve()
                except OSError:
                    matches = expected_path == indexed_path
                if not matches:
                    source_mismatches.append({
                        "paper_id": paper.paper_id,
                        "paper_source_path": str(expected_path),
                        "indexed_source_path": str(indexed_path),
                    })
        if source_mismatches:
            lines.append(
                f"\n## Source Mismatches ({len(source_mismatches)}; PaperStore and LocalRAG differ)"
            )
            for item in source_mismatches[:20]:
                lines.append(
                    f"- {item['paper_id']}: {item['paper_source_path']} != "
                    f"{item['indexed_source_path']}"
                )
            if len(source_mismatches) > 20:
                lines.append(f"- ... {len(source_mismatches) - 20} more not shown")
        vector_unhealthy = bool(vector_health and not vector_health.get("healthy"))
        source_repairs = len(missing_sources) + len(stale_sources) + len(source_mismatches)
        if vector_unhealthy:
            overall = "unhealthy"
        elif source_repairs:
            overall = "needs_repair"
        else:
            overall = "healthy"
        lines.insert(1, f"Overall health: {overall}")
        if redundant:
            lines.extend([
                f"\n## Maintenance Warnings ({len(redundant)})",
                f"- Redundant derived collections: {len(redundant)}",
                "- Retrieval health is unaffected when Chroma health is healthy.",
                "- Full-library rebuild is not recommended for this warning; "
                "use paper_rag_cleanup instead.",
            ])
            lines.extend(f"  - {name}" for name in redundant[:20])
            if len(redundant) > 20:
                lines.append(f"  - ... {len(redundant) - 20} more not shown")
        lines.extend([
            "\n## Repair Decision",
            f"- blocking_issue_count: {source_repairs + int(vector_unhealthy)}",
            f"- maintenance_warning_count: {len(redundant)}",
            "- full_rebuild_recommended: false",
        ])
        if source_repairs:
            lines.append(
                "- recommended_scope: repair only the affected paper(s); do not rebuild the library"
            )
        elif vector_unhealthy:
            lines.append(
                "- recommended_scope: inspect failed collections and try scoped repair first"
            )
        else:
            lines.append("- recommended_scope: none")
        return ToolResult(tool_call_id="", name=self.name, output="\n".join(lines))


class PaperRAGCleanupTool(Tool):
    """Remove only derived Chroma collections unused by LocalRAG chunks."""

    def __init__(self, rag_client: Any = None) -> None:
        self._rag = rag_client

    @property
    def name(self) -> str:
        return "paper_rag_cleanup"

    @property
    def description(self) -> str:
        return (
            "Preview or remove redundant derived Chroma collections without rebuilding "
            "documents, chunks, or embeddings. Use this only for the non-blocking "
            "'Redundant derived collections' maintenance warning. Never run a full-library "
            "reindex merely to clear that warning. dry_run defaults to true."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "dry_run": {
                    "type": "boolean",
                    "description": (
                        "Preview exact redundant collection names when true; remove only "
                        "those validated derived collections when false."
                    ),
                    "default": True,
                },
            },
        }

    @property
    def read_only(self) -> bool:
        return False

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if self._rag is None:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="RAG client is not available.",
                is_error=True,
            )
        dry_run = bool(arguments.get("dry_run", True))
        result = await self._rag.cleanup_redundant_vector_collections(dry_run=dry_run)
        if result.get("error"):
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"RAG redundant cleanup refused: {result['error']}",
                is_error=True,
            )
        planned = list(result.get("planned_collections") or [])
        removed = list(result.get("removed_collections") or [])
        if dry_run:
            detail = "\n".join(f"- {name}" for name in planned) or "- none"
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    "# Paper RAG Cleanup Preview\n"
                    f"Redundant derived collections: {len(planned)}\n{detail}\n"
                    "No data was changed. Set dry_run=false only after explicit repair approval."
                ),
            )
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=(
                "# Paper RAG Cleanup\n"
                f"Removed redundant derived collections: {len(removed)}"
                + ("\n" + "\n".join(f"- {name}" for name in removed) if removed else "")
                + "\nDocuments, chunks, embeddings, PaperStore records, and source files were unchanged."
            ),
        )


class PaperRAGReindexTool(Tool):
    """Rebuild local RAG chunks and embeddings."""

    def __init__(self, store: PaperStore, rag_client: Any = None) -> None:
        self._store = store
        self._rag = rag_client

    @property
    def name(self) -> str:
        return "paper_rag_reindex"

    @property
    def description(self) -> str:
        return (
            "Repair one paper or one unhealthy collection in ggbot's configured RAG "
            "index. A full-library rebuild is a last-resort recovery operation for broad "
            "Chroma/HNSW corruption and runs only when the current user explicitly confirms "
            "a full rebuild. Do not use it for source mismatches, missing paper sources, or "
            "redundant derived collections. Existing embeddings are reused by default."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "string",
                    "description": "Paper/document id to reindex. Omit when all=true.",
                },
                "collection": {
                    "type": "string",
                    "description": "Optional collection scope.",
                },
                "all": {
                    "type": "boolean",
                    "description": (
                        "Safely rebuild the optional collection, or the full Chroma index "
                        "when collection is omitted."
                    ),
                    "default": False,
                },
                "refresh_embeddings": {
                    "type": "boolean",
                    "description": (
                        "Regenerate embeddings during collection/full rebuild. Defaults to "
                        "false; enable only for missing embeddings or an embedding model change."
                    ),
                    "default": False,
                },
            },
        }

    @property
    def read_only(self) -> bool:
        return False

    @property
    def exclusive(self) -> bool:
        """All vector maintenance shares one persistent Chroma database."""
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if self._rag is None:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="RAG client is not available.",
                is_error=True,
            )
        collection = arguments.get("collection") or None
        if arguments.get("all") is True:
            if collection is None and getattr(ctx, "mutation_scope", "") != "full_rebuild":
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output=(
                        "Full-library rebuild not executed. It is a last-resort operation "
                        "and requires a new explicit user instruction such as "
                        "'确认执行全库重建'. Use paper_rag_cleanup for redundant derived "
                        "collections and paper_replace_source for a source mismatch."
                    ),
                    is_error=True,
                )
            refresh_embeddings = bool(arguments.get("refresh_embeddings", False))
            result = await self._rag.rebuild_vector_index(
                collection=collection,
                refresh_embeddings=refresh_embeddings,
                papers=self._store.list(collection=collection),
            )
            if not result.get("rebuilt"):
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output=(
                        f"RAG rebuild failed for {collection or 'all collections'}: "
                        f"{result.get('error', 'unknown error')}"
                    ),
                    is_error=True,
                )
            for item in (result.get("recovery") or {}).get("recovered_items", []):
                self._store.update_metadata(
                    item["paper_id"],
                    extra={
                        "rag_status": {
                            "indexed": True,
                            "indexing": False,
                            "status": "indexed",
                            "doc_id": item["paper_id"],
                            "chunk_count": item.get("chunk_count", 0),
                        },
                    },
                )
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    "# Paper RAG Reindex\n"
                    f"Indexed: {result['indexed']} / {result['count']}\n"
                    f"Failed: {result['failed']}\n"
                    f"Embeddings refreshed: {'yes' if refresh_embeddings else 'no'}\n"
                    f"Strategy: {result.get('rebuild_strategy', 'collection_swap')}\n"
                    f"Removed derived collections: {len(result.get('removed_collections', []))}"
                    + (
                        f"\nWarning: {result['cleanup_warning']}"
                        if result.get("cleanup_warning")
                        else ""
                    )
                ),
            )
        paper_id = str(arguments.get("paper_id", "")).strip()
        if not paper_id:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="paper_id is required unless all=true.",
                is_error=True,
            )
        paper = self._store.get(paper_id)
        if paper is None:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"Paper not found: {paper_id}",
                is_error=True,
            )
        source_path = paper_index_source_path(paper)
        result = await self._rag.reindex_document(
            paper_id,
            collection=paper.collection if collection is None else collection,
            source_path=source_path,
            title=paper.title,
            metadata=paper_rag_metadata(paper),
        )
        if not result.get("indexed"):
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"RAG reindex failed for {paper_id}: {result.get('error', 'unknown error')}",
                is_error=True,
            )
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=(
                f"RAG reindexed {result['doc_id']} in collection "
                f"'{result['collection']}' with {result['chunk_count']} chunk(s)."
            ),
        )


def _evidence_filters_from_args(arguments: dict[str, Any]) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    for key in (
        "source_type",
        "evidence_type",
        "authority_level",
        "organization",
        "version",
        "implementation_status",
    ):
        value = str(arguments.get(key, "")).strip()
        if value:
            filters[key] = value
    for key in ("topic_tags", "tech_stack"):
        values = arguments.get(key, [])
        if isinstance(values, str):
            values = [item.strip() for item in values.split(",") if item.strip()]
        elif isinstance(values, list):
            values = [str(item).strip() for item in values if str(item).strip()]
        else:
            values = []
        if values:
            filters[key] = values
    return filters


def _paper_matches_evidence_filters(paper: Any, filters: dict[str, Any]) -> bool:
    if not filters:
        return True
    extra = getattr(paper, "extra", {}) or {}
    for key, expected in filters.items():
        actual = extra.get(key)
        if isinstance(expected, list):
            actual_values = actual if isinstance(actual, list) else []
            if not {str(item).casefold() for item in actual_values}.intersection(
                str(item).casefold() for item in expected
            ):
                return False
        elif key in {"organization", "version"}:
            if str(expected).casefold() not in str(actual or "").casefold():
                return False
        elif str(actual or "").casefold() != str(expected).casefold():
            return False
    return True


def _format_evidence_summary(metadata: dict[str, Any]) -> str:
    parts = []
    for label, key in (
        ("source", "source_type"),
        ("role", "evidence_type"),
        ("authority", "authority_level"),
        ("org", "organization"),
        ("status", "implementation_status"),
    ):
        value = str(metadata.get(key, "") or "").strip()
        if value:
            parts.append(f"{label}={value}")
    return "; ".join(parts)


def _format_list_field(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if str(item).strip())
    if isinstance(value, str):
        return value
    return ""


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
        if not source.is_file():
            return False
        source.unlink()
        return True
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_paper_tools(
    store: PaperStore,
    rag_client: Any = None,
    memory_store: Any = None,
    metadata_enricher: Any = None,
    batch_service: PaperBatchIngestService | None = None,
) -> list[Tool]:
    """Create all paper tools bound to the given store and RAG client."""
    return [
        PaperCollectionListTool(store),
        PaperSearchTool(store, rag_client),
        PaperListTool(store),
        PaperReadTool(store, rag_client),
        PaperCiteTool(store),
        PaperIngestTool(store, rag_client, memory_store, metadata_enricher),
        PaperReplaceSourceTool(store, rag_client),
        PaperBatchIngestTool(store, rag_client, memory_store, metadata_enricher, batch_service),
        PaperBatchStatusTool(store, rag_client, memory_store, metadata_enricher, batch_service),
        PaperRAGStatusTool(rag_client, store),
        PaperRAGCleanupTool(rag_client),
        PaperRAGReindexTool(store, rag_client),
    ]
