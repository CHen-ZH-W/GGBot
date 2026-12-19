"""Collection listing, library search and citation tools."""

from __future__ import annotations

import json
import re
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.papers.evidence import PaperEvidence, format_reference, has_retrieval_evidence, paper_citation, source_link
from ggbot.research.papers.store import PaperStore
from ggbot.tools.base import Tool, ToolContext


def source_fields(*, importing: bool = False) -> dict[str, Any]:
    """Use the same supported evidence metadata for ingestion and retrieval."""
    types = ["paper", "tech_report", "company_blog", "personal_blog"]
    return {
        "source_type": {"type": "string", "enum": ["auto", *types], "default": "auto"}
                       if importing else {"type": "string", "enum": types},
        "evidence_type": {"type": "string", "description": "Theory, benchmark, production or practice."},
        "authority_level": {"type": "string", "description": "peer_reviewed, official or practitioner."},
        "organization": {"type": "string"},
        "version": {"type": "string"},
        "implementation_status": {"type": "string"},
        "topic_tags": {"type": "array", "items": {"type": "string"}},
        "tech_stack": {"type": "array", "items": {"type": "string"}},
    }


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

    def __init__(self, store: PaperStore, rag_client: Any = None) -> None:
        self._store = store
        self._rag = rag_client

    @property
    def name(self) -> str:
        return "paper_search"

    @property
    def description(self) -> str:
        return (
            "Hybrid search across local papers. Returns the best cited chunk and score per paper. "
            "Start with 5 and a known collection. Expand for broad surveys. Use paper_read "
            "with query for more evidence from one paper."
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
                "query": {"type": "string", "pattern": r"\S"},
                "top_k": {
                    "type": "integer",
                    "description": "Maximum distinct papers (default 5, max 10).",
                    "default": self._DEFAULT_TOP_K,
                    "minimum": 1,
                    "maximum": self._MAX_TOP_K,
                },
                "collection": {"type": "string"},
                **source_fields(),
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
        visual_pages = {}
        for result in results:
            if result.metadata.get("colpali_pages"):
                revision = (result.document_id, result.metadata.get("multimodal_artifact"))
                visual_pages.setdefault(revision, []).append(result.metadata)
            if result.document_id in seen_documents:
                continue
            seen_documents.add(result.document_id)
            if len(distinct_results) < top_k:
                distinct_results.append(result)

        lines: list[str] = [f"# Paper Search Results: {query}\n", "Cite relevant passages using their [number] in this turn."]
        for r in distinct_results:
            paper = self._store.get(r.document_id)
            revision = (r.document_id, r.metadata.get("multimodal_artifact"))
            matches = visual_pages.get(revision, [])
            catalog = PaperEvidence.current(self._rag, paper) if matches or has_retrieval_evidence(r.metadata) else None
            location = catalog.location(r.metadata) if catalog else None
            i = paper_citation(ctx, paper, r.document_id, r.text[:500], chunk_id=r.chunk_id,
                               metadata=r.metadata, page=r.page, source=location)
            lines.append(f"## {i}. {r.document_id}")
            lines.append(f"Source [{i}]")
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
            # The best text passage can differ from the best visual hit in the same paper.
            if catalog:
                if location:
                    lines.append(source_link(location))
                remaining = 1600
                seen_objects = set()
                for oid, ref in catalog.top_page_references(matches, [r.metadata], 700):
                    lines.append(ref)
                    remaining -= len(ref)
                    seen_objects.add(oid)
                for obj in catalog.linked(r.metadata):
                    if obj["id"] in seen_objects:
                        continue
                    ref = format_reference(obj, min(remaining, 700))
                    if not ref:
                        break
                    lines.append(ref)
                    remaining -= len(ref)
            lines.append("")
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output="\n".join(lines),
        )


class PaperListTool(Tool):
    """List papers in the local library."""

    managed_description = "Use scope=collections to find existing IDs before classifying a discovery."

    def __init__(self, store: PaperStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "paper_list"

    @property
    def description(self) -> str:
        return (
            "List papers by collection, status or tag. Use scope=collections before "
            "classification to obtain existing collection IDs. Omit collection_id on "
            "ingest if no existing collection clearly matches."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object", "additionalProperties": False,
            "properties": {
                "scope": {"type": "string", "enum": ["papers", "collections"], "default": "papers"},
                "collection": {"type": "string", "description": "Collection name."},
                "status": {"type": "string", "enum": ["unread", "skimming", "read", "important", "archived"]},
                "tag": {"type": "string"},
            },
            "if": {"required": ["scope"], "properties": {"scope": {"const": "collections"}}},
            "then": {"maxProperties": 1},
        }

    def parameters_for(self, *, managed: bool) -> dict[str, Any]:
        if not managed:
            return self.parameters
        return {
            "type": "object", "additionalProperties": False,
            "properties": {"scope": {"type": "string", "enum": ["collections"]}},
            "required": ["scope"],
        }

    @property
    def read_only(self) -> bool:
        return True

    def _collections(self) -> ToolResult:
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

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if arguments == {"scope": "collections"}:
            return self._collections()
        if ctx.managed_run or arguments.get("scope", "papers") != "papers":
            return ToolResult("", self.name, "Expected scope=collections without filters.", is_error=True)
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


def _evidence_filters_from_args(arguments: dict[str, Any]) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    for key, field in source_fields().items():
        if key not in arguments:
            continue
        value = arguments[key]
        if field["type"] == "array":
            if isinstance(value, str):
                value = value.split(",")
            if not isinstance(value, list):
                continue
            value = [str(item).strip() for item in value if str(item).strip()]
        else:
            value = str(value).strip()
        if value:
            filters[key] = value
    return filters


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
