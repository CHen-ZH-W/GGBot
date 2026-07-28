"""Paper tools — ggbot Tool implementations for the research assistant.

Exposes paper and RAG tools:

- ``paper_search`` — search the knowledge base
- ``paper_list`` — list local paper library
- ``paper_read`` — read a paper's chunks / summary
- ``paper_cite`` — generate a citation reference
- ``paper_ingest`` — ingest a paper into the library
- ``paper_rag_status`` — inspect local RAG index health
- ``paper_rag_reindex`` — rebuild local RAG chunks/embeddings
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.papers.batch import PaperBatchIngestService
from ggbot.research.papers.ingest import ingest_paper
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
            "Results include citations and relevance scores."
        )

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
                    "description": "Maximum number of results.",
                    "default": 10,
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
        top_k = int(arguments.get("top_k", 10))
        collection = arguments.get("collection") or None
        evidence_filters = _evidence_filters_from_args(arguments)

        if self._rag is not None:
            try:
                results = await self._rag.search(
                    query=query,
                    top_k=top_k,
                    collection=collection,
                    filters=evidence_filters,
                )
                if results:
                    lines: list[str] = [f"# Paper Search Results: {query}\n"]
                    for i, r in enumerate(results, 1):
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
            except Exception:
                pass  # fall through to local-only search

        # Metadata fallback for papers that have not been full-text indexed yet.
        papers = self._store.list(collection=collection)
        papers = [paper for paper in papers if _paper_matches_evidence_filters(paper, evidence_filters)]
        query_lower = query.lower()
        matched = [
            p for p in papers
            if query_lower in p.title.lower()
            or query_lower in p.notes_summary.lower()
            or any(query_lower in tag.lower() for tag in p.tags)
        ]
        if not matched:
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    f"No local RAG chunks or paper metadata found matching '{query}'. "
                    "Use paper_ingest with a local pdf_path/text path to index full text."
                ),
            )

        lines = [f"# Local Paper Metadata Search: {query}\n"]
        lines.append("_Full-text RAG had no chunk hit; showing metadata matches._\n")
        for p in matched[:top_k]:
            lines.append(f"- **{p.title}** ({p.year or 'n.d.'}) — {p.venue}")
            lines.append(f"  Status: {p.reading_status.value} | Tags: {', '.join(p.tags) if p.tags else 'none'}")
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
    """Read a specific paper's details or a section chunk."""

    def __init__(self, store: PaperStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "paper_read"

    @property
    def description(self) -> str:
        return (
            "Read a paper's metadata and notes. "
            "Provide paper_id to get details including title, authors, "
            "abstract/notes, and reading status."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "paper_id": {"type": "string", "description": "The paper ID to read."},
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
                output=f"Paper '{paper_id}' not found in local library.",
                is_error=True,
            )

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
        if paper.notes_summary:
            lines.append(f"\n## Notes\n{paper.notes_summary}")

        return ToolResult(
            tool_call_id="",
            name=self.name,
            output="\n".join(lines),
        )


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
        except (FileNotFoundError, ValueError) as exc:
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

    def __init__(self, rag_client: Any = None) -> None:
        self._rag = rag_client

    @property
    def name(self) -> str:
        return "paper_rag_status"

    @property
    def description(self) -> str:
        return (
            "Inspect ggbot's local paper RAG index health, including document count, "
            "chunk count, embedding coverage, missing sources, and stale sources."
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
        if vector_operation:
            vector_line = (
                f"{vector_operation.get('operation', 'vector')} "
                f"{vector_operation.get('status', 'unknown')} "
                f"for {vector_operation.get('doc_id', 'unknown')}"
            )
            if vector_operation.get("error"):
                vector_line += f": {vector_operation['error']}"
            lines.append(f"Last vector operation: {vector_line}")
        if stats.get("missing_sources"):
            lines.append("\n## Missing Sources")
            for item in stats["missing_sources"][:20]:
                lines.append(f"- {item['doc_id']}: {item['source_path']}")
        if stats.get("stale_sources"):
            lines.append("\n## Stale Sources")
            for item in stats["stale_sources"][:20]:
                lines.append(f"- {item['doc_id']}: {item['source_path']}")
        return ToolResult(tool_call_id="", name=self.name, output="\n".join(lines))


class PaperRAGReindexTool(Tool):
    """Rebuild local RAG chunks and embeddings."""

    def __init__(self, rag_client: Any = None) -> None:
        self._rag = rag_client

    @property
    def name(self) -> str:
        return "paper_rag_reindex"

    @property
    def description(self) -> str:
        return (
            "Rebuild ggbot's local paper RAG index for one paper or a collection. "
            "Use this after changing source files, chunking settings, or embedding model."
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
                    "description": "Reindex all indexed documents in the optional collection.",
                    "default": False,
                },
            },
        }

    @property
    def read_only(self) -> bool:
        return False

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
            result = await self._rag.reindex_all(collection=collection)
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=(
                    "# Paper RAG Reindex\n"
                    f"Indexed: {result['indexed']} / {result['count']}\n"
                    f"Failed: {result['failed']}"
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
        result = await self._rag.reindex_document(paper_id, collection=collection)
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
        PaperReadTool(store),
        PaperCiteTool(store),
        PaperIngestTool(store, rag_client, memory_store, metadata_enricher),
        PaperBatchIngestTool(store, rag_client, memory_store, metadata_enricher, batch_service),
        PaperBatchStatusTool(store, rag_client, memory_store, metadata_enricher, batch_service),
        PaperRAGStatusTool(rag_client),
        PaperRAGReindexTool(rag_client),
    ]
