"""Read paper sources and ranked document passages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.papers.evidence import PaperEvidence, format_reference, has_retrieval_evidence, paper_citation, source_link
from ggbot.research.papers.ingest import paper_index_source_path
from ggbot.research.papers.store import PaperStore
from ggbot.tools.base import Tool, ToolContext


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
                "start_line": {"type": "integer", "minimum": 1,
                               "description": "Read the indexed Markdown snapshot at this 1-based source line."},
                "end_line": {"type": "integer", "minimum": 1,
                             "description": "Inclusive last source line. Default: up to 40 lines from start_line."},
                "source_version": {"type": "string",
                                   "description": "Optional version from a Markdown source URL; rejects stale citations."},
                "list_objects": {"type": "boolean",
                                 "description": "List figures and tables in source order. Use cursor and top_k to paginate."},
                "source_page": {
                    "type": "integer", "minimum": 1,
                    "description": "List figures and tables on a 1-based physical PDF page. Use top_k and cursor for more objects, then object_id for full content.",
                },
                "object_id": {
                    "type": "string",
                    "description": "Read a linked figure or table returned by paper_search or paper_read. Use page and page_size for long tables.",
                },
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

        browse_objects = arguments.get("list_objects") is True
        lines_requested = "start_line" in arguments or "end_line" in arguments
        if lines_requested or browse_objects:
            if query or "source_page" in arguments or "object_id" in arguments or (lines_requested and browse_objects):
                return ToolResult(tool_call_id="", name=self.name, is_error=True,
                                  output="Choose a source line range, object listing, object ID, PDF page, or query.")
            evidence = PaperEvidence.current(self._rag_client, paper)
            if evidence is None or arguments.get("source_version", evidence.version) != evidence.version:
                return ToolResult(tool_call_id="", name=self.name, is_error=True, output="Indexed evidence unavailable for this version.")
            if browse_objects:
                ids = list(evidence.index)
                lines = [f"{len(ids)} indexed figures and tables."]
                for oid in ids[cursor:cursor + top_k]:
                    if obj := evidence.object(oid):
                        lines.append(format_reference(obj, 800) or f"{obj['label']} (object_id={oid})")
                if cursor + top_k < len(ids):
                    lines.append(f"More objects: next_cursor={cursor + top_k}")
                return ToolResult(tool_call_id="", name=self.name, output="\n".join(lines))
            first, last = arguments.get("start_line"), arguments.get("end_line")
            if type(first) is not int or (last is not None and type(last) is not int):
                return ToolResult(tool_call_id="", name=self.name, is_error=True, output="A source line range requires integer start_line and optional end_line.")
            try:
                last = evidence.line_range(first, last)
            except (OSError, ValueError, IndexError) as exc:
                return ToolResult(tool_call_id="", name=self.name, is_error=True, output=str(exc))
            body = "\n".join(evidence.source_lines[first - 1:last])
            start = (page - 1) * page_size
            if start and start >= len(body):
                return ToolResult(tool_call_id="", name=self.name, is_error=True, output="Source excerpt page is out of range.")
            source = dict(start_line=first, end_line=last, url=evidence.line_url(first, last))
            excerpt = body[start:start + page_size]
            number = paper_citation(ctx, paper, paper_id, excerpt, source=source)
            lines = [f"Source [{number}] " + source_link(source), excerpt]
            if start + page_size < len(body):
                lines.append(f"Next page: {page + 1} (page_size={page_size}, start_line={first}, end_line={last})")
            return ToolResult(tool_call_id="", name=self.name, output="\n".join(lines))

        if "source_page" in arguments:
            physical_page = arguments["source_page"]
            if type(physical_page) is not int or physical_page < 1 or query or "object_id" in arguments:
                return ToolResult(tool_call_id="", name=self.name, is_error=True,
                                  output="Use source_page as a positive physical PDF page number on its own with paper_id, top_k and cursor.")
            evidence = PaperEvidence.current(self._rag_client, paper)
            if evidence is None:
                return ToolResult(tool_call_id="", name=self.name, is_error=True,
                                  output="This paper has no indexed figure/table catalog.")
            if evidence.snapshot:
                return ToolResult(tool_call_id="", name=self.name, is_error=True,
                                  output="Use start_line for this Markdown source or list_objects for its figures and tables.")
            ids = evidence.objects_by_page.get(physical_page, [])
            lines = [f"PDF page {physical_page}: {len(ids)} indexed figures and tables."]
            for oid in ids[cursor:cursor + top_k]:
                obj = evidence.object(oid)
                lines.append(format_reference(obj, 800) or f"{obj['label']} (object_id={oid})")
            if cursor + top_k < len(ids):
                lines.append(f"More objects on this PDF page: next_cursor={cursor + top_k}")
            return ToolResult(tool_call_id="", name=self.name, output="\n".join(lines))

        if "object_id" in arguments:
            evidence = PaperEvidence.current(self._rag_client, paper)
            obj = (evidence.object(arguments["object_id"], full=True) if evidence
                   and arguments.get("source_version", evidence.version) == evidence.version else None)
            if not obj:
                return ToolResult(tool_call_id="", name=self.name, output="Paper object not found.", is_error=True)
            sections = [obj["text"]]
            for reference in obj.get("paragraphs", []):
                loc = reference.get("source_location")
                at = source_link(loc) if loc else f"PDF pages {reference['pages']}"
                sections.append(f"Referenced by {reference['chunk_id']} ({at}):\n{reference['text']}")
            body = "\n\n".join(sections)
            start = (page - 1) * page_size
            if start and start >= len(body):
                return ToolResult(tool_call_id="", name=self.name, output="Object page is out of range.", is_error=True)
            loc = obj.get("source_location")
            at = source_link(loc) if loc else f"PDF pages: {obj['pages']}"
            excerpt = body[start:start + page_size]
            number = paper_citation(ctx, paper, paper_id, excerpt, source=loc, label=str(obj["label"]),
                                    page=next(iter(obj.get("pages") or []), None))
            lines = [str(obj["label"]), f"Source [{number}] {at}", excerpt]
            lines += [f"Original asset: {a['url']}" for a in obj["assets"]]
            if obj.get("original_url") and not obj["assets"]:
                lines.append(f"Original image URL: {obj['original_url']}")
            if start + page_size < len(body):
                lines.append(f"Next page: {page + 1} (page_size={page_size})")
            return ToolResult(tool_call_id="", name=self.name, output="\n".join(lines))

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
                ctx=ctx,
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
        number = paper_citation(ctx, paper, paper_id, body[start:end], label=f"characters {start + 1}–{end}")
        lines.append(f"Source [{number}]\n\n## Body\n{body[start:end]}")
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
        ctx: ToolContext,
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
            "**Content Source**: document-scoped RAG relevant chunks",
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
        # On the initial batch use the original query's visual page scores. Later
        # aspect scores are on different scales; cursors use their selected rows.
        visual_matches = [
            r.metadata for r in result_batches[0]
            if r.document_id == paper.paper_id and (r.metadata or {}).get("colpali_pages")
        ] if not cursor and not excluded_chunk_ids else []
        catalog = PaperEvidence.current(self._rag_client, paper) if visual_matches or any(
            has_retrieval_evidence(e["result"].metadata or {}) for e in selected
        ) else None
        seen_objects = set()
        visual_chars = 1600
        if catalog:
            primary = [entry["result"].metadata or {} for entry in selected]
            for oid, ref in catalog.top_page_references(visual_matches, primary, 700):
                lines.append(ref)
                seen_objects.add(oid)
                remaining -= len(ref)
                visual_chars -= len(ref)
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
            source = catalog.location(metadata) if catalog else None
            if source:
                location.append(source_link(source))
            if isinstance(start, int) and isinstance(end, int):
                location.append(f"characters={start + 1}-{end}")
            if result.page is not None:
                location.append(f"page={result.page}")
            lines.append(f"\n## Relevant Chunk {index}: {citation}")
            number = paper_citation(ctx, paper, paper.paper_id, excerpt, chunk_id=result.chunk_id,
                                    metadata=metadata, page=result.page, source=source)
            lines.append(f"Source [{number}]")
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
            if catalog:
                for obj in catalog.linked(metadata):
                    if obj["id"] in seen_objects:
                        continue
                    visual_match = obj["relation"] == "on_page" and obj.get("matched_pages")
                    limit = min(remaining, 800, visual_chars) if visual_match else min(remaining, 800)
                    ref = format_reference(obj, limit)
                    if not ref:
                        continue
                    lines.append(ref)
                    remaining -= len(ref)
                    if visual_match:
                        visual_chars -= len(ref)
                    seen_objects.add(obj["id"])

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
                number = paper_citation(ctx, paper, paper.paper_id, excerpt, chunk_id=neighbor.chunk_id,
                                        metadata=metadata, page=getattr(neighbor, "page", None),
                                        source=catalog.location(metadata) if catalog else None)
                lines.append(f"Source [{number}]")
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
