"""Inspect and maintain paper retrieval indexes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.papers.ingest import mark_indexed, paper_index_source_path, reindex_paper
from ggbot.research.papers.store import PaperStore
from ggbot.tools.base import Tool, ToolContext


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
        ]
        if "structured_chunk_tokens" in stats:
            lines.append(f"Structured chunking: {stats['structured_chunk_tokens']} BGE subwords / "
                         f"{stats['structured_overlap_tokens']} maximum overlap")
        lines.append(f"Plain text chunking: {stats.get('chunk_size', 'unknown')} chars / "
                     f"{stats.get('chunk_overlap', 'unknown')} overlap")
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
                "use paper_rag_maintain(action=cleanup) instead.",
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


class PaperRAGMaintainTool(Tool):
    """Keep cleanup and reindex mutually exclusive, including their approvals."""

    name = "paper_rag_maintain"
    exclusive = True
    description = (
        "action=cleanup previews redundant derived collections. Never run a full-library "
        "reindex to clear this warning. Set dry_run=false only after the user confirms "
        "cleanup. action=reindex repairs one paper by paper_id or one collection with "
        "all=true and collection. A full rebuild (all=true without collection) is a "
        "last-resort operation requiring explicit user confirmation this turn."
    )

    _CLEANUP_CONFIRMATION = re.compile(
        r"(?:请)?(?:确认|执行|开始)(?:执行)?清理(?:冗余|多余|无用)(?:的)?(?:派生)?(?:向量)?(?:索引|集合)[。！!]?|"
        r"(?:please )?(?:confirm|execute|run) cleanup of redundant (?:derived |vector )?(?:collections|indexes)[.!]?",
        re.IGNORECASE,
    )
    _FULL_REBUILD_CONFIRMATION = re.compile(
        r"(?:请)?(?:确认|开始|立即|现在开始|帮我|我要|希望)?(?:执行|进行)?"
        r"(?:全库|全量|整个|全部)(?:知识库|论文库|索引|RAG)?(?:重建|重索引)(?:一下|吧)?[。！!]?|"
        r"(?:please +)?(?:confirm|execute|start|run) +(?:a +|the +)?(?:full|entire|whole) +"
        r"(?:library +)?(?:rag +)?(?:rebuild|reindex)[.!]?",
        re.IGNORECASE,
    )

    def __init__(self, store: PaperStore, rag_client: Any = None) -> None:
        self._store = store
        self._rag = rag_client

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object", "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": ["cleanup", "reindex"]},
                "dry_run": {"type": "boolean", "default": True},
                "paper_id": {"type": "string", "pattern": r"\S"},
                "collection": {"type": "string", "pattern": r"\S"},
                "all": {"type": "boolean", "default": False},
                "refresh_embeddings": {"type": "boolean", "default": False},
            },
            "required": ["action"],
            "if": {"properties": {"action": {"const": "cleanup"}}},
            "then": {"propertyNames": {"enum": ["action", "dry_run"]}},
            "else": {
                "not": {"required": ["dry_run"]},
                "if": {"required": ["all"], "properties": {"all": {"const": True}}},
                "then": {"not": {"required": ["paper_id"]}},
                "else": {"required": ["paper_id"], "not": {"required": ["refresh_embeddings"]}},
            },
        }

    def _full_rebuild_confirmed(self, ctx: ToolContext | None) -> bool:
        if ctx is None or ctx.managed_run:
            return False
        if ctx.mutation_scope != "unrestricted":
            return ctx.mutation_scope == "full_rebuild"
        return bool(self._FULL_REBUILD_CONFIRMATION.fullmatch(ctx.request_text.strip()))

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if self._rag is None:
            return ToolResult("", self.name, "RAG client is not available.", is_error=True)
        action = arguments.get("action")
        if action == "cleanup" and not arguments.keys() - {"action", "dry_run"}:
            return await self._cleanup(arguments, ctx)
        if action != "reindex" or "dry_run" in arguments:
            return ToolResult("", self.name, "Choose cleanup or reindex with matching fields.", is_error=True)
        return await self._reindex(arguments, ctx)

    async def _cleanup(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if arguments.get("dry_run") is False and (
            ctx.managed_run or ctx.mutation_scope != "unrestricted"
            or not self._CLEANUP_CONFIRMATION.fullmatch(ctx.request_text.strip())
        ):
            return ToolResult("", self.name, "Cleanup requires explicit confirmation: 确认清理冗余索引", is_error=True)
        dry_run = arguments.get("dry_run") is not False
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
                    "No data was changed. Set dry_run=false only after explicit approval (确认清理冗余索引)."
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


    async def _reindex(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        collection = str(arguments.get("collection", "")).strip() or None
        if arguments.get("all") is True:
            if collection is None and not self._full_rebuild_confirmed(ctx):
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output=(
                        "Full-library rebuild not executed. It is a last-resort operation "
                        "and requires a new explicit user instruction such as "
                        "'确认执行全库重建'. Use paper_rag_maintain(action=cleanup) for redundant derived "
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
                mark_indexed(self._store, item["paper_id"], item)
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
        result = await reindex_paper(self._store, self._rag, paper, collection)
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
