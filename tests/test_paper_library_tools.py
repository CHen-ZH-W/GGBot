"""Paper library and retrieval tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ggbot.bus.events import ToolCall
from ggbot.research.papers import Paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.papers.tools import (
    PaperRAGMaintainTool,
    PaperRAGStatusTool,
    PaperReadTool,
    PaperSearchTool,
    create_paper_tools,
)
from ggbot.research.rag.client import RAGClient
from ggbot.tools.base import ToolContext
from ggbot.tools.registry import ToolRegistry


def test_all_paper_tool_schemas_build_with_paper_read_pagination(tmp_path: Path):
    registry = ToolRegistry()
    registry.register_many(
        create_paper_tools(PaperStore(tmp_path), RAGClient(workspace=tmp_path))
    )

    schemas = registry.get_schemas()
    paper_search = next(schema for schema in schemas if schema["name"] == "paper_search")
    paper_read = next(schema for schema in schemas if schema["name"] == "paper_read")
    replace_source = next(
        schema for schema in schemas if schema["name"] == "paper_replace_source"
    )
    assert len(schemas) == 9
    retired = {
        "organization": "lab", "version": "v1", "implementation_status": "prototype",
        "topic_tags": ["agents"], "tech_stack": ["Python"], "source_type": "paper",
        "evidence_type": "theory", "authority_level": "official",
    }
    managed = registry.scoped({"paper_ingest"}, managed=True)
    for key, value in retired.items():
        assert not registry.validate(ToolCall("search", "paper_search", {"query": "topic", key: value}))[0]
        call = ToolCall("import", "paper_ingest", {"title": "topic", key: value})
        assert not registry.validate(call)[0]
        assert not managed.validate(call)[0]
    assert registry.validate(ToolCall("import", "paper_ingest", {"title": "topic", "tags": ["rag"]}))[0]
    maintenance = next(schema for schema in schemas if schema["name"] == "paper_rag_maintain")
    assert maintenance["parameters"]["properties"]["action"]["enum"] == ["cleanup", "reindex"]
    search_top_k = paper_search["parameters"]["properties"]["top_k"]
    page_size = paper_read["parameters"]["properties"]["page_size"]
    query = paper_read["parameters"]["properties"]["query"]
    top_k = paper_read["parameters"]["properties"]["top_k"]
    aspects = paper_read["parameters"]["properties"]["aspects"]
    cursor = paper_read["parameters"]["properties"]["cursor"]
    excluded = paper_read["parameters"]["properties"]["exclude_chunk_ids"]

    assert page_size == {
        "type": "integer",
        "description": (
            "Characters per full-body page when query is omitted "
            "(default 12000, min 100, max 50000). Keep it unchanged across pages."
        ),
        "default": 12000,
        "minimum": 100,
        "maximum": 50000,
    }
    assert "document-scoped RAG" in query["description"]
    assert top_k["default"] == 5
    assert top_k["maximum"] == 8
    assert aspects["maxItems"] == 4
    assert cursor["default"] == 0
    assert excluded["maxItems"] == 64
    assert search_top_k == {
        "type": "integer",
        "description": "Maximum distinct papers (default 5, max 10).",
        "default": 5,
        "minimum": 1,
        "maximum": 10,
    }
    assert replace_source["parameters"]["required"] == ["paper_id"]
    assert "Do not edit papers.jsonl" in replace_source["description"]
    assert maintenance["parameters"]["properties"]["dry_run"]["default"] is True
    assert "Never run a full-library reindex" in maintenance["description"]
    assert maintenance["parameters"]["properties"]["refresh_embeddings"]["default"] is False
    assert "last-resort" in maintenance["description"]


def test_paper_store_hot_reloads_externally_changed_source_path(tmp_path: Path):
    old_source = tmp_path / "old.md"
    new_source = tmp_path / "replacement.pdf"
    old_source.write_text("# Old source", encoding="utf-8")
    new_source.write_bytes(b"%PDF-1.7 replacement")
    store = PaperStore(tmp_path)
    store.add(Paper(
        paper_id="paper-hot-reload",
        title="Hot Reload Paper",
        pdf_path=str(old_source),
    ))

    papers_path = tmp_path / "research" / "papers" / "papers.jsonl"
    record = json.loads(papers_path.read_text(encoding="utf-8"))
    record["pdf_path"] = str(new_source)
    papers_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    refreshed = store.get("paper-hot-reload")
    assert refreshed is not None
    assert refreshed.pdf_path == str(new_source)

    store.update_metadata("paper-hot-reload", tags=["preserved"])
    reloaded = PaperStore(tmp_path).get("paper-hot-reload")
    assert reloaded is not None
    assert reloaded.pdf_path == str(new_source)
    assert reloaded.tags == ["preserved"]


def test_paper_read_returns_source_body_and_character_pages(tmp_path: Path):
    source = tmp_path / "long-paper.md"
    body = "FIRST_MARKER\n" + ("a" * 140) + "\nSECOND_MARKER\n" + ("b" * 140)
    source.write_text(body, encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    paper_store.add(Paper(
        paper_id="paper-page-test",
        title="Paged Paper",
        pdf_path=str(source),
        collection="papers",
    ))
    tool = PaperReadTool(paper_store)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    async def _run():
        first = await tool.execute(
            {"paper_id": "paper-page-test", "page": 1, "page_size": 150},
            ctx,
        )
        second = await tool.execute(
            {"paper_id": "paper-page-test", "page": 2, "page_size": 150},
            ctx,
        )
        invalid = await tool.execute(
            {"paper_id": "paper-page-test", "page": 99, "page_size": 150},
            ctx,
        )
        return first, second, invalid

    first, second, invalid = asyncio.run(_run())

    assert not first.is_error
    assert f"**Source Path**: {source}" in first.output
    assert "**Content Source**: original Markdown file" in first.output
    assert "**Body Page**: 1/3" in first.output
    assert "FIRST_MARKER" in first.output
    assert "SECOND_MARKER" not in first.output
    assert "page=2, page_size=150; do not change page_size" in first.output
    assert not second.is_error
    assert "**Body Page**: 2/3" in second.output
    assert "SECOND_MARKER" in second.output
    assert invalid.is_error
    assert "Valid pages: 1-3" in invalid.output


def test_paper_read_uses_rag_body_and_reports_indexed_source_path(tmp_path: Path):
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    parsed_source = tmp_path / "parsed-source.md"
    parsed_source.write_text(
        "# Indexed body\n\nThe full method and formula are available here.",
        encoding="utf-8",
    )
    paper_store.add(Paper(
        paper_id="rag-body-test",
        title="Indexed Paper",
        pdf_path=str(tmp_path / "missing-original.pdf"),
        collection="papers",
        extra={"parsed_text_path": str(parsed_source)},
    ))
    rag_client = RAGClient(workspace=tmp_path)
    rag_client.store.ingest_text(
        "# Indexed body\n\nThe full method and formula are available here.",
        collection="papers",
        document_id="rag-body-test",
        title="Indexed Paper",
        source_path=str(parsed_source),
    )
    tool = PaperReadTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(tool.execute({"paper_id": "rag-body-test"}, ctx))

    assert not result.is_error
    assert "**Content Source**: parsed text file" in result.output
    assert f"**Indexed Source Path**: {tmp_path / 'parsed-source.md'}" in result.output
    assert "The full method and formula are available here." in result.output


def test_paper_read_rejects_stale_rag_chunks_after_source_path_changes(tmp_path: Path):
    current_source = tmp_path / "current.md"
    indexed_source = tmp_path / "old.md"
    current_source.write_text("# Current\n\nCURRENT_SOURCE_MARKER", encoding="utf-8")
    indexed_source.write_text("# Old\n\nOLD_INDEX_MARKER", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    paper_store.add(Paper(
        paper_id="stale-reader",
        title="Stale Reader",
        pdf_path=str(current_source),
    ))
    rag_client = RAGClient(workspace=tmp_path)
    rag_client.store.ingest_path(
        indexed_source,
        collection="",
        document_id="stale-reader",
        title="Stale Reader",
    )
    tool = PaperReadTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    direct = asyncio.run(tool.execute({"paper_id": "stale-reader"}, ctx))
    queried = asyncio.run(tool.execute(
        {"paper_id": "stale-reader", "query": "marker"},
        ctx,
    ))

    assert not direct.is_error
    assert "CURRENT_SOURCE_MARKER" in direct.output
    assert "OLD_INDEX_MARKER" not in direct.output
    assert queried.is_error
    assert "Paper source is out of sync" in queried.output


def test_paper_read_query_returns_only_document_scoped_relevant_chunks(tmp_path: Path):
    indexed_source = tmp_path / "target.md"
    indexed_source.write_text(
        (
            "# Method\n\nBoundary-aware score refinement uses prototype distance. "
            "The main formula combines local anomaly scores.\n\n"
            "# Unrelated Appendix\n\nThis appendix discusses deployment hardware only."
        ),
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    paper_store.add(Paper(
        paper_id="target-paper",
        title="Target Paper",
        pdf_path=str(tmp_path / "missing-target.pdf"),
        collection="papers",
        extra={"parsed_text_path": str(indexed_source)},
    ))
    rag_client = RAGClient(workspace=tmp_path)
    rag_client.store.ingest_path(
        indexed_source,
        collection="papers",
        document_id="target-paper",
        title="Target Paper",
    )
    rag_client.store.ingest_text(
        "Boundary score formula " * 200,
        collection="papers",
        document_id="competing-paper",
        title="Competing Paper",
    )
    tool = PaperReadTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(tool.execute(
        {
            "paper_id": "target-paper",
            "query": "boundary score formula",
            "top_k": 3,
            "include_neighbors": False,
        },
        ctx,
    ))
    with_neighbors = asyncio.run(tool.execute(
        {
            "paper_id": "target-paper",
            "query": "boundary score formula",
            "top_k": 1,
        },
        ctx,
    ))

    assert not result.is_error
    assert "**Content Source**: document-scoped RAG relevant chunks" in result.output
    assert "Boundary-aware score refinement" in result.output
    assert "deployment hardware" not in result.output
    assert "competing-paper" not in result.output
    assert "**Indexed Source Path**" in result.output
    assert not with_neighbors.is_error
    assert "### Adjacent Context" in with_neighbors.output
    assert "deployment hardware" in with_neighbors.output


def test_paper_read_query_paginates_all_relevant_chunks_without_duplicates(tmp_path: Path):
    class PaginatedPaperRAG:
        def __init__(self):
            self.queries: list[str] = []
            self.results = [
                SimpleNamespace(
                    chunk_id=f"chunk-{index}",
                    document_id="paged-paper",
                    text=f"Evidence block {index}",
                    score=1.0 - index * 0.05,
                    page=None,
                    metadata={
                        "section": f"Section {index}",
                        "citation": f"Paged Paper § Section {index}",
                        "chunk_index": index,
                    },
                    bm25_score=0.5,
                    dense_score=0.5,
                    rrf_score=0.03,
                )
                for index in range(12)
            ]

        async def search(self, **kwargs):
            self.queries.append(kwargs["query"])
            return self.results[:kwargs["top_k"]]

        async def get_document_summary(self, *args, **kwargs):
            return SimpleNamespace(source_path="paged.md", chunk_count=len(self.results))

        async def get_document_chunks(self, *args, **kwargs):
            return []

    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    paper_store.add(Paper(
        paper_id="paged-paper",
        title="Paged Paper",
        collection="papers",
    ))
    rag = PaginatedPaperRAG()
    tool = PaperReadTool(paper_store, rag)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:paged")

    async def _page(cursor: int, excluded: list[str]):
        return await tool.execute(
            {
                "paper_id": "paged-paper",
                "query": "complete comparison",
                "aspects": ["method formulas", "experiments limitations"],
                "top_k": 4,
                "cursor": cursor,
                "exclude_chunk_ids": excluded,
                "include_neighbors": False,
            },
            ctx,
        )

    first = asyncio.run(_page(0, []))
    second = asyncio.run(_page(4, [f"chunk-{index}" for index in range(4)]))
    third = asyncio.run(_page(8, [f"chunk-{index}" for index in range(8)]))

    assert "**Has More**: true" in first.output
    assert "**Indexed Chunks**: 12" in first.output
    assert "**Candidate Chunks**: 12" in first.output
    assert "**Next Cursor**: 4" in first.output
    assert "**Next Cursor**: 8" in second.output
    assert "**Has More**: false" in third.output
    for index, output in enumerate((first.output, second.output, third.output)):
        for chunk_index in range(index * 4, index * 4 + 4):
            assert f"**Chunk ID**: chunk-{chunk_index}" in output
    combined = "\n".join((first.output, second.output, third.output))
    combined_lines = combined.splitlines()
    assert all(
        combined_lines.count(f"**Chunk ID**: chunk-{index}") == 1
        for index in range(12)
    )
    assert set(rag.queries) == {
        "complete comparison",
        "method formulas",
        "experiments limitations",
    }


def test_paper_rag_status_reports_source_totals_and_truncation():
    class _RAG:
        async def stats(self, collection=None):
            return {
                "document_count": 27,
                "chunk_count": 27,
                "embedded_chunk_count": 27,
                "embedding_coverage": 1.0,
                "stale_sources": [
                    {"doc_id": f"paper-{index}", "source_path": f"source-{index}.md"}
                    for index in range(27)
                ],
                "missing_sources": [],
            }

    result = asyncio.run(PaperRAGStatusTool(_RAG()).execute({}, None))

    assert "## Stale Sources (27; path exists, source fingerprint changed)" in result.output
    assert "- ... 7 more not shown" in result.output


def test_paper_rag_status_reports_paper_store_local_rag_source_mismatch(tmp_path: Path):
    current_source = tmp_path / "current.md"
    indexed_source = tmp_path / "indexed.md"
    current_source.write_text("# Current", encoding="utf-8")
    indexed_source.write_text("# Indexed", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    paper_store.add(Paper(
        paper_id="mismatch-paper",
        title="Mismatch Paper",
        pdf_path=str(current_source),
    ))
    rag_client = RAGClient(workspace=tmp_path)
    rag_client.store.ingest_path(
        indexed_source,
        collection="",
        document_id="mismatch-paper",
    )
    tool = PaperRAGStatusTool(rag_client, paper_store)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(tool.execute({}, ctx))

    assert "## Source Mismatches (1; PaperStore and LocalRAG differ)" in result.output
    assert "mismatch-paper" in result.output
    assert str(current_source) in result.output
    assert str(indexed_source) in result.output


def test_paper_rag_status_marks_redundancy_as_non_blocking_maintenance():
    class _RAG:
        async def stats(self, collection=None):
            return {
                "document_count": 2,
                "chunk_count": 4,
                "embedded_chunk_count": 4,
                "embedding_coverage": 1.0,
                "embedding_provider": "static",
                "vector_store_provider": "chroma",
                "retrieval_mode": "hybrid",
                "rerank_method": "none",
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "missing_sources": [],
                "stale_sources": [],
                "vector_store": {
                    "health": {
                        "healthy": True,
                        "collections": [],
                        "redundant_collections": ["ggbot_rag_old", "ggbot_stage_old"],
                    },
                },
            }

    result = asyncio.run(PaperRAGStatusTool(_RAG()).execute({}, None))

    assert "Overall health: healthy" in result.output
    assert "## Maintenance Warnings (2)" in result.output
    assert "Retrieval health is unaffected" in result.output
    assert "use paper_rag_maintain(action=cleanup) instead" in result.output
    assert "full_rebuild_recommended: false" in result.output


def test_paper_rag_reindex_requires_explicit_full_scope_and_reuses_embeddings(tmp_path: Path):
    class _RAG:
        def __init__(self):
            self.calls: list[dict[str, Any]] = []

        async def rebuild_vector_index(self, **kwargs):
            self.calls.append(dict(kwargs))
            return {
                "rebuilt": True,
                "count": 0,
                "indexed": 0,
                "failed": 0,
                "removed_collections": [],
            }

    rag = _RAG()
    tool = PaperRAGMaintainTool(PaperStore(tmp_path), rag)
    blocked = asyncio.run(tool.execute(
        {"action": "reindex", "all": True},
        ToolContext(workspace=tmp_path, mutation_scope="write"),
    ))
    approved = asyncio.run(tool.execute(
        {"action": "reindex", "all": True},
        ToolContext(workspace=tmp_path, mutation_scope="full_rebuild"),
    ))

    assert blocked.is_error is True
    assert "确认执行全库重建" in blocked.output
    assert not approved.is_error
    assert "Embeddings refreshed: no" in approved.output
    assert rag.calls == [{
        "collection": None,
        "refresh_embeddings": False,
        "papers": [],
    }]


def test_paper_rag_cleanup_tool_defaults_to_preview(tmp_path):
    class _RAG:
        def __init__(self):
            self.calls: list[bool] = []

        async def cleanup_redundant_vector_collections(self, *, dry_run=True):
            self.calls.append(dry_run)
            return {
                "planned_collections": ["ggbot_rag_stale"],
                "removed_collections": [],
            }

    rag = _RAG()
    result = asyncio.run(PaperRAGMaintainTool(PaperStore(tmp_path), rag).execute(
        {"action": "cleanup"},
        ToolContext(workspace=Path.cwd(), mutation_scope="write"),
    ))

    assert not result.is_error
    assert "Cleanup Preview" in result.output
    assert "No data was changed" in result.output
    assert rag.calls == [True]


def test_paper_search_returns_one_best_chunk_per_document(tmp_path: Path):
    class DuplicateChunkRAG:
        def __init__(self):
            self.top_k = 0

        async def search(self, **kwargs):
            self.top_k = kwargs["top_k"]
            base = {
                "score": 0.8,
                "page": None,
                "metadata": {},
                "bm25_score": 0.4,
                "dense_score": 0.7,
                "rrf_score": 0.03,
            }
            return [
                SimpleNamespace(
                    **base,
                    chunk_id="a-1",
                    document_id="paper-a",
                    text="best chunk from A",
                ),
                SimpleNamespace(
                    **base,
                    chunk_id="a-2",
                    document_id="paper-a",
                    text="duplicate chunk from A",
                ),
                SimpleNamespace(
                    **base,
                    chunk_id="b-1",
                    document_id="paper-b",
                    text="best chunk from B",
                ),
            ]

    rag = DuplicateChunkRAG()
    tool = PaperSearchTool(PaperStore(tmp_path), rag)
    result = asyncio.run(tool.execute(
        {"query": "point cloud anomaly", "top_k": 2},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))

    assert not result.is_error
    assert rag.top_k == 6
    assert "## 1. paper-a" in result.output
    assert "## 2. paper-b" in result.output
    assert "duplicate chunk from A" not in result.output


def test_paper_search_auto_routes_explicit_and_library_matching_questions(tmp_path: Path):
    paper_store = PaperStore(tmp_path)
    paper_store.add(Paper(
        paper_id="memory-paper",
        title="Memory Layers for Autonomous Agents",
        tags=["Agent Memory", "long-term memory"],
        extra={"keywords": ["context engineering"]},
    ))
    search_tool = PaperSearchTool(paper_store)

    assert search_tool.should_auto_search("论文库中这个方向有哪些代表工作？") is True
    assert search_tool.should_auto_search("Agent Memory 最近有哪些研究进展？") is True
    assert search_tool.should_auto_search("context engineering 有哪些进展？") is True
    assert search_tool.should_auto_search("Memory Layers 这篇论文的方法是什么？") is True
    assert search_tool.should_auto_search("帮我写一个 Python 排序函数") is False
    assert search_tool.should_auto_search("把这篇论文移动到另一个分类") is False

    metadata_result = asyncio.run(search_tool.execute(
        {"query": "Agent Memory 最近有哪些研究进展？"},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:routing"),
    ))
    assert metadata_result.is_error is True
    assert "automatic metadata/BM25 fallback is disabled" in metadata_result.output

    class BrokenRAG:
        async def search(self, **kwargs):
            raise RuntimeError("embedding unavailable")

    failed_rag_result = asyncio.run(PaperSearchTool(paper_store, BrokenRAG()).execute(
        {"query": "Agent Memory 最近有哪些研究进展？"},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:routing"),
    ))
    assert failed_rag_result.is_error is True
    assert "Full-text RAG query failed (RuntimeError: embedding unavailable)" in failed_rag_result.output
    assert "No BM25, local-vector, or metadata fallback was used" in failed_rag_result.output
    assert "Memory Layers for Autonomous Agents" not in failed_rag_result.output

def test_unified_paper_tools_restrict_managed_calls_and_mixed_fields(tmp_path):
    registry = ToolRegistry()
    registry.register_many(create_paper_tools(PaperStore(tmp_path)))
    managed = registry.scoped({"paper_list", "paper_ingest"}, managed=True)
    descriptions = {s["name"]: s["description"] for s in managed.get_schemas()}
    assert "batch" not in descriptions["paper_ingest"]
    schemas = {s["name"]: s["parameters"] for s in managed.get_schemas()}
    assert not {"sources", "pdf_path", "source_path", "image_paths", "temporary_source"}.intersection(
        schemas["paper_ingest"]["properties"],
    )
    assert managed.validate(ToolCall("URL", "paper_ingest", {"source_url": "https://example.test"}))[0]
    assert schemas["paper_list"]["properties"]["scope"]["enum"] == ["collections"]
    batch = {"sources": [{"source_url": "https://example.test/paper"}]}
    assert registry.validate(ToolCall("1", "paper_ingest", batch))[0]
    assert registry.validate(ToolCall("2", "paper_list", {}))[0]
    assert managed.validate(ToolCall("3", "paper_list", {"scope": "collections"}))[0]
    for name, args in [
        ("paper_list", {}), ("paper_list", {"scope": "papers"}),
        ("paper_ingest", batch), ("paper_ingest", {"title": "single", "notify_on_completion": False}),
        ("paper_ingest", {"title": "local", "pdf_path": "test.md", "temporary_source": True}),
    ]:
        call = ToolCall("4", name, args)
        assert not managed.validate(call)[0]
        result = asyncio.run(managed.execute(call, ToolContext(tmp_path, managed_run=True)))
        assert result.is_error
    for name, args in [
        ("paper_list", {"scope": "collections", "tag": "x"}),
        ("paper_ingest", {**batch, "title": "mixed"}),
        ("paper_ingest", {"sources": [{"title": "no source"}]}),
        ("paper_ingest", {"sources": []}),
        ("paper_rag_maintain", {"action": "cleanup", "all": True}),
        ("paper_rag_maintain", {"action": "reindex", "paper_id": "p", "all": True}),
        ("paper_rag_maintain", {"action": "reindex", "all": True, "collection": " "}),
        ("paper_rag_maintain", {"action": "reindex", "all": True, "dry_run": True}),
    ]:
        assert not registry.validate(ToolCall("5", name, args))[0]


def test_index_cleanup_requires_its_own_current_user_approval(tmp_path):
    from unittest.mock import AsyncMock

    rag = AsyncMock()
    rag.cleanup_redundant_vector_collections.return_value = {"removed_collections": ["stale"]}
    registry = ToolRegistry()
    registry.register_many(create_paper_tools(PaperStore(tmp_path), rag))
    call = ToolCall("1", "paper_rag_maintain", {"action": "cleanup", "dry_run": False})
    for text in ("", "确认执行全库重建", "不要执行清理冗余索引", "确认清理冗余索引？"):
        assert asyncio.run(registry.execute(call, ToolContext(tmp_path, request_text=text))).is_error
    rag.cleanup_redundant_vector_collections.assert_not_called()
    result = asyncio.run(registry.execute(call, ToolContext(tmp_path, request_text="确认清理冗余索引")))
    assert not result.is_error
    rag.cleanup_redundant_vector_collections.assert_awaited_once_with(dry_run=False)
    rebuild = ToolCall("2", "paper_rag_maintain", {"action": "reindex", "all": True})
    for text in ("确认清理冗余索引", "确认不要全库重建", "执行全库重建？", "confirm no full rebuild"):
        assert asyncio.run(registry.execute(rebuild, ToolContext(tmp_path, request_text=text))).is_error
    rag.rebuild_vector_index.assert_not_called()
