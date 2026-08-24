"""Tests for ggbot's embedded local RAG."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import ggbot.research.papers.batch as batch_module
import ggbot.research.papers.ingest as ingest_module
from ggbot.bus.events import ChatResponse
from ggbot.research.papers import Paper
from ggbot.research.papers.batch import PaperBatchIngestService
from ggbot.research.papers.ingest import PaperMetadataEnricher, ingest_paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.papers.tools import (
    PaperBatchIngestTool,
    PaperBatchStatusTool,
    PaperCollectionListTool,
    PaperIngestTool,
    PaperRAGCleanupTool,
    PaperRAGReindexTool,
    PaperRAGStatusTool,
    PaperReadTool,
    PaperSearchTool,
    create_paper_tools,
)
from ggbot.research.pdf import extract_pdf
from ggbot.research.rag.client import RAGClient
from ggbot.research.rag.embeddings import EmbeddingProvider
from ggbot.research.rag.local import LocalChunk, LocalRAGStore
from ggbot.research.rag.query import QueryProcessor
from ggbot.research.rag.vector import ChromaVectorIndex, VectorSearchHit
from ggbot.tools.base import ToolContext
from ggbot.tools.registry import ToolRegistry


class StaticChatProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        return ChatResponse(content=self.content)


class SlowTrackingChatProvider:
    def __init__(self, delay: float = 0.02) -> None:
        self.delay = delay
        self.calls = 0
        self.active = 0
        self.max_active = 0

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)
            return ChatResponse(content="{}")
        finally:
            self.active -= 1


class SequenceChatProvider:
    def __init__(self, contents: list[str]) -> None:
        self.contents = contents
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        index = min(len(self.calls) - 1, len(self.contents) - 1)
        return ChatResponse(content=self.contents[index])


def test_local_rag_ingests_and_searches_text_file(tmp_path: Path):
    source = tmp_path / "paper.md"
    source.write_text(
        "# Retrieval Paper\n\n"
        "This paper studies hybrid retrieval with BM25 sparse search and local indexing.",
        encoding="utf-8",
    )
    store = LocalRAGStore(tmp_path, chunk_size=80, chunk_overlap=10)

    doc = store.ingest_path(source, collection="papers", title="Retrieval Paper")
    hits = store.search("hybrid retrieval BM25", collection="papers")
    collections = store.list_collections(include_stats=True)

    assert doc.title == "Retrieval Paper"
    assert hits
    assert hits[0].document_id == doc.doc_id
    assert "hybrid retrieval" in hits[0].text.lower()
    assert collections == [{"name": "papers", "document_count": 1, "chunk_count": store.count_chunks("papers")}]


def test_rag_search_preserves_explicit_empty_collection(tmp_path: Path):
    client = RAGClient(workspace=tmp_path)

    async def _run():
        await client.ingest_text(
            "shared marker from the unclassified document",
            document_id="unclassified",
            collection="",
        )
        await client.ingest_text(
            "shared marker from a classified document",
            document_id="classified",
            collection="papers",
        )
        return await client.search("shared marker", collection="", mode="bm25")

    results = asyncio.run(_run())

    assert [result.document_id for result in results] == ["unclassified"]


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
    cleanup = next(schema for schema in schemas if schema["name"] == "paper_rag_cleanup")
    reindex = next(schema for schema in schemas if schema["name"] == "paper_rag_reindex")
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
    assert cleanup["parameters"]["properties"]["dry_run"]["default"] is True
    assert "Never run a full-library reindex" in cleanup["description"]
    assert reindex["parameters"]["properties"]["refresh_embeddings"]["default"] is False
    assert "last-resort" in reindex["description"]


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


def test_local_rag_remove_document_removes_chunks(tmp_path: Path):
    source = tmp_path / "paper.md"
    source.write_text("# Removable Paper\n\nDelete these chunks.", encoding="utf-8")
    store = LocalRAGStore(tmp_path, chunk_size=40, chunk_overlap=5)
    doc = store.ingest_path(source, collection="papers", title="Removable Paper")

    removed = store.remove_document(doc.doc_id, collection="papers")

    assert removed is True
    assert store.get_document_summary(doc.doc_id, collection="papers") is None
    assert store.get_document_chunks(doc.doc_id, collection="papers") == []


def test_local_rag_remove_document_deletes_owned_images_only(tmp_path: Path):
    image_dir = tmp_path / "research" / "rag" / "images" / "doc-hash"
    image_dir.mkdir(parents=True)
    owned_image = image_dir / "img_1.png"
    owned_image.write_bytes(b"owned")
    external_image = tmp_path / "external.png"
    external_image.write_bytes(b"external")
    store = LocalRAGStore(tmp_path, chunk_size=80, chunk_overlap=10)
    doc = store.ingest_text(
        "Visual context.\n\n[IMAGE: img_1]",
        collection="papers",
        document_id="visual-paper",
        title="Visual Paper",
        metadata={
            "images": [
                {"id": "img_1", "path": str(owned_image)},
                {"id": "external", "path": str(external_image)},
            ]
        },
    )

    removed = store.remove_document(doc.doc_id, collection="papers")

    assert removed is True
    assert not owned_image.exists()
    assert not image_dir.exists()
    assert external_image.exists()


def test_local_rag_preserves_section_metadata_and_citation(tmp_path: Path):
    source = tmp_path / "sectioned-paper.md"
    source.write_text(
        "# Sectioned Paper\n\n"
        "This introduction frames the retrieval problem.\n\n"
        "## Method\n\n"
        "Hybrid retrieval combines BM25 and dense semantic search for reranking.",
        encoding="utf-8",
    )
    store = LocalRAGStore(tmp_path, chunk_size=180, chunk_overlap=20)

    doc = store.ingest_path(
        source,
        collection="papers",
        document_id="paper-1",
        title="Sectioned Paper",
    )
    chunks = store.get_document_chunks(doc.doc_id, collection="papers")
    method_chunk = next(chunk for chunk in chunks if "Hybrid retrieval" in chunk.text)

    assert method_chunk.metadata["section"] == "Method"
    assert method_chunk.metadata["section_path"] == ["Sectioned Paper", "Method"]
    assert method_chunk.metadata["citation"].startswith("Sectioned Paper § Method [chunk ")


def test_local_rag_updates_collection_and_tags(tmp_path: Path):
    store = LocalRAGStore(tmp_path)
    doc = store.ingest_text(
        "Metadata should stay aligned between papers and retrieval chunks.",
        document_id="paper-1",
        collection="inbox",
        metadata={"tags": ["old"], "year": 2024},
    )

    updated = store.update_document_metadata(
        doc.doc_id,
        collection="reviewed",
        metadata={"tags": ["rag", "agents"], "year": None},
    )

    assert updated is True
    assert store.get_document_summary(doc.doc_id, collection="inbox") is None
    summary = store.get_document_summary(doc.doc_id, collection="reviewed")
    assert summary is not None
    assert summary.metadata["tags"] == ["rag", "agents"]
    assert "year" not in summary.metadata
    chunks = store.get_document_chunks(doc.doc_id, collection="reviewed")
    assert chunks
    assert all(chunk.collection == "reviewed" for chunk in chunks)
    assert all(chunk.metadata["tags"] == ["rag", "agents"] for chunk in chunks)
    assert all("year" not in chunk.metadata for chunk in chunks)


def test_rag_client_summary_uses_local_chunks(tmp_path: Path):
    client = RAGClient(workspace=tmp_path)

    async def _run():
        doc = await client.ingest_text(
            "Agent memory and retrieval augmented generation belong together.",
            collection="notes",
            document_id="paper-1",
            title="Agent RAG",
        )
        summary = await client.get_document_summary(doc.doc_id, collection="notes")
        hits = await client.search("retrieval generation", collection="notes")
        return summary, hits

    summary, hits = asyncio.run(_run())

    assert summary is not None
    assert summary.doc_id == "paper-1"
    assert summary.chunk_count == 1
    assert hits[0].document_id == "paper-1"


def test_query_processor_extracts_filters_and_keywords():
    processed = QueryProcessor().process("collection:papers tag:rag,agent 如何配置 hybrid RAG?")

    assert processed.search_query == "如何配置 hybrid RAG?"
    assert processed.filters == {"collection": "papers", "tags": ["rag", "agent"]}
    assert "hybrid" in processed.keywords
    assert "RAG" in processed.keywords


def test_query_processor_extracts_evidence_chain_filters():
    processed = QueryProcessor().process(
        "source_type:company_blog evidence:production topic:serving,latency tech:vllm rerank latency"
    )

    assert processed.search_query == "rerank latency"
    assert processed.filters["source_type"] == "company_blog"
    assert processed.filters["evidence_type"] == "production"
    assert processed.filters["topic_tags"] == ["serving", "latency"]
    assert processed.filters["tech_stack"] == ["vllm"]


def test_rag_client_applies_query_filters_and_explains_search(tmp_path: Path):
    client = RAGClient(workspace=tmp_path)

    async def _run():
        await client.ingest_text(
            "Hybrid retrieval combines BM25 and dense semantic search.",
            document_id="paper-1",
            collection="papers",
            metadata={"tags": ["rag"]},
        )
        await client.ingest_text(
            "Agent planning belongs in another collection.",
            document_id="paper-2",
            collection="agents",
            metadata={"tags": ["planning"]},
        )
        hits = await client.search("collection:papers tag:rag semantic search", top_k=5)
        explanation = await client.explain_search("collection:papers semantic search", top_k=5)
        return hits, explanation

    hits, explanation = asyncio.run(_run())

    assert [hit.document_id for hit in hits] == ["paper-1"]
    assert explanation["query"]["filters"]["collection"] == "papers"
    assert explanation["retrieval"]["mode"] == "hybrid"


def test_rag_client_filters_evidence_metadata(tmp_path: Path):
    client = RAGClient(workspace=tmp_path)

    async def _run():
        await client.ingest_text(
            "Production rollout notes discuss reranking latency and cache behavior.",
            document_id="company-note",
            collection="evidence",
            metadata={
                "source_type": "company_blog",
                "evidence_type": "production",
                "authority_level": "official",
                "topic_tags": ["latency", "serving"],
                "tech_stack": ["vllm"],
            },
        )
        await client.ingest_text(
            "A paper studies reranking quality with controlled benchmarks.",
            document_id="paper-note",
            collection="evidence",
            metadata={
                "source_type": "paper",
                "evidence_type": "theory",
                "authority_level": "peer_reviewed",
                "topic_tags": ["rerank"],
                "tech_stack": ["bert"],
            },
        )
        hits = await client.search(
            "reranking latency",
            collection="evidence",
            filters={"source_type": "company_blog", "topic_tags": ["latency"]},
        )
        inline_hits = await client.search(
            "source_type:paper evidence:theory reranking",
            collection="evidence",
        )
        return hits, inline_hits

    hits, inline_hits = asyncio.run(_run())

    assert [hit.document_id for hit in hits] == ["company-note"]
    assert [hit.document_id for hit in inline_hits] == ["paper-note"]


def test_rag_stats_reindex_and_evaluate(tmp_path: Path):
    source = tmp_path / "source.md"
    source.write_text(
        "# Source\n\nInitial text about sparse BM25 retrieval.",
        encoding="utf-8",
    )
    client = RAGClient(workspace=tmp_path)

    async def _run():
        doc = await client.ingest_path(source, collection="papers", document_id="paper-1")
        source.write_text(
            "# Source\n\nUpdated text about sparse BM25 retrieval and dense vectors.",
            encoding="utf-8",
        )
        stale = await client.stats(collection="papers")
        reindexed = await client.reindex_document(doc.doc_id, collection="papers")
        fresh = await client.stats(collection="papers")
        report = await client.evaluate(
            [{"query": "dense vectors", "expected_document_ids": ["paper-1"]}],
            collection="papers",
        )
        return stale, reindexed, fresh, report

    stale, reindexed, fresh, report = asyncio.run(_run())

    assert stale["stale_sources"] == [{"doc_id": "paper-1", "source_path": str(source)}]
    assert reindexed["indexed"] is True
    assert reindexed["chunk_count"] >= 1
    assert fresh["stale_sources"] == []
    assert report["query_count"] == 1
    assert report["recall_at_k"] == 1.0
    assert fresh["chunk_size"] == 1000
    assert fresh["chunk_overlap"] == 200


def test_rag_stats_ignores_text_boundary_whitespace(tmp_path: Path):
    source = tmp_path / "source.md"
    source.write_text("# Source\n\nStable text.\n", encoding="utf-8")
    store = LocalRAGStore(tmp_path)

    document = store.ingest_path(source, document_id="paper-1")
    source.write_text("\n# Source\n\nStable text.\n\n", encoding="utf-8")
    reloaded = LocalRAGStore(tmp_path)

    assert document.source_hash
    assert reloaded.stats()["stale_sources"] == []


def test_rag_stats_supports_legacy_text_record_without_source_hash(tmp_path: Path):
    source = tmp_path / "source.md"
    source.write_text("# Source\n\nStable text.\n", encoding="utf-8")
    store = LocalRAGStore(tmp_path)
    store.ingest_path(source, document_id="paper-1")
    documents_path = tmp_path / "research" / "rag" / "documents.jsonl"
    record = json.loads(documents_path.read_text(encoding="utf-8"))
    record.pop("source_hash")
    documents_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    legacy_store = LocalRAGStore(tmp_path)

    assert legacy_store.stats()["stale_sources"] == []


def test_rag_stats_tracks_source_separately_from_appended_text(tmp_path: Path):
    source = tmp_path / "source.md"
    source.write_text("# Source\n\nStable text.\n", encoding="utf-8")
    store = LocalRAGStore(tmp_path)

    document = store.ingest_path(
        source,
        document_id="paper-1",
        appended_text="<image_captions>described figure</image_captions>",
    )

    assert document.source_hash != document.content_hash
    assert store.stats()["stale_sources"] == []

    source.write_text("# Source\n\nChanged text.\n", encoding="utf-8")
    assert store.stats()["stale_sources"] == [
        {"doc_id": "paper-1", "source_path": str(source)}
    ]


def test_rag_stats_uses_pdf_binary_hash_not_extraction_output(
    tmp_path: Path,
    monkeypatch,
):
    source = tmp_path / "source.pdf"
    source.write_bytes(b"stable pdf bytes")
    store = LocalRAGStore(tmp_path)
    extracted_text = ["First extraction output"]

    def _extract(path: Path):
        return extracted_text[0], {
            "doc_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
            "pdf_extraction_backend": "test",
        }

    monkeypatch.setattr(store, "_extract_source", _extract)
    document = store.ingest_path(
        source,
        document_id="paper-1",
        appended_text="<image_captions>described figure</image_captions>",
    )

    extracted_text[0] = "Different extraction output from the same PDF"
    assert document.source_hash == document.metadata["doc_hash"]
    assert store.stats()["stale_sources"] == []

    source.write_bytes(b"changed pdf bytes")
    assert store.stats()["stale_sources"] == [
        {"doc_id": "paper-1", "source_path": str(source)}
    ]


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
    assert "use paper_rag_cleanup instead" in result.output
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
    tool = PaperRAGReindexTool(PaperStore(tmp_path), rag)
    blocked = asyncio.run(tool.execute(
        {"all": True},
        ToolContext(workspace=tmp_path, mutation_scope="write"),
    ))
    approved = asyncio.run(tool.execute(
        {"all": True},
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


def test_paper_rag_cleanup_tool_defaults_to_preview():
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
    result = asyncio.run(PaperRAGCleanupTool(rag).execute(
        {},
        ToolContext(workspace=Path.cwd(), mutation_scope="write"),
    ))

    assert not result.is_error
    assert "Cleanup Preview" in result.output
    assert "No data was changed" in result.output
    assert rag.calls == [True]


def test_paper_ingest_indexes_local_file_for_paper_search(tmp_path: Path):
    source = tmp_path / "rag-note.md"
    source.write_text(
        "Local RAG should work without MCP or any external retrieval server.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    search_tool = PaperSearchTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    async def _run():
        ingest_result = await ingest_tool.execute(
            {
                "title": "Standalone RAG",
                "authors": ["GG Bot"],
                "pdf_path": str(source),
                "collection": "papers",
                "tags": ["rag"],
            },
            ctx,
        )
        search_result = await search_tool.execute(
            {"query": "external retrieval server", "collection": "papers"},
            ctx,
        )
        return ingest_result, search_result

    ingest_result, search_result = asyncio.run(_run())

    assert not ingest_result.is_error
    assert "RAG indexed:" in ingest_result.output
    assert not search_result.is_error
    assert "Paper Search Results" in search_result.output
    assert "external retrieval server" in search_result.output
    assert "BM25=" in search_result.output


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
        extra={"topic_tags": ["memory architecture"]},
    ))
    search_tool = PaperSearchTool(paper_store)

    assert search_tool.should_auto_search("论文库中这个方向有哪些代表工作？") is True
    assert search_tool.should_auto_search("Agent Memory 最近有哪些研究进展？") is True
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


def test_paper_ingest_uses_only_existing_collection_ids(tmp_path: Path):
    classified_source = tmp_path / "classified.md"
    unclassified_source = tmp_path / "unclassified.md"
    classified_source.write_text("# Classified\n\nAgent systems.", encoding="utf-8")
    unclassified_source.write_text("# Unclassified\n\nNo clear category.", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    existing = paper_store.create_collection("Agents")
    list_tool = PaperCollectionListTool(paper_store)
    ingest_tool = PaperIngestTool(paper_store)
    ingest_properties = ingest_tool.parameters["properties"]
    assert "collection_id" in ingest_properties
    assert "collection" not in ingest_properties
    ctx = ToolContext(workspace=tmp_path)

    async def _run():
        listed = await list_tool.execute({}, ctx)
        rejected = await ingest_tool.execute(
            {
                "title": "Should not create a directory",
                "pdf_path": str(classified_source),
                "collection": "Invented by the model",
            },
            ctx,
        )
        classified = await ingest_tool.execute(
            {
                "title": "Existing collection match",
                "pdf_path": str(classified_source),
                "collection_id": existing["collection_id"],
            },
            ctx,
        )
        unclassified = await ingest_tool.execute(
            {
                "title": "No existing collection match",
                "pdf_path": str(unclassified_source),
            },
            ctx,
        )
        return listed, rejected, classified, unclassified

    listed, rejected, classified, unclassified = asyncio.run(_run())

    assert existing["collection_id"] in listed.output
    assert rejected.is_error
    assert "choose an existing collection_id or leave it empty" in rejected.output
    assert not classified.is_error
    assert not unclassified.is_error
    assert [item["path"] for item in paper_store.list_collections()] == ["Agents"]
    papers = {paper.title: paper for paper in paper_store.list()}
    assert papers["Existing collection match"].collection_id == existing["collection_id"]
    assert papers["No existing collection match"].collection_id == ""


def test_paper_batch_ingest_tool_returns_compact_batch_summary(tmp_path: Path):
    source_one = tmp_path / "first.md"
    source_two = tmp_path / "second.md"
    source_one.write_text("# First Batch Tool Paper\n\nBatch import retrieval text.", encoding="utf-8")
    source_two.write_text("# Second Batch Tool Paper\n\nBatch import memory text.", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    batch_collection = paper_store.create_collection("batch-tools")
    rag_client = RAGClient(workspace=tmp_path)
    completions: list[dict[str, Any]] = []

    async def on_completion(job: dict[str, Any]) -> bool:
        completions.append(job)
        return True

    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=rag_client,
        completion_callback=on_completion,
    )
    ingest_tool = PaperBatchIngestTool(paper_store, rag_client, batch_service=batch_service)
    status_tool = PaperBatchStatusTool(paper_store, rag_client, batch_service=batch_service)
    batch_properties = ingest_tool.parameters["properties"]
    assert "collection" not in batch_properties
    assert "collection_id" not in batch_properties
    assert "tags" not in batch_properties
    assert "collection_id" in batch_properties["sources"]["items"]["properties"]

    async def _run():
        ctx = ToolContext(
            workspace=tmp_path,
            channel="webui",
            session_key="webui:batch-chat",
        )
        rejected = await ingest_tool.execute(
            {
                "sources": [{"source_path": str(source_one)}],
                "collection_id": batch_collection["collection_id"],
            },
            ctx,
        )
        rejected_tags = await ingest_tool.execute(
            {
                "sources": [
                    {
                        "source_path": str(source_one),
                        "title": "First Batch Tool Paper",
                        "collection_id": batch_collection["collection_id"],
                    },
                    {
                        "source_path": str(source_two),
                        "title": "Second Batch Tool Paper",
                        "collection_id": batch_collection["collection_id"],
                    },
                ],
                "tags": ["batch"],
            },
            ctx,
        )
        result = await ingest_tool.execute(
            {
                "sources": [
                    {
                        "source_path": str(source_one),
                        "title": "First Batch Tool Paper",
                        "collection_id": batch_collection["collection_id"],
                    },
                    {
                        "source_path": str(source_two),
                        "title": "Second Batch Tool Paper",
                        "collection_id": batch_collection["collection_id"],
                    },
                ],
                "metadata_model": False,
            },
            ctx,
        )
        batch_id = result.output.split("Batch ID: ", 1)[1].split(".", 1)[0]
        status = None
        for _ in range(30):
            status = await status_tool.execute({"batch_id": batch_id}, ctx)
            if "completed" in status.output:
                break
            await asyncio.sleep(0.02)
        await batch_service.run_batch(batch_id)
        return rejected, rejected_tags, result, status

    rejected, rejected_tags, result, status = asyncio.run(_run())

    assert rejected.is_error
    assert "Batch-level collection binding is not supported" in rejected.output
    assert rejected_tags.is_error
    assert "each paper must be classified from its own content" in rejected_tags.output
    assert not result.is_error
    assert "Paper batch queued: 2 item(s)." in result.output
    assert "continuing in the background" in result.output
    assert "completion summary will be posted here automatically" in result.output
    assert "First Batch Tool Paper" not in result.output
    assert status is not None
    assert "imported=2" in status.output
    assert paper_store.count() == 2
    assert len(completions) == 1
    assert completions[0]["origin"] == {
        "session_key": "webui:batch-chat",
        "channel": "webui",
    }
    public_job = batch_service.get_status(completions[0]["batch_id"])
    assert public_job is not None
    assert "origin" not in public_job


def test_paper_batch_ingest_accepts_html_article_urls(tmp_path: Path, monkeypatch):
    html_by_url = {
        "https://example.com/engineering/one": (
            "<html><head><title>First HTML Article</title></head><body>"
            "<article><h1>First HTML Article</h1><p>Agent batch import text.</p></article>"
            "</body></html>"
        ),
        "https://example.com/engineering/two": (
            "<html><head><title>Second HTML Article</title></head><body>"
            "<article><h1>Second HTML Article</h1><p>Watcher monitor import text.</p></article>"
            "</body></html>"
        ),
    }

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=html_by_url[url],
                request=httpx.Request("GET", url),
            )

        async def send(self, request: httpx.Request) -> httpx.Response:
            return await self.get(str(request.url))

    monkeypatch.setattr(ingest_module, "_is_blocked_host", lambda url: False)
    monkeypatch.setattr(ingest_module.httpx, "AsyncClient", FakeAsyncClient)

    paper_store = PaperStore(tmp_path)
    html_collection = paper_store.create_collection("html-batch")
    rag_client = RAGClient(workspace=tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=rag_client,
    )
    ingest_tool = PaperBatchIngestTool(paper_store, rag_client, batch_service=batch_service)
    status_tool = PaperBatchStatusTool(paper_store, rag_client, batch_service=batch_service)

    async def _run():
        ctx = ToolContext(workspace=tmp_path)
        result = await ingest_tool.execute(
            {
                "sources": [
                    {
                        "source_url": "https://example.com/engineering/one",
                        "collection_id": html_collection["collection_id"],
                    },
                    {
                        "source_url": "https://example.com/engineering/two",
                        "collection_id": html_collection["collection_id"],
                    },
                ],
                "metadata_model": False,
            },
            ctx,
        )
        batch_id = result.output.split("Batch ID: ", 1)[1].split(".", 1)[0]
        status = None
        for _ in range(30):
            status = await status_tool.execute({"batch_id": batch_id}, ctx)
            if "completed" in status.output:
                break
            await asyncio.sleep(0.02)
        return result, status

    result, status = asyncio.run(_run())
    papers = paper_store.list(collection="html-batch")

    assert not result.is_error
    assert status is not None
    assert "completed" in status.output
    assert "imported=2" in status.output
    assert "failed=0" in status.output
    assert {paper.title for paper in papers} == {"First HTML Article", "Second HTML Article"}
    assert all(Path(paper.pdf_path).suffix == ".md" for paper in papers)
    assert any(
        "Agent batch import text" in Path(paper.pdf_path).read_text(encoding="utf-8")
        for paper in papers
    )


def test_download_paper_source_retries_transient_proxy_connection_failure(
    tmp_path: Path,
    monkeypatch,
):
    url = "https://example.com/engineering/transient"
    calls = 0

    class FlakyAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FlakyAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, request_url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            nonlocal calls
            calls += 1
            request = httpx.Request("GET", request_url)
            if calls < 3:
                raise httpx.ConnectError("", request=request)
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<html><head><title>Recovered Article</title></head>"
                "<body><article><h1>Recovered Article</h1><p>Body.</p></article></body></html>",
                request=request,
            )

        async def send(self, request: httpx.Request) -> httpx.Response:
            raise AssertionError("redirect not expected")

    monkeypatch.setattr(ingest_module, "_is_blocked_host", lambda request_url: False)
    monkeypatch.setattr(ingest_module, "_PAPER_DOWNLOAD_RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setattr(ingest_module.httpx, "AsyncClient", FlakyAsyncClient)

    downloaded = asyncio.run(ingest_module.download_paper_source(url, tmp_path))

    assert calls == 3
    assert downloaded.suffix == ".md"
    assert "# Recovered Article" in downloaded.read_text(encoding="utf-8")


def test_download_paper_source_reports_empty_proxy_connection_error(
    tmp_path: Path,
    monkeypatch,
):
    url = "https://example.com/engineering/unreachable"
    calls = 0

    class FailingAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FailingAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, request_url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ConnectError("", request=httpx.Request("GET", request_url))

        async def send(self, request: httpx.Request) -> httpx.Response:
            raise AssertionError("redirect not expected")

    monkeypatch.setattr(ingest_module, "_is_blocked_host", lambda request_url: False)
    monkeypatch.setattr(ingest_module, "_PAPER_DOWNLOAD_RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setattr(ingest_module.httpx, "AsyncClient", FailingAsyncClient)

    with pytest.raises(ingest_module.PaperSourceDownloadError) as error:
        asyncio.run(ingest_module.download_paper_source(url, tmp_path))

    assert calls == 3
    assert url in str(error.value)
    assert "ConnectError" in str(error.value)
    assert "HTTPS proxy" in str(error.value)


def test_html_article_conversion_preserves_markdown_structure():
    converted = ingest_module._html_to_markdown_document(
        """
        <html>
          <head><title>Structured Agent Article</title></head>
          <body>
            <nav>Home Pricing Sign in</nav>
            <main>
              <section><p>Published Mar 25, 2026</p></section>
              <article>
                <header>
                  <h1>Structured Agent Article</h1>
                  <p>By Ada Example</p>
                </header>
                <p>An <strong>important</strong> result with
                  <a href="/research/result">supporting evidence</a>.</p>
                <h2><div>Key findings</div></h2>
                <ul><li>Preserves lists</li><li>Keeps structure</li></ul>
                <blockquote><p>Readable imports matter.</p></blockquote>
                <pre><code class="language-python">print("hello")
print("world")</code></pre>
                <figure>
                  <img src="/images/chart.png" alt="Evaluation chart">
                  <figcaption>Evaluation results</figcaption>
                </figure>
                <table>
                  <thead><tr><th>Mode</th><th>Score</th></tr></thead>
                  <tbody><tr><td>Auto</td><td>92</td></tr></tbody>
                </table>
              </article>
            </main>
            <aside class="related">Related posts</aside>
            <footer>Copyright</footer>
          </body>
        </html>
        """,
        source_url="https://example.com/engineering/structured",
    )

    assert converted.count("# Structured Agent Article") == 1
    assert (
        "Source: [https://example.com/engineering/structured]"
        "(https://example.com/engineering/structured)"
    ) in converted
    assert "An **important** result with [supporting evidence]" in converted
    assert "(https://example.com/research/result)" in converted
    assert "Published Mar 25, 2026" in converted
    assert "## Key findings" in converted
    assert "- Preserves lists\n- Keeps structure" in converted
    assert "> Readable imports matter." in converted
    assert '```python\nprint("hello")\nprint("world")\n```' in converted
    assert "![Evaluation chart](https://example.com/images/chart.png)" in converted
    assert "*Evaluation results*" in converted
    assert "| Mode | Score |" in converted
    assert "| Auto | 92 |" in converted
    assert "Home Pricing Sign in" not in converted
    assert "Related posts" not in converted
    assert "Copyright" not in converted


def test_paper_batch_limits_metadata_model_concurrency(tmp_path: Path):
    sources = []
    for index in range(3):
        source = tmp_path / f"metadata-limited-{index}.md"
        source.write_text(f"# Metadata Limited {index}\n\nBatch metadata test.", encoding="utf-8")
        sources.append({"source_path": str(source), "title": f"Metadata Limited {index}"})
    provider = SlowTrackingChatProvider()
    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
        metadata_enricher=PaperMetadataEnricher(provider),
        prepare_concurrency=3,
        metadata_concurrency=1,
        index_concurrency=1,
    )

    async def _run():
        job = batch_service.create_batch(
            sources,
            options={"metadata_model": True, "index_rag": False},
            start=False,
        )
        return await batch_service.run_batch(job["batch_id"])

    result = asyncio.run(_run())

    assert result is not None
    assert result["status"] == "completed"
    assert paper_store.count() == 3
    assert provider.calls == 3
    assert provider.max_active == 1


def test_paper_batch_derives_tags_independently_from_each_item_content(tmp_path: Path):
    retrieval_source = tmp_path / "retrieval.md"
    watcher_source = tmp_path / "watcher.md"
    retrieval_source.write_text(
        "# Retrieval Routes\n\nBM25 hybrid retrieval and reranking evaluation.",
        encoding="utf-8",
    )
    watcher_source.write_text(
        "# Watcher Scheduling\n\nCron monitoring, missed-run recovery, and durable reports.",
        encoding="utf-8",
    )

    class ContentAwareMetadataProvider:
        async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
            item_input = messages[-1].content
            tags = (
                ["hybrid-retrieval", "reranking"]
                if "BM25 hybrid retrieval" in item_input
                else ["cron-monitoring", "run-recovery"]
            )
            return ChatResponse(
                content=json.dumps(
                    {
                        "title": "",
                        "authors": [],
                        "venue": "",
                        "year": None,
                        "arxiv_id": "",
                        "doi": "",
                        "tags": tags,
                        "source_type": "paper",
                        "evidence_type": "",
                        "authority_level": "unknown",
                        "organization": "",
                        "version": "",
                        "published_at": "",
                        "implementation_status": "",
                        "topic_tags": [],
                        "tech_stack": [],
                    }
                )
            )

    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
        metadata_enricher=PaperMetadataEnricher(ContentAwareMetadataProvider()),
        metadata_concurrency=1,
    )

    async def run() -> None:
        job = batch_service.create_batch(
            [
                {"source_path": str(retrieval_source)},
                {"source_path": str(watcher_source)},
            ],
            options={"metadata_model": True, "index_rag": False},
            start=False,
        )
        result = await batch_service.run_batch(job["batch_id"])
        assert result is not None
        assert result["status"] == "completed"

    asyncio.run(run())

    tags_by_title = {paper.title: paper.tags for paper in paper_store.list()}
    assert tags_by_title == {
        "Retrieval Routes": ["hybrid-retrieval", "reranking"],
        "Watcher Scheduling": ["cron-monitoring", "run-recovery"],
    }


def test_paper_batch_retries_transient_item_failure(tmp_path: Path, monkeypatch):
    source = tmp_path / "transient.md"
    source.write_text("# Transient Batch Paper\n\nRetry the shared ingest path.", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
    )
    real_ingest = batch_module.ingest_paper
    calls = 0

    async def flaky_ingest(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary source read failure")
        return await real_ingest(**kwargs)

    monkeypatch.setattr(batch_module, "ingest_paper", flaky_ingest)

    async def _run():
        job = batch_service.create_batch(
            [{"source_path": str(source), "source_filename": source.name}],
            options={"metadata_model": False, "index_rag": False},
            start=False,
        )
        return await batch_service.run_batch(job["batch_id"])

    result = asyncio.run(_run())

    assert result is not None
    assert result["status"] == "completed"
    assert result["summary"]["imported"] == 1
    assert result["items"][0]["attempts"] == 2
    assert calls == 2


def test_paper_batch_keeps_import_when_metadata_json_is_unusable(tmp_path: Path):
    source = tmp_path / "metadata-json-fallback.md"
    source.write_text(
        "# Metadata JSON Fallback\n\nThe deterministic parser remains available.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    provider = StaticChatProvider("this is not JSON")
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
        metadata_enricher=PaperMetadataEnricher(provider),
    )

    async def _run():
        job = batch_service.create_batch(
            [{"source_path": str(source), "source_filename": source.name}],
            options={"metadata_model": True, "index_rag": False},
            start=False,
        )
        return await batch_service.run_batch(job["batch_id"])

    result = asyncio.run(_run())
    paper = paper_store.list()[0]

    assert result is not None
    assert result["status"] == "completed"
    assert result["summary"]["imported"] == 1
    assert paper.title == "Metadata JSON Fallback"
    assert paper.extra["metadata_parse_method"] == "heuristic"
    assert paper.extra["metadata_model_error"] == (
        "metadata model returned unusable structured output after one repair"
    )
    assert len(provider.calls) == 2


def test_paper_batch_status_exposes_failed_source_and_error(tmp_path: Path):
    missing = tmp_path / "missing-paper.pdf"
    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
    )
    status_tool = PaperBatchStatusTool(
        paper_store,
        batch_service=batch_service,
    )

    async def _run():
        job = batch_service.create_batch(
            [{"source_path": str(missing), "source_filename": missing.name}],
            options={"metadata_model": False, "index_rag": False},
            start=False,
        )
        await batch_service.run_batch(job["batch_id"])
        return await status_tool.execute(
            {"batch_id": job["batch_id"]},
            ToolContext(workspace=tmp_path),
        )

    status = asyncio.run(_run())

    assert "failed=1" in status.output
    assert "missing-paper.pdf" in status.output
    assert "Paper file not found" in status.output
    assert "alternate URL" in status.output


def test_paper_batch_status_preserves_empty_exception_type(tmp_path: Path, monkeypatch):
    url = "https://example.com/engineering/unreachable"
    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
    )
    status_tool = PaperBatchStatusTool(
        paper_store,
        batch_service=batch_service,
    )

    async def failing_ingest(**kwargs):
        raise httpx.ConnectError("", request=httpx.Request("GET", url))

    monkeypatch.setattr(batch_module, "ingest_paper", failing_ingest)
    monkeypatch.setattr(batch_module, "_BATCH_ITEM_RETRY_DELAY_SECONDS", 0.0)

    async def _run():
        job = batch_service.create_batch(
            [{"source_url": url}],
            options={"metadata_model": False, "index_rag": False},
            start=False,
        )
        result = await batch_service.run_batch(job["batch_id"])
        status = await status_tool.execute(
            {"batch_id": job["batch_id"]},
            ToolContext(workspace=tmp_path),
        )
        return result, status

    result, status = asyncio.run(_run())

    assert result is not None
    assert result["items"][0]["attempts"] == 2
    assert result["items"][0]["error"] == "ConnectError"
    assert url in status.output
    assert "ConnectError" in status.output
    assert "unknown error" not in status.output


def test_paper_ingest_records_evidence_metadata_for_filtered_search(tmp_path: Path):
    source = tmp_path / "company-blog.md"
    source.write_text(
        "# Production RAG\n\nOfficial deployment notes mention reranking latency budgets.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("reports")
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    search_tool = PaperSearchTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    async def _run():
        ingest_result = await ingest_tool.execute(
            {
                "title": "Production RAG Notes",
                "pdf_path": str(source),
                "collection": "reports",
                "source_type": "company_blog",
                "evidence_type": "production",
                "authority_level": "official",
                "organization": "Example AI",
                "topic_tags": ["latency"],
                "tech_stack": ["vllm"],
            },
            ctx,
        )
        search_result = await search_tool.execute(
            {
                "query": "reranking latency",
                "collection": "reports",
                "source_type": "company_blog",
                "evidence_type": "production",
                "topic_tags": ["latency"],
            },
            ctx,
        )
        return ingest_result, search_result

    ingest_result, search_result = asyncio.run(_run())
    paper = paper_store.list()[0]
    chunks = rag_client.store.get_document_chunks(paper.paper_id, collection=paper.collection)

    assert not ingest_result.is_error
    assert paper.extra["source_type"] == "company_blog"
    assert paper.extra["evidence_type"] == "production"
    assert paper.extra["authority_level"] == "official"
    assert chunks[0].metadata["source_type"] == "company_blog"
    assert not search_result.is_error
    assert "Paper Search Results" in search_result.output
    assert "**Citation**:" in search_result.output
    assert "source=company_blog" in search_result.output
    assert "role=production" in search_result.output
    assert "**Technical Layer**:" in search_result.output
    assert "topics=latency" in search_result.output
    assert "tech=vllm" in search_result.output


def test_paper_ingest_uses_source_url_for_low_risk_metadata_without_rule_tags(tmp_path: Path):
    source = tmp_path / "vllm-serving-report.md"
    source.write_text(
        "# vLLM Serving Report\n\n"
        "Production deployment notes discuss vLLM reranking latency, "
        "Kubernetes, and cache behavior.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("reports")
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    async def _run():
        return await ingest_tool.execute(
            {
                "title": "vLLM Serving Report",
                "pdf_path": str(source),
                "source_url": "https://engineering.fb.com/2024/05/01/ai-research/vllm-serving.md",
                "collection": "reports",
            },
            ctx,
        )

    result = asyncio.run(_run())
    paper = paper_store.list()[0]
    chunks = rag_client.store.get_document_chunks(paper.paper_id, collection=paper.collection)

    assert not result.is_error
    assert paper.extra["source_type"] == "company_blog"
    assert paper.extra["evidence_type"] == ""
    assert paper.extra["authority_level"] == ""
    assert paper.extra["organization"] == "Meta Engineering"
    assert paper.extra["published_at"] == "2024-05-01"
    assert paper.extra["implementation_status"] == ""
    assert paper.extra["tech_stack"] == []
    assert paper.extra["topic_tags"] == []
    assert paper.tags == []
    assert chunks[0].metadata["source_type"] == "company_blog"
    assert chunks[0].metadata["tags"] == paper.tags


def test_paper_ingest_uses_metadata_model_for_generated_fields(tmp_path: Path):
    source = tmp_path / "raw-library-item.md"
    source.write_text(
        "# Raw Library Item\n\n"
        "DeltaGraph is evaluated on multi-hop scientific QA and reports calibrated citations.",
        encoding="utf-8",
    )
    provider = StaticChatProvider(
        '{"title":"DeltaGraph: Calibrated Citation Planning",'
        '"authors":["Mira Chen","Noah Patel"],'
        '"venue":"ExampleConf",'
        '"year":2026,'
        '"tags":["citation-planning","scientific-qa","calibration"],'
        '"source_type":"paper",'
        '"evidence_type":"benchmark",'
        '"authority_level":"peer_reviewed",'
        '"topic_tags":["citation-planning","evaluation"],'
        '"tech_stack":["DeltaGraph"]}'
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(
        paper_store,
        rag_client,
        metadata_enricher=PaperMetadataEnricher(provider),
    )
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "papers"},
        ctx,
    ))
    paper = paper_store.list()[0]
    chunks = rag_client.store.get_document_chunks(paper.paper_id, collection=paper.collection)

    assert not result.is_error
    assert len(provider.calls) == 1
    assert paper.title == "DeltaGraph: Calibrated Citation Planning"
    assert paper.authors == ["Mira Chen", "Noah Patel"]
    assert paper.year == 2026
    assert paper.tags == ["citation-planning", "scientific-qa", "calibration"]
    assert paper.extra["metadata_parse_method"] == "model"
    assert paper.extra["topic_tags"] == ["citation-planning", "evaluation"]
    assert chunks[0].metadata["tags"] == paper.tags
    assert chunks[0].metadata["metadata_parse_method"] == "model"


def test_paper_ingest_falls_back_to_topic_tags_when_primary_tags_are_empty(tmp_path: Path):
    source = tmp_path / "topic-only.md"
    source.write_text(
        "# Topic-only Metadata\n\nMCP code execution improves agent tool efficiency.",
        encoding="utf-8",
    )
    provider = StaticChatProvider(
        '{"title":"","authors":[],"venue":"","year":null,"arxiv_id":"","doi":"",'
        '"tags":["ai","model"],"source_type":"company_blog","evidence_type":"practice",'
        '"authority_level":"official","organization":"","version":"","published_at":"",'
        '"implementation_status":"","topic_tags":["mcp","code-execution","tool-calling"],'
        '"tech_stack":[]}'
    )
    paper_store = PaperStore(tmp_path)
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(
        paper_store,
        rag_client,
        metadata_enricher=PaperMetadataEnricher(provider),
    )
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute({"pdf_path": str(source)}, ctx))
    paper = paper_store.list()[0]
    chunks = rag_client.store.get_document_chunks(paper.paper_id)

    assert not result.is_error
    assert paper.tags == ["mcp", "code-execution", "tool-calling"]
    assert paper.extra["topic_tags"] == paper.tags
    assert paper.extra["tags_source"] == "topic_tags"
    assert chunks[0].metadata["tags"] == paper.tags


def test_remote_article_uses_parsed_title_over_conflicting_model_title(tmp_path: Path):
    existing_source = tmp_path / "existing.md"
    existing_source.write_text("# Demystifying evals for AI agents\n", encoding="utf-8")
    remote_source = tmp_path / "think-tool.md"
    remote_source.write_text(
        "# The think tool: Enabling Claude to stop and think\n\n"
        "The article describes deliberate reasoning during complex tool use.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    provider = StaticChatProvider(
        '{"title":"Demystifying evals for AI agents","authors":[],"venue":"","year":null,'
        '"arxiv_id":"","doi":"","tags":["tool-use"],"source_type":"company_blog",'
        '"evidence_type":"practice","authority_level":"official","organization":"Anthropic",'
        '"version":"","published_at":"","implementation_status":"","topic_tags":["reasoning"],'
        '"tech_stack":[]}'
    )

    async def _run():
        first = await ingest_paper(
            store=paper_store,
            rag_client=None,
            title="Demystifying evals for AI agents",
            source_path=existing_source,
            workspace=tmp_path,
            index_rag=False,
        )
        second = await ingest_paper(
            store=paper_store,
            rag_client=None,
            title="",
            source_path=remote_source,
            source_url="https://example.com/engineering/think-tool",
            workspace=tmp_path,
            metadata_enricher=PaperMetadataEnricher(provider),
            index_rag=False,
        )
        return first, second

    first, second = asyncio.run(_run())

    assert not first.duplicate
    assert not second.duplicate
    assert second.paper.title == "The think tool: Enabling Claude to stop and think"
    assert second.paper.extra["title_source"] == "parsed"
    assert paper_store.count() == 2


def test_paper_ingest_reports_duplicate_match_reason(tmp_path: Path):
    first_source = tmp_path / "first.md"
    second_source = tmp_path / "second.md"
    first_source.write_text("# First title\n", encoding="utf-8")
    second_source.write_text("# Different title\n", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    source_url = "https://example.com/article?b=2&a=1"

    async def _run():
        first = await ingest_paper(
            store=paper_store,
            rag_client=None,
            title="First title",
            source_path=first_source,
            source_url=source_url,
            workspace=tmp_path,
            index_rag=False,
        )
        duplicate = await ingest_paper(
            store=paper_store,
            rag_client=None,
            title="Different title",
            source_path=second_source,
            source_url="https://example.com/article?a=1&b=2",
            workspace=tmp_path,
            index_rag=False,
        )
        return first, duplicate

    first, duplicate = asyncio.run(_run())

    assert not first.duplicate
    assert duplicate.duplicate
    assert duplicate.paper.paper_id == first.paper.paper_id
    assert duplicate.rag["duplicate_reason"] == "source_url"
    assert paper_store.count() == 1


def test_paper_batch_status_shows_duplicate_source_and_reason(tmp_path: Path):
    source = tmp_path / "duplicate.md"
    source.write_text("# Duplicate source\n", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    paper_store.add(
        Paper(
            paper_id="existing-paper",
            title="Existing article",
            source_url="https://example.com/existing",
        )
    )
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
    )
    status_tool = PaperBatchStatusTool(
        paper_store,
        batch_service=batch_service,
    )

    async def _run():
        job = batch_service.create_batch(
            [{
                "source_path": str(source),
                "source_url": "https://example.com/existing",
            }],
            options={"metadata_model": False, "index_rag": False},
            start=False,
        )
        await batch_service.run_batch(job["batch_id"])
        status = await status_tool.execute(
            {"batch_id": job["batch_id"]},
            ToolContext(workspace=tmp_path),
        )
        return job, status

    job, status = asyncio.run(_run())
    public_job = batch_service.get_status(job["batch_id"])

    assert not status.is_error
    assert "Duplicate items:" in status.output
    assert "https://example.com/existing" in status.output
    assert "by source_url" in status.output
    assert public_job is not None
    assert public_job["items"][0]["duplicate_reason"] == "source_url"


def test_metadata_model_accepts_loose_field_text() -> None:
    provider = StaticChatProvider(
        "Title: Loose Metadata Import\n"
        "Authors: Mira Chen, Noah Patel\n"
        "Year: 2026\n"
        "Tags: citation planning, scientific qa\n"
        "Source type: paper\n"
        "Evidence type: benchmark\n"
        "Authority level: peer_reviewed"
    )
    enricher = PaperMetadataEnricher(provider)

    metadata = asyncio.run(enricher.enrich(text_preview="Loose metadata text."))

    assert metadata.title == "Loose Metadata Import"
    assert metadata.authors == ["Mira Chen", "Noah Patel"]
    assert metadata.year == 2026
    assert metadata.tags == ["citation-planning", "scientific-qa"]
    assert metadata.source_type == "paper"
    assert metadata.evidence_type == "benchmark"
    assert metadata.authority_level == "peer_reviewed"


def test_metadata_model_requests_complete_json_without_tools() -> None:
    provider = StaticChatProvider(
        '{"title":"Prompted JSON Import",'
        '"authors":["Ada Lovelace"],'
        '"venue":"",'
        '"year":2026,'
        '"arxiv_id":"",'
        '"doi":"",'
        '"tags":["structured-output"],'
        '"source_type":"paper",'
        '"evidence_type":"",'
        '"authority_level":"",'
        '"organization":"",'
        '"version":"",'
        '"published_at":"",'
        '"implementation_status":"",'
        '"topic_tags":[],'
        '"tech_stack":[]}'
    )
    enricher = PaperMetadataEnricher(provider)

    metadata = asyncio.run(enricher.enrich(text_preview="Structured JSON output."))

    assert provider.calls
    assert provider.calls[0][1]["tools"] is None
    assert provider.calls[0][1]["max_tokens"] is None
    assert "Fill this exact JSON template" in provider.calls[0][0][1].content
    assert metadata.title == "Prompted JSON Import"
    assert metadata.authors == ["Ada Lovelace"]
    assert metadata.year == 2026
    assert metadata.tags == ["structured-output"]
    assert metadata.source_type == "paper"


def test_metadata_model_repairs_incomplete_json_once() -> None:
    provider = SequenceChatProvider(
        [
            '{"title":"Recovered Metadata", "authors":["Mira Chen"]',
            (
                '{"title":"Recovered Metadata","authors":["Mira Chen"],'
                '"venue":"","year":null,"arxiv_id":"","doi":"","tags":[],'
                '"source_type":"paper","evidence_type":"","authority_level":"",'
                '"organization":"","version":"","published_at":"",'
                '"implementation_status":"","topic_tags":[],"tech_stack":[]}'
            ),
        ]
    )
    enricher = PaperMetadataEnricher(provider)

    metadata = asyncio.run(enricher.enrich(text_preview="Repair this metadata."))

    assert len(provider.calls) == 2
    assert provider.calls[1][1]["tools"] is None
    assert "previous response was not one complete valid JSON object" in (
        provider.calls[1][0][-1].content
    )
    assert metadata.title == "Recovered Metadata"
    assert metadata.authors == ["Mira Chen"]
    assert metadata.source_type == "paper"


def test_paper_ingest_extracts_markdown_metadata_without_manual_title(tmp_path: Path):
    source = tmp_path / "metadata-paper.md"
    source.write_text(
        "---\n"
        "authors: A. Author, B. Builder\n"
        "year: 2025\n"
        "---\n"
        "# Metadata Paper\n\n"
        "A paper about automatic metadata extraction.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    async def _run():
        return await ingest_tool.execute(
            {"pdf_path": str(source), "collection": "papers"},
            ctx,
        )

    result = asyncio.run(_run())
    paper = paper_store.list()[0]

    assert not result.is_error
    assert paper.title == "Metadata Paper"
    assert paper.authors == ["A. Author", "B. Builder"]
    assert paper.year == 2025


def test_paper_ingest_extracts_markdown_body_date_and_byline(tmp_path: Path):
    source = tmp_path / "web-article.md"
    source.write_text(
        "# Practical RAG Routing\n\n"
        "By Mira Chen and Noah Patel\n\n"
        "Published: 2024-05-01\n\n"
        "This article discusses router evaluation and retrieval traces.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("articles")
    ingest_tool = PaperIngestTool(paper_store, RAGClient(workspace=tmp_path))
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "articles"},
        ctx,
    ))
    paper = paper_store.list()[0]

    assert not result.is_error
    assert paper.authors == ["Mira Chen", "Noah Patel"]
    assert paper.year == 2024
    assert paper.extra["published_at"] == "2024-05-01"
    assert paper.extra["year_source"] == "parsed"


def test_paper_ingest_extracts_markdown_frontmatter_date_alias_with_crlf_and_bom(tmp_path: Path):
    source = tmp_path / "frontmatter-article.md"
    source.write_text(
        "\ufeff---\r\n"
        "title: Frontmatter Article\r\n"
        "authors: Ada Lovelace, Grace Hopper\r\n"
        "publication_date: 2023-11-15\r\n"
        "---\r\n"
        "\r\n"
        "Article text.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("articles")
    ingest_tool = PaperIngestTool(paper_store, RAGClient(workspace=tmp_path))
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "articles"},
        ctx,
    ))
    paper = paper_store.list()[0]

    assert not result.is_error
    assert paper.title == "Frontmatter Article"
    assert paper.authors == ["Ada Lovelace", "Grace Hopper"]
    assert paper.year == 2023
    assert paper.extra["published_at"] == "2023-11-15"


def test_paper_ingest_ignores_unknown_model_date_when_markdown_has_date(tmp_path: Path):
    source = tmp_path / "model-placeholder-date.md"
    source.write_text(
        "---\n"
        "date: 2022-08-09\n"
        "---\n"
        "# Model Placeholder Date\n\n"
        "A web article with an explicit frontmatter date.",
        encoding="utf-8",
    )
    provider = StaticChatProvider(
        '{"published_at":"Unknown","tags":["retrieval-routing"]}'
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("articles")
    ingest_tool = PaperIngestTool(
        paper_store,
        RAGClient(workspace=tmp_path),
        metadata_enricher=PaperMetadataEnricher(provider),
    )
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "articles"},
        ctx,
    ))
    paper = paper_store.list()[0]

    assert not result.is_error
    assert paper.year == 2022
    assert paper.extra["published_at"] == "2022-08-09"
    assert paper.extra["year_source"] == "parsed"


def test_paper_ingest_indexes_pdf_file_with_pypdf_reader(tmp_path: Path, monkeypatch):
    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakePdfReader:
        metadata = {"/Title": "PDF RAG Paper", "/Author": "A. Author, B. Builder"}
        is_encrypted = False
        pages = [
            FakePage(
                "PDF RAG Paper\n\n"
                "Hybrid retrieval from PDF text should enter the local RAG index."
            )
        ]

        def __init__(self, path: str) -> None:
            self.path = path

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "markitdown", None)
    source = tmp_path / "pdf-rag-paper.pdf"
    source.write_bytes(b"%PDF-1.4\n% fake test pdf\n")
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    search_tool = PaperSearchTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    async def _run():
        ingest_result = await ingest_tool.execute(
            {"pdf_path": str(source), "collection": "papers"},
            ctx,
        )
        search_result = await search_tool.execute(
            {"query": "hybrid retrieval PDF text", "collection": "papers"},
            ctx,
        )
        return ingest_result, search_result

    ingest_result, search_result = asyncio.run(_run())
    paper = paper_store.list()[0]

    assert not ingest_result.is_error
    assert "RAG indexed:" in ingest_result.output
    assert paper.title == "PDF RAG Paper"
    assert paper.authors == ["A. Author", "B. Builder"]
    assert Path(paper.pdf_path).suffix == ".pdf"
    assert not search_result.is_error
    assert "Paper Search Results" in search_result.output
    assert "Hybrid retrieval from PDF text" in search_result.output


def test_paper_ingest_does_not_guess_pdf_year_from_body_text(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return (
                "PDF RAG Paper\n\n"
                "The introduction mentions prior systems from 2019 and 2020, "
                "but does not declare the publication year."
            )

    class FakePdfReader:
        metadata = {"/Title": "PDF RAG Paper", "/Author": "A. Author"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "markitdown", None)
    source = tmp_path / "pdf-rag-paper.pdf"
    source.write_bytes(b"%PDF-1.4\n% fake test pdf\n")
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    ingest_tool = PaperIngestTool(paper_store, RAGClient(workspace=tmp_path))
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "papers"},
        ctx,
    ))
    paper = paper_store.list()[0]

    assert not result.is_error
    assert paper.year is None
    assert paper.extra["year_status"] == "needs_review"


def test_paper_ingest_model_corrects_pdf_year_and_improves_tags(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return (
                "Hybrid Retrieval Paper\n\n"
                "The introduction mentions prior systems from 2019 and 2020. "
                "The paper studies hybrid retrieval and reranking for RAG."
            )

    class FakePdfReader:
        metadata = {"/Title": "Hybrid Retrieval Paper", "/Author": "A. Author"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "markitdown", None)
    source = tmp_path / "hybrid-retrieval.pdf"
    source.write_bytes(b"%PDF-1.4\n% fake test pdf\n")
    provider = StaticChatProvider(
        '{"year":2024,'
        '"tags":["paper","model","hybrid-retrieval"],'
        '"source_type":"paper",'
        '"evidence_type":"benchmark",'
        '"authority_level":"peer_reviewed",'
        '"topic_tags":["retrieval","reranking","model"],'
        '"tech_stack":["RAG"]}'
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    ingest_tool = PaperIngestTool(
        paper_store,
        RAGClient(workspace=tmp_path),
        metadata_enricher=PaperMetadataEnricher(provider),
    )
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "papers"},
        ctx,
    ))
    paper = paper_store.list()[0]

    assert not result.is_error
    assert paper.year == 2024
    assert paper.extra["year_source"] == "model"
    assert paper.tags == ["hybrid-retrieval"]
    assert "paper" not in paper.tags
    assert "model" not in paper.tags


def test_paper_ingest_derives_year_from_arxiv_id(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return (
                "Hybrid Retrieval Paper\n\n"
                "arXiv:2405.12345\n\n"
                "The related work mentions older systems from 2019."
            )

    class FakePdfReader:
        metadata = {"/Title": "Hybrid Retrieval Paper", "/Author": "A. Author"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "markitdown", None)
    source = tmp_path / "hybrid-retrieval.pdf"
    source.write_bytes(b"%PDF-1.4\n% fake test pdf\n")
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    ingest_tool = PaperIngestTool(paper_store, RAGClient(workspace=tmp_path))
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "papers"},
        ctx,
    ))
    paper = paper_store.list()[0]

    assert not result.is_error
    assert paper.arxiv_id == "2405.12345"
    assert paper.year == 2024
    assert paper.extra["year_source"] == "parsed"


def test_paper_ingest_extracts_pdf_year_from_publication_context(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return (
                "Hybrid Retrieval Paper\n"
                "Proceedings of NeurIPS 2024\n\n"
                "The related work mentions older systems from 2019."
            )

    class FakePdfReader:
        metadata = {"/Title": "Hybrid Retrieval Paper", "/Author": "A. Author"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "markitdown", None)
    source = tmp_path / "hybrid-retrieval.pdf"
    source.write_bytes(b"%PDF-1.4\n% fake test pdf\n")
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    ingest_tool = PaperIngestTool(paper_store, RAGClient(workspace=tmp_path))
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "papers"},
        ctx,
    ))
    paper = paper_store.list()[0]

    assert not result.is_error
    assert paper.year == 2024
    assert paper.extra["year_source"] == "parsed"


def test_paper_ingest_uses_model_corrected_pdf_text_for_rag(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return (
                "HYBRID RETRIEVAL PAPER\n\n"
                "Hy-\nbrid retriev-\nal from PDF text is noisy and mis-wrapped."
            )

    class FakePdfReader:
        metadata = {"/Title": "Hybrid Retrieval Paper"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "markitdown", None)
    source = tmp_path / "noisy.pdf"
    source.write_bytes(b"%PDF-1.4\n% fake test pdf\n")
    provider = SequenceChatProvider([
        "# Hybrid Retrieval Paper\n\nHybrid retrieval from PDF text is corrected for RAG indexing.",
        "{}",
    ])
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(
        paper_store,
        rag_client,
        metadata_enricher=PaperMetadataEnricher(provider, pdf_parse_enabled=True),
    )
    search_tool = PaperSearchTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    async def _run():
        ingest_result = await ingest_tool.execute(
            {"pdf_path": str(source), "collection": "papers"},
            ctx,
        )
        search_result = await search_tool.execute(
            {"query": "corrected RAG indexing", "collection": "papers"},
            ctx,
        )
        return ingest_result, search_result

    ingest_result, search_result = asyncio.run(_run())
    paper = paper_store.list()[0]
    chunks = rag_client.store.get_document_chunks(paper.paper_id, collection=paper.collection)
    parsed_path = Path(paper.extra["parsed_text_path"])

    assert not ingest_result.is_error
    assert len(provider.calls) == 2
    assert paper.extra["text_parse_method"] == "model_corrected"
    assert parsed_path.suffix == ".md"
    assert parsed_path.read_text(encoding="utf-8").startswith("# Hybrid Retrieval Paper")
    assert chunks
    assert "corrected for RAG indexing" in chunks[0].text
    assert "Hy-\nbrid" not in chunks[0].text
    assert "corrected for RAG indexing" in search_result.output


def test_paper_ingest_skips_pdf_text_model_by_default(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return (
                "HYBRID RETRIEVAL PAPER\n\n"
                "Hy-\nbrid retrieval from PDF text should use the fast heuristic path."
            )

    class FakePdfReader:
        metadata = {"/Title": "Hybrid Retrieval Paper"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "markitdown", None)
    source = tmp_path / "fast.pdf"
    source.write_bytes(b"%PDF-1.4\n% fake test pdf\n")
    provider = StaticChatProvider(
        '{"tags":["hybrid-retrieval"],"topic_tags":["retrieval"],"tech_stack":["BM25"]}'
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("papers")
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(
        paper_store,
        rag_client,
        metadata_enricher=PaperMetadataEnricher(provider),
    )
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "papers"},
        ctx,
    ))
    paper = paper_store.list()[0]
    chunks = rag_client.store.get_document_chunks(paper.paper_id, collection=paper.collection)

    assert not result.is_error
    assert len(provider.calls) == 1
    assert paper.tags == ["hybrid-retrieval"]
    assert paper.extra["metadata_parse_method"] == "model"
    assert paper.extra["text_parse_method"] == "heuristic"
    assert "parsed_text_path" not in paper.extra
    assert chunks
    assert "fast heuristic path" in chunks[0].text


def test_pdf_extraction_adds_image_placeholders_and_metadata(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return "PDF text with an architecture diagram."

    class FakePdfReader:
        metadata = {"/Title": "Visual RAG Paper"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    class FakeFitzPage:
        def get_images(self, full: bool = True):
            return [(7,)]

    class FakeFitzDoc:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> FakeFitzPage:
            return FakeFitzPage()

        def extract_image(self, xref: int) -> dict[str, Any]:
            return {"image": b"fake-image", "ext": "png", "width": 640, "height": 480}

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "fitz", SimpleNamespace(open=lambda path: FakeFitzDoc()))
    source = tmp_path / "visual.pdf"
    source.write_bytes(b"%PDF-1.4 fake")

    extracted = extract_pdf(source, image_storage_dir=tmp_path / "images")

    assert extracted.title == "Visual RAG Paper"
    assert "[IMAGE:" in extracted.text
    assert extracted.images
    assert extracted.images[0]["page"] == 1
    assert extracted.images[0]["position"]["width"] == 640
    assert Path(extracted.images[0]["path"]).is_file()


def test_rag_client_skips_pdf_images_by_default(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return "PDF text with an architecture diagram."

    class FakePdfReader:
        metadata = {"/Title": "Visual RAG Paper"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    class RaisingFitz:
        @staticmethod
        def open(path: str):
            raise AssertionError("fitz should not be used when multimodal is disabled")

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "fitz", RaisingFitz)
    source = tmp_path / "visual.pdf"
    source.write_bytes(b"%PDF-1.4 fake")
    client = RAGClient(workspace=tmp_path, embedding_provider=None)

    async def _run():
        doc = await client.ingest_path(source, document_id="visual")
        return client.store.get_document_chunks(doc.doc_id)

    chunks = asyncio.run(_run())

    assert chunks
    assert all("[IMAGE:" not in chunk.text for chunk in chunks)
    assert all("images" not in chunk.metadata for chunk in chunks)


def test_rag_client_captions_only_referenced_chunk_images(tmp_path: Path):
    image_path = tmp_path / "diagram.png"
    image_path.write_bytes(b"not-a-real-png-but-enough-for-data-url")

    class FakeProvider:
        async def chat(self, messages, tools=None, model=None, temperature=0.0, max_tokens=500):
            return SimpleNamespace(content="Architecture diagram showing hybrid retrieval.")

    client = RAGClient(workspace=tmp_path, embedding_provider=None)
    client.multimodal_enabled = True
    client._gateway = SimpleNamespace(
        agent_loop=SimpleNamespace(provider=FakeProvider())
    )

    async def _run():
        doc = await client.ingest_text(
            "The method is summarized here.\n\n[IMAGE: img_1]",
            document_id="visual-paper",
            collection="papers",
            metadata={
                "images": [
                    {"id": "img_1", "path": str(image_path), "page": 2},
                    {"id": "unused", "path": str(image_path), "page": 3},
                ]
            },
        )
        return client.store.get_document_chunks(doc.doc_id, collection="papers")

    chunks = asyncio.run(_run())
    visual_chunk = next(chunk for chunk in chunks if "img_1" in chunk.text)

    assert "Description: Architecture diagram showing hybrid retrieval." in visual_chunk.text
    assert visual_chunk.metadata["image_refs"] == ["img_1"]
    assert visual_chunk.metadata["images"][0]["id"] == "img_1"
    assert visual_chunk.metadata["page"] == 2
    assert visual_chunk.metadata["image_captions"] == [
        {"id": "img_1", "caption": "Architecture diagram showing hybrid retrieval."}
    ]


def test_paper_ingest_uses_frontmatter_evidence_metadata_for_tags(tmp_path: Path):
    source = tmp_path / "frontmatter-report.md"
    source.write_text(
        "---\n"
        "source_type: tech_report\n"
        "evidence_type: benchmark\n"
        "authority_level: official\n"
        "organization: Example Lab\n"
        "published_at: 2026-07-13\n"
        "tags: rag, chroma, bm25, retrieval, benchmark\n"
        "tech_stack: RAG, Chroma, BM25\n"
        "topic_tags: retrieval, benchmark, latency\n"
        "---\n"
        "# Frontmatter Report\n\n"
        "A benchmark report about retrieval systems.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    paper_store.create_collection("reports")
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    result = asyncio.run(ingest_tool.execute(
        {"pdf_path": str(source), "collection": "reports"},
        ctx,
    ))
    paper = paper_store.list()[0]
    chunks = rag_client.store.get_document_chunks(paper.paper_id, collection=paper.collection)

    assert not result.is_error
    assert paper.extra["source_type"] == "tech_report"
    assert paper.extra["evidence_type"] == "benchmark"
    assert paper.extra["authority_level"] == "official"
    assert paper.extra["organization"] == "Example Lab"
    assert paper.extra["published_at"] == "2026-07-13"
    assert paper.extra["tech_stack"] == ["RAG", "Chroma", "BM25"]
    assert paper.extra["topic_tags"] == ["retrieval", "benchmark", "latency"]
    assert paper.tags == ["rag", "chroma", "bm25", "retrieval", "benchmark"]
    assert chunks[0].metadata["tags"] == paper.tags


def test_paper_ingest_resolves_relative_workspace_path_and_copies_to_library(tmp_path: Path):
    source = tmp_path / "saved-article.md"
    source.write_text(
        "# Saved Article\n\n"
        "This file was written by the chat file tool before paper_ingest.",
        encoding="utf-8",
    )
    source_text = source.read_text(encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="webui", session_key="webui:test")

    async def _run():
        return await ingest_tool.execute(
            {
                "pdf_path": "saved-article.md",
                "source_url": "https://example.com/article",
                "tags": ["saved"],
            },
            ctx,
        )

    result = asyncio.run(_run())
    paper = paper_store.list()[0]

    assert not result.is_error
    assert paper.title == "Saved Article"
    assert not source.exists()
    assert Path(paper.pdf_path).parent == tmp_path / "research" / "papers" / "files"
    assert Path(paper.pdf_path).read_text(encoding="utf-8") == source_text
    assert paper.source_url == "https://example.com/article"


def test_paper_ingest_deletes_explicit_conversation_temporary_source(tmp_path: Path):
    source = tmp_path / "temporary-web-article.md"
    source.write_text(
        "# Temporary Web Article\n\nConversation-captured page contents.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="webui", session_key="webui:test")

    result = asyncio.run(ingest_tool.execute(
        {
            "pdf_path": "temporary-web-article.md",
            "temporary_source": True,
        },
        ctx,
    ))
    paper = paper_store.list()[0]
    managed_copy = Path(paper.pdf_path)

    assert not result.is_error
    assert "Temporary conversation source deleted." in result.output
    assert not source.exists()
    assert managed_copy.is_file()
    assert managed_copy.read_text(encoding="utf-8").startswith("# Temporary Web Article")


def test_paper_ingest_never_deletes_temporary_source_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "local-paper.md"
    source.write_text("# Local Paper\n\nUser-owned source.", encoding="utf-8")
    paper_store = PaperStore(workspace)
    rag_client = RAGClient(workspace=workspace)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    ctx = ToolContext(workspace=workspace, channel="webui", session_key="webui:test")

    result = asyncio.run(ingest_tool.execute(
        {
            "pdf_path": str(source),
            "temporary_source": True,
        },
        ctx,
    ))

    assert not result.is_error
    assert "Temporary conversation source deleted." not in result.output
    assert source.is_file()


def test_paper_ingest_never_deletes_managed_library_source(tmp_path: Path):
    library_dir = tmp_path / "research" / "papers" / "files"
    library_dir.mkdir(parents=True)
    source = library_dir / "managed-paper.md"
    source.write_text("# Managed Paper\n\nCanonical library source.", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    rag_client = RAGClient(workspace=tmp_path)
    ingest_tool = PaperIngestTool(paper_store, rag_client)
    ctx = ToolContext(workspace=tmp_path, channel="webui", session_key="webui:test")

    result = asyncio.run(ingest_tool.execute(
        {
            "pdf_path": "research/papers/files/managed-paper.md",
            "temporary_source": True,
        },
        ctx,
    ))

    assert not result.is_error
    assert source.is_file()


def test_hybrid_search_fuses_bm25_and_dense_hits(tmp_path: Path):
    store = LocalRAGStore(tmp_path)
    store.ingest_text(
        "alpha exact proprietary term",
        document_id="bm25-doc",
        title="BM25 Doc",
    )
    store.ingest_text(
        "semantic neighbor concept",
        document_id="dense-doc",
        title="Dense Doc",
    )
    chunks = {chunk.document_id: chunk for chunk in store._chunks.values()}
    store.update_chunk_embeddings({
        chunks["bm25-doc"].chunk_id: [1.0, 0.0],
        chunks["dense-doc"].chunk_id: [0.0, 1.0],
    })

    hits = store.search("alpha", query_embedding=[0.0, 1.0], mode="hybrid", top_k=2)

    assert {hit.document_id for hit in hits} == {"bm25-doc", "dense-doc"}
    assert any(hit.bm25_score > 0 for hit in hits)
    assert any(hit.dense_score > 0 for hit in hits)
    assert all(hit.rrf_score > 0 for hit in hits)


class StaticEmbeddingProvider(EmbeddingProvider):
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeVectorIndex:
    provider = "chroma"

    def __init__(self) -> None:
        self.upserted: list[Any] = []
        self.deleted: list[tuple[str, str | None]] = []
        self.searched_collections: list[list[str]] = []
        self.searched_document_ids: list[str | None] = []

    @property
    def available(self) -> bool:
        return True

    @property
    def status(self) -> dict[str, Any]:
        return {"provider": "chroma", "available": True, "path": "fake"}

    def upsert_chunks(self, chunks: list[Any]) -> None:
        self.upserted.extend(chunks)

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        collections: list[str],
        document_id: str | None = None,
    ):
        self.searched_collections.append(list(collections))
        self.searched_document_ids.append(document_id)
        return [
            VectorSearchHit(chunk_id=chunk.chunk_id, score=0.99, metadata=chunk.metadata)
            for chunk in self.upserted
            if chunk.collection in collections
            and (document_id is None or chunk.document_id == document_id)
        ][:top_k]

    def delete_document(self, doc_id: str, *, collection: str | None = None) -> None:
        self.deleted.append((doc_id, collection))


class LeakyVectorIndex(FakeVectorIndex):
    def search(self, query_embedding: list[float], *, top_k: int, collections: list[str]):
        self.searched_collections.append(list(collections))
        return [
            VectorSearchHit(chunk_id=chunk.chunk_id, score=0.99, metadata=chunk.metadata)
            for chunk in self.upserted
        ][:top_k]


class UpsertFailingVectorIndex(FakeVectorIndex):
    def upsert_chunks(self, chunks: list[Any]) -> None:
        raise RuntimeError("chroma upsert failed")


class DeleteFailingVectorIndex(FakeVectorIndex):
    def delete_document(self, doc_id: str, *, collection: str | None = None) -> None:
        raise RuntimeError("chroma delete failed")


class SearchFailingVectorIndex(FakeVectorIndex):
    def search(self, query_embedding: list[float], *, top_k: int, collections: list[str]):
        raise RuntimeError("hnsw segment unreadable")


class RebuildableVectorIndex(FakeVectorIndex):
    def __init__(self) -> None:
        super().__init__()
        self.rebuild_calls: list[dict[str, Any]] = []

    def health_check(self, chunks: list[Any], *, collection: str | None = None):
        selected = [
            chunk for chunk in chunks
            if collection is None or chunk.collection == collection
        ]
        return {
            "healthy": True,
            "probe_performed": True,
            "collections": [],
            "chunk_count": len(selected),
            "redundant_collections": [],
        }

    def rebuild(self, chunks: list[Any], *, collection: str | None = None):
        selected = [
            chunk for chunk in chunks
            if collection is None or chunk.collection == collection
        ]
        self.rebuild_calls.append({"collection": collection, "chunks": list(selected)})
        return {
            "rebuilt": True,
            "removed_collections": ["ggbot_rag_legacy"],
            "promoted_collections": ["ggbot_rag_rebuilt"],
            "health": self.health_check(selected, collection=collection),
        }


class FakeChromaCollection:
    def __init__(self, client: FakeChromaClient, name: str, metadata: dict[str, Any] | None = None):
        self.client = client
        self.name = name
        self.metadata = metadata or {}
        self.rows: dict[str, dict[str, Any]] = {}
        self.query_error = ""

    def upsert(self, *, ids, embeddings, documents, metadatas):
        for chunk_id, embedding, document, metadata in zip(ids, embeddings, documents, metadatas):
            self.rows[str(chunk_id)] = {
                "embedding": embedding,
                "document": document,
                "metadata": metadata,
            }

    def count(self):
        return len(self.rows)

    def query(self, **kwargs):
        if self.query_error:
            raise RuntimeError(self.query_error)
        where = kwargs.get("where") or {}
        rows = [
            (chunk_id, row)
            for chunk_id, row in self.rows.items()
            if all(row["metadata"].get(key) == value for key, value in where.items())
        ]
        ids = [chunk_id for chunk_id, _ in rows[:int(kwargs.get("n_results", 1))]]
        return {
            "ids": [ids],
            "distances": [[0.0] * len(ids)],
            "metadatas": [[self.rows[item]["metadata"] for item in ids]],
        }

    def delete(self, *, where):
        document_id = where.get("document_id")
        self.rows = {
            key: value
            for key, value in self.rows.items()
            if value["metadata"].get("document_id") != document_id
        }

    def modify(self, *, name, metadata):
        self.client.collections.pop(self.name)
        self.name = name
        self.metadata = metadata
        self.client.collections[name] = self


class FakeChromaClient:
    def __init__(self):
        self.collections: dict[str, FakeChromaCollection] = {}

    def create_collection(self, *, name, metadata=None):
        if name in self.collections:
            raise RuntimeError(f"collection {name} already exists")
        collection = FakeChromaCollection(self, name, metadata)
        self.collections[name] = collection
        return collection

    def get_or_create_collection(self, *, name, metadata=None):
        return self.collections.get(name) or self.create_collection(name=name, metadata=metadata)

    def get_collection(self, *, name):
        if name not in self.collections:
            raise RuntimeError(f"collection {name} not found")
        return self.collections[name]

    def list_collections(self, limit=None, offset=None):
        values = list(self.collections.values())
        start = int(offset or 0)
        if limit is None:
            return values[start:]
        return values[start:start + int(limit)]

    def delete_collection(self, *, name):
        if name not in self.collections:
            raise RuntimeError(f"collection {name} not found")
        self.collections.pop(name)


def test_rag_client_uses_supplied_embedding_provider(tmp_path: Path):
    client = RAGClient(workspace=tmp_path, embedding_provider=StaticEmbeddingProvider())

    async def _run():
        await client.ingest_text("Vision transformers describe images.", document_id="vision")
        return await client.search("anything", mode="dense")

    hits = asyncio.run(_run())

    assert hits
    assert hits[0].document_id == "vision"
    assert hits[0].dense_score > 0


def test_rag_client_uses_chroma_vector_index_when_available(tmp_path: Path):
    vector_index = FakeVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"

    async def _run():
        doc = await client.ingest_text(
            "Vector databases store embeddings for dense retrieval.",
            document_id="vector-doc",
            collection="papers",
        )
        hits = await client.search("anything", collection="papers", mode="dense")
        stats = await client.stats(collection="papers")
        removed = await client.remove_document(doc.doc_id, collection="papers")
        return hits, stats, removed

    hits, stats, removed = asyncio.run(_run())

    assert vector_index.upserted
    assert hits
    assert hits[0].document_id == "vector-doc"
    assert hits[0].dense_score == 0.99
    assert stats["vector_store"]["provider"] == "chroma"
    assert removed is True
    assert vector_index.deleted == [("vector-doc", None)]


def test_rag_client_scopes_chroma_search_to_one_document(tmp_path: Path):
    vector_index = FakeVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"

    async def _run():
        await client.ingest_text(
            "Target formula and method.",
            document_id="target-doc",
            collection="papers",
        )
        await client.ingest_text(
            "Other formula and method.",
            document_id="other-doc",
            collection="papers",
        )
        return await client.search(
            "formula method",
            collection="papers",
            document_id="target-doc",
            mode="hybrid",
        )

    hits = asyncio.run(_run())

    assert hits
    assert {hit.document_id for hit in hits} == {"target-doc"}
    assert vector_index.searched_document_ids[-1] == "target-doc"


def test_rag_client_queries_vector_index_for_unclassified_collection(tmp_path: Path):
    vector_index = FakeVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"

    async def _run():
        await client.ingest_text(
            "Unclassified papers should still be searchable with dense vectors.",
            document_id="unclassified-doc",
            collection="",
        )
        return await client.search("anything", mode="dense")

    hits = asyncio.run(_run())

    assert hits
    assert hits[0].document_id == "unclassified-doc"
    assert vector_index.searched_collections[-1] == [""]


def test_rag_client_filters_vector_hits_to_requested_collection(tmp_path: Path):
    vector_index = LeakyVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"

    async def _run():
        await client.ingest_text(
            "Slash collection document.",
            document_id="paper-slash",
            collection="a/b",
        )
        await client.ingest_text(
            "Underscore collection document.",
            document_id="paper-underscore",
            collection="a_b",
        )
        slash_hits = await client.search("anything", collection="a/b", mode="dense", top_k=5)
        underscore_hits = await client.search("anything", collection="a_b", mode="dense", top_k=5)
        return slash_hits, underscore_hits

    slash_hits, underscore_hits = asyncio.run(_run())

    assert [hit.document_id for hit in slash_hits] == ["paper-slash"]
    assert [hit.document_id for hit in underscore_hits] == ["paper-underscore"]


def test_rag_client_cleans_old_vector_collection_when_moving_document(tmp_path: Path):
    vector_index = FakeVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"

    async def _run():
        doc = await client.ingest_text(
            "Move collection document.",
            document_id="move-doc",
            collection="old",
        )
        moved = await client.update_document_metadata(
            doc.doc_id,
            collection="new",
            metadata={"collection_id": "new"},
        )
        old_hits = await client.search("anything", collection="old", mode="dense")
        new_hits = await client.search("anything", collection="new", mode="dense")
        return moved, old_hits, new_hits

    moved, old_hits, new_hits = asyncio.run(_run())

    assert moved is True
    assert ("move-doc", "old") in vector_index.deleted
    assert old_hits == []
    assert [hit.document_id for hit in new_hits] == ["move-doc"]


def test_rag_client_reindex_cleans_existing_vector_entries_before_upsert(tmp_path: Path):
    source = tmp_path / "reindex.md"
    source.write_text("# Reindex\n\nInitial vector text.", encoding="utf-8")
    vector_index = FakeVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"

    async def _run():
        doc = await client.ingest_path(
            source,
            document_id="reindex-doc",
            collection="papers",
        )
        source.write_text("# Reindex\n\nUpdated vector text.", encoding="utf-8")
        return await client.reindex_document(doc.doc_id, collection="papers")

    result = asyncio.run(_run())

    assert result["indexed"] is True
    assert ("reindex-doc", None) in vector_index.deleted


def test_rag_client_does_not_fallback_when_chroma_query_fails(tmp_path: Path):
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=SearchFailingVectorIndex(),
    )
    client.vector_store_provider = "chroma"

    async def _run():
        await client.ingest_text(
            "BM25 could find this exact fallback marker.",
            document_id="strict-rag",
            collection="papers",
        )
        return await client.search("fallback marker", mode="hybrid")

    with pytest.raises(RuntimeError, match="hnsw segment unreadable"):
        asyncio.run(_run())


def test_rag_client_reindex_reports_vector_delete_and_upsert_failures(tmp_path: Path):
    source = tmp_path / "strict-reindex.md"
    source.write_text("# Strict reindex\n\nOriginal text.", encoding="utf-8")

    async def _run(vector_index: FakeVectorIndex):
        client = RAGClient(
            workspace=tmp_path,
            embedding_provider=StaticEmbeddingProvider(),
            vector_index=vector_index,
        )
        client.vector_store_provider = "chroma"
        await client.ingest_path(
            source,
            document_id="strict-reindex",
            collection="papers",
        )
        source.write_text("# Strict reindex\n\nUpdated text.", encoding="utf-8")
        return await client.reindex_document("strict-reindex", collection="papers")

    delete_result = asyncio.run(_run(DeleteFailingVectorIndex()))
    assert delete_result["indexed"] is False
    assert "chroma delete failed" in delete_result["error"]

    source.write_text("# Strict reindex\n\nOriginal text.", encoding="utf-8")
    upsert_result = asyncio.run(_run(UpsertFailingVectorIndex()))
    assert upsert_result["indexed"] is False
    assert "chroma upsert failed" in upsert_result["error"]


def test_rag_client_rebuilds_collection_and_all_from_local_chunks(tmp_path: Path):
    vector_index = RebuildableVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"

    async def _run():
        await client.ingest_text("Collection A text.", document_id="a", collection="a")
        await client.ingest_text("Collection B text.", document_id="b", collection="b")
        scoped = await client.rebuild_vector_index(collection="a")
        full = await client.rebuild_vector_index()
        return scoped, full

    scoped, full = asyncio.run(_run())

    assert scoped["rebuilt"] is True
    assert scoped["document_count"] == 1
    assert {chunk.collection for chunk in vector_index.rebuild_calls[0]["chunks"]} == {"a"}
    assert full["rebuilt"] is True
    assert full["document_count"] == 2
    assert {chunk.collection for chunk in vector_index.rebuild_calls[1]["chunks"]} == {"a", "b"}
    assert full["removed_collections"] == ["ggbot_rag_legacy"]


def test_rag_rebuild_recovers_papers_missing_from_local_rag(tmp_path: Path):
    source = tmp_path / "managed-paper.md"
    source.write_text("# Recovered paper\n\nFull text evidence.", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    paper_store.add(Paper(
        paper_id="recovered-paper",
        title="Recovered Paper",
        pdf_path=str(source),
    ))
    vector_index = RebuildableVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"

    result = asyncio.run(client.rebuild_vector_index(papers=paper_store.list()))

    assert result["rebuilt"] is True
    assert result["recovery"]["recovered"] == 1
    assert result["recovery"]["recovered_paper_ids"] == ["recovered-paper"]
    assert client.store.get_document_summary("recovered-paper") is not None
    assert {chunk.document_id for chunk in vector_index.rebuild_calls[0]["chunks"]} == {
        "recovered-paper"
    }


def test_rag_rebuild_reconciles_existing_document_with_paper_store_source(tmp_path: Path):
    old_source = tmp_path / "old.md"
    current_source = tmp_path / "current.md"
    old_source.write_text("# Old\n\nOLD_FULL_REBUILD_MARKER", encoding="utf-8")
    current_source.write_text(
        "# Current\n\nCURRENT_FULL_REBUILD_MARKER",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    paper_store.add(Paper(
        paper_id="reconciled-paper",
        title="Reconciled Paper",
        pdf_path=str(current_source),
    ))
    vector_index = RebuildableVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"
    client.store.ingest_path(old_source, document_id="reconciled-paper")

    result = asyncio.run(client.rebuild_vector_index(papers=paper_store.list()))
    summary = client.store.get_document_summary("reconciled-paper")
    text = asyncio.run(client.get_document_text("reconciled-paper", max_chars=0))

    assert result["rebuilt"] is True
    assert result["recovery"]["recovered_paper_ids"] == ["reconciled-paper"]
    assert summary is not None
    assert summary.source_path == str(current_source)
    assert "CURRENT_FULL_REBUILD_MARKER" in text
    assert "OLD_FULL_REBUILD_MARKER" not in text


def test_rag_rebuild_stops_before_chroma_replacement_when_recorded_source_is_missing(
    tmp_path: Path,
):
    paper_store = PaperStore(tmp_path)
    paper_store.add(Paper(
        paper_id="missing-paper",
        title="Missing Paper",
        pdf_path=str(tmp_path / "missing.pdf"),
    ))
    vector_index = RebuildableVectorIndex()
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=vector_index,
    )
    client.vector_store_provider = "chroma"

    result = asyncio.run(client.rebuild_vector_index(papers=paper_store.list()))

    assert result["rebuilt"] is False
    assert result["recovery"]["failed"] == 1
    assert "recorded source file is missing" in result["error"]
    assert vector_index.rebuild_calls == []


def test_chroma_health_probe_reads_hnsw_and_detects_damage(tmp_path: Path):
    rag = RAGClient(workspace=tmp_path, embedding_provider=StaticEmbeddingProvider())
    asyncio.run(rag.ingest_text("Health probe text.", document_id="health", collection="papers"))
    chunks = rag.store.list_chunks(collection="papers")
    index = ChromaVectorIndex(tmp_path)
    fake_client = FakeChromaClient()
    index._client = fake_client
    collection = fake_client.create_collection(
        name=index._chroma_collection_name("papers"),
        metadata={"ggbot_collection": "papers"},
    )
    index._upsert_collection(collection, chunks)
    collection.query_error = "hnsw segment unreadable"

    health = index.health_check(chunks, collection="papers")

    assert health["probe_performed"] is True
    assert health["healthy"] is False
    assert "hnsw segment unreadable" in health["collections"][0]["error"]


def test_chroma_search_applies_document_id_filter(tmp_path: Path):
    rag = RAGClient(workspace=tmp_path, embedding_provider=StaticEmbeddingProvider())

    async def _ingest():
        await rag.ingest_text("Target evidence.", document_id="target", collection="papers")
        await rag.ingest_text("Other evidence.", document_id="other", collection="papers")

    asyncio.run(_ingest())
    chunks = rag.store.list_chunks(collection="papers")
    index = ChromaVectorIndex(tmp_path)
    fake_client = FakeChromaClient()
    index._client = fake_client
    collection = fake_client.create_collection(
        name=index._chroma_collection_name("papers"),
        metadata={"ggbot_collection": "papers"},
    )
    index._upsert_collection(collection, chunks)

    hits = index.search(
        [1.0, 0.0],
        top_k=5,
        collections=["papers"],
        document_id="target",
    )

    assert hits
    assert {hit.metadata["document_id"] for hit in hits} == {"target"}


def test_chroma_health_reopens_stale_client_before_reporting_hnsw_damage(
    tmp_path: Path,
):
    class ClosableFakeChromaClient(FakeChromaClient):
        def __init__(self):
            super().__init__()
            self.closed = False

        def close(self):
            self.closed = True

    class ReopeningChromaVectorIndex(ChromaVectorIndex):
        def __init__(self, clients):
            super().__init__(tmp_path)
            self._clients = iter(clients)
            self._client = next(self._clients)

        def _ensure_client(self):
            if self._client is None:
                self._client = next(self._clients)
            return self._client

    chunk = LocalChunk(
        chunk_id="chunk-1",
        document_id="paper-1",
        text="healthy persisted vector",
        collection="papers",
        embedding=[1.0, 0.0, 0.0],
    )
    stale = ClosableFakeChromaClient()
    fresh = FakeChromaClient()
    index = ReopeningChromaVectorIndex([stale, fresh])
    name = index._chroma_collection_name("papers")
    for client in (stale, fresh):
        collection = client.create_collection(
            name=name,
            metadata={"ggbot_collection": "papers"},
        )
        index._upsert_collection(collection, [chunk])
    stale.collections[name].query_error = (
        "Internal error: Error creating hnsw segment reader: Nothing found on disk"
    )

    health = index.health_check([chunk], collection="papers")

    assert stale.closed is True
    assert index._client is fresh
    assert health["healthy"] is True
    assert health["collections"][0]["query_ok"] is True


def test_real_chroma_probe_rebuild_and_delete_lifecycle(tmp_path: Path):
    pytest.importorskip("chromadb")
    index = ChromaVectorIndex(tmp_path, persist_path=tmp_path / "real-chroma")
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=index,
    )
    client.vector_store_provider = "chroma"

    async def _run():
        initial_chroma_client = index._ensure_client()
        alpha = await client.ingest_text(
            "alpha real Chroma evidence",
            document_id="real-alpha",
            collection="a/b",
        )
        await client.ingest_text(
            "beta real Chroma evidence",
            document_id="real-beta",
            collection="a_b",
        )
        empty = await client.ingest_text(
            "empty collection real Chroma evidence",
            document_id="real-empty",
            collection="",
        )
        empty_hits = await client.search("empty collection", collection="", mode="dense")
        scoped = await client.rebuild_vector_index(collection="a_b")
        after_scoped_rebuild = index._ensure_client()
        index._ensure_client().create_collection(name="ggbot_rag_stale_collection")
        full = await client.rebuild_vector_index()
        after_full_rebuild = index._ensure_client()
        removed = await client.remove_document(alpha.doc_id, collection="a/b")
        return (
            empty,
            empty_hits,
            scoped,
            full,
            removed,
            initial_chroma_client,
            after_scoped_rebuild,
            after_full_rebuild,
        )

    (
        empty,
        empty_hits,
        scoped,
        full,
        removed,
        initial_chroma_client,
        after_scoped_rebuild,
        after_full_rebuild,
    ) = asyncio.run(_run())
    health = index.health_check(client.store.list_chunks())
    names = {
        index._collection_item_name(item)
        for item in index._list_collections(index._ensure_client())
    }
    alpha_collection = index._ensure_client().get_collection(
        name=index._chroma_collection_name("a/b")
    )

    assert [hit.document_id for hit in empty_hits] == [empty.doc_id]
    assert index._chroma_collection_name("a/b") != index._chroma_collection_name("a_b")
    assert scoped["rebuilt"] is True
    assert scoped["health"]["healthy"] is True
    assert full["rebuilt"] is True
    assert full["health"]["healthy"] is True
    assert full["rebuild_strategy"] == "fresh_database_swap"
    assert initial_chroma_client is not after_scoped_rebuild
    assert after_scoped_rebuild is not after_full_rebuild
    assert not list(tmp_path.glob("real-chroma.rebuild-*"))
    assert not list(tmp_path.glob("real-chroma.backup-*"))
    assert "ggbot_rag_stale_collection" not in names
    assert removed is True
    assert client.last_vector_status["status"] == "deleted"
    assert alpha_collection.count() == 0
    assert health["probe_performed"] is True
    assert health["healthy"] is True


def test_full_chroma_database_swap_rolls_back_when_final_probe_fails(
    tmp_path: Path,
    monkeypatch,
):
    pytest.importorskip("chromadb")
    persist_path = tmp_path / "rollback-chroma"
    index = ChromaVectorIndex(tmp_path, persist_path=persist_path)
    chunks = [
        LocalChunk(
            chunk_id="rollback_0001",
            document_id="rollback",
            text="authoritative source-backed chunk",
            collection="papers",
            embedding=[1.0, 0.0, 0.0],
        )
    ]
    index.upsert_chunks(chunks)
    assert index.health_check(chunks)["healthy"] is True

    monkeypatch.setattr(
        index,
        "health_check",
        lambda *args, **kwargs: {
            "healthy": False,
            "probe_performed": True,
            "error": "forced installed-path probe failure",
        },
    )

    with pytest.raises(RuntimeError, match="installed Chroma index failed health check"):
        index.rebuild(chunks)

    restored = ChromaVectorIndex(tmp_path, persist_path=persist_path)
    assert restored.health_check(chunks)["healthy"] is True
    assert not list(tmp_path.glob("rollback-chroma.rebuild-*"))
    assert not list(tmp_path.glob("rollback-chroma.backup-*"))
    restored._refresh_client()


def test_chroma_rebuild_replaces_legacy_and_redundant_collections(tmp_path: Path):
    rag = RAGClient(workspace=tmp_path, embedding_provider=StaticEmbeddingProvider())

    async def _ingest():
        await rag.ingest_text("Slash collection.", document_id="slash", collection="a/b")
        await rag.ingest_text("Underscore collection.", document_id="underscore", collection="a_b")

    asyncio.run(_ingest())
    chunks = rag.store.list_chunks()
    index = ChromaVectorIndex(tmp_path)
    fake_client = FakeChromaClient()
    index._client = fake_client
    fake_client.create_collection(
        name=index._legacy_chroma_collection_name("a/b"),
        metadata={"ggbot_collection": "a/b"},
    )
    fake_client.create_collection(
        name="ggbot_rag_stale_collection",
        metadata={"ggbot_collection": "deleted"},
    )
    fake_client.create_collection(
        name="ggbot_stage_deadbeef_orphan",
        metadata={"ggbot_staging": True},
    )

    result = index.rebuild(chunks)

    assert result["rebuilt"] is True
    assert index._chroma_collection_name("a/b") != index._chroma_collection_name("a_b")
    assert index._legacy_chroma_collection_name("a/b") not in fake_client.collections
    assert "ggbot_rag_stale_collection" not in fake_client.collections
    assert not any(name.startswith("ggbot_stage_") for name in fake_client.collections)
    assert result["health"]["healthy"] is True


def test_chroma_cleanup_removes_only_redundant_derived_collections(tmp_path: Path):
    index = ChromaVectorIndex(tmp_path)
    fake_client = FakeChromaClient()
    index._client = fake_client
    chunks = [
        LocalChunk(
            chunk_id="active_0001",
            document_id="active",
            text="active authoritative chunk",
            collection="papers",
            embedding=[1.0, 0.0],
        )
    ]
    index.upsert_chunks(chunks)
    active_name = index._chroma_collection_name("papers")
    fake_client.create_collection(
        name="ggbot_rag_stale_collection",
        metadata={"ggbot_collection": "deleted"},
    )
    fake_client.create_collection(
        name="ggbot_stage_deadbeef_orphan",
        metadata={"ggbot_staging": True},
    )

    preview = index.cleanup_redundant_collections(chunks)

    assert preview["dry_run"] is True
    assert preview["planned_collections"] == [
        "ggbot_rag_stale_collection",
        "ggbot_stage_deadbeef_orphan",
    ]
    assert "ggbot_rag_stale_collection" in fake_client.collections

    cleaned = index.cleanup_redundant_collections(chunks, dry_run=False)

    assert cleaned["cleaned"] is True
    assert cleaned["removed_collections"] == preview["planned_collections"]
    assert active_name in fake_client.collections
    assert fake_client.collections[active_name].count() == 1
    assert chunks[0].embedding == [1.0, 0.0]
    assert cleaned["health"]["healthy"] is True
    assert cleaned["health"]["redundant_collections"] == []


def test_chroma_scoped_rebuild_rejects_shared_legacy_collection(tmp_path: Path):
    rag = RAGClient(workspace=tmp_path, embedding_provider=StaticEmbeddingProvider())

    async def _ingest():
        await rag.ingest_text("Slash collection.", document_id="slash", collection="a/b")
        await rag.ingest_text("Underscore collection.", document_id="underscore", collection="a_b")

    asyncio.run(_ingest())
    index = ChromaVectorIndex(tmp_path)
    fake_client = FakeChromaClient()
    index._client = fake_client
    shared_name = index._legacy_chroma_collection_name("a/b")
    fake_client.create_collection(
        name=shared_name,
        metadata={"ggbot_collection": "a/b"},
    )

    with pytest.raises(RuntimeError, match="run a full rebuild"):
        index.rebuild(rag.store.list_chunks(), collection="a/b")

    assert shared_name in fake_client.collections


def test_chroma_collection_enumeration_reads_every_page(tmp_path: Path):
    index = ChromaVectorIndex(tmp_path)
    fake_client = FakeChromaClient()
    for number in range(205):
        fake_client.create_collection(name=f"ggbot_rag_page_{number:03d}")

    names = {
        index._collection_item_name(item)
        for item in index._list_collections(fake_client)
    }

    assert len(names) == 205
    assert "ggbot_rag_page_204" in names


def test_rag_client_records_vector_upsert_failure(tmp_path: Path):
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=UpsertFailingVectorIndex(),
    )
    client.vector_store_provider = "chroma"

    async def _run():
        await client.ingest_text(
            "Vector upsert failure should be visible.",
            document_id="upsert-fail",
            collection="papers",
        )
        return await client.stats(collection="papers")

    stats = asyncio.run(_run())

    assert client.last_vector_status["operation"] == "upsert"
    assert client.last_vector_status["status"] == "failed"
    assert "chroma upsert failed" in client.last_vector_status["error"]
    assert stats["vector_store"]["last_operation"]["status"] == "failed"


def test_rag_client_records_vector_delete_failure_but_removes_local_document(tmp_path: Path):
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=DeleteFailingVectorIndex(),
    )
    client.vector_store_provider = "chroma"

    async def _run():
        await client.ingest_text(
            "Vector delete failure should not block local deletion.",
            document_id="delete-fail",
            collection="papers",
        )
        removed = await client.remove_document("delete-fail", collection="papers")
        return removed

    removed = asyncio.run(_run())

    assert removed is True
    assert client.store.get_document_summary("delete-fail") is None
    assert client.last_vector_status["operation"] == "delete"
    assert client.last_vector_status["status"] == "failed"
    assert "chroma delete failed" in client.last_vector_status["error"]


class FakeProvider:
    async def chat(self, messages: list[Any], **kwargs: Any):
        return type("Response", (), {"content": "Diagram showing a retrieval pipeline with image captioning."})()


def test_rag_client_stitches_image_captions_into_chunks(tmp_path: Path):
    image = tmp_path / "figure.png"
    image.write_bytes(b"not-a-real-png-but-enough-for-data-url")
    gateway = type(
        "Gateway",
        (),
        {
            "agent_loop": type(
                "Loop",
                (),
                {
                    "config": type(
                        "Config",
                        (),
                        {
                            "workspace_path": tmp_path,
                            "research": SimpleNamespace(multimodal_enabled=True),
                        },
                    )(),
                    "provider": FakeProvider(),
                },
            )()
        },
    )()
    client = RAGClient(gateway=gateway, workspace=tmp_path)
    client.multimodal_enabled = True
    client.embedding_provider = None

    async def _run():
        await client.ingest_text(
            "Base paper text.",
            document_id="multimodal",
            image_paths=[image],
        )
        return await client.search("image captioning retrieval pipeline")

    hits = asyncio.run(_run())

    assert hits
    assert "image captioning" in hits[0].text.lower()
