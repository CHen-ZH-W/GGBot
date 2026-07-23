"""Tests for ggbot's embedded local RAG."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ggbot.bus.events import ChatResponse, ToolCall
from ggbot.research.papers.batch import PaperBatchIngestService
from ggbot.research.papers.ingest import PaperMetadataEnricher
from ggbot.research.papers.store import PaperStore
from ggbot.research.papers.tools import PaperBatchIngestTool, PaperBatchStatusTool, PaperIngestTool, PaperSearchTool
from ggbot.research.pdf import extract_pdf
from ggbot.research.rag.client import RAGClient
from ggbot.research.rag.embeddings import EmbeddingProvider
from ggbot.research.rag.local import LocalRAGStore
from ggbot.research.rag.query import QueryProcessor
from ggbot.research.rag.vector import VectorSearchHit
from ggbot.tools.base import ToolContext


class StaticChatProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        return ChatResponse(content=self.content)


class SequenceChatProvider:
    def __init__(self, contents: list[str]) -> None:
        self.contents = contents
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        index = min(len(self.calls) - 1, len(self.contents) - 1)
        return ChatResponse(content=self.contents[index])


class ToolCallMetadataProvider:
    def __init__(self) -> None:
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        return ChatResponse(
            content="metadata is attached as a tool call",
            tool_calls=[
                ToolCall(
                    id="tc_metadata",
                    name="set_paper_metadata",
                    arguments={
                        "title": "Tool Metadata Import",
                        "authors": ["Ada Lovelace"],
                        "year": 2026,
                        "tags": ["structured-output"],
                        "source_type": "paper",
                    },
                )
            ],
        )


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
        metadata={"tags": ["old"]},
    )

    updated = store.update_document_metadata(
        doc.doc_id,
        collection="reviewed",
        metadata={"tags": ["rag", "agents"]},
    )

    assert updated is True
    assert store.get_document_summary(doc.doc_id, collection="inbox") is None
    summary = store.get_document_summary(doc.doc_id, collection="reviewed")
    assert summary is not None
    assert summary.metadata["tags"] == ["rag", "agents"]
    chunks = store.get_document_chunks(doc.doc_id, collection="reviewed")
    assert chunks
    assert all(chunk.collection == "reviewed" for chunk in chunks)
    assert all(chunk.metadata["tags"] == ["rag", "agents"] for chunk in chunks)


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


def test_paper_ingest_indexes_local_file_for_paper_search(tmp_path: Path):
    source = tmp_path / "rag-note.md"
    source.write_text(
        "Local RAG should work without MCP or any external retrieval server.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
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


def test_paper_batch_ingest_tool_returns_compact_batch_summary(tmp_path: Path):
    source_one = tmp_path / "first.md"
    source_two = tmp_path / "second.md"
    source_one.write_text("# First Batch Tool Paper\n\nBatch import retrieval text.", encoding="utf-8")
    source_two.write_text("# Second Batch Tool Paper\n\nBatch import memory text.", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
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
                    {"source_path": str(source_one), "title": "First Batch Tool Paper"},
                    {"source_path": str(source_two), "title": "Second Batch Tool Paper"},
                ],
                "collection": "batch-tools",
                "tags": ["batch"],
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

    assert not result.is_error
    assert "Paper batch queued: 2 item(s)." in result.output
    assert "First Batch Tool Paper" not in result.output
    assert status is not None
    assert "imported=2" in status.output
    assert paper_store.count() == 2


def test_paper_ingest_records_evidence_metadata_for_filtered_search(tmp_path: Path):
    source = tmp_path / "company-blog.md"
    source.write_text(
        "# Production RAG\n\nOfficial deployment notes mention reranking latency budgets.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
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


def test_metadata_model_prefers_tool_call_arguments() -> None:
    provider = ToolCallMetadataProvider()
    enricher = PaperMetadataEnricher(provider)

    metadata = asyncio.run(enricher.enrich(text_preview="Structured tool output."))

    assert provider.calls
    assert provider.calls[0][1]["tools"][0]["name"] == "set_paper_metadata"
    assert metadata.title == "Tool Metadata Import"
    assert metadata.authors == ["Ada Lovelace"]
    assert metadata.year == 2026
    assert metadata.tags == ["structured-output"]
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

    @property
    def available(self) -> bool:
        return True

    @property
    def status(self) -> dict[str, Any]:
        return {"provider": "chroma", "available": True, "path": "fake"}

    def upsert_chunks(self, chunks: list[Any]) -> None:
        self.upserted.extend(chunks)

    def search(self, query_embedding: list[float], *, top_k: int, collections: list[str]):
        self.searched_collections.append(list(collections))
        return [
            VectorSearchHit(chunk_id=chunk.chunk_id, score=0.99, metadata=chunk.metadata)
            for chunk in self.upserted
            if chunk.collection in collections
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
