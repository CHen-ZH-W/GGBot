"""Bibliographic metadata extraction and enrichment."""

from __future__ import annotations

import asyncio
from pathlib import Path

from ggbot.research.papers.ingest import PaperMetadataEnricher, ingest_paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.papers.tools import PaperIngestTool, PaperSearchTool
from ggbot.research.rag.client import RAGClient
from ggbot.tools.base import ToolContext
from tests.paper_provider_fakes import SequenceChatProvider, StaticChatProvider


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
