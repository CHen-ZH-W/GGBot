"""Paper ingestion, managed sources and PDF indexing."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

from ggbot.research.papers.ingest import PaperMetadataEnricher
from ggbot.research.papers.store import PaperStore
from ggbot.research.papers.tools import PaperListTool, PaperIngestTool, PaperSearchTool
from ggbot.research.rag.client import RAGClient
from ggbot.tools.base import ToolContext
from tests.paper_provider_fakes import SequenceChatProvider, StaticChatProvider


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


def test_paper_ingest_uses_only_existing_collection_ids(tmp_path: Path):
    classified_source = tmp_path / "classified.md"
    unclassified_source = tmp_path / "unclassified.md"
    classified_source.write_text("# Classified\n\nAgent systems.", encoding="utf-8")
    unclassified_source.write_text("# Unclassified\n\nNo clear category.", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    existing = paper_store.create_collection("Agents")
    list_tool = PaperListTool(paper_store)
    ingest_tool = PaperIngestTool(paper_store)
    ingest_properties = ingest_tool.parameters["properties"]
    assert "collection_id" in ingest_properties
    assert "collection" not in ingest_properties
    ctx = ToolContext(workspace=tmp_path)

    async def _run():
        listed = await list_tool.execute({"scope": "collections"}, ctx)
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


def test_full_text_upgrades_watcher_metadata_and_preserves_user_edits(tmp_path):
    from ggbot.research.watcher.sources import WatchItem
    from ggbot.research.watcher.store import WatcherStore

    store = PaperStore(tmp_path)
    collection = store.create_collection("Reading")
    watcher = WatcherStore(tmp_path, paper_store=store)
    watcher.add_items([WatchItem("arxiv:item", "Existing catalogue entry", authors=["Original author"])])
    assert watcher.ingest("arxiv:item", collection_id=collection["collection_id"])
    assert watcher.get_status("arxiv:item") == "metadata_only"
    paper_id = store.list()[0].paper_id
    store.add_note(paper_id, "Keep this note")
    store.update_metadata(paper_id, tags=["reading-group"], extra={"source_type": "tech_report"})
    source = tmp_path / "attached.md"
    source.write_text("# Existing catalogue entry\n\nA searchable lemon orchard.", encoding="utf-8")
    rag = RAGClient(workspace=tmp_path)
    tool = PaperIngestTool(store, rag)
    ctx = ToolContext(workspace=tmp_path)
    attached = asyncio.run(tool.execute({"source_path": str(source)}, ctx))
    paper = PaperStore(tmp_path).get(paper_id)
    assert not attached.is_error and "Duplicate" not in attached.output
    assert store.count() == 1 and Path(paper.pdf_path).read_bytes() == source.read_bytes()
    assert paper.notes_summary == "Keep this note" and paper.collection_id == collection["collection_id"]
    assert paper.authors == ["Original author"] and "reading-group" in paper.tags
    assert watcher.get_status("arxiv:item") == "ingested"
    hits = asyncio.run(rag.search("orchard", mode="bm25", filters={"source_type": "tech_report"}))
    assert [hit.document_id for hit in hits] == [paper_id]
    retried = asyncio.run(tool.execute({"title": paper.title, "source_path": paper.pdf_path}, ctx))
    assert "Duplicate" in retried.output and Path(paper.pdf_path).is_file()
