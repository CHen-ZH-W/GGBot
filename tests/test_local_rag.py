"""Local document storage, query filters and retrieval statistics."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

from ggbot.research.rag.client import RAGClient
from ggbot.research.rag.local import LocalRAGStore
from ggbot.research.rag.query import QueryProcessor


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


def test_filter_applies_to_candidates_before_small_top_k_in_each_mode(tmp_path):
    from ggbot.research.papers.library_tools import PaperSearchTool
    from ggbot.research.papers.store import PaperStore
    from ggbot.tools.base import ToolContext
    from tests.vector_fakes import FakeVectorIndex, StaticEmbeddingProvider

    client = RAGClient(workspace=tmp_path, embedding_provider=StaticEmbeddingProvider(),
                       vector_index=FakeVectorIndex())
    tool = PaperSearchTool(PaperStore(tmp_path), client)

    async def run():
        for i in range(24):
            await client.ingest_text("orchard orchard orchard", document_id=f"blog-{i}",
                                     metadata={"source_type": "blog"})
        await client.ingest_text("Five trees grow in this orchard.", document_id="paper-only",
                                 metadata={"source_type": "paper"})
        for mode in ("bm25", "dense", "hybrid"):
            client.retrieval_mode = mode
            for k in (1, 2):
                hits = await client.search("orchard", top_k=k, filters={"source_type": "paper"})
                assert [h.document_id for h in hits] == ["paper-only"]
            response = await tool.execute({"query": "orchard", "top_k": 1, "source_type": "paper"},
                                          ToolContext(workspace=tmp_path))
            assert "paper-only" in response.output and "blog-" not in response.output

    asyncio.run(run())


def test_query_processor_preserves_research_identifiers_and_urls():
    query = "arxiv:2411.12345 doi:10.1234/abc https://example.org/paper"
    result = QueryProcessor().process(f"tag:rag {query}")
    assert result.filters == {"tags": ["rag"]}
    assert result.search_query == query
