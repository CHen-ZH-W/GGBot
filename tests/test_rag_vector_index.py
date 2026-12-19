"""Vector search, synchronization and index recovery."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ggbot.research.papers import Paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.rag.client import RAGClient
from tests.vector_fakes import (
    DeleteFailingVectorIndex,
    FakeVectorIndex,
    LeakyVectorIndex,
    RebuildableVectorIndex,
    SearchFailingVectorIndex,
    StaticEmbeddingProvider,
    UpsertFailingVectorIndex,
)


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
            vector_index=FakeVectorIndex(),
        )
        client.vector_store_provider = "chroma"
        await client.ingest_path(
            source,
            document_id="strict-reindex",
            collection="papers",
        )
        client.vector_index = vector_index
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


def test_rag_client_records_vector_upsert_failure(tmp_path: Path):
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=UpsertFailingVectorIndex(),
    )
    client.vector_store_provider = "chroma"

    async def _run():
        with pytest.raises(RuntimeError, match="configured vector index failed"):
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


def test_rag_client_retains_local_document_when_vector_deletion_fails(tmp_path: Path):
    client = RAGClient(
        workspace=tmp_path,
        embedding_provider=StaticEmbeddingProvider(),
        vector_index=DeleteFailingVectorIndex(),
    )
    client.vector_store_provider = "chroma"

    async def _run():
        await client.ingest_text(
            "Vector delete failure keeps recoverable local data.",
            document_id="delete-fail",
            collection="papers",
        )
        with pytest.raises(RuntimeError, match="chroma delete failed"):
            await client.remove_document("delete-fail", collection="papers")

    asyncio.run(_run())

    assert client.store.get_document_summary("delete-fail") is not None
    assert client.store.get_document_chunks("delete-fail")
    assert client.last_vector_status["status"] == "failed"
    assert "chroma delete failed" in client.last_vector_status["error"]


@pytest.mark.asyncio
async def test_rebuild_stages_source_repair_and_retains_prior_revision_on_failure(tmp_path, monkeypatch):
    vector = RebuildableVectorIndex()
    rag = RAGClient(workspace=tmp_path, embedding_provider=StaticEmbeddingProvider(), vector_index=vector)
    rag.vector_store_provider = "chroma"
    path = tmp_path / "article.md"
    path.write_text("# Article\n\nOriginal corpus.")
    paper = Paper(paper_id="paper-a", title="Article", pdf_path=str(path))
    assert (await rag.rebuild_vector_index(papers=[paper]))["rebuilt"]
    old = rag.store.get_document_summary(paper.paper_id)
    root = tmp_path / old.metadata["multimodal_artifact"]
    path.write_text("# Article\n\nA different paragraph for this revised source.")
    missing = Paper(paper_id="missing", title="Missing", pdf_path=str(tmp_path / "missing.md"))
    assert not (await rag.rebuild_vector_index(papers=[paper, missing]))["rebuilt"]
    assert rag.store.get_document_summary(paper.paper_id) == old
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise RuntimeError("failed swap")
        patch.setattr(vector, "rebuild", fail)
        result = await rag.rebuild_vector_index(papers=[paper])
        assert not result["rebuilt"] and "failed swap" in result["error"]
    assert sorted(root.parent.iterdir()) == [root]
    assert "Original corpus" in rag.store.get_document_chunks(paper.paper_id)[0].text
    assert not vector.upserted and not vector.deleted
    result = await rag.rebuild_vector_index(papers=[paper])
    assert result["rebuilt"] and result["recovery"]["recovered"] == 1
    assert not root.exists()
    assert "different paragraph" in rag.store.get_document_chunks(paper.paper_id)[0].text


@pytest.mark.asyncio
async def test_refresh_never_publishes_stale_embeddings_or_overwrites_concurrent_ingest(tmp_path, monkeypatch):
    vector = RebuildableVectorIndex()
    rag = RAGClient(workspace=tmp_path, vector_index=vector, embedding_provider=StaticEmbeddingProvider())
    await rag.ingest_text("Initial evidence.", document_id="initial")

    async def rotated(texts):
        return [[0., 1.] for _ in texts]

    monkeypatch.setattr(rag.embedding_provider, "embed_texts", rotated)
    with monkeypatch.context() as patch:
        patch.setattr(vector, "rebuild", lambda *a, **kw: {"rebuilt": False, "error": "failed"})
        result = await rag.rebuild_vector_index(refresh_embeddings=True)
        assert not result["rebuilt"]
        assert rag.store.list_chunks()[0].embedding == [1., 0.]
    with monkeypatch.context() as patch:
        def fail_local(*args):
            raise OSError("simulated write failure")
        patch.setattr(rag.store, "replace_snapshot", fail_local)
        result = await rag.rebuild_vector_index(refresh_embeddings=True)
        assert not result["rebuilt"]
        assert vector.rebuild_calls[-2]["chunks"][0].embedding == [0., 1.]
        assert vector.rebuild_calls[-1]["chunks"][0].embedding == [1., 0.]

    async def intervening_change(texts):
        other = RAGClient(workspace=tmp_path)
        other.store.ingest_text("New arrival.", document_id="new")
        return await rotated(texts)

    monkeypatch.setattr(rag.embedding_provider, "embed_texts", intervening_change)
    result = await rag.rebuild_vector_index(refresh_embeddings=True)
    assert not result["rebuilt"] and "changed during rebuild" in result["error"]
    assert len(vector.rebuild_calls) == 2
    assert rag.store.get_document_summary("new")
    assert rag.store.get_document_chunks("initial")[0].embedding == [1., 0.]


@pytest.mark.asyncio
async def test_plain_text_reindex_failure_leaves_original_local_content(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Original text.")
    client = RAGClient(workspace=tmp_path, embedding_provider=StaticEmbeddingProvider(),
                       vector_index=FakeVectorIndex())
    client.vector_store_provider = "chroma"
    await client.ingest_path(path, document_id="notes")
    path.write_text("Updated text.")
    client.vector_index = UpsertFailingVectorIndex()
    assert not (await client.reindex_document("notes"))["indexed"]
    assert client.store.get_document_chunks("notes")[0].text == "Original text."
