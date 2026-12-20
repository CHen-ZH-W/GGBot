"""Chroma health, cleanup and rebuild operations."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ggbot.research.rag.client import RAGClient
from ggbot.research.rag.local import LocalChunk
from ggbot.research.rag.vector import ChromaVectorIndex
from tests.vector_fakes import FakeChromaClient, StaticEmbeddingProvider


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
    # Old Chroma rows can outlive the local catalogue revision.
    for row in collection.rows.values():
        row["metadata"].update(topic_tags='["old"]', source_type="tech_report", version="v1")

    hits = index.search(
        [1.0, 0.0],
        top_k=5,
        collections=["papers"],
        document_id="target",
    )

    assert hits
    assert {hit.metadata["document_id"] for hit in hits} == {"target"}
    assert all({"topic_tags", "source_type", "version"}.isdisjoint(hit.metadata) for hit in hits)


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


def test_scoped_rebuild_final_probe_failure_restores_original_collections(tmp_path, monkeypatch):
    rag = RAGClient(workspace=tmp_path, embedding_provider=StaticEmbeddingProvider())
    asyncio.run(rag.ingest_text("Known good.", document_id="known", collection="papers"))
    asyncio.run(rag.ingest_text("Other.", document_id="other", collection="other"))
    index = ChromaVectorIndex(tmp_path)
    fake = index._client = FakeChromaClient()
    chunks = rag.store.list_chunks()
    index.upsert_chunks(chunks)
    old = dict(fake.collections)
    monkeypatch.setattr(index, "health_check", lambda *a, **kw: {"healthy": False})
    with pytest.raises(RuntimeError, match="failed health check"):
        index.rebuild(chunks, collection="papers")
    assert fake.collections == old
    assert all(c.count() == 1 for c in fake.collections.values())
