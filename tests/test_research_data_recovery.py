"""Failure and restart contracts for durable paper/RAG state."""

import asyncio
from pathlib import Path

import pytest

from ggbot.research.papers import Paper
from ggbot.research.papers.batch import PaperBatchIngestService
from ggbot.research.papers.ingest import ingest_paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.rag.client import RAGClient
from ggbot.research.rag.embeddings import EmbeddingProvider
from ggbot.research.rag.local import LocalRAGStore


def test_paper_ingest_persists_failed_configured_vector_index(tmp_path: Path):
    class FailedVector:
        def upsert_chunks(self, chunks):
            raise RuntimeError("chroma upsert failed")

        def delete_document(self, doc_id):
            pass

    source = tmp_path / "source.md"
    source.write_text("# Reliable retrieval\n\nA scientific source.", encoding="utf-8")
    store = PaperStore(tmp_path)
    rag = RAGClient(workspace=tmp_path, vector_index=FailedVector())
    rag.vector_store_provider = "chroma"
    result = asyncio.run(ingest_paper(
        store=store, rag_client=rag, title="Reliable retrieval", source_path=source,
        workspace=tmp_path,
    ))
    assert result.rag["indexed"] is False
    assert result.rag["status"] == "failed"
    assert "chroma upsert failed" in result.rag["error"]
    assert store.get(result.paper.paper_id).extra["rag_status"] == result.rag
    assert rag.store.get_document_chunks(result.paper.paper_id) == []
    assert Path(result.paper.pdf_path).is_file()
    assert source.exists()


def test_bm25_does_not_load_configured_embedding(tmp_path: Path):
    class UnavailableEmbedding(EmbeddingProvider):
        async def embed_texts(self, texts):
            raise AssertionError("BM25 must not load a semantic model")

    rag = RAGClient(workspace=tmp_path, embedding_provider=UnavailableEmbedding())
    rag.vector_store_provider = "chroma"
    rag.store.ingest_text("Sparse keyword retrieval", document_id="sparse")
    results = asyncio.run(rag.search("keyword", mode="bm25"))
    assert [hit.document_id for hit in results] == ["sparse"]


def test_evaluation_recalls_all_relevant_documents(tmp_path: Path):
    rag = RAGClient(workspace=tmp_path)
    rag.retrieval_mode = "bm25"
    rag.store.ingest_text("alpha query", document_id="a")
    rag.store.ingest_text("beta unrelated", document_id="b")
    report = asyncio.run(rag.evaluate([
        {"query": "alpha", "expected_document_ids": ["a", "b", "a"]},
        {"query": "missing", "expected_document_ids": ["b"]},
    ], top_k=1))
    assert report["recall_at_k"] == 0.25
    assert report["hit_rate_at_k"] == 0.5
    assert report["mrr"] == 0.5
    assert report["results"][0]["relevant_count"] == 2
    assert report["results"][0]["retrieved_relevant_count"] == 1


def test_paper_write_failure_preserves_previous_snapshot(tmp_path: Path, monkeypatch):
    import ggbot.research.storage as storage

    store = PaperStore(tmp_path)
    collection = store.create_collection("Original")
    store.add(Paper(paper_id="p", title="Original", collection_id=collection["collection_id"]))
    before = {path.name: path.read_bytes() for path in (store._path, store._collections_path)}

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as fault:
        fault.setattr(storage, "atomic_write", fail_write)
        with pytest.raises(OSError, match="disk full"):
            store.update_collection(collection["collection_id"], name="Uncommitted")
    assert {path.name: path.read_bytes() for path in (store._path, store._collections_path)} == before
    assert store.get("p").collection == "Original"
    assert store.get_collection(collection["collection_id"]).name == "Original"


@pytest.mark.parametrize("kind", ["paper", "rag"])
def test_interrupted_file_set_commit_recovers(tmp_path: Path, monkeypatch, kind: str):
    import ggbot.research.storage as storage

    if kind == "paper":
        store = PaperStore(tmp_path)
        collection = store.create_collection("Before")
        store.add(Paper(paper_id="p", title="Example", collection_id=collection["collection_id"]))
        second_file = "collections.jsonl"
        mutate = lambda: store.update_collection(collection["collection_id"], name="After")
    else:
        store = LocalRAGStore(tmp_path)
        store.ingest_text("Before content", document_id="d")
        second_file = "chunks.jsonl"
        mutate = lambda: store.ingest_text("After content", document_id="d", title="After")
    real_write = storage.atomic_write

    def interrupted_write(path, content):
        if path.name == second_file:
            raise OSError("interrupted after first snapshot replacement")
        real_write(path, content)

    with monkeypatch.context() as fault:
        fault.setattr(storage, "atomic_write", interrupted_write)
        with pytest.raises(OSError, match="interrupted"):
            mutate()
    assert store._files.journal.exists()
    if kind == "paper":
        recovered = PaperStore(tmp_path)
        assert recovered.get("p").collection == "After"
        assert recovered.get_collection(collection["collection_id"]).name == "After"
    else:
        recovered = LocalRAGStore(tmp_path)
        assert recovered.get_document_summary("d").title == "After"
        assert [chunk.text for chunk in recovered.get_document_chunks("d")] == ["After content"]
    assert not store._files.journal.exists()


def test_store_instances_reload_before_writing(tmp_path: Path):
    first = PaperStore(tmp_path)
    second = PaperStore(tmp_path)
    collection = first.create_collection("Shared")
    first.add(Paper(paper_id="a", title="A", collection_id=collection["collection_id"]))
    second.add(Paper(paper_id="b", title="B", collection_id=collection["collection_id"]))
    assert {paper.paper_id for paper in first.list()} == {"a", "b"}
    rag_first = LocalRAGStore(tmp_path)
    rag_second = LocalRAGStore(tmp_path)
    rag_first.ingest_text("alpha", document_id="a")
    rag_second.ingest_text("beta", document_id="b")
    assert {doc.doc_id for doc in rag_first.list_documents()} == {"a", "b"}


@pytest.mark.parametrize("has_paper_checkpoint", [True, False])
def test_batch_restart_resumes_index_without_duplicate_paper(tmp_path: Path, has_paper_checkpoint: bool):
    source = tmp_path / "resume.md"
    source.write_text("# Resume\n\nRecovery preserves source files.", encoding="utf-8")

    async def run():
        store = PaperStore(tmp_path)
        rag = RAGClient(workspace=tmp_path)
        service = PaperBatchIngestService(workspace=tmp_path, paper_store=store, rag_client=rag)
        job = service.create_batch([{"source_path": str(source)}], start=False)
        result = await ingest_paper(
            store=store, rag_client=rag, title="", source_path=source, workspace=tmp_path,
            index_rag=False,
        )
        service.store.update_item(
            job["batch_id"], "item_1", status="indexing",
            paper_id=result.paper.paper_id if has_paper_checkpoint else "",
        )
        restarted = PaperBatchIngestService(workspace=tmp_path, paper_store=store, rag_client=rag)
        assert await restarted.recover_pending() == 1
        await asyncio.gather(*list(restarted._tasks.values()))
        assert await restarted.recover_pending() == 0
        return restarted.get_status(job["batch_id"]), store, rag

    job, store, rag = asyncio.run(run())
    assert job["status"] == "completed"
    assert job["items"][0]["status"] in {"imported", "duplicate"}
    assert job["items"][0]["rag"]["indexed"] is True
    assert store.count() == 1
    assert rag.store.count_chunks() >= 1
    assert source.exists()


def test_batch_shutdown_keeps_unfinished_work_recoverable(tmp_path: Path, monkeypatch):
    async def run():
        entered = asyncio.Event()
        service = PaperBatchIngestService(workspace=tmp_path, paper_store=PaperStore(tmp_path))

        async def blocked(*args):
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(service, "_ingest_item", blocked)
        job = service.create_batch([{"source_path": "unused"}])
        await entered.wait()
        await service.shutdown()
        current = service.get_status(job["batch_id"])
        assert current["status"] == "queued"
        assert current["items"][0]["status"] == "queued"
        assert service.store.unfinished_ids() == [job["batch_id"]]
    asyncio.run(run())


def test_batch_shutdown_does_not_launch_jobs_created_while_draining(tmp_path: Path, monkeypatch):
    source = tmp_path / "queued.md"
    source.write_text("# Queue survives shutdown\n\nDurable source.", encoding="utf-8")

    async def run():
        entered = asyncio.Event()
        cancelling = asyncio.Event()
        release_cancel = asyncio.Event()
        service = PaperBatchIngestService(workspace=tmp_path, paper_store=PaperStore(tmp_path))
        actual_ingest = service._ingest_item

        async def blocked(*args):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelling.set()
                await release_cancel.wait()
                raise

        monkeypatch.setattr(service, "_ingest_item", blocked)
        first = service.create_batch([{"source_path": str(source)}])
        await entered.wait()
        shutdown = asyncio.create_task(service.shutdown())
        await cancelling.wait()
        second = service.create_batch([{"source_path": str(source)}])
        service.start(second["batch_id"])
        assert second["batch_id"] not in service._tasks
        assert service.get_status(second["batch_id"])["status"] == "queued"
        release_cancel.set()
        await shutdown
        assert not service._tasks
        service.start(second["batch_id"])
        assert not service._tasks

        monkeypatch.setattr(service, "_ingest_item", actual_ingest)
        assert await service.recover_pending() == 2
        await asyncio.gather(*list(service._tasks.values()))
        assert service.get_status(first["batch_id"])["status"] == "completed"
        assert service.get_status(second["batch_id"])["status"] == "completed"
        assert service.paper_store.count() == 1

    asyncio.run(run())
