"""Failure boundaries when LocalRAG publishes text and page artifacts together."""

from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter

from ggbot.research.rag import colpali, structured
from ggbot.research.rag.chunks import LocalChunk
from ggbot.research.rag.client import RAGClient
from ggbot.research.rag.processing_runtime import artifact_parent
from tests.vector_fakes import FakeVectorIndex, StaticEmbeddingProvider


class ReplacingVectors(FakeVectorIndex):
    def delete_document(self, doc_id, *, collection=None):
        super().delete_document(doc_id, collection=collection)
        self.upserted[:] = [
            c
            for c in self.upserted
            if c.document_id != doc_id or (collection is not None and c.collection != collection)
        ]


def client_for(workspace, vectors):
    client = RAGClient(
        workspace=workspace, embedding_provider=StaticEmbeddingProvider(), vector_index=vectors
    )
    client.research = SimpleNamespace(pdf_parser="mineru", colpali_enabled=True)
    client.vector_store_provider = "chroma"
    return client


def source_pdf(workspace, revision):
    path = workspace / f"{revision}.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    writer.add_metadata({"/Title": revision})
    writer.write(path)
    return path


async def text_worker(snapshot, dest, doc_id, research):
    dest.mkdir()
    revision = snapshot.stem
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    (dest / "document.json").write_text(
        json.dumps({"source": {"sha256": digest, "pages": 1}, "blocks": []})
    )
    (dest / "objects.json").write_text("{}")
    return [
        LocalChunk(
            f"{doc_id}-{revision}",
            doc_id,
            f"{revision} evidence",
            metadata={"kind": "body", "pages": [1]},
        )
    ]


async def page_worker(snapshot, dest, doc_id, research):
    dest.mkdir()
    (dest / "page-vector-marker").write_text(snapshot.stem)


@pytest.fixture
def setup_index(tmp_path, monkeypatch):
    monkeypatch.setattr(structured, "prepare_structured_pdf", text_worker)
    monkeypatch.setattr(colpali, "build_page_index", page_worker)
    vectors = ReplacingVectors()
    return client_for(tmp_path, vectors), vectors


async def ingest(client, path):
    return await client.ingest_path(path, collection="papers", document_id="paper")


async def assert_revision(client, vectors, source):
    # Reopen LocalRAG's authoritative files so an uncommitted in-memory view cannot pass.
    reopened = client_for(client.workspace, vectors)
    document = reopened.store.get_document_summary("paper")
    assert document.source_path == str(source)
    assert document.source_hash == hashlib.sha256(source.read_bytes()).hexdigest()
    current = reopened.workspace / document.metadata["multimodal_artifact"]
    assert (current / "visual/page-vector-marker").read_text() == source.stem
    assert (
        json.loads((current / "structured/document.json").read_text())["source"]["sha256"]
        == document.source_hash
    )
    assert list(artifact_parent(client.workspace, "paper").iterdir()) == [current]
    chunks = reopened.store.get_document_chunks("paper")
    assert [c.text for c in chunks] == [f"{source.stem} evidence"]
    assert [c.chunk_id for c in vectors.upserted] == [chunks[0].chunk_id]
    hits = await reopened.search("evidence", collection="papers", document_id="paper", mode="dense")
    assert [hit.chunk_id for hit in hits] == [chunks[0].chunk_id]
    return current


def test_failed_page_worker_preserves_published_revision_and_retry_replaces_it(
    tmp_path, monkeypatch, setup_index
):
    client, vectors = setup_index
    old, new = (source_pdf(tmp_path, name) for name in ("old", "new"))

    async def run():
        await ingest(client, old)
        original_path = await assert_revision(client, vectors, old)

        async def failing_visual(snapshot, dest, doc_id, research):
            await page_worker(snapshot, dest, doc_id, research)
            raise RuntimeError("page encoder stopped after writing its first file")

        monkeypatch.setattr(colpali, "build_page_index", failing_visual)
        result = await client.reindex_document("paper", source_path=new)
        assert not result["indexed"] and "page encoder stopped" in result["error"]
        assert await assert_revision(client, vectors, old) == original_path

        monkeypatch.setattr(colpali, "build_page_index", page_worker)
        result = await client.reindex_document("paper", source_path=new)
        assert result["indexed"]
        assert await assert_revision(client, vectors, new) != original_path
        assert not original_path.exists()

    asyncio.run(asyncio.wait_for(run(), 8))


def test_partial_vector_write_restores_old_vectors_files_and_source(
    tmp_path, monkeypatch, setup_index
):
    client, vectors = setup_index
    old, new = (source_pdf(tmp_path, name) for name in ("original", "replacement"))

    async def run():
        await ingest(client, old)
        original_path = await assert_revision(client, vectors, old)
        write = vectors.upsert_chunks

        def partial_failure(chunks):
            write(chunks[:1])
            if any(c.text == "replacement evidence" for c in chunks):
                raise RuntimeError("vector batch failed after the first write")

        monkeypatch.setattr(vectors, "upsert_chunks", partial_failure)
        with pytest.raises(RuntimeError, match="vector batch failed"):
            await ingest(client, new)
        assert await assert_revision(client, vectors, old) == original_path

    asyncio.run(asyncio.wait_for(run(), 8))


def test_concurrent_slow_preparation_cannot_replace_a_newer_commit(
    tmp_path, monkeypatch, setup_index
):
    client, vectors = setup_index
    old, slow, fast = (source_pdf(tmp_path, name) for name in ("baseline", "slow", "fast"))

    async def run():
        await ingest(client, old)
        started, release = asyncio.Event(), asyncio.Event()

        async def pause_slow(snapshot, dest, doc_id, research):
            if snapshot.stem == "slow":
                started.set()
                await release.wait()
            return await text_worker(snapshot, dest, doc_id, research)

        monkeypatch.setattr(structured, "prepare_structured_pdf", pause_slow)
        task = asyncio.create_task(ingest(client, slow))
        try:
            await asyncio.wait_for(started.wait(), 5)
            independent = client_for(tmp_path, vectors)
            await ingest(independent, fast)
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="changed during indexing"):
            await task
        await assert_revision(client, vectors, fast)

    asyncio.run(asyncio.wait_for(run(), 8))


def test_cancellation_joins_inflight_worker_before_staging_cleanup(
    tmp_path, monkeypatch, setup_index
):
    client, vectors = setup_index
    old, new = (source_pdf(tmp_path, name) for name in ("stable", "cancelled"))

    async def run():
        await ingest(client, old)
        started, finished = asyncio.Event(), asyncio.Event()

        async def slow_visual(snapshot, dest, doc_id, research):
            await page_worker(snapshot, dest, doc_id, research)
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                assert snapshot.is_file() and dest.is_dir()
                finished.set()

        monkeypatch.setattr(colpali, "build_page_index", slow_visual)
        task = asyncio.create_task(ingest(client, new))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()
        await assert_revision(client, vectors, old)

    asyncio.run(asyncio.wait_for(run(), 8))


def test_replacing_pdf_with_markdown_removes_only_the_replaced_artifact(tmp_path, setup_index):
    client, vectors = setup_index
    pdf = source_pdf(tmp_path, "initial")
    other = source_pdf(tmp_path, "other")
    md = tmp_path / "note.md"
    md.write_text("# Replacement\n\nMarkdown evidence for the revised paper.")

    async def run():
        first = await ingest(client, pdf)
        untouched = await client.ingest_path(other, document_id="another", collection="papers")
        old_root = tmp_path / first.metadata["multimodal_artifact"]
        untouched_root = tmp_path / untouched.metadata["multimodal_artifact"]
        result = await client.reindex_document("paper", source_path=md)
        assert result["indexed"]
        reopened = client_for(tmp_path, vectors)
        doc = reopened.store.get_document_summary("paper")
        assert doc.source_path == str(md) and doc.metadata["doc_type"] == "md"
        current = tmp_path / doc.metadata["multimodal_artifact"]
        assert doc.metadata["colpali_indexed"] is False and "pdf_backend" not in doc.metadata
        assert (current / "structured/source.md").read_bytes() == md.read_bytes()
        assert not old_root.exists() and list(artifact_parent(tmp_path, "paper").iterdir()) == [current]
        assert (untouched_root / "visual/page-vector-marker").read_text() == "other"
        chunks = reopened.store.get_document_chunks("paper")
        assert [c.chunk_id for c in vectors.upserted if c.document_id == "paper"] == [
            c.chunk_id for c in chunks
        ]
        assert all(c.metadata["multimodal_artifact"] == doc.metadata["multimodal_artifact"] for c in chunks)
        assert any(
            "Markdown evidence" in h.text
            for h in await reopened.search("Markdown", document_id="paper", mode="dense")
        )

    asyncio.run(asyncio.wait_for(run(), 8))


def test_unavailable_vector_store_cannot_leave_an_unpublished_revision(
    tmp_path, monkeypatch, setup_index
):
    client, vectors = setup_index
    old, new = (source_pdf(tmp_path, name) for name in ("retained", "offline"))

    async def run():
        await ingest(client, old)
        active = await assert_revision(client, vectors, old)

        def unavailable(*args, **kwargs):
            raise RuntimeError("vector store unavailable before deletion")

        monkeypatch.setattr(vectors, "delete_document", unavailable)
        with pytest.raises(RuntimeError, match="vector store unavailable"):
            await ingest(client, new)
        assert await assert_revision(client, vectors, old) == active

    asyncio.run(asyncio.wait_for(run(), 8))


@pytest.mark.parametrize(
    "already_committed", [False, True], ids=["before-disk-commit", "after-disk-commit"]
)
def test_authoritative_store_failure_honors_the_revision_recovered_from_disk(
    tmp_path, monkeypatch, setup_index, already_committed
):
    client, vectors = setup_index
    old, new = (source_pdf(tmp_path, name) for name in ("before", "after"))

    async def run():
        await ingest(client, old)
        previous = await assert_revision(client, vectors, old)
        save = client.store._save

        def interrupted_save():
            if already_committed:
                save()
            raise OSError("interrupted LocalRAG write")

        monkeypatch.setattr(client.store, "_save", interrupted_save)
        if already_committed:
            await ingest(client, new)
            assert await assert_revision(client, vectors, new) != previous
            assert not previous.exists()
        else:
            with pytest.raises(OSError, match="interrupted LocalRAG write"):
                await ingest(client, new)
            assert await assert_revision(client, vectors, old) == previous

    asyncio.run(asyncio.wait_for(run(), 8))
