import asyncio
import json
import threading
from types import SimpleNamespace
from uuid import uuid4

from ggbot.research.rag import colpali
from ggbot.research.rag.client import RAGClient
from ggbot.research.rag.processing_runtime import artifact_parent
from tests.vector_fakes import FakeVectorIndex, StaticEmbeddingProvider


def prepare(tmp_path):
    c = RAGClient(
        workspace=tmp_path, embedding_provider=StaticEmbeddingProvider(), vector_index=FakeVectorIndex()
    )
    c.research = SimpleNamespace(colpali_enabled=True)
    c.vector_store_provider = "chroma"
    for doc_id, collection in (("one", "papers"), ("two", "other"), ("md", "papers")):
        md = {}
        if doc_id != "md":
            folder = artifact_parent(tmp_path, doc_id) / uuid4().hex
            for dirname in ("visual", "structured"):
                (folder / dirname).mkdir(parents=True)
            (folder / "visual/index.json").write_text("{}")
            (folder / "structured/objects.json").write_text(json.dumps({"fig1": {"pages": [1]}}))
            md = dict(
                multimodal_artifact=str(folder.relative_to(tmp_path)),
                source_sha256=doc_id * 16,
                pages=[2],
                page=2,
                objects=["fig1"],
            )
        asyncio.run(c.ingest_text("Anomaly method by " + doc_id, document_id=doc_id, collection=collection))
        if md:
            # Simulate the server-published PDF revision in the retrieval fixture.
            c.store.update_document_metadata(doc_id, metadata=md)
    return c


def test_hybrid_parallel_and_link_scope(tmp_path, monkeypatch):
    client = prepare(tmp_path)
    started = threading.Event()
    ann_started = threading.Event()
    original = client.store.bm25_search

    def sparse(*args, **kw):
        started.set()
        assert ann_started.wait(5)
        return original(*args, **kw)

    monkeypatch.setattr(client.store, "bm25_search", sparse)
    original_search = client.vector_index.search

    def ann(*args, **kw):
        ann_started.set()
        return original_search(*args, **kw)

    monkeypatch.setattr(client.vector_index, "search", ann)

    async def pages(config, q, docs):
        assert await asyncio.to_thread(started.wait, 5)
        assert [d["doc_id"] for d in docs] == ["one"]
        return {"hits": [{"doc_id": "one", "score": 19.0, "page": 1}], "errors": []}

    monkeypatch.setattr(colpali, "search_pages", pages)
    result = asyncio.run(client.search("Anomaly", document_id="one", collection="papers"))
    assert {h.document_id for h in result} == {"one"}
    assert result[0].page == 2
    assert result[0].metadata["colpali_pages"][0]["page"] == 1
    assert result[0].metadata["colpali_pages"][0]["objects"] == ["fig1"]
    assert not client.store.get_chunk(result[0].chunk_id).metadata.get("colpali_pages")
    assert result[0].bm25_score > 0 and result[0].dense_score > 0


def test_visual_failure_keeps_text_and_explains_modes(tmp_path, monkeypatch):
    client = prepare(tmp_path)
    seen = []

    async def broken(config, q, docs):
        seen.extend(d["doc_id"] for d in docs)
        return {"hits": [], "errors": [{"doc_id": "one", "error": "bad shard"}]}

    monkeypatch.setattr(colpali, "search_pages", broken)
    result = asyncio.run(client.explain_search("Anomaly", collection="papers"))
    assert result["results"]
    assert result["retrieval"]["colpali"]["errors"][0]["error"] == "bad shard"
    assert result["results"][0]["metadata"]["colpali_errors"]
    assert seen == ["one"]
    for mode in ("bm25", "dense"):
        assert asyncio.run(client.search("Anomaly", mode=mode))
    assert asyncio.run(client.search("Anomaly", document_id="md"))
    assert seen == ["one"]


def test_active_index_rejects_another_document_owner(tmp_path):
    client = prepare(tmp_path)
    doc = client.store.get_document_summary("one")
    other = client.store.get_document_summary("two")
    doc.metadata["multimodal_artifact"] = other.metadata["multimodal_artifact"]
    requests, errors = colpali.active_indexes(tmp_path, [doc])
    assert not requests and errors[0]["doc_id"] == "one"


def test_cancelled_build_waits_for_worker_acknowledgement(tmp_path, monkeypatch):
    async def run():
        started = asyncio.Event()
        finish = asyncio.Event()

        async def writing(config, **request):
            started.set()
            await finish.wait()
            (tmp_path / "finished").write_text("safe to remove staging")

        monkeypatch.setattr(colpali, "_call", writing)
        task = asyncio.create_task(
            colpali.build_page_index(tmp_path / "file.pdf", tmp_path / "visual", "doc", None)
        )
        await started.wait()
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        finish.set()
        try:
            await task
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("Expected caller cancellation")
        assert (tmp_path / "finished").is_file()

    asyncio.run(run())


def test_markdown_candidates_and_metadata_filter_are_respected(tmp_path, monkeypatch):
    c = prepare(tmp_path)
    c.store.update_document_metadata("md", metadata={"doc_type": "md", "tags": ["data"]})
    c.store.update_document_metadata("one", metadata={"doc_type": "pdf", "tags": ["vision"]})
    c.store.update_document_metadata("two", metadata={"doc_type": "pdf", "tags": ["data"]})
    called = []

    async def pages(config, q, docs):
        called.append([d["doc_id"] for d in docs])
        return {"hits": [], "errors": []}

    monkeypatch.setattr(colpali, "search_pages", pages)
    hits = asyncio.run(c.search("Anomaly", collection="papers", filters={"tags": ["data"]}))
    assert {h.document_id for h in hits} == {"md"}
    assert not called
    hits = asyncio.run(c.search("Anomaly", filters={"tags": ["data"]}))
    assert {h.document_id for h in hits} == {"md", "two"}
    assert called == [["two"]]


def test_text_only_collection_runs_bm25_and_ann_in_parallel_with_native_ranks(tmp_path, monkeypatch):
    client = prepare(tmp_path)
    for doc_id, text, tag in (
        ("a", "Anomaly baseline", "public"),
        ("b", "Anomaly Anomaly", "private"),
        ("c", "Another baseline", "public"),
    ):
        asyncio.run(
            client.ingest_text(
                text, collection="manuals", document_id=doc_id, metadata={"doc_type": "md", "tags": [tag]}
            )
        )
    query = "Anomaly"
    processed = client.query_processor.process(query)
    processed.filters["tags"] = ["public"]
    sparse_pool = client.store.bm25_search(query, top_k=3, collection="manuals")
    dense_pool = client._vector_dense_search([1.0, 0.0], top_k=3, collection="manuals")
    expected = client._fuse_text_hits(client._apply_metadata_filters(sparse_pool, processed),
                                      client._apply_metadata_filters(dense_pool, processed), 2)
    assert [h.document_id for h in expected] == ["a", "c"]

    # Require both native backends to enter before either can return.
    barrier = threading.Barrier(2, timeout=5)
    bm25 = client.store.bm25_search
    ann = client.vector_index.search

    def sparse(*args, **kwargs):
        barrier.wait()
        return bm25(*args, **kwargs)

    def dense(*args, **kwargs):
        barrier.wait()
        return ann(*args, **kwargs)

    async def unexpected_visual(*args, **kwargs):
        raise AssertionError("A collection of Markdown documents has no visual page index")

    monkeypatch.setattr(client.store, "bm25_search", sparse)
    monkeypatch.setattr(client.vector_index, "search", dense)
    monkeypatch.setattr(colpali, "search_pages", unexpected_visual)
    hits = asyncio.run(client.search(query, collection="manuals", top_k=2, filters={"tags": ["public"]}))
    assert [(h.chunk_id, h.score, h.bm25_score, h.dense_score) for h in hits] == [
        (h.chunk_id, h.score, h.bm25_score, h.dense_score) for h in expected
    ]
    assert client.vector_index.searched_collections[-1] == ["manuals"]
