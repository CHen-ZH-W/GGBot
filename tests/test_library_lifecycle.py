"""Cross-store checks against a temporary Markdown library."""
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from ggbot.research.papers.ingest import ingest_paper, replace_paper_source
from tests.research_api_fixtures import _app


@pytest.mark.asyncio
async def test_change_delete_and_reimport_filter_old_provenance(tmp_path, monkeypatch):
    app, gateway = _app(tmp_path)
    store, rag = gateway._paper_store, gateway._rag_client
    memory = gateway._research_memory_store
    path = tmp_path / "article.md"
    path.write_text("# Alpha\n\nOriginal discussion of experiments.")
    params = dict(store=store, rag_client=rag, workspace=tmp_path)
    first = await ingest_paper(**params, title="Article", source_path=path, memory_store=memory)
    paper_id = first.paper.paper_id
    revision = first.paper.extra["source_revision"]
    assert first.rag["indexed"]
    assert memory.list_evidence(kind="paper_metadata")
    assert not memory.list_evidence()
    memory.sediment_paper_note(first.paper, "The old setup.")
    assert memory.list_memory(kind="read_paper")
    changed = tmp_path / "revised.md"
    changed.write_text("# Alpha\n\nRevised experiment settings.")
    updated = await replace_paper_source(**params, paper_id=paper_id, source_path=changed)
    assert updated.paper.extra["source_revision"] != revision
    assert not memory.list_memory(kind="read_paper")
    memory.sediment_paper_note(updated.paper, "The new setup.")
    assert len(memory.list_memory(kind="read_paper")) == 1
    managed = Path(updated.paper.pdf_path)
    url = f"/api/research/papers/{paper_id}"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        with monkeypatch.context() as patch:
            patch.setattr(rag, "remove_document", AsyncMock(side_effect=RuntimeError("offline")))
            assert (await client.delete(url)).status_code == 503
            assert store.get(paper_id) and managed.exists()
            assert rag.store.get_document_summary(paper_id)
        assert (await client.delete(url)).status_code == 200
    assert not memory.list_memory() and not memory.list_evidence(kind="paper_metadata")
    assert not rag.store.get_document_summary(paper_id)
    assert not managed.exists()
    new_source = tmp_path / "again.md"
    new_source.write_text("# Alpha\n\nNew publication.")
    second = await ingest_paper(**params, title="Article", source_path=new_source, memory_store=memory)
    assert second.paper.paper_id != paper_id
    assert not memory.list_memory(kind="read_paper")


@pytest.mark.asyncio
async def test_failed_metadata_sync_is_visible_and_rebuild_repairs_it(tmp_path):
    from tests.vector_fakes import RebuildableVectorIndex, StaticEmbeddingProvider, UpsertFailingVectorIndex

    app, gateway = _app(tmp_path)
    store, rag = gateway._paper_store, gateway._rag_client
    source = tmp_path / "draft.md"
    source.write_text("# Study\n\nDetails of a careful evaluation.")
    rag.embedding_provider = StaticEmbeddingProvider()
    record = await ingest_paper(store=store, rag_client=rag, workspace=tmp_path,
                                source_path=source, title="Study")
    pid = record.paper.paper_id
    rag.vector_store_provider = "chroma"
    rag.vector_index = UpsertFailingVectorIndex()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.patch(f"/api/research/papers/{pid}", json={"tags": ["revised"]})
        assert not response.json()["rag_updated"]
        assert store.get(pid).extra["rag_status"]["needs_rebuild"]
        rag.vector_index = RebuildableVectorIndex()
        result = await client.post("/api/research/rag/reindex", json={"all": True, "confirm_full_rebuild": True})
        assert result.json()["rebuilt"]
    assert store.get(pid).extra["rag_status"]["indexed"]
    assert not store.get(pid).extra["rag_status"].get("needs_rebuild")
    assert rag.vector_index.rebuild_calls[0]["chunks"][0].metadata["tags"] == ["revised"]
