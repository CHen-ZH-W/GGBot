"""Research paper import endpoints."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

from ggbot.bus.events import ChatResponse
from ggbot.channels.http_channel import HTTPChannel
from ggbot.research.api import register_routes
from ggbot.research.papers.ingest import PaperMetadataEnricher
from tests.research_api_fixtures import DummyGateway, _app


_RETIRED_METADATA = {
    "source_type": "tech_report", "evidence_type": "benchmark", "authority_level": "official",
    "organization": "Example Lab", "version": "v1", "implementation_status": "prototype",
    "topic_tags": "sampling", "tech_stack": "Python",
}


class StaticChatProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        return ChatResponse(content=self.content)


class BlockingRAGClient:
    def __init__(self) -> None:
        self.started: asyncio.Event | None = None
        self.release: asyncio.Event | None = None
        self.calls: list[dict[str, Any]] = []

    def _ensure_events(self) -> None:
        if self.started is None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

    async def ingest_path(self, path: str | Path, **kwargs: Any) -> Any:
        self._ensure_events()
        assert self.started is not None
        assert self.release is not None
        self.calls.append({"path": path, **kwargs})
        self.started.set()
        await self.release.wait()
        return SimpleNamespace(doc_id=kwargs.get("document_id", "doc"))

    async def get_document_summary(self, doc_id: str, *, collection: str = "") -> Any:
        return SimpleNamespace(chunk_count=2)


def test_paper_import_and_search_schemas_omit_retired_fields(tmp_path: Path):
    app, _ = _app(tmp_path)
    api = app.openapi()
    for path in ("/api/research/papers/import", "/api/research/papers/import/batch"):
        content = api["paths"][path]["post"]["requestBody"]["content"]
        schema = content["multipart/form-data"]["schema"]["$ref"].split("/")[-1]
        fields = api["components"]["schemas"][schema]["properties"]
        assert {"tags", "published_at"} <= fields.keys()
        assert _RETIRED_METADATA.keys().isdisjoint(fields)
    params = api["paths"]["/api/research/search"]["get"]["parameters"]
    assert _RETIRED_METADATA.keys().isdisjoint(param["name"] for param in params)


async def test_paper_api_ignores_retired_fields_on_ingest_update_and_search(tmp_path: Path):
    app, gateway = _app(tmp_path)
    retired = _RETIRED_METADATA
    source = tmp_path / "new.md"
    source.write_text("# New Paper\n\nStratified sampling estimates.", encoding="utf-8")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        result = await client.post("/api/research/papers/ingest", json={"source_path": "new.md", **retired})
        assert result.status_code == 200
        paper = result.json()
        assert paper["rag"]["indexed"]
        assert retired.keys().isdisjoint(paper["extra"])
        assert paper["tags"] == []
        updated = await client.patch(
            f"/api/research/papers/{paper['paper_id']}",
            json={**retired, "published_at": "2025-11-07", "tags": ["stats"]},
        )
        assert updated.status_code == 200
        assert retired.keys().isdisjoint(updated.json()["extra"])
        assert updated.json()["extra"]["published_at"] == "2025-11-07"
        hits = await client.get("/api/research/search", params={**retired, "query": "sampling", "debug": True})
        assert hits.status_code == 200
        assert hits.json()["debug"]["query"]["filters"] == {}
        metadata = hits.json()["results"][0]["metadata"]
        assert retired.keys().isdisjoint(metadata)
        assert metadata["published_at"] == "2025-11-07"
        assert metadata["tags"] == ["stats"]
    assert retired.keys().isdisjoint(gateway._paper_store.get(paper["paper_id"]).extra)


def test_paper_file_import_accepts_markdown_only_path(tmp_path: Path):
    app, gateway = _app(tmp_path)
    gateway._paper_store.create_collection("agents")

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            imported = await client.post(
                "/api/research/papers/import",
                data={
                    "title": "Agent Paper",
                    "authors": "A. Researcher, B. Builder",
                    "collection": "agents",
                    "tags": "rag,agent",
                },
                files={"file": ("agent-paper.md", b"# Agent Paper\n\nResearch text.", "text/markdown")},
            )
            rejected = await client.post(
                "/api/research/papers/import",
                data={"title": "Bad"},
                files={"file": ("bad.txt", b"not a paper", "text/plain")},
            )
            return imported, rejected

    imported, rejected = asyncio.run(_run())

    assert imported.status_code == 200
    data = imported.json()
    assert data["title"] == "Agent Paper"
    assert data["collection"] == "agents"
    assert data["authors"] == ["A. Researcher", "B. Builder"]
    assert data["tags"] == ["rag", "agent"]
    assert Path(data["pdf_path"]).suffix == ".md"
    assert gateway._paper_store.count() == 1
    assert rejected.status_code == 400


def test_paper_file_import_can_queue_background_rag_indexing(tmp_path: Path):
    channel = HTTPChannel(config={"allowed_hosts": ["testserver"], "host": "127.0.0.1", "port": 18080})
    gateway = DummyGateway(tmp_path)
    rag = BlockingRAGClient()
    gateway._rag_client = rag
    gateway.channels[channel.name] = channel
    register_routes(gateway)
    channel._gateway = gateway

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=channel.app),
            base_url="http://testserver",
        ) as client:
            imported = await client.post(
                "/api/research/papers/import",
                data={"title": "Queued Paper", "rag_background": "true"},
                files={"file": ("queued.md", b"# Queued\n\nEmbedding should run later.", "text/markdown")},
            )
            paper_id = imported.json()["paper_id"]
            paper = gateway._paper_store.get(paper_id)
            assert paper is not None
            queued_status = dict(paper.extra["rag_status"])
            for _ in range(10):
                if rag.started is not None:
                    break
                await asyncio.sleep(0.01)
            assert rag.started is not None
            await asyncio.wait_for(rag.started.wait(), timeout=1)
            assert rag.release is not None
            rag.release.set()
            completed = gateway._paper_store.get(paper_id)
            for _ in range(10):
                if completed is not None and completed.extra.get("rag_status", {}).get("indexed"):
                    break
                await asyncio.sleep(0.01)
                completed = gateway._paper_store.get(paper_id)
            return imported, queued_status, completed

    imported, queued_status, completed = asyncio.run(_run())

    assert imported.status_code == 200
    assert imported.json()["rag"]["indexing"] is True
    assert queued_status["status"] == "queued"
    assert queued_status["indexing"] is True
    assert completed is not None
    assert completed.extra["rag_status"]["indexed"] is True
    assert completed.extra["rag_status"]["chunk_count"] == 2


def test_paper_batch_file_import_queues_multiple_files_with_compact_status(tmp_path: Path):
    app, gateway = _app(tmp_path)
    gateway._paper_store.create_collection("batch")

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            queued = await client.post(
                "/api/research/papers/import/batch",
                data={"collection": "batch", "tags": "rag,batch", "tech_stack": "Python", "version": "v2"},
                files=[
                    ("files", ("one.md", b"# First Batch Paper\n\nHybrid retrieval notes.", "text/markdown")),
                    ("files", ("two.md", b"# Second Batch Paper\n\nAgent memory notes.", "text/markdown")),
                ],
            )
            batch_id = queued.json()["batch_id"]
            status = queued
            for _ in range(30):
                status = await client.get(f"/api/research/papers/import/batches/{batch_id}")
                if status.json()["status"] in {"completed", "completed_with_errors", "failed"}:
                    break
                await asyncio.sleep(0.02)
            listing = await client.get("/api/research/papers", params={"collection": "batch"})
            return queued, status, listing

    queued, status, listing = asyncio.run(_run())

    assert queued.status_code == 200
    assert queued.json()["summary"]["total"] == 2
    assert queued.json()["options"]["tags"] == ["rag", "batch"]
    assert {"tech_stack", "version"}.isdisjoint(queued.json()["options"])
    data = status.json()
    assert data["status"] == "completed"
    assert data["summary"]["imported"] == 2
    assert data["summary"]["failed"] == 0
    assert {item["source_filename"] for item in data["items"]} == {"one.md", "two.md"}
    assert listing.json()["count"] == 2
    assert gateway._paper_store.count() == 2


def test_paper_file_import_infers_date_from_url_only(tmp_path: Path):
    app, gateway = _app(tmp_path)
    gateway._paper_store.create_collection("reports")

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/api/research/papers/import",
                data={
                    "title": "vLLM Serving Notes",
                    "collection": "reports",
                    "source_url": "https://engineering.fb.com/2024/05/01/ai-research/vllm-serving/",
                },
                files={
                    "file": (
                        "vllm-serving.md",
                        b"# vLLM Serving Notes\n\nProduction deployment notes discuss vLLM latency.",
                        "text/markdown",
                    )
                },
            )

    imported = asyncio.run(_run())

    assert imported.status_code == 200
    data = imported.json()
    assert data["source_url"] == "https://engineering.fb.com/2024/05/01/ai-research/vllm-serving/"
    assert {"source_type", "organization"}.isdisjoint(data["extra"])
    assert data["extra"]["published_at"] == "2024-05-01"
    assert data["tags"] == []
    assert gateway._paper_store.count() == 1


def test_paper_file_import_derives_year_from_upload_filename(tmp_path: Path):
    app, gateway = _app(tmp_path)
    gateway._paper_store.create_collection("vision")

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/api/research/papers/import",
                data={"collection": "vision"},
                files={
                    "file": (
                        "cvpr-2024-visual-agents.md",
                        b"# Visual Agents\n\nThis paper text does not declare a publication year.",
                        "text/markdown",
                    )
                },
            )

    imported = asyncio.run(_run())

    assert imported.status_code == 200
    data = imported.json()
    assert data["title"] == "Visual Agents"
    assert data["year"] == 2024
    assert data["extra"]["year_source"] == "filename"
    assert data["extra"]["source_filename"] == "cvpr-2024-visual-agents.md"
    assert "cvpr-2024-visual-agents" in Path(data["pdf_path"]).name
    assert gateway._paper_store.count() == 1


def test_paper_file_import_uses_metadata_model_for_generated_fields(tmp_path: Path):
    app, gateway = _app(tmp_path)
    gateway._paper_store.create_collection("modeled")
    provider = StaticChatProvider(
        '{"title":"Model Parsed Import",'
        '"authors":["Dana Scully"],'
        '"venue":"ModelConf",'
        '"year":2026,'
        '"tags":["model-tag","paper-import"],'
        '"published_at":"2026-04-01"}'
    )
    gateway._paper_metadata_enricher = PaperMetadataEnricher(provider)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/api/research/papers/import",
                data={"collection": "modeled"},
                files={
                    "file": (
                        "unstructured.md",
                        b"# Weak Heading\n\nA library import note with domain-specific metadata.",
                        "text/markdown",
                    )
                },
            )

    imported = asyncio.run(_run())

    assert imported.status_code == 200
    data = imported.json()
    assert len(provider.calls) == 1
    assert data["title"] == "Model Parsed Import"
    assert data["authors"] == ["Dana Scully"]
    assert data["tags"] == ["model-tag", "paper-import"]
    assert data["extra"]["metadata_parse_method"] == "model"
    assert data["extra"]["published_at"] == "2026-04-01"


def test_paper_file_import_extracts_markdown_metadata_and_delete(tmp_path: Path):
    app, gateway = _app(tmp_path)
    gateway._paper_store.create_collection("parsed")

    markdown = (
        "---\n"
        "authors: Ada Lovelace, Grace Hopper\n"
        "year: 2026\n"
        "tags: agents, papers\n"
        "---\n"
        "# Parsed Paper\n\n"
        "Research content."
    ).encode()

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            imported = await client.post(
                "/api/research/papers/import",
                data={"collection": "parsed"},
                files={"file": ("parsed-paper.md", markdown, "text/markdown")},
            )
            imported_data = imported.json()
            paper_id = imported_data["paper_id"]
            paper_path = Path(imported_data["pdf_path"])
            content = await client.get(f"/api/research/papers/{paper_id}/content")
            deleted = await client.delete(f"/api/research/papers/{paper_id}")
            missing = await client.get(f"/api/research/papers/{paper_id}")
            return imported, content, deleted, missing, paper_path

    imported, content, deleted, missing, paper_path = asyncio.run(_run())

    assert imported.status_code == 200
    data = imported.json()
    assert data["title"] == "Parsed Paper"
    assert data["authors"] == ["Ada Lovelace", "Grace Hopper"]
    assert data["year"] == 2026
    assert data["tags"] == ["agents", "papers"]
    assert content.status_code == 200
    assert "Research content." in content.json()["content"]
    assert not paper_path.exists()
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert deleted.json()["file_deleted"] is True
    assert gateway._paper_store.count() == 0
    assert missing.status_code == 404


def test_http_paper_import_rejects_paths_outside_workspace(tmp_path: Path):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    external = tmp_path / 'private.md'
    external.write_text('# Private\nDo not expose.', encoding='utf-8')
    (workspace / 'linked.md').symlink_to(external)
    app, gateway = _app(workspace)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://testserver') as client:
            for source in [str(external), '../private.md', 'linked.md']:
                response = await client.post('/api/research/papers/ingest', json={'title': 'Private', 'source_path': source})
                assert response.status_code == 403
        assert gateway._paper_store.list() == []
    asyncio.run(run())
