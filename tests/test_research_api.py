"""Tests for research API route registration."""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

from ggbot.bus.events import ChatResponse
from ggbot.channels.http_channel import HTTPChannel
from ggbot.cron import CronManager
from ggbot.research.api import register_routes
from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.papers.ingest import PaperMetadataEnricher
from ggbot.research.papers.store import PaperStore
from ggbot.research.rag.client import RAGClient
from ggbot.research.workflows import DeepResearchWorkspace
from ggbot.research.watcher.sources import WatchItem
from ggbot.research.watcher.store import WatcherStore
from ggbot.research.watcher.workspace import WatcherWorkspace


class DummySource:
    @property
    def name(self) -> str:
        return "dummy"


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


class RecordingRebuildRAGClient:
    def __init__(self, *, succeeds: bool = True) -> None:
        self.succeeds = succeeds
        self.calls: list[dict[str, Any]] = []
        self.cleanup_calls: list[dict[str, Any]] = []

    async def rebuild_vector_index(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(dict(kwargs))
        if not self.succeeds:
            return {"rebuilt": False, "error": "hnsw repair failed"}
        return {
            "rebuilt": True,
            "count": 2,
            "indexed": 2,
            "failed": 0,
            "removed_collections": ["ggbot_rag_legacy"],
        }

    async def cleanup_redundant_vector_collections(self, **kwargs: Any) -> dict[str, Any]:
        self.cleanup_calls.append(dict(kwargs))
        dry_run = bool(kwargs.get("dry_run", True))
        return {
            "cleaned": not dry_run,
            "dry_run": dry_run,
            "planned_collections": ["ggbot_rag_stale"],
            "removed_collections": [] if dry_run else ["ggbot_rag_stale"],
        }


class DummyGateway:
    def __init__(self, workspace: Path) -> None:
        self.channels: dict[str, Any] = {}
        self._paper_store = PaperStore(workspace)
        self._rag_client = RAGClient(workspace=workspace)
        self._research_memory_store = ResearchMemoryStore(workspace)
        self._watcher_store = WatcherStore(workspace, paper_store=self._paper_store)
        self._watcher_sources = [DummySource()]
        self.cron_manager = CronManager(workspace)
        self._watcher_workspace = WatcherWorkspace(
            workspace,
            cron_manager=self.cron_manager,
            paper_store=self._paper_store,
            memory_store=self._research_memory_store,
        )
        self._workflow_workspace = DeepResearchWorkspace(
            workspace,
            memory_store=self._research_memory_store,
            rag_client=self._rag_client,
        )
        self.published: list[Any] = []

    async def publish(self, inbound: Any) -> None:
        self.published.append(inbound)


def _app(tmp_path: Path) -> tuple[Any, DummyGateway]:
    channel = HTTPChannel(config={"host": "127.0.0.1", "port": 18080})
    gateway = DummyGateway(tmp_path)
    gateway.channels[channel.name] = channel
    register_routes(gateway)
    channel._gateway = gateway
    return channel.app, gateway


def test_research_routes_register_on_http_channel(tmp_path: Path):
    app, _ = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.get("/api/research/papers")

    resp = asyncio.run(_run())

    assert resp.status_code == 200
    assert resp.json() == {"papers": [], "count": 0}


def test_register_routes_is_idempotent(tmp_path: Path):
    channel = HTTPChannel(config={"host": "127.0.0.1", "port": 18080})
    gateway = DummyGateway(tmp_path)
    gateway.channels[channel.name] = channel

    register_routes(gateway)
    register_routes(gateway)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=channel.app),
            base_url="http://testserver",
        ) as client:
            return await client.get("/api/research/watcher/sources")

    resp = asyncio.run(_run())
    assert resp.status_code == 200
    assert resp.json()["count"] == 1


def test_paper_api_uses_http_error_statuses(tmp_path: Path):
    app, _ = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return (
                await client.get("/api/research/papers/missing"),
                await client.post("/api/research/papers/ingest", json={"title": ""}),
            )

    missing, invalid_ingest = asyncio.run(_run())

    assert missing.status_code == 404
    assert invalid_ingest.status_code == 400


def test_paper_api_sediments_ingest_and_notes_but_not_reading_status(tmp_path: Path):
    app, gateway = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            created = await client.post(
                "/api/research/papers/ingest",
                json={
                    "title": "Reranking for RAG",
                    "authors": ["A. Researcher"],
                    "tags": ["rag", "rerank"],
                },
            )
            paper_id = created.json()["paper_id"]
            note = await client.post(
                f"/api/research/papers/{paper_id}/notes",
                json={"note": "Useful ablation table; revisit before reranker experiment."},
            )
            status = await client.patch(
                f"/api/research/papers/{paper_id}/status",
                json={"status": "read"},
            )
            collections = await client.get("/api/research/papers/collections")
            return created, note, status, collections

    created, note, status, collections = asyncio.run(_run())

    assert created.status_code == 200
    assert created.json()["collection"] == ""
    assert created.json()["collection_id"] == ""
    assert note.status_code == 200
    assert status.status_code == 200
    assert collections.json() == {"collections": [], "count": 0}
    evidence = gateway._research_memory_store.list_evidence(kind="paper_metadata")
    memories = gateway._research_memory_store.list_memory(kind="read_paper")
    assert len(evidence) == 1
    assert "Reranking for RAG" in evidence[0]["content"]
    assert len(memories) == 1
    assert any("Useful ablation" in item["content"] for item in memories)
    assert all("marked read" not in item["content"] for item in memories)


def test_paper_collections_can_be_created_and_listed(tmp_path: Path):
    app, _ = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            created = await client.post(
                "/api/research/papers/collections",
                json={"name": "agents"},
            )
            listed = await client.get("/api/research/papers/collections")
            return created, listed

    created, listed = asyncio.run(_run())

    assert created.status_code == 200
    assert created.json()["name"] == "agents"
    assert created.json()["parent_id"] is None
    assert created.json()["path"] == "agents"
    assert created.json()["paper_count"] == 0
    assert listed.status_code == 200
    assert listed.json()["collections"] == [created.json()]


def test_paper_ingest_rejects_implicit_collection_creation(tmp_path: Path):
    app, gateway = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            existing = await client.post(
                "/api/research/papers/collections",
                json={"name": "Agents"},
            )
            rejected = await client.post(
                "/api/research/papers/ingest",
                json={
                    "title": "Invented collection",
                    "collection": "Created as an ingest side effect",
                },
            )
            classified = await client.post(
                "/api/research/papers/ingest",
                json={
                    "title": "Existing collection",
                    "collection_id": existing.json()["collection_id"],
                },
            )
            unclassified = await client.post(
                "/api/research/papers/ingest",
                json={"title": "No clear collection"},
            )
            return existing, rejected, classified, unclassified

    existing, rejected, classified, unclassified = asyncio.run(_run())

    assert rejected.status_code == 400
    assert "choose an existing collection_id or leave it empty" in rejected.json()["detail"]
    assert classified.status_code == 200
    assert classified.json()["collection_id"] == existing.json()["collection_id"]
    assert unclassified.status_code == 200
    assert unclassified.json()["collection_id"] == ""
    assert [item["path"] for item in gateway._paper_store.list_collections()] == ["Agents"]


def test_legacy_collection_markers_migrate_to_directory_nodes(tmp_path: Path):
    papers_dir = tmp_path / "research" / "papers"
    papers_dir.mkdir(parents=True)
    legacy_rows = [
        {
            "paper_id": "collection:agents",
            "title": "Collection: agents",
            "collection": "agents",
            "reading_status": "archived",
            "extra": {"collection_marker": True},
        },
        {
            "paper_id": "paper-1",
            "title": "Legacy Paper",
            "collection": "agents",
        },
    ]
    (papers_dir / "papers.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in legacy_rows),
        encoding="utf-8",
    )

    store = PaperStore(tmp_path)

    collections = store.list_collections()
    assert len(collections) == 1
    assert collections[0]["path"] == "agents"
    assert collections[0]["paper_count"] == 1
    assert store.count() == 1
    paper = store.get("paper-1")
    assert paper is not None
    assert paper.collection_id == collections[0]["collection_id"]
    persisted = (papers_dir / "papers.jsonl").read_text(encoding="utf-8")
    assert "collection_marker" not in persisted
    assert (papers_dir / "collections.jsonl").exists()


def test_nested_paper_collections_filter_rename_and_move(tmp_path: Path):
    app, gateway = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            root = await client.post(
                "/api/research/papers/collections",
                json={"name": "AI"},
            )
            root_id = root.json()["collection_id"]
            child = await client.post(
                "/api/research/papers/collections",
                json={"name": "Agents", "parent_id": root_id},
            )
            child_id = child.json()["collection_id"]
            imported = await client.post(
                "/api/research/papers/import",
                data={"collection_id": child_id, "title": "Nested Paper"},
                files={"file": ("nested.md", b"# Nested\n\nContent.", "text/markdown")},
            )
            parent_listing = await client.get(
                "/api/research/papers",
                params={"collection_id": root_id, "include_descendants": "true"},
            )
            direct_listing = await client.get(
                "/api/research/papers",
                params={"collection_id": root_id, "include_descendants": "false"},
            )
            renamed = await client.patch(
                f"/api/research/papers/collections/{root_id}",
                json={"name": "Machine Learning"},
            )
            moved = await client.patch(
                f"/api/research/papers/collections/{child_id}",
                json={"parent_id": None},
            )
            cycle = await client.patch(
                f"/api/research/papers/collections/{child_id}",
                json={"parent_id": child_id},
            )
            return root, child, imported, parent_listing, direct_listing, renamed, moved, cycle

    root, child, imported, parent_listing, direct_listing, renamed, moved, cycle = asyncio.run(_run())

    assert root.status_code == 200
    assert child.status_code == 200
    assert child.json()["path"] == "AI/Agents"
    assert imported.status_code == 200
    assert imported.json()["collection_id"] == child.json()["collection_id"]
    assert imported.json()["collection"] == "AI/Agents"
    assert parent_listing.json()["count"] == 1
    assert direct_listing.json()["count"] == 0
    assert renamed.status_code == 200
    assert renamed.json()["path"] == "Machine Learning"
    assert moved.status_code == 200
    assert moved.json()["path"] == "Agents"
    assert cycle.status_code == 400
    paper = gateway._paper_store.get(imported.json()["paper_id"])
    assert paper is not None
    assert paper.collection == "Agents"


def test_paper_collection_delete_keeps_papers(tmp_path: Path):
    app, gateway = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            root = await client.post(
                "/api/research/papers/collections",
                json={"name": "AI"},
            )
            root_id = root.json()["collection_id"]
            child = await client.post(
                "/api/research/papers/collections",
                json={"name": "Agents", "parent_id": root_id},
            )
            child_id = child.json()["collection_id"]
            imported = await client.post(
                "/api/research/papers/import",
                data={"collection_id": child_id, "title": "Keep Paper"},
                files={"file": ("keep.md", b"# Keep\n\nContent.", "text/markdown")},
            )
            deleted = await client.delete(f"/api/research/papers/collections/{root_id}")
            listed = await client.get("/api/research/papers/collections")
            papers = await client.get("/api/research/papers")
            missing = await client.delete(f"/api/research/papers/collections/{root_id}")
            return imported, deleted, listed, papers, missing

    imported, deleted, listed, papers, missing = asyncio.run(_run())

    assert imported.status_code == 200
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert deleted.json()["collection_count"] == 2
    assert deleted.json()["paper_count"] == 1
    assert listed.json() == {"collections": [], "count": 0}
    assert papers.json()["count"] == 1
    assert papers.json()["papers"][0]["collection"] == ""
    assert papers.json()["papers"][0]["collection_id"] == ""
    assert missing.status_code == 404
    paper = gateway._paper_store.get(imported.json()["paper_id"])
    assert paper is not None
    assert paper.collection == ""
    assert paper.collection_id == ""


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
    channel = HTTPChannel(config={"host": "127.0.0.1", "port": 18080})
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
                data={"collection": "batch", "tags": "rag,batch"},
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
    data = status.json()
    assert data["status"] == "completed"
    assert data["summary"]["imported"] == 2
    assert data["summary"]["failed"] == 0
    assert {item["source_filename"] for item in data["items"]} == {"one.md", "two.md"}
    assert listing.json()["count"] == 2
    assert gateway._paper_store.count() == 2


def test_paper_file_import_uses_source_url_for_auto_evidence_metadata(tmp_path: Path):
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
    assert data["extra"]["source_type"] == "company_blog"
    assert data["extra"]["organization"] == "Meta Engineering"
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
        '"source_type":"tech_report",'
        '"evidence_type":"benchmark",'
        '"authority_level":"official",'
        '"organization":"Model Lab",'
        '"topic_tags":["metadata-extraction"],'
        '"tech_stack":["ggbot"]}'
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
    assert data["extra"]["source_type"] == "tech_report"
    assert data["extra"]["organization"] == "Model Lab"


def test_paper_metadata_can_move_collection_and_replace_tags(tmp_path: Path):
    app, gateway = _app(tmp_path)
    gateway._paper_store.create_collection("inbox")
    gateway._paper_store.create_collection("reviewed")

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            imported = await client.post(
                "/api/research/papers/import",
                data={"collection": "inbox", "tags": "old,remove-me"},
                files={"file": ("metadata.md", b"# Metadata\n\nContent.", "text/markdown")},
            )
            paper_id = imported.json()["paper_id"]
            updated = await client.patch(
                f"/api/research/papers/{paper_id}",
                json={"collection": "reviewed", "tags": ["rag", "rag", "agents"]},
            )
            old_collection = await client.get(
                "/api/research/papers",
                params={"collection": "inbox"},
            )
            new_collection = await client.get(
                "/api/research/papers",
                params={"collection": "reviewed"},
            )
            return updated, old_collection, new_collection

    updated, old_collection, new_collection = asyncio.run(_run())

    assert updated.status_code == 200
    assert updated.json()["collection"] == "reviewed"
    assert updated.json()["tags"] == ["rag", "agents"]
    assert old_collection.json()["count"] == 0
    assert new_collection.json()["count"] == 1
    paper = gateway._paper_store.list(collection="reviewed")[0]
    assert paper.tags == ["rag", "agents"]


def test_paper_metadata_can_update_and_delete_year_and_authors(tmp_path: Path):
    app, gateway = _app(tmp_path)

    markdown = (
        "---\n"
        "authors: Original Author\n"
        "year: 2024\n"
        "---\n"
        "# Editable Metadata\n\n"
        "Research content."
    ).encode()

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            imported = await client.post(
                "/api/research/papers/import",
                files={"file": ("editable.md", markdown, "text/markdown")},
            )
            paper_id = imported.json()["paper_id"]
            updated = await client.patch(
                f"/api/research/papers/{paper_id}",
                json={
                    "year": 2026,
                    "authors": ["Ada Lovelace", "Ada Lovelace", "Grace Hopper"],
                },
            )
            updated_doc = gateway._rag_client.store.get_document_summary(paper_id)
            updated_rag = dict(updated_doc.metadata) if updated_doc is not None else None
            deleted = await client.patch(
                f"/api/research/papers/{paper_id}",
                json={"year": None, "authors": []},
            )
            deleted_doc = gateway._rag_client.store.get_document_summary(paper_id)
            deleted_rag = dict(deleted_doc.metadata) if deleted_doc is not None else None
            return updated, updated_rag, deleted, deleted_rag

    updated, updated_rag, deleted, deleted_rag = asyncio.run(_run())

    assert updated.status_code == 200
    assert updated.json()["year"] == 2026
    assert updated.json()["authors"] == ["Ada Lovelace", "Grace Hopper"]
    assert updated.json()["extra"]["year_source"] == "manual"
    assert "year_status" not in updated.json()["extra"]
    assert updated_rag is not None
    assert updated_rag["year"] == 2026
    assert updated_rag["authors"] == ["Ada Lovelace", "Grace Hopper"]

    assert deleted.status_code == 200
    assert deleted.json()["year"] is None
    assert deleted.json()["authors"] == []
    assert deleted.json()["extra"]["year_status"] == "needs_review"
    assert "year_source" not in deleted.json()["extra"]
    assert deleted_rag is not None
    assert "year" not in deleted_rag
    assert deleted_rag["authors"] == []
    assert deleted_rag["year_status"] == "needs_review"


def test_paper_metadata_rejects_invalid_year_and_authors(tmp_path: Path):
    app, _ = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            created = await client.post(
                "/api/research/papers/ingest",
                json={"title": "Validation"},
            )
            paper_id = created.json()["paper_id"]
            invalid_year = await client.patch(
                f"/api/research/papers/{paper_id}",
                json={"year": "2026"},
            )
            invalid_authors = await client.patch(
                f"/api/research/papers/{paper_id}",
                json={"authors": "Ada Lovelace"},
            )
            return invalid_year, invalid_authors

    invalid_year, invalid_authors = asyncio.run(_run())

    assert invalid_year.status_code == 400
    assert invalid_year.json()["detail"] == "year must be a four-digit integer or null"
    assert invalid_authors.status_code == 400
    assert invalid_authors.json()["detail"] == "authors must be a list"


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


def test_rag_status_debug_search_reindex_and_evaluate(tmp_path: Path):
    app, gateway = _app(tmp_path)
    gateway._paper_store.create_collection("rag")

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            imported = await client.post(
                "/api/research/papers/import",
                data={
                    "collection": "rag",
                    "title": "Hybrid Retrieval",
                    "source_type": "tech_report",
                    "evidence_type": "benchmark",
                    "organization": "Example Lab",
                    "topic_tags": "retrieval,latency",
                    "tech_stack": "bm25,chroma",
                },
                files={
                    "file": (
                        "hybrid.md",
                        b"# Hybrid Retrieval\n\nBM25 exact matching and dense semantic search are fused with RRF.",
                        "text/markdown",
                    )
                },
            )
            paper_id = imported.json()["paper_id"]
            status = await client.get("/api/research/rag/status")
            debug_search = await client.get(
                "/api/research/search",
                params={
                    "query": "collection:rag semantic search",
                    "debug": "true",
                    "source_type": "tech_report",
                    "topic_tags": "retrieval",
                },
            )
            eval_resp = await client.post(
                "/api/research/rag/evaluate",
                json={
                    "top_k": 5,
                    "cases": [
                        {
                            "query": "BM25 dense RRF",
                            "expected_document_ids": [paper_id],
                        }
                    ],
                },
            )
            source = Path(imported.json()["pdf_path"])
            source.write_text(
                "# Hybrid Retrieval\n\nBM25 exact matching, dense semantic search, and reranking.",
                encoding="utf-8",
            )
            reindexed = await client.post(
                "/api/research/rag/reindex",
                json={"paper_id": paper_id},
            )
            return imported, status, debug_search, eval_resp, reindexed

    imported, status, debug_search, eval_resp, reindexed = asyncio.run(_run())

    assert imported.status_code == 200
    assert imported.json()["rag"]["indexed"] is True
    assert imported.json()["extra"]["source_type"] == "tech_report"
    assert imported.json()["extra"]["evidence_type"] == "benchmark"
    assert status.status_code == 200
    assert status.json()["document_count"] == 1
    assert status.json()["chunk_count"] >= 1
    assert status.json()["chunk_size"] == 1000
    assert status.json()["chunk_overlap"] == 200
    assert debug_search.status_code == 200
    assert debug_search.json()["debug"]["query"]["filters"]["collection"] == "rag"
    assert debug_search.json()["debug"]["query"]["filters"]["source_type"] == "tech_report"
    assert debug_search.json()["source"] == "local_rag"
    assert eval_resp.status_code == 200
    assert eval_resp.json()["recall_at_k"] == 1.0
    assert reindexed.status_code == 200
    assert reindexed.json()["indexed"] is True
    assert gateway._rag_client.store.count_chunks("rag") >= 1


def test_paper_content_hot_reloads_pdf_path_without_showing_old_rag_markdown(
    tmp_path: Path,
):
    app, gateway = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            imported = await client.post(
                "/api/research/papers/import",
                data={"title": "Externally Replaced Paper"},
                files={
                    "file": (
                        "old.md",
                        b"# Old abstract page\n\nOLD_MARKDOWN_ONLY",
                        "text/markdown",
                    )
                },
            )
            paper_id = imported.json()["paper_id"]
            files_dir = tmp_path / "research" / "papers" / "files"
            new_pdf = files_dir / "replacement.pdf"
            new_pdf.write_bytes(b"%PDF-1.7 replacement")
            papers_path = tmp_path / "research" / "papers" / "papers.jsonl"
            record = json.loads(papers_path.read_text(encoding="utf-8"))
            record["pdf_path"] = str(new_pdf)
            papers_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            content = await client.get(f"/api/research/papers/{paper_id}/content")
            return imported, content

    imported, content = asyncio.run(_run())

    assert imported.status_code == 200
    assert content.status_code == 200
    data = content.json()
    assert data["paper"]["pdf_path"].endswith("replacement.pdf")
    assert data["file_type"] == "pdf"
    assert data["content_state"] == "out_of_sync"
    assert data["content"] == ""
    assert "OLD_MARKDOWN_ONLY" not in data["content"]
    assert data["indexed_source_path"].endswith(".md")
    assert "?v=" in data["file_url"]


def test_single_reindex_uses_hot_reloaded_paper_store_source(tmp_path: Path):
    app, gateway = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            imported = await client.post(
                "/api/research/papers/import",
                data={"title": "Reindex Current Source"},
                files={
                    "file": (
                        "old.md",
                        b"# Old source\n\nOLD_REINDEX_MARKER",
                        "text/markdown",
                    )
                },
            )
            paper_id = imported.json()["paper_id"]
            files_dir = tmp_path / "research" / "papers" / "files"
            current_source = files_dir / "current.md"
            current_source.write_text(
                "# Current source\n\nCURRENT_REINDEX_MARKER",
                encoding="utf-8",
            )
            papers_path = tmp_path / "research" / "papers" / "papers.jsonl"
            record = json.loads(papers_path.read_text(encoding="utf-8"))
            record["pdf_path"] = str(current_source)
            papers_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            before = await client.get(f"/api/research/papers/{paper_id}/content")
            reindexed = await client.post(
                "/api/research/rag/reindex",
                json={"paper_id": paper_id},
            )
            after = await client.get(f"/api/research/papers/{paper_id}/content")
            summary = await gateway._rag_client.get_document_summary(paper_id)
            return before, reindexed, after, summary

    before, reindexed, after, summary = asyncio.run(_run())

    assert before.json()["content_state"] == "out_of_sync"
    assert "CURRENT_REINDEX_MARKER" in before.json()["content"]
    assert "OLD_REINDEX_MARKER" not in before.json()["content"]
    assert reindexed.status_code == 200
    assert reindexed.json()["source_path"].endswith("current.md")
    assert summary is not None
    assert summary.source_path.endswith("current.md")
    assert after.json()["content_state"] == "indexed"
    assert "CURRENT_REINDEX_MARKER" in after.json()["content"]


def test_replace_paper_source_updates_live_store_rag_and_managed_file(tmp_path: Path):
    app, gateway = _app(tmp_path)
    replacement = tmp_path / "replacement.md"
    replacement.write_text(
        "# Replacement source\n\nNEW_REPLACEMENT_MARKER",
        encoding="utf-8",
    )

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            imported = await client.post(
                "/api/research/papers/import",
                data={"title": "Replace Source"},
                files={
                    "file": (
                        "old.md",
                        b"# Old source\n\nOLD_REPLACEMENT_MARKER",
                        "text/markdown",
                    )
                },
            )
            original_path = Path(imported.json()["pdf_path"])
            paper_id = imported.json()["paper_id"]
            replaced = await client.post(
                f"/api/research/papers/{paper_id}/source",
                json={"pdf_path": str(replacement)},
            )
            content = await client.get(f"/api/research/papers/{paper_id}/content")
            summary = await gateway._rag_client.get_document_summary(paper_id)
            return imported, original_path, replaced, content, summary

    imported, original_path, replaced, content, summary = asyncio.run(_run())

    assert imported.status_code == 200
    assert replaced.status_code == 200
    data = replaced.json()
    assert data["paper_id"] == imported.json()["paper_id"]
    assert data["old_file_deleted"] is True
    assert not original_path.exists()
    managed_source = Path(data["pdf_path"])
    assert managed_source.is_file()
    assert managed_source.parent == tmp_path / "research" / "papers" / "files"
    assert summary is not None
    assert summary.source_path == str(managed_source)
    assert content.json()["content_state"] == "indexed"
    assert "NEW_REPLACEMENT_MARKER" in content.json()["content"]
    assert "OLD_REPLACEMENT_MARKER" not in content.json()["content"]


def test_rag_rebuild_api_supports_collection_full_and_surfaces_failure(tmp_path: Path):
    channel = HTTPChannel(config={"host": "127.0.0.1", "port": 18080})
    gateway = DummyGateway(tmp_path)
    successful = RecordingRebuildRAGClient()
    gateway._rag_client = successful
    gateway.channels[channel.name] = channel
    register_routes(gateway)
    channel._gateway = gateway

    async def _success():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=channel.app),
            base_url="http://testserver",
        ) as client:
            scoped = await client.post(
                "/api/research/rag/reindex",
                json={"all": True, "collection": "papers", "refresh_embeddings": False},
            )
            unconfirmed_full = await client.post(
                "/api/research/rag/reindex",
                json={"all": True},
            )
            full = await client.post(
                "/api/research/rag/reindex",
                json={"all": True, "confirm_full_rebuild": True},
            )
            cleanup_preview = await client.post(
                "/api/research/rag/cleanup",
                json={},
            )
            cleanup_blocked = await client.post(
                "/api/research/rag/cleanup",
                json={"dry_run": False},
            )
            cleanup = await client.post(
                "/api/research/rag/cleanup",
                json={"dry_run": False, "confirm_cleanup": True},
            )
            return scoped, unconfirmed_full, full, cleanup_preview, cleanup_blocked, cleanup

    scoped, unconfirmed_full, full, cleanup_preview, cleanup_blocked, cleanup = asyncio.run(
        _success()
    )

    assert scoped.status_code == 200
    assert unconfirmed_full.status_code == 409
    assert "confirm_full_rebuild=true" in unconfirmed_full.json()["detail"]
    assert full.status_code == 200
    assert cleanup_preview.status_code == 200
    assert cleanup_blocked.status_code == 409
    assert cleanup.status_code == 200
    assert successful.calls == [
        {"collection": "papers", "refresh_embeddings": False, "papers": []},
        {"collection": None, "refresh_embeddings": False, "papers": []},
    ]
    assert successful.cleanup_calls == [{"dry_run": True}, {"dry_run": False}]

    failed_channel = HTTPChannel(config={"host": "127.0.0.1", "port": 18081})
    failed_gateway = DummyGateway(tmp_path / "failed")
    failed_gateway._rag_client = RecordingRebuildRAGClient(succeeds=False)
    failed_gateway.channels[failed_channel.name] = failed_channel
    register_routes(failed_gateway)
    failed_channel._gateway = failed_gateway

    async def _failure():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=failed_channel.app),
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/api/research/rag/reindex",
                json={"all": True, "confirm_full_rebuild": True},
            )

    failed = asyncio.run(_failure())
    assert failed.status_code == 500
    assert failed.json()["detail"] == "hnsw repair failed"


def test_watcher_items_and_actions(tmp_path: Path):
    app, gateway = _app(tmp_path)
    gateway._watcher_store.add_items([
        WatchItem(
            item_id="arxiv:1234.5678",
            title="A useful paper",
            url="https://arxiv.org/pdf/1234.5678",
            authors=["A. Researcher"],
            source="dummy",
            published_at="2026-07-06",
            arxiv_id="1234.5678",
        )
    ])

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return (
                await client.get("/api/research/watcher/items"),
                await client.post("/api/research/watcher/items/arxiv:1234.5678/accept"),
                await client.get(
                    "/api/research/watcher/items",
                    params={"status": "accepted"},
                ),
                await client.post(
                    "/api/research/watcher/items/arxiv:1234.5678/ingest",
                    json={},
                ),
            )

    listed, accepted, accepted_only, ingested = asyncio.run(_run())

    assert listed.status_code == 200
    assert listed.json()["items"][0]["status"] == "new"
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "accepted"
    assert accepted_only.json()["count"] == 1
    assert ingested.status_code == 200
    assert ingested.json()["collection_id"] == ""
    assert gateway._paper_store.count() == 1


def test_watcher_missing_item_status(tmp_path: Path):
    app, _ = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.post("/api/research/watcher/items/unknown/accept")

    resp = asyncio.run(_run())

    assert resp.status_code == 404


def test_watcher_dashboard_task_daily_task_and_manual_run(tmp_path: Path):
    app, gateway = _app(tmp_path)
    today = gateway._watcher_workspace.today()
    yesterday = (date.fromisoformat(today) - timedelta(days=1)).isoformat()

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            monitor = await client.post(
                "/api/research/watcher/tasks",
                json={
                    "title": "Check updates",
                    "target_urls": ["https://example.org/papers"],
                    "prompt": "Only papers published in the lookback window.",
                    "schedule_time": "09:30",
                },
            )
            await client.post(
                "/api/research/watcher/daily-tasks",
                json={"title": "Yesterday unfinished task", "date": yesterday},
            )
            monitor_id = monitor.json()["task_id"]
            daily = await client.post(
                "/api/research/watcher/daily-tasks",
                json={"title": "Read the strongest update", "date": today, "due_time": "23:30"},
            )
            completed = await client.patch(
                f"/api/research/watcher/daily-tasks/{daily.json()['task_id']}",
                json={"status": "completed"},
            )
            queued = await client.post(f"/api/research/watcher/tasks/{monitor_id}/run")
            dashboard = await client.get(f"/api/research/watcher/dashboard?date={today}")
            default_dashboard = await client.get("/api/research/watcher/dashboard")
            return monitor, completed, queued, dashboard, default_dashboard

    monitor, completed, queued, dashboard, default_dashboard = asyncio.run(_run())

    assert monitor.status_code == 200
    assert completed.json()["status"] == "completed"
    assert queued.json()["queued"] is True
    assert len(gateway.published) == 1
    assert "Qualification prompt" in gateway.published[0].text
    assert gateway.published[0].metadata["background_run"] is True
    assert gateway.published[0].metadata["ephemeral_session"] is True
    assert gateway.published[0].metadata["suppress_response"] is True
    assert dashboard.json()["date"] == today
    assert dashboard.json()["timezone"] == "local"
    assert dashboard.json()["monitor_tasks"][0]["title"] == "Check updates"
    assert dashboard.json()["monitor_tasks"][0]["timezone"] == "local"
    assert "next_run_at" in dashboard.json()["monitor_tasks"][0]
    assert [task["title"] for task in dashboard.json()["daily_tasks"]] == ["Read the strongest update"]
    assert dashboard.json()["daily_tasks"][0]["status"] == "completed"
    assert dashboard.json()["daily_tasks"][0]["due_time"] == ""
    assert default_dashboard.json()["date"] == gateway._watcher_workspace.today()
    assert default_dashboard.json()["daily_tasks"][0]["title"] == "Read the strongest update"
    assert "next_run_at" in default_dashboard.json()["report_schedules"][0]


def test_watcher_report_delete(tmp_path: Path):
    app, gateway = _app(tmp_path)
    report = gateway._watcher_workspace.save_report({
        "report_type": "daily",
        "title": "Daily review",
        "period_end": gateway._watcher_workspace.today(),
        "content": "## 摘要\n\n测试报告。",
    })

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            deleted = await client.delete(f"/api/research/watcher/reports/{report['report_id']}")
            missing = await client.delete(f"/api/research/watcher/reports/{report['report_id']}")
            dashboard = await client.get("/api/research/watcher/dashboard")
            return deleted, missing, dashboard

    deleted, missing, dashboard = asyncio.run(_run())

    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert missing.status_code == 404
    assert dashboard.json()["reports"] == []


def test_watcher_manual_report_generate_uses_concrete_scheduled_time(tmp_path: Path):
    app, gateway = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/api/research/watcher/reports/generate",
                json={"report_type": "daily"},
            )

    resp = asyncio.run(_run())

    assert resp.status_code == 200
    assert resp.json()["queued"] is True
    assert len(gateway.published) == 1
    assert "watcher_report_prepare_run" in gateway.published[0].text
    assert "{{cron_scheduled_run_at}}" not in gateway.published[0].text
    assert gateway.published[0].metadata["watcher_report_type"] == "daily"


def test_deepresearch_workflow_api_queues_background_run(tmp_path: Path):
    app, gateway = _app(tmp_path)

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            dashboard = await client.get("/api/research/workflows")
            collection = await client.post(
                "/api/research/papers/collections",
                json={"name": "Agents"},
            )
            collection_id = collection.json()["collection_id"]
            created = await client.post(
                "/api/research/workflows/deepresearch/runs",
                json={
                    "objective": "Compare claim verification methods for paper-grounded research agents.",
                    "mode": "literature_review",
                    "collection_id": collection_id,
                    "constraints": ["prefer local papers"],
                },
            )
            run_id = created.json()["run"]["run_id"]
            fetched = await client.get(f"/api/research/workflows/deepresearch/runs/{run_id}")
            scheduler = await client.get(f"/api/research/workflows/deepresearch/runs/{run_id}/scheduler")
            deterministic = await client.post(
                f"/api/research/workflows/deepresearch/runs/{run_id}/deterministic",
                json={"max_task_waves": 0, "finish_report": True, "write_memory": False},
            )
            deleted = await client.delete(f"/api/research/workflows/deepresearch/runs/{run_id}")
            return dashboard, created, fetched, scheduler, deterministic, deleted, collection_id

    dashboard, created, fetched, scheduler, deterministic, deleted, collection_id = asyncio.run(_run())

    assert dashboard.status_code == 200
    assert dashboard.json()["templates"][0]["template_id"] == "deepresearch"
    assert hasattr(gateway, "_deepresearch_service")
    assert created.status_code == 200
    assert created.json()["queued"] is True
    assert created.json()["run"]["collection"] == "Agents"
    assert created.json()["run"]["collection_id"] == collection_id
    assert fetched.json()["status"] == "running"
    assert fetched.json()["collection"] == "Agents"
    assert scheduler.status_code == 200
    assert scheduler.json()["budget"]["max_workers"] == 4
    assert deterministic.status_code == 200
    assert deterministic.json()["run"]["status"] == "completed"
    assert deterministic.json()["report"]["used_claim_ids"] == []
    assert len(gateway.published) == 1
    assert "[Deep Research workflow]" in gateway.published[0].text
    assert "Paper collection scope: Agents" in gateway.published[0].text
    assert gateway.published[0].metadata["background_run"] is True
    assert gateway.published[0].metadata["workflow_type"] == "deepresearch"
    assert deleted.json()["deleted"] is True
