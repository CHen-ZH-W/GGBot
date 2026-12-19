"""Document contents and RAG index endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from ggbot.channels.http_channel import HTTPChannel
from ggbot.research.api import register_routes
from tests.research_api_fixtures import DummyGateway, _app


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
    channel = HTTPChannel(config={"allowed_hosts": ["testserver"], "host": "127.0.0.1", "port": 18080})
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

    failed_channel = HTTPChannel(config={"allowed_hosts": ["testserver"], "host": "127.0.0.1", "port": 18081})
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
