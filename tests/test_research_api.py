"""Research route registration and paper library HTTP operations."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from ggbot.channels.http_channel import HTTPChannel
from ggbot.research.api import register_routes
from ggbot.research.papers.store import PaperStore
from tests.research_api_fixtures import DummyGateway, _app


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
    channel = HTTPChannel(config={"allowed_hosts": ["testserver"], "host": "127.0.0.1", "port": 18080})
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


def test_paper_api_paginates_globally_sorted_results(tmp_path: Path):
    from ggbot.research.papers import Paper
    app, gateway = _app(tmp_path)
    for index in range(12):
        gateway._paper_store.add(Paper(paper_id=f'p{index}', title=f'Paper {index + 1}', year=2000 + index))
    gateway._paper_store.add(Paper(paper_id='missing', title='Undated'))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://testserver') as client:
            page = await client.get('/api/research/papers', params={'limit': 10, 'offset': 10})
            assert page.status_code == 200
            assert page.json()['count'] == 13
            assert [paper['paper_id'] for paper in page.json()['papers']] == ['p1', 'p0', 'missing']
            title = await client.get('/api/research/papers', params={'limit': 10, 'offset': 10, 'sort_by': 'title', 'sort_direction': 'asc'})
            assert [paper['paper_id'] for paper in title.json()['papers']] == ['p10', 'p11', 'missing']
            assert (await client.get('/api/research/papers', params={'limit': 101})).status_code == 400
    asyncio.run(run())
