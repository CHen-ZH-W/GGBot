"""Watcher and Deep Research dashboard endpoints."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from pathlib import Path

import httpx

from ggbot.research.watcher.sources import WatchItem
from tests.research_api_fixtures import _app


def test_watcher_items_and_actions(tmp_path: Path, monkeypatch):
    app, gateway = _app(tmp_path)
    async def download(url, directory, *, research=None):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "remote-sample.md"
        path.write_text("# A useful paper\n\nOriginal passage.", encoding="utf-8")
        return path

    monkeypatch.setattr("ggbot.research.papers.ingest.download_paper_source", download)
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
    assert ingested.json()["status"] == "ingested"
    assert Path(gateway._paper_store.get(ingested.json()["paper_id"]).pdf_path).is_file()
    assert ingested.json()["indexed"] is True
    assert [hit.document_id for hit in asyncio.run(gateway._rag_client.search("passage", mode="bm25"))] == [
        ingested.json()["paper_id"]
    ]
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
    assert deterministic.json()["run"]["status"] == "needs_repair"
    assert any("task plan" in issue for issue in deterministic.json()["run"]["unresolved_questions"])
    assert deterministic.json()["memory"] is None
    assert deterministic.json()["report"]["used_claim_ids"] == []
    assert len(gateway.published) == 1
    assert "[Deep Research workflow]" in gateway.published[0].text
    assert "Paper collection scope: Agents" in gateway.published[0].text
    assert gateway.published[0].metadata["background_run"] is True
    assert gateway.published[0].metadata["workflow_type"] == "deepresearch"
    assert deleted.json()["deleted"] is True
