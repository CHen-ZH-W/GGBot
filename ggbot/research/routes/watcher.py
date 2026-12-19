"""Register watcher endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, HTTPException

from .paper_support import _collection_path_from_request


def _watch_item_to_dict(item: Any, status: str = "new") -> dict[str, Any]:
    return {
        "item_id": item.item_id,
        "title": item.title,
        "url": item.url,
        "authors": item.authors,
        "abstract": item.abstract,
        "source": item.source,
        "published_at": item.published_at,
        "doi": item.doi,
        "arxiv_id": item.arxiv_id,
        "extra": item.extra,
        "status": status,
    }


def register_watcher(app: FastAPI, gateway: Any) -> None:
    paper_store = getattr(gateway, "_paper_store", None)
    watcher_store = getattr(gateway, "_watcher_store", None)
    watcher_sources = getattr(gateway, "_watcher_sources", [])
    watcher_workspace = getattr(gateway, "_watcher_workspace", None)
    background_run_manager = getattr(gateway, "_background_run_manager", None)

    # ------------------------------------------------------------------
    # GET /api/research/watcher/sources
    # ------------------------------------------------------------------
    @app.get("/api/research/watcher/sources")
    async def list_watcher_sources():
        return {
            "sources": [
                {
                    "name": source.name,
                    "type": type(source).__name__,
                }
                for source in watcher_sources
            ],
            "count": len(watcher_sources),
        }

    # ------------------------------------------------------------------
    # Watcher dashboard: monitor tasks, daily work, reports
    # ------------------------------------------------------------------
    @app.get("/api/research/watcher/dashboard")
    async def watcher_dashboard(date: str = ""):
        dashboard_timezone = (
            getattr(watcher_workspace, "default_timezone", "local")
            if watcher_workspace is not None
            else "local"
        )
        daily_date = date.strip() or (
            watcher_workspace.today()
            if watcher_workspace is not None
            else datetime.now(UTC).date().isoformat()
        )
        if watcher_workspace is None:
            return {
                "date": daily_date,
                "timezone": dashboard_timezone,
                "monitor_tasks": [],
                "daily_tasks": [],
                "reports": [],
                "report_schedules": [],
                "runs": [],
                "background_runs": [],
            }
        return {
            "date": daily_date,
            "timezone": dashboard_timezone,
            "monitor_tasks": watcher_workspace.list_monitor_tasks(),
            "daily_tasks": watcher_workspace.list_daily_tasks(daily_date),
            "reports": watcher_workspace.list_reports(),
            "report_schedules": watcher_workspace.list_report_schedules(),
            "runs": watcher_workspace.list_runs(limit=20),
            "background_runs": (
                background_run_manager.list_runs(kind="watcher_", limit=50)
                if background_run_manager is not None
                else []
            ),
        }

    @app.post("/api/research/watcher/tasks")
    async def create_watcher_task(body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.create_monitor_task(body)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/research/watcher/tasks/{task_id}")
    async def update_watcher_task(task_id: str, body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.update_monitor_task(task_id, body)
        except (TypeError, ValueError) as exc:
            status = 404 if "not found" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.delete("/api/research/watcher/tasks/{task_id}")
    async def delete_watcher_task(task_id: str):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        if not watcher_workspace.delete_monitor_task(task_id):
            raise HTTPException(status_code=404, detail="monitor task not found")
        return {"task_id": task_id, "deleted": True}

    @app.post("/api/research/watcher/tasks/{task_id}/run")
    async def run_watcher_task(task_id: str):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        task = watcher_workspace.get_monitor_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="monitor task not found")
        from ggbot.bus.events import InboundMessage
        from ggbot.research.watcher.workspace import watcher_background_metadata

        inbound = InboundMessage(
            text=watcher_workspace.monitor_prompt(task),
            channel="webui",
            chat_id=f"watcher-{task_id}",
            metadata=watcher_background_metadata(
                watcher_task_id=task_id,
                manual_run=True,
            ),
        )
        await gateway.publish(inbound)
        return {
            "task_id": task_id,
            "queued": True,
            "execution_id": inbound.metadata.get("background_execution_id", ""),
        }

    @app.post("/api/research/watcher/daily-tasks")
    async def create_daily_task(body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.create_daily_task(body)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/research/watcher/daily-tasks/{task_id}")
    async def update_daily_task(task_id: str, body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.update_daily_task(task_id, body)
        except (TypeError, ValueError) as exc:
            status = 404 if "not found" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.delete("/api/research/watcher/daily-tasks/{task_id}")
    async def delete_daily_task(task_id: str):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        if not watcher_workspace.delete_daily_task(task_id):
            raise HTTPException(status_code=404, detail="daily task not found")
        return {"task_id": task_id, "deleted": True}

    @app.post("/api/research/watcher/report-schedules")
    async def configure_report_schedule(body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.configure_report_schedule(body)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/research/watcher/reports/generate")
    async def generate_watcher_report(body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        report_type = str(body.get("report_type", "daily"))
        if report_type not in {"daily", "weekly", "monthly"}:
            raise HTTPException(status_code=400, detail="invalid report_type")
        from ggbot.bus.events import InboundMessage
        from ggbot.research.watcher.workspace import watcher_background_metadata

        schedule = watcher_workspace.get_report_schedule(report_type) or {"report_type": report_type}
        scheduled_run_at = datetime.now(UTC).isoformat()
        prompt = watcher_workspace.report_prompt(schedule).replace(
            "{{cron_scheduled_run_at}}",
            scheduled_run_at,
        )
        inbound = InboundMessage(
            text=prompt,
            channel="webui",
            chat_id=f"watcher-report-{report_type}",
            metadata=watcher_background_metadata(
                watcher_report_type=report_type,
                manual_run=True,
                scheduled_run_at=scheduled_run_at,
            ),
        )
        await gateway.publish(inbound)
        return {
            "report_type": report_type,
            "queued": True,
            "execution_id": inbound.metadata.get("background_execution_id", ""),
        }

    @app.delete("/api/research/watcher/reports/{report_id}")
    async def delete_watcher_report(report_id: str):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        if not watcher_workspace.delete_report(report_id):
            raise HTTPException(status_code=404, detail="report not found")
        return {"report_id": report_id, "deleted": True}

    # ------------------------------------------------------------------
    # GET /api/research/watcher/items
    # ------------------------------------------------------------------
    @app.get("/api/research/watcher/items")
    async def list_watcher_items(status: str | None = None):
        if watcher_store is None:
            return {"items": [], "count": 0}
        items = watcher_store.get_items(status=status)
        return {
            "items": [
                _watch_item_to_dict(item, watcher_store.get_status(item.item_id))
                for item in items
            ],
            "count": len(items),
        }

    # ------------------------------------------------------------------
    # POST /api/research/watcher/items/{item_id}/accept
    # ------------------------------------------------------------------
    @app.post("/api/research/watcher/items/{item_id}/accept")
    async def accept_watcher_item(item_id: str):
        if watcher_store is None:
            raise HTTPException(status_code=503, detail="Watcher store not available")
        if not watcher_store.review(item_id, "accept"):
            raise HTTPException(status_code=404, detail=f"Watcher item '{item_id}' not found")
        return {"item_id": item_id, "status": watcher_store.get_status(item_id)}

    # ------------------------------------------------------------------
    # POST /api/research/watcher/items/{item_id}/dismiss
    # ------------------------------------------------------------------
    @app.post("/api/research/watcher/items/{item_id}/dismiss")
    async def dismiss_watcher_item(item_id: str, body: dict[str, Any] | None = None):
        if watcher_store is None:
            raise HTTPException(status_code=503, detail="Watcher store not available")
        reason = (body or {}).get("reason", "")
        if not watcher_store.review(item_id, "dismiss", str(reason)):
            raise HTTPException(status_code=404, detail=f"Watcher item '{item_id}' not found")
        return {"item_id": item_id, "status": watcher_store.get_status(item_id)}

    # ------------------------------------------------------------------
    # POST /api/research/watcher/items/{item_id}/ingest
    # ------------------------------------------------------------------
    @app.post("/api/research/watcher/items/{item_id}/ingest")
    async def ingest_watcher_item(item_id: str, body: dict[str, Any] | None = None):
        if watcher_store is None:
            raise HTTPException(status_code=503, detail="Watcher store not available")
        payload = body or {}
        collection_id = str(payload.get("collection_id", "")).strip()
        collection = _collection_path_from_request(
            paper_store,
            collection=str(payload.get("collection", "")),
            collection_id=collection_id,
        )
        result = await watcher_store.ingest_source(item_id, collection, collection_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Watcher item '{item_id}' not found")
        return {
            "item_id": item_id,
            **result,
            "collection": collection,
            "collection_id": collection_id,
        }
