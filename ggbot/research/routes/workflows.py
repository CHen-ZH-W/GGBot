"""Register workflows endpoints."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException

from .paper_support import _collection_path_from_request, _research_workspace

logger = logging.getLogger(__name__)


def register_workflows(app: FastAPI, gateway: Any) -> None:
    paper_store = getattr(gateway, "_paper_store", None)
    workflow_workspace = getattr(gateway, "_workflow_workspace", None)
    workflow_service = getattr(gateway, "_deepresearch_service", None)
    if workflow_service is None and workflow_workspace is not None:
        try:
            from ggbot.research.workflows import DeepResearchAgentTeam, DeepResearchService

            agent_team = getattr(gateway, "_deepresearch_agent_team", None)
            agent_loop = getattr(gateway, "agent_loop", None)
            if agent_team is None and agent_loop is not None:
                provider = getattr(agent_loop, "provider", None)
                tool_registry = getattr(agent_loop, "tool_registry", None)
                if provider is not None and tool_registry is not None:
                    agent_team = DeepResearchAgentTeam(
                        workspace=workflow_workspace,
                        provider=provider,
                        base_registry=tool_registry,
                        workspace_path=_research_workspace(gateway),
                    )
                    gateway._deepresearch_agent_team = agent_team
            workflow_service = DeepResearchService(
                workflow_workspace,
                publisher=getattr(gateway, "publish", None),
                agent_team=agent_team,
            )
            gateway._deepresearch_service = workflow_service
        except Exception:
            logger.exception("Failed to initialise Deep Research service")


    # ------------------------------------------------------------------
    # Workflows: Deep Research harness
    # ------------------------------------------------------------------
    @app.get("/api/research/workflows")
    async def workflows_dashboard():
        if workflow_workspace is None:
            return {"templates": [], "runs": []}
        return workflow_workspace.dashboard()

    @app.post("/api/research/workflows/deepresearch/runs")
    async def create_deepresearch_run(body: dict[str, Any]):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        queued = bool(body.get("autostart", True))
        payload = dict(body)
        collection_id = str(payload.get("collection_id", "")).strip()
        if collection_id:
            if paper_store is None:
                raise HTTPException(status_code=503, detail="Paper store not available")
            payload["collection"] = _collection_path_from_request(
                paper_store,
                collection=str(payload.get("collection", "")),
                collection_id=collection_id,
            )
            payload["collection_id"] = collection_id
        try:
            if workflow_service is not None:
                return await workflow_service.create_run(payload, autostart=queued)
            run = workflow_workspace.create_run(payload)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if queued:
            await _queue_deepresearch_run(run["run_id"])
        return {
            "run": workflow_workspace.get_run(run["run_id"]),
            "queued": queued,
        }

    @app.get("/api/research/workflows/deepresearch/runs/{run_id}")
    async def get_deepresearch_run(run_id: str):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        run = workflow_workspace.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="deep research run not found")
        return run

    @app.get("/api/research/workflows/deepresearch/runs/{run_id}/scheduler")
    async def get_deepresearch_scheduler(run_id: str):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        try:
            return workflow_workspace.scheduler_snapshot(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/research/workflows/deepresearch/runs/{run_id}/start")
    async def start_deepresearch_run(run_id: str):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        if workflow_workspace.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail="deep research run not found")
        try:
            await _queue_deepresearch_run(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"run": workflow_workspace.get_run(run_id), "queued": True}

    @app.post("/api/research/workflows/deepresearch/runs/{run_id}/deterministic")
    async def run_deepresearch_deterministic(
        run_id: str,
        body: dict[str, Any] | None = None,
    ):
        if workflow_workspace is None or workflow_service is None:
            raise HTTPException(status_code=503, detail="Deep Research service not available")
        if workflow_workspace.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail="deep research run not found")
        options = body or {}
        try:
            return await workflow_service.run_deterministic(
                run_id,
                max_task_waves=int(options.get("max_task_waves", 20)),
                max_verification_rounds=options.get("max_verification_rounds"),
                finish_report=bool(options.get("finish_report", True)),
                write_memory=bool(options.get("write_memory", True)),
                use_agent_team=bool(options.get("use_agent_team", False)),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/research/workflows/deepresearch/runs/{run_id}")
    async def delete_deepresearch_run(run_id: str):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        if not workflow_workspace.delete_run(run_id):
            raise HTTPException(status_code=404, detail="deep research run not found")
        return {"run_id": run_id, "deleted": True}

    async def _queue_deepresearch_run(run_id: str) -> None:
        if workflow_service is not None:
            await workflow_service.queue_agent_run(run_id)
            return

        from ggbot.bus.events import InboundMessage
        from ggbot.research.workflows import deepresearch_background_metadata

        await gateway.publish(InboundMessage(
            text=workflow_workspace.start_prompt(run_id),
            channel="webui",
            chat_id=f"deepresearch-{run_id}",
            metadata=deepresearch_background_metadata(
                deepresearch_run_id=run_id,
                manual_run=True,
            ),
        ))
