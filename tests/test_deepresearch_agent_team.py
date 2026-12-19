"""Tests for bounded Deep Research agent teams."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from ggbot.bus.events import ChatResponse, ToolCall
from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.workflows import (
    AgentTeamResearchWorker,
    DAGScheduler,
    DeepResearchAgentTeam,
    DeepResearchWorkspace,
    create_deepresearch_tools,
    tool_names_for_role,
)
from ggbot.tools.base import ToolContext
from ggbot.tools.registry import ToolRegistry


class ScriptedWorkerProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.run_id = ""

    @property
    def name(self) -> str:
        return "scripted-worker"

    async def chat(self, messages: list[Any], tools: list[dict[str, Any]] | None = None, **kwargs: Any) -> ChatResponse:
        names = {tool["name"] for tool in (tools or [])}
        self.calls.append({"messages": messages, "tool_names": names, "kwargs": kwargs})
        if len(self.calls) == 1:
            return ChatResponse(tool_calls=[
                ToolCall(
                    id="tool-1",
                    name="deepresearch_evidence_record",
                    arguments={
                        "run_id": self.run_id,
                        "task_id": "T1",
                        "evidence_id": "ev-agent",
                        "source_id": "paper-agent",
                        "source_type": "paper",
                        "title": "Agent Team Paper",
                        "section": "Findings",
                        "citation": "Agent Team Paper § Findings [chunk 1]",
                        "evidence_span": "Agent workers must persist traceable evidence spans.",
                    },
                ),
                ToolCall(
                    id="tool-2",
                    name="deepresearch_claim_record",
                    arguments={
                        "run_id": self.run_id,
                        "task_id": "T1",
                        "statement": "Agent workers must persist traceable evidence spans.",
                        "claim_type": "reported_fact",
                        "evidence_ids": ["ev-agent"],
                    },
                ),
            ])
        return ChatResponse(content="Worker agent recorded one evidence item and one claim.")


def _agent_team_workspace(tmp_path: Path) -> tuple[DeepResearchWorkspace, DeepResearchAgentTeam, ScriptedWorkerProvider]:
    provider = ScriptedWorkerProvider()
    workspace = DeepResearchWorkspace(tmp_path)
    registry = ToolRegistry()
    registry.register_many(create_deepresearch_tools(workspace))
    team = DeepResearchAgentTeam(
        workspace=workspace,
        provider=provider,
        base_registry=registry,
        workspace_path=tmp_path,
    )
    return workspace, team, provider


def test_deepresearch_agent_team_roles_have_least_privilege_tools(tmp_path: Path):
    workspace, team, _ = _agent_team_workspace(tmp_path)

    worker_names = set(team.make_registry("worker").list_tools())
    red_names = set(team.make_registry("red_critic").list_tools())
    writer_names = set(team.make_registry("writer").list_tools())

    assert set(tool_names_for_role("worker")).issuperset(worker_names)
    assert {"deepresearch_evidence_record", "deepresearch_claim_record"}.issubset(worker_names)
    assert "deepresearch_report" not in worker_names
    assert "deepresearch_memory_writeback" not in worker_names
    assert "deepresearch_verification_record" in red_names
    assert "deepresearch_claim_record" not in red_names
    assert "deepresearch_verified_claim_pool" in writer_names
    assert "paper_search" not in writer_names
    assert "deepresearch_memory_writeback" not in writer_names


def test_agent_team_worker_runs_ready_dag_task_with_minimal_tools(tmp_path: Path):
    workspace, team, provider = _agent_team_workspace(tmp_path)
    run = workspace.create_run({"objective": "Use worker agents."})
    run_id = run["run_id"]
    provider.run_id = run_id
    workspace.save_plan(run_id, {
        "tasks": [{
            "task_id": "T1",
            "question": "Find evidence about agent worker persistence.",
            "task_type": "method_review",
        }],
    })

    scheduler = DAGScheduler(
        workspace,
        AgentTeamResearchWorker(team),
        max_concurrency=1,
    )
    results = asyncio.run(scheduler.run_ready_tasks(run_id))
    final = workspace.get_run(run_id)

    assert results[0].status == "completed"
    assert final["tasks"][0]["status"] == "completed"
    assert final["evidence"][0]["evidence_id"] == "ev-agent"
    assert final["claims"][0]["evidence_ids"] == ["ev-agent"]
    first_tool_names = provider.calls[0]["tool_names"]
    assert "deepresearch_evidence_record" in first_tool_names
    assert "deepresearch_claim_record" in first_tool_names
    assert "deepresearch_report" not in first_tool_names
    assert "deepresearch_memory_writeback" not in first_tool_names


def test_agent_team_worker_receives_relevant_cross_run_shared_evidence(tmp_path: Path):
    provider = ScriptedWorkerProvider()
    memory = ResearchMemoryStore(tmp_path)
    memory.record_evidence({
        "kind": "intermediate_result",
        "content": "Hybrid retrieval improved recall on the local benchmark.",
        "tags": ["hybrid retrieval", "benchmark"],
        "confidence": "high",
    })
    workspace = DeepResearchWorkspace(tmp_path, memory_store=memory)
    registry = ToolRegistry()
    registry.register_many(create_deepresearch_tools(workspace))
    team = DeepResearchAgentTeam(
        workspace=workspace,
        provider=provider,
        base_registry=registry,
        workspace_path=tmp_path,
    )
    run = workspace.create_run({"objective": "Evaluate hybrid retrieval."})
    provider.run_id = run["run_id"]
    workspace.save_plan(run["run_id"], {
        "tasks": [{
            "task_id": "T1",
            "question": "Check hybrid retrieval benchmark evidence.",
        }],
    })

    asyncio.run(team.run_worker_task(
        workspace.get_run(run["run_id"])["tasks"][0],
        workspace.get_run(run["run_id"]),
        type("Context", (), {"run_id": run["run_id"]})(),
    ))

    prompt = provider.calls[0]["messages"][1].content
    assert "Relevant cross-run memory and shared evidence" in prompt
    assert "Hybrid retrieval improved recall" in prompt

def test_run_ready_uses_only_selected_backend_and_one_wave(tmp_path):
    workspace, team, provider = _agent_team_workspace(tmp_path)
    run_id = workspace.create_run({"objective": "Bounded team."})["run_id"]
    provider.run_id = run_id
    workspace.save_plan(run_id, {"tasks": [
        {"task_id": "T1", "question": "Find evidence."},
        {"task_id": "T2", "question": "Compare.", "dependencies": ["T1"]},
    ]})
    registry = ToolRegistry()
    registry.register_many(create_deepresearch_tools(workspace))
    args = {"run_id": run_id, "mode": "agent_team"}
    call = ToolCall("run", "deepresearch_run_ready", args)
    assert not registry.validate(call)[0]
    missing = ToolCall("bad", call.name, {"run_id": run_id})
    assert not registry.validate(missing)[0]
    assert asyncio.run(registry.execute(call, ToolContext(tmp_path))).is_error
    assert workspace.scheduler_snapshot(run_id)["ready_task_ids"] == ["T1"]
    assert not provider.calls
    registry = ToolRegistry()
    registry.register_many(create_deepresearch_tools(workspace, agent_team=team))
    result = asyncio.run(registry.execute(call, ToolContext(tmp_path)))
    assert not result.is_error and provider.calls
    payload = json.loads(result.output)
    assert payload["mode"] == "agent_team"
    assert payload["scheduler"]["completed_task_ids"] == ["T1"]
    assert payload["scheduler"]["ready_task_ids"] == ["T2"]


def test_workflow_roles_cannot_change_task_claim_or_preview_scope(tmp_path):
    workspace, team, _ = _agent_team_workspace(tmp_path)
    run = workspace.create_run({"objective": "Keep roles scoped."})["run_id"]
    worker = team.make_registry("worker", bindings={"run_id": run, "task_id": "A"})
    fields = {"run_id": run, "task_id": "A", "evidence_span": "source"}
    assert worker.validate(ToolCall("own", "deepresearch_evidence_record", fields))[0]
    assert not worker.validate(ToolCall("wrong", "deepresearch_evidence_record", {**fields, "task_id": "B"}))[0]
    writer = team.make_registry("writer", bindings={"run_id": run, "action": "preview"})
    assert writer.validate(ToolCall("ok", "deepresearch_report", {"run_id": run, "action": "preview"}))[0]
    assert not writer.validate(ToolCall("wrong", "deepresearch_report", {
        "run_id": run, "action": "finish", "status": "failed",
    }))[0]
    critic = team.make_registry("red_critic", bindings={"run_id": run, "claim_id": "C"})
    assert not critic.validate(ToolCall("wrong", "deepresearch_verification_record", {
        "run_id": run, "claim_id": "D", "status": "supported",
    }))[0]
