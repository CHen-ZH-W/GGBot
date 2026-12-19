"""Tests for the Deep Research service entrypoint."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from ggbot.bus.events import InboundMessage
from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.workflows import DeepResearchService, DeepResearchWorkspace
from tests.research_helpers import seed_source


def _populated_workspace(
    tmp_path: Path,
) -> tuple[DeepResearchWorkspace, ResearchMemoryStore, str]:
    memory = ResearchMemoryStore(tmp_path)
    workspace = DeepResearchWorkspace(tmp_path, memory_store=memory)
    seed_source(workspace, "paper-service", "A structured service can orchestrate verified claim writing.")
    run = workspace.create_run({"objective": "Verify a Deep Research service chain."})
    workspace.save_plan(run["run_id"], {
        "tasks": [{
            "task_id": "T1",
            "question": "Collect service-level claim evidence.",
            "required_evidence": ["primary paper evidence"],
        }],
    })
    workspace.update_task(run["run_id"], {"task_id": "T1", "status": "completed"})
    evidence = workspace.record_evidence(run["run_id"], {
        "task_id": "T1",
        "source_id": "paper-service",
        "source_type": "paper",
        "title": "Service Harness",
        "section": "Evaluation",
        "citation": "Service Harness § Evaluation [chunk 1]",
        "evidence_span": "A structured service can orchestrate verified claim writing.",
    })
    workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "A structured service can orchestrate verified claim writing.",
        "claim_type": "reported_fact",
        "evidence_ids": [evidence["evidence_id"]],
    })
    workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "Service-level orchestration may reduce repeated glue code in future Deep Research runs.",
        "claim_type": "research_hypothesis",
        "evidence_ids": [evidence["evidence_id"]],
    })
    workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "This unsupported service claim must stay out of verified memory.",
        "claim_type": "reported_fact",
    })
    return workspace, memory, run["run_id"]


def test_deepresearch_service_queues_background_agent_run(tmp_path: Path):
    published: list[InboundMessage] = []

    async def _publish(message: InboundMessage) -> None:
        published.append(message)

    async def _run() -> dict[str, Any]:
        workspace = DeepResearchWorkspace(tmp_path)
        service = DeepResearchService(workspace, publisher=_publish)
        return await service.create_run(
            {"objective": "Queue through the service.", "autostart": True},
            autostart=True,
        )

    result = asyncio.run(_run())

    assert result["queued"] is True
    assert result["run"]["status"] == "running"
    assert len(published) == 1
    message = published[0]
    assert message.text.startswith("[Deep Research workflow]")
    assert message.channel == "webui"
    assert message.chat_id.startswith("deepresearch-")
    assert message.metadata["background_run"] is True
    assert message.metadata["workflow_type"] == "deepresearch"
    assert message.metadata["manual_run"] is True


def test_deepresearch_service_runs_deterministic_chain_and_memory_writeback(tmp_path: Path):
    workspace, memory, run_id = _populated_workspace(tmp_path)
    service = DeepResearchService(workspace)

    result = asyncio.run(service.run_deterministic(
        run_id,
        max_task_waves=0,
        finish_report=True,
        write_memory=True,
    ))

    run = result["run"]
    assert run["status"] == "completed"
    assert "## 2. 核心结论" in run["final_report"]
    assert "unsupported service claim must stay out" not in run["final_report"].lower()
    assert result["verification"]["rounds"]
    assert result["memory"]["written_memory"]
    memories = memory.list_memory(limit=20)
    assert any(item["kind"] == "verified_knowledge" for item in memories)
    assert any(item["kind"] == "research_hypothesis" for item in memories)
    assert any(item["kind"] == "open_question" for item in memories)
    assert all(
        "unsupported service claim" not in item["content"].lower()
        for item in memories
    )


def test_evidence_only_run_requests_synthesis_before_completion(tmp_path):
    space = DeepResearchWorkspace(tmp_path, memory_store=ResearchMemoryStore(tmp_path))
    seed_source(space, "one", "Observations from a lemon orchard.")
    run_id = space.create_run({"objective": "Study the orchard."})["run_id"]
    space.save_plan(run_id, {"tasks": [{"task_id": "T1", "question": "lemon orchard"}]})
    result = asyncio.run(DeepResearchService(space).run_deterministic(run_id))
    assert result["run"]["evidence"] and not result["run"]["claims"]
    assert result["run"]["status"] == "needs_repair" and result["memory"] is None
    assert result["run"]["unresolved_questions"]
    assert not result["run"]["final_report"] and not result["run"]["completed_at"]
    assert not any(a["kind"] == "report" for a in result["run"]["artifacts"])
