"""Tests for Deep Research verified memory writeback."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.workflows import DeepResearchWorkspace, VerifiedMemoryWriter, create_deepresearch_tools
from ggbot.tools.base import ToolContext
from tests.research_helpers import seed_source


def _workspace_with_memory_candidates(tmp_path: Path) -> tuple[DeepResearchWorkspace, ResearchMemoryStore, str]:
    memory = ResearchMemoryStore(tmp_path)
    workspace = DeepResearchWorkspace(tmp_path, memory_store=memory)
    seed_source(workspace, "paper-memory", "Verified claims should retain source evidence in memory writeback.")
    run = workspace.create_run({"objective": "Write verified claims into memory."})
    workspace.save_plan(run["run_id"], {
        "tasks": [{"task_id": "T1", "question": "Collect memory writeback claims."}],
    })
    workspace.update_task(run["run_id"], {"task_id": "T1", "status": "completed"})
    evidence = workspace.record_evidence(run["run_id"], {
        "task_id": "T1",
        "source_id": "paper-memory",
        "source_type": "paper",
        "title": "Verified Memory",
        "section": "Findings",
        "citation": "Verified Memory § Findings [chunk 1]",
        "evidence_span": "Verified claims should retain source evidence in memory writeback.",
    })
    workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "Verified claims should retain source evidence in memory writeback.",
        "claim_type": "reported_fact",
        "evidence_ids": [evidence["evidence_id"]],
    })
    workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "Memory writeback may improve continuity across future Deep Research runs.",
        "claim_type": "research_hypothesis",
        "evidence_ids": [evidence["evidence_id"]],
    })
    workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "This unsupported rejected claim must not become memory.",
        "claim_type": "reported_fact",
    })
    verify_tool = next(
        item for item in create_deepresearch_tools(workspace)
        if item.name == "deepresearch_verify_claims"
    )
    asyncio.run(verify_tool.execute(
        {"run_id": run["run_id"], "include_red_blue": True},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))
    return workspace, memory, run["run_id"]


def test_verified_memory_writer_records_only_allowed_memory_types(tmp_path: Path):
    workspace, memory, run_id = _workspace_with_memory_candidates(tmp_path)

    result = VerifiedMemoryWriter(memory).write_from_run(workspace.get_run(run_id))
    memories = memory.list_memory(limit=20)
    evidence = memory.list_evidence(limit=20)

    kinds = {item["kind"] for item in memories}
    statuses = {(item["kind"], item["status"]) for item in memories}
    assert {"verified_knowledge", "research_hypothesis", "open_question"}.issubset(kinds)
    assert ("verified_knowledge", "verified") in statuses
    assert ("research_hypothesis", "tentative") in statuses
    assert ("open_question", "open") in statuses
    assert any("claim:" in ref for item in memories for ref in item["source_refs"])
    assert any(item["kind"] == "claim" and item["status"] == "verified" for item in evidence)
    assert any(item["kind"] == "conflict" and item["status"] == "insufficient_evidence" for item in evidence)
    assert all("unsupported rejected claim" not in item["content"] for item in memories)
    assert result["written_memory"]
    assert result["written_evidence"]


def test_memory_writeback_tool_supports_dry_run_and_dedup(tmp_path: Path):
    workspace, memory, run_id = _workspace_with_memory_candidates(tmp_path)
    tool = next(
        item for item in create_deepresearch_tools(workspace)
        if item.name == "deepresearch_memory_writeback"
    )

    dry = asyncio.run(tool.execute(
        {"run_id": run_id, "dry_run": True},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))
    dry_payload = json.loads(dry.output)
    assert dry.is_error is False
    assert dry_payload["dry_run"] is True
    assert memory.list_memory(limit=20) == []

    first = asyncio.run(tool.execute(
        {"run_id": run_id},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))
    second = asyncio.run(tool.execute(
        {"run_id": run_id},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))
    second_payload = json.loads(second.output)

    assert first.is_error is False
    assert second.is_error is False
    assert second_payload["written_memory"] == []
    assert any(item["reason"] == "duplicate_memory" for item in second_payload["skipped"])


def test_memory_writeback_tool_errors_without_memory_store(tmp_path: Path):
    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({"objective": "No memory store."})
    tool = next(
        item for item in create_deepresearch_tools(workspace)
        if item.name == "deepresearch_memory_writeback"
    )

    result = asyncio.run(tool.execute(
        {"run_id": run["run_id"]},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))

    assert result.is_error is True
    assert "research memory store is not configured" in result.output


def test_verified_records_expire_when_grounding_chunk_disappears(tmp_path):
    workspace, memory, run_id = _workspace_with_memory_candidates(tmp_path)
    VerifiedMemoryWriter(memory).write_from_run(workspace.get_run(run_id))
    assert memory.list_memory(kind="verified_knowledge")
    workspace.rag_client.store.remove_document("paper-memory")
    assert not memory.list_memory(kind="verified_knowledge")
    assert not any(row["status"] == "verified" for row in memory.list_evidence())
