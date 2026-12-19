"""Tests for Deep Research workflow state."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.workflows import DeepResearchWorkspace
from tests.research_helpers import seed_source


def test_concurrent_updates_and_recovery_preserve_run_history(tmp_path: Path):
    first, second = DeepResearchWorkspace(tmp_path), DeepResearchWorkspace(tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(store.create_run, {"objective": name})
                   for store, name in [(first, "First"), (second, "Second")]]
        ids = {future.result()["run_id"] for future in futures}
    path = tmp_path / "research/workflows/deepresearch/runs.json"
    broken = '{"interrupted":'
    path.write_text(broken, encoding="utf-8")
    third = second.create_run({"objective": "Third"})
    assert {run["run_id"] for run in first.list_runs()} == ids | {third["run_id"]}
    assert [p.read_text() for p in path.parent.glob("*.corrupt")] == [broken]
    path.write_text(broken)
    path.with_suffix(".json.bak").write_text("{}")
    with pytest.raises(ValueError, match="restore a valid snapshot"):
        first.create_run({"objective": "Fourth"})
    assert path.read_text() == broken


def test_deepresearch_workspace_records_claim_evidence_and_report(tmp_path: Path):
    memory = ResearchMemoryStore(tmp_path)
    memory.record_memory({
        "kind": "direction",
        "content": "Focus on trustworthy literature-review research agents.",
        "tags": ["deepresearch"],
    })
    workspace = DeepResearchWorkspace(tmp_path, memory_store=memory)
    seed_source(workspace, "paper:abc", "The verifier checks each generated claim against cited source spans.")

    run = workspace.create_run({
        "objective": "Design a verified literature-review harness.",
        "mode": "experiment_design",
        "constraints": ["local paper RAG first"],
    })
    prompt = workspace.start_prompt(run["run_id"])
    context = workspace.context_snapshot(run["run_id"])
    planned = workspace.save_plan(run["run_id"], {
        "research_brief": {
            "objective": run["objective"],
            "known_findings": ["Claim verification is the central quality gate."],
        },
        "tasks": [
            {
                "task_id": "T1",
                "question": "What evidence schema is needed for claim verification?",
                "task_type": "method_review",
                "required_evidence": ["paper evidence spans"],
                "source_priority": ["paper_library_rag"],
                "priority": 5,
            }
        ],
        "report_sections": ["核心结论", "实验建议"],
    })
    task = workspace.update_task(run["run_id"], {
        "task_id": "T1",
        "status": "completed",
        "summary": "Evidence must retain source and location metadata.",
    })
    evidence = workspace.record_evidence(run["run_id"], {
        "task_id": "T1",
        "source_id": "paper:abc",
        "source_type": "paper",
        "title": "Claim Verification for Research Agents",
        "section": "Method",
        "evidence_span": "The verifier checks each generated claim against cited source spans.",
        "relation": "support",
    })
    claim = workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "A trustworthy research harness should store claim-level evidence spans.",
        "claim_type": "experiment_recommendation",
        "evidence_ids": [evidence["evidence_id"]],
        "confidence": "high",
    })
    verification = workspace.record_verification(run["run_id"], {
        "claim_id": claim["claim_id"],
        "status": "supported",
        "accepted_evidence_ids": [evidence["evidence_id"]],
    })
    with pytest.raises(ValueError, match="finding linked"):
        workspace.finish_run(run["run_id"], {"status": "completed"})
    fact = workspace.record_claim(run["run_id"], {
        "task_id": "T1", "statement": evidence["evidence_span"], "claim_type": "reported_fact",
        "evidence_ids": [evidence["evidence_id"]],
    })
    workspace.record_verification(run["run_id"], {"claim_id": fact["claim_id"], "status": "supported"})
    finished = workspace.finish_run(run["run_id"], {
        "status": "completed",
        "summary": "Verified harness baseline saved.",
        "final_report": "# 研究问题与范围\n\n结论见 claim/evidence 记录。",
        "next_actions": ["Add Python TaskGroup scheduler"],
    })

    assert "deepresearch_context" in prompt
    assert context["memory"][0]["kind"] == "direction"
    assert planned["tasks"][0]["task_id"] == "T1"
    assert task["status"] == "completed"
    assert evidence["evidence_id"].startswith("ev_")
    assert verification["status"] == "partially_supported"
    assert finished["status"] == "completed"
    assert finished["claims"][0]["status"] == "partially_supported"
    assert finished["final_report"].startswith("# Deep Research Report")
    assert {artifact["kind"] for artifact in finished["artifacts"]} == {"plan", "draft", "report"}


def test_task_update_cannot_persist_cycle(tmp_path):
    workspace = DeepResearchWorkspace(tmp_path)
    run_id = workspace.create_run({"objective": "Check the plan"})["run_id"]
    workspace.save_plan(run_id, {"tasks": [
        {"task_id": "T1", "question": "Collect"},
        {"task_id": "T2", "question": "Review", "dependencies": ["T1"]},
    ]})
    before = workspace.get_run(run_id)
    with pytest.raises(ValueError):
        workspace.update_task(run_id, {"task_id": "T1", "dependencies": ["T2"]})
    assert workspace.get_run(run_id) == before
    assert DeepResearchWorkspace(tmp_path).get_run(run_id) == before
