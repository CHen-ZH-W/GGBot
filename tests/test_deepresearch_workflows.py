"""Tests for Deep Research workflow state."""

from __future__ import annotations

from pathlib import Path

from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.workflows import DeepResearchWorkspace


def test_deepresearch_workspace_records_claim_evidence_and_report(tmp_path: Path):
    memory = ResearchMemoryStore(tmp_path)
    memory.record_memory({
        "kind": "direction",
        "content": "Focus on trustworthy paper-grounded research agents.",
        "tags": ["deepresearch"],
    })
    workspace = DeepResearchWorkspace(tmp_path, memory_store=memory)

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
    assert verification["status"] == "supported"
    assert finished["status"] == "completed"
    assert finished["claims"][0]["status"] == "supported"
    assert finished["final_report"].startswith("# 研究问题")
    assert {artifact["kind"] for artifact in finished["artifacts"]} == {"plan", "report"}
