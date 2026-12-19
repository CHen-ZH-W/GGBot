"""Tests for Deep Research Claim-Evidence verification."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ggbot.research.workflows import ClaimEvidenceVerifier, DeepResearchWorkspace, create_deepresearch_tools
from ggbot.tools.base import ToolContext
from tests.research_helpers import seed_source


def _workspace_with_task(tmp_path: Path) -> tuple[DeepResearchWorkspace, str]:
    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({"objective": "Verify claim evidence."})
    workspace.save_plan(run["run_id"], {
        "tasks": [{"task_id": "T1", "question": "Check claim verification."}],
    })
    workspace.update_task(run["run_id"], {"task_id": "T1", "status": "completed"})
    return workspace, run["run_id"]


def _tool(workspace: DeepResearchWorkspace, name: str):
    return next(item for item in create_deepresearch_tools(workspace) if item.name == name)


def test_verifier_supports_reported_fact_with_traceable_paper_evidence(tmp_path: Path):
    workspace, run_id = _workspace_with_task(tmp_path)
    seed_source(workspace, "paper-1", "The verifier links every reported fact to a cited source span.")
    evidence = workspace.record_evidence(run_id, {
        "task_id": "T1",
        "source_id": "paper-1",
        "source_type": "paper",
        "title": "Verifier Paper",
        "section": "Method",
        "citation": "Verifier Paper § Method [chunk 1]",
        "evidence_span": "The verifier links every reported fact to a cited source span.",
    })
    claim = workspace.record_claim(run_id, {
        "task_id": "T1",
        "statement": "The verifier links every reported fact to a cited source span.",
        "claim_type": "reported_fact",
        "evidence_ids": [evidence["evidence_id"]],
    })

    result = ClaimEvidenceVerifier().verify_run(workspace.get_run(run_id))[0]
    record = workspace.record_verification(run_id, result.as_record())
    verified = workspace.get_run(run_id)["claims"][0]

    assert result.claim_id == claim["claim_id"]
    assert result.status == "supported"
    assert result.accepted_evidence_ids == [evidence["evidence_id"]]
    assert result.issues == []
    assert record["risk_score"] == 2
    assert verified["status"] == "supported"


def test_verify_claims_tool_flags_missing_evidence_and_creates_repair_task(tmp_path: Path):
    workspace, run_id = _workspace_with_task(tmp_path)
    claim = workspace.record_claim(run_id, {
        "task_id": "T1",
        "statement": "This unsupported statement needs a source span.",
        "claim_type": "reported_fact",
    })
    tool = _tool(workspace, "deepresearch_verify_claims")

    result = asyncio.run(tool.execute(
        {
            "run_id": run_id,
            "claim_ids": [claim["claim_id"]],
            "include_red_blue": True,
            "create_repair_tasks": True,
        },
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))
    payload = json.loads(result.output)
    run = workspace.get_run(run_id)

    assert result.is_error is False
    assert payload["verified"][0]["status"] == "insufficient_evidence"
    assert payload["verified"][0]["risk_score"] >= 3
    assert payload["verified"][0]["blue_repair_decisions"][0]["action"] == "ADD_EVIDENCE"
    assert payload["inserted_repair_tasks"][0]["repair_for_claim_id"] == claim["claim_id"]
    assert run["claims"][0]["status"] == "insufficient_evidence"
    assert run["tasks"][1]["dynamic"] is True


def test_verifier_rejects_under_contextualized_comparative_claim(tmp_path: Path):
    workspace, run_id = _workspace_with_task(tmp_path)
    seed_source(workspace, "paper-a", "Method A is evaluated on one internal setting.")
    evidence = workspace.record_evidence(run_id, {
        "task_id": "T1",
        "source_id": "paper-a",
        "source_type": "paper",
        "title": "Agent Method A",
        "section": "Results",
        "evidence_span": "Method A is evaluated on one internal setting.",
    })
    workspace.record_claim(run_id, {
        "task_id": "T1",
        "statement": "Method A is better than Method B for long-horizon agents.",
        "claim_type": "comparative_synthesis",
        "evidence_ids": [evidence["evidence_id"]],
    })

    result = ClaimEvidenceVerifier().verify_run(workspace.get_run(run_id))[0]

    assert result.status == "invalid_comparison"
    assert result.risk_score >= 5
    assert any("single_source_comparison" in issue for issue in result.issues)
    assert result.red_team_issues
    assert result.blue_repair_decisions[0].action == "NARROW_CLAIM"


def test_verified_claim_pool_filters_writer_context(tmp_path: Path):
    workspace, run_id = _workspace_with_task(tmp_path)
    seed_source(workspace, "paper-1", "Structured research memory may reduce repeated search.")
    evidence = workspace.record_evidence(run_id, {
        "task_id": "T1",
        "source_id": "paper-1",
        "source_type": "paper",
        "title": "Memory Paper",
        "section": "Discussion",
        "citation": "Memory Paper § Discussion [chunk 1]",
        "evidence_span": "Structured research memory may reduce repeated search.",
    })
    workspace.record_claim(run_id, {
        "task_id": "T1",
        "statement": "Structured research memory may reduce repeated search.",
        "claim_type": "research_hypothesis",
        "evidence_ids": [evidence["evidence_id"]],
    })
    workspace.record_claim(run_id, {
        "task_id": "T1",
        "statement": "A broken factual claim has no evidence.",
        "claim_type": "reported_fact",
    })
    verify_tool = _tool(workspace, "deepresearch_verify_claims")
    pool_tool = _tool(workspace, "deepresearch_verified_claim_pool")

    asyncio.run(verify_tool.execute(
        {"run_id": run_id, "include_red_blue": True},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))
    pool_result = asyncio.run(pool_tool.execute(
        {"run_id": run_id},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))
    pool = json.loads(pool_result.output)

    assert pool_result.is_error is False
    assert pool["usable_claims"] == []
    assert pool["tentative_hypotheses"][0]["statement"].startswith("尚待实验验证")
    assert pool["tentative_hypotheses"][0]["evidence_ids"] == [evidence["evidence_id"]]
    assert pool["unresolved_disputes"][0]["status"] == "insufficient_evidence"
    assert pool["evidence"][0]["evidence_id"] == evidence["evidence_id"]
