"""Tests for Deep Research report writing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ggbot.research.workflows import DeepResearchWorkspace, ReportWriter, create_deepresearch_tools
from ggbot.tools.base import ToolContext


def _workspace_with_verified_claims(tmp_path: Path) -> tuple[DeepResearchWorkspace, str, str]:
    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({
        "objective": "Write a traceable Deep Research report.",
        "constraints": ["local paper RAG first"],
    })
    workspace.save_plan(run["run_id"], {
        "research_brief": {
            "research_scope": ["claim-level verification", "citation rendering"],
        },
        "tasks": [{"task_id": "T1", "question": "Collect verified report claims."}],
    })
    workspace.update_task(run["run_id"], {"task_id": "T1", "status": "completed"})
    evidence = workspace.record_evidence(run["run_id"], {
        "task_id": "T1",
        "source_id": "paper-1",
        "source_type": "paper",
        "title": "Traceable Research Reports",
        "section": "Method",
        "citation": "Traceable Research Reports § Method [chunk 1]",
        "evidence_span": "A report writer should preserve claim and evidence identifiers.",
    })
    workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "A report writer should preserve claim and evidence identifiers.",
        "claim_type": "reported_fact",
        "evidence_ids": [evidence["evidence_id"]],
    })
    workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "Structured research memory may reduce repeated searches.",
        "claim_type": "research_hypothesis",
        "evidence_ids": [evidence["evidence_id"]],
    })
    workspace.record_claim(run["run_id"], {
        "task_id": "T1",
        "statement": "This rejected factual sentence must not appear in the report.",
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
    return workspace, run["run_id"], evidence["evidence_id"]


def test_report_writer_uses_verified_pool_and_traceable_citations(tmp_path: Path):
    workspace, run_id, evidence_id = _workspace_with_verified_claims(tmp_path)

    draft = ReportWriter().draft(workspace.get_run(run_id))
    report = draft["final_report"]

    for title in [
        "## 1. 研究问题与范围",
        "## 2. 核心结论",
        "## 3. 技术路线与代表工作",
        "## 4. 方法对比",
        "## 5. 证据冲突与争议",
        "## 6. 尚未解决的问题",
        "## 7. 研究假设与实验建议",
        "## 8. 参考来源",
    ]:
        assert title in report
    assert "claim_id=" in report
    assert f"evidence_id={evidence_id}" in report
    assert "Traceable Research Reports § Method" in report
    assert "尚待实验验证：Structured research memory may reduce repeated searches." in report
    assert "This rejected factual sentence must not appear in the report" not in report
    assert draft["used_evidence_ids"] == [evidence_id]
    assert draft["unresolved_questions"]


def test_draft_report_tool_can_finish_run(tmp_path: Path):
    workspace, run_id, evidence_id = _workspace_with_verified_claims(tmp_path)
    tool = next(
        item for item in create_deepresearch_tools(workspace)
        if item.name == "deepresearch_draft_report"
    )

    result = asyncio.run(tool.execute(
        {"run_id": run_id, "finish": True, "status": "completed"},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))
    payload = json.loads(result.output)
    finished = workspace.get_run(run_id)

    assert result.is_error is False
    assert payload["used_evidence_ids"] == [evidence_id]
    assert payload["finished_run"]["status"] == "completed"
    assert finished["final_report"].startswith("# Deep Research Report")
    assert "This rejected factual sentence must not appear in the report" not in finished["final_report"]
