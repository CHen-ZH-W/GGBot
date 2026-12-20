"""Tests for Deep Research paper-RAG workers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ggbot.research.rag.client import RAGClient
from ggbot.research.workflows import (
    DAGScheduler,
    DeepResearchWorkspace,
    PaperRAGResearchWorker,
    create_deepresearch_tools,
)
from ggbot.tools.base import ToolContext


async def _ingest_claim_evidence_paper(client: RAGClient) -> None:
    await client.ingest_text(
        "# Trustworthy Harness\n\n"
        "## Claim Evidence\n\n"
        "Claim-Evidence verification links every reported fact to page-level source spans. "
        "It also preserves citation metadata for later verifier checks.",
        collection="papers",
        document_id="paper-claim-evidence",
        title="Trustworthy Harness",
        metadata={
            "source_url": "https://example.org/trustworthy-harness",
        },
    )


def _planned_workspace(tmp_path: Path, rag: RAGClient) -> tuple[DeepResearchWorkspace, str]:
    workspace = DeepResearchWorkspace(tmp_path, rag_client=rag)
    run = workspace.create_run({
        "objective": "Study claim-evidence verification for research agents.",
        "collection": "papers",
    })
    workspace.save_plan(run["run_id"], {
        "tasks": [{
            "task_id": "T1",
            "question": "claim evidence verification source spans citation metadata",
            "task_type": "method_review",
            "source_priority": ["paper_library_rag", "academic_search", "web_search"],
        }],
    })
    return workspace, run["run_id"]


def test_paper_rag_worker_saves_evidence_package_metadata(tmp_path: Path):
    rag = RAGClient(workspace=tmp_path)
    asyncio.run(_ingest_claim_evidence_paper(rag))
    workspace, run_id = _planned_workspace(tmp_path, rag)
    scheduler = DAGScheduler(
        workspace,
        PaperRAGResearchWorker(rag),
        max_concurrency=1,
    )

    results = asyncio.run(scheduler.run_ready_tasks(run_id))
    run = workspace.get_run(run_id)
    task = run["tasks"][0]
    evidence = run["evidence"][0]

    assert results[0].status == "completed"
    assert task["status"] == "completed"
    assert task["summary"].startswith("Collected 1 local paper-library evidence")
    assert run["budget_used"]["tool_calls"] == 1
    assert run["budget_used"]["search_calls"] == 1
    assert run["claims"] == []
    assert evidence["source_id"] == "paper-claim-evidence"
    assert evidence["chunk_id"].startswith("paper-claim-evidence")
    assert evidence["source_type"] == "paper"
    assert "source_type" not in evidence["metadata"]
    assert evidence["title"] == "Trustworthy Harness"
    assert evidence["url"] == "https://example.org/trustworthy-harness"
    assert evidence["section"] == "Claim Evidence"
    assert evidence["citation"].startswith("Trustworthy Harness § Claim Evidence")
    assert "page-level source spans" in evidence["evidence_span"]
    assert evidence["retrieval_score"] is not None
    assert evidence["metadata"]["source_url"] == "https://example.org/trustworthy-harness"


def test_paper_rag_worker_blocks_without_local_evidence(tmp_path: Path):
    rag = RAGClient(workspace=tmp_path)
    workspace, run_id = _planned_workspace(tmp_path, rag)
    scheduler = DAGScheduler(
        workspace,
        PaperRAGResearchWorker(rag),
        max_concurrency=1,
    )

    results = asyncio.run(scheduler.run_ready_tasks(run_id))
    run = workspace.get_run(run_id)
    task = run["tasks"][0]

    assert results[0].status == "blocked"
    assert task["status"] == "blocked"
    assert task["unresolved_questions"] == [
        "claim evidence verification source spans citation metadata"
    ]
    assert run["unresolved_questions"] == [
        "T1: claim evidence verification source spans citation metadata"
    ]
    assert run["evidence"] == []
    assert run["budget_used"]["search_calls"] == 1


def test_scheduler_run_ready_tool_uses_paper_rag_worker(tmp_path: Path):
    rag = RAGClient(workspace=tmp_path)
    asyncio.run(_ingest_claim_evidence_paper(rag))
    workspace, run_id = _planned_workspace(tmp_path, rag)
    tool = next(
        item for item in create_deepresearch_tools(workspace)
        if item.name == "deepresearch_run_ready"
    )

    result = asyncio.run(tool.execute(
        {"run_id": run_id, "mode": "local_rag"},
        ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test"),
    ))
    payload = json.loads(result.output)

    assert result.is_error is False
    assert payload["results"][0]["status"] == "completed"
    assert payload["scheduler"]["completed_task_ids"] == ["T1"]
    assert workspace.get_run(run_id)["evidence"][0]["citation"]
