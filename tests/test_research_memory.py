"""Tests for layered research memory and shared evidence stores."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.papers import Paper, ReadingStatus
from ggbot.research.memory_tools import (
    ResearchEvidenceListTool,
    ResearchEvidenceRecordTool,
    ResearchMemoryListTool,
    ResearchMemoryRecordTool,
)
from ggbot.tools.base import ToolContext


def test_research_memory_and_evidence_are_separate_layers(tmp_path: Path):
    store = ResearchMemoryStore(tmp_path)

    memory = store.record_memory({
        "kind": "stage_conclusion",
        "content": "Hybrid retrieval needs reranking before synthesis.",
        "tags": ["rag"],
        "source_refs": ["paper:abc"],
        "confidence": "high",
    })
    evidence = store.record_evidence({
        "kind": "conflict",
        "content": "Agent A and Agent B disagree on dataset suitability.",
        "source_refs": ["agent:a", "agent:b"],
        "task_id": "survey-1",
    })

    assert memory["memory_id"].startswith("memory_")
    assert evidence["evidence_id"].startswith("evidence_")
    assert store.list_memory(kind="stage_conclusion")[0]["content"].startswith("Hybrid")
    assert store.list_evidence(task_id="survey-1")[0]["kind"] == "conflict"
    assert (tmp_path / "research" / "memory" / "memory.jsonl").exists()
    assert (tmp_path / "research" / "evidence" / "evidence.jsonl").exists()


def test_research_memory_prompt_block_explains_boundaries(tmp_path: Path):
    store = ResearchMemoryStore(tmp_path)
    store.record_memory({
        "kind": "experiment_plan",
        "content": "Run ablations for reranker top-k.",
        "tags": ["rag"],
    })
    store.record_evidence({
        "kind": "citation",
        "content": "Paper X reports improved recall.",
        "source_refs": ["paper:x#chunk-1"],
    })

    block = store.to_prompt_block()

    assert "长期研究画像" in block
    assert "会话上下文" in block
    assert "论文库/RAG" in block
    assert "共享证据池" in block
    assert "Run ablations" in block
    assert "Paper X" in block


def test_research_memory_tools_record_and_list(tmp_path: Path):
    store = ResearchMemoryStore(tmp_path)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:t1")

    async def _run():
        recorded = await ResearchMemoryRecordTool(store).execute({
            "kind": "decision",
            "content": "Prioritize reranker evaluation this week.",
            "tags": ["planning"],
        }, ctx)
        listed = await ResearchMemoryListTool(store).execute({"tag": "planning"}, ctx)
        evidence = await ResearchEvidenceRecordTool(store).execute({
            "kind": "intermediate_result",
            "content": "Subagent extracted three candidate baselines.",
            "task_id": "team-1",
        }, ctx)
        evidence_list = await ResearchEvidenceListTool(store).execute({"task_id": "team-1"}, ctx)
        return recorded, listed, evidence, evidence_list

    recorded, listed, evidence, evidence_list = asyncio.run(_run())

    assert not recorded.is_error
    assert not evidence.is_error
    assert json.loads(listed.output)[0]["kind"] == "decision"
    assert json.loads(evidence_list.output)[0]["kind"] == "intermediate_result"


def test_report_sedimentation_skips_empty_reports(tmp_path: Path):
    store = ResearchMemoryStore(tmp_path)

    skipped = store.sediment_report({
        "report_id": "r1",
        "report_type": "daily",
        "title": "Empty daily report",
        "period_start": "2026-07-12",
        "period_end": "2026-07-12",
        "content": "本周期暂无可总结记录。",
    })
    kept = store.sediment_report({
        "report_id": "r2",
        "report_type": "weekly",
        "title": "Weekly research review",
        "period_start": "2026-07-06",
        "period_end": "2026-07-12",
        "content": "本周完成了 reranker 评估计划，并确认下周继续实验。",
    })

    assert skipped is None
    assert kept is not None
    memories = store.list_memory(kind="stage_conclusion")
    assert len(memories) == 1
    assert "Weekly research review" in memories[0]["content"]
    assert memories[0]["source_refs"] == ["report:r2"]


def test_paper_sedimentation_keeps_legacy_status_helper_without_api_trigger(tmp_path: Path):
    store = ResearchMemoryStore(tmp_path)
    paper = Paper(
        paper_id="paper1",
        title="Useful Reranking Paper",
        authors=["A. Researcher"],
        venue="ICLR",
        year=2026,
        doi="10.1000/rerank",
        collection="RAG",
        tags=["rag", "rerank"],
        reading_status=ReadingStatus.UNREAD,
    )

    evidence = store.sediment_paper_ingest(paper, {"indexed": True, "chunk_count": 12})
    note = store.sediment_paper_note(paper, "Strong ablation section; compare top-k settings.")
    status = store.sediment_paper_status(paper, "important")

    assert evidence["kind"] == "paper_metadata"
    assert "RAG indexed with 12 chunk" in evidence["content"]
    memories = store.list_memory(kind="read_paper")
    assert len(memories) == 2
    assert any("Strong ablation" in item["content"] for item in memories)
    assert any("marked important" in item["content"] for item in memories)


def test_relevance_search_links_related_research_memories(tmp_path: Path):
    store = ResearchMemoryStore(tmp_path)
    first = store.record_memory({
        "kind": "direction",
        "content": "Investigate hybrid retrieval for scientific RAG.",
        "tags": ["rag", "retrieval"],
        "importance": "high",
    })
    second = store.record_memory({
        "kind": "experiment_plan",
        "content": "Compare dense and hybrid retrieval on the paper benchmark.",
        "tags": ["rag", "retrieval", "benchmark"],
    })
    store.record_memory({
        "kind": "decision",
        "content": "Use a larger image encoder for microscopy.",
        "tags": ["vision"],
    })

    results = store.search_memory("dense retrieval benchmark", limit=2)

    assert [item["memory_id"] for item in results] == [second["memory_id"], first["memory_id"]]
    assert first["memory_id"] in second["related_memory_ids"]
