"""Tests for layered research memory and shared evidence stores."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.papers import Paper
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

    assert store.to_prompt_block() == ""
    assert store.to_prompt_block(query="unrelated") == ""
    block = store.to_prompt_block(query="reranker")
    assert "Run ablations" in block and "experiment_plan" in block
    assert "Paper X" not in block and "<" not in block
    assert store.search_evidence("recall")[0]["content"].startswith("Paper X")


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


def test_paper_note_records_one_memory_with_its_source(tmp_path: Path):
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
    )

    evidence = store.paper_metadata(paper, {"indexed": True, "chunk_count": 12})
    note = store.sediment_paper_note(paper, "Strong ablation section; compare top-k settings.")

    assert note is not None
    assert evidence["kind"] == "paper_metadata"
    assert "RAG indexed with 12 chunk" in evidence["content"]
    memories = store.list_memory(kind="read_paper")
    assert len(memories) == 1
    assert "Strong ablation" in memories[0]["content"]
    assert memories[0]["source_refs"] == ["paper:paper1"]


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


def test_ordinary_memory_is_tentative_and_rerecord_merges_sources(tmp_path):
    store = ResearchMemoryStore(tmp_path)
    ctx = ToolContext(workspace=tmp_path)
    tool = ResearchMemoryRecordTool(store)
    fields = {"kind": "stage_conclusion", "content": "The sample increased."}
    initial = json.loads(asyncio.run(tool.execute(dict(fields, status="verified"), ctx)).output)
    assert initial["status"] == "tentative"
    a = store.record_memory(dict(fields, source_refs=["paper:a"], tags=["first"]))
    b = ResearchMemoryStore(tmp_path).record_memory(dict(fields, source_refs=["paper:b"], tags=["second"]))
    assert a["memory_id"] == b["memory_id"] == initial["memory_id"]
    assert b["source_refs"] == ["paper:a", "paper:b"] and b["tags"] == ["first", "second"]
    assert b["status"] == "tentative" and len(store.list_memory()) == 1
    path = tmp_path / "research/memory/memory.jsonl"
    path.write_text(json.dumps(dict(initial, kind="verified_knowledge", status="verified")) + "\n")
    assert ResearchMemoryStore(tmp_path).list_memory()[0]["status"] == "tentative"


def test_memory_withdrawal_applies_to_prompt_and_persists(tmp_path):
    store = ResearchMemoryStore(tmp_path)
    ctx = ToolContext(workspace=tmp_path, session_key="webui:case")
    tool = ResearchMemoryRecordTool(store)
    fields = {"kind": "experiment_plan", "content": "Benchmark Falcon retrieval."}
    result = asyncio.run(tool.execute(fields, ctx))
    assert not result.is_error
    original = json.loads(result.output)
    assert "session:webui:case" in original["source_refs"]
    assert "Falcon" in store.to_prompt_block(query="Falcon")
    assert not store.to_prompt_block(query="volcano")
    retired = asyncio.run(tool.execute({"retire_id": original["memory_id"]}, ctx))
    assert not retired.is_error
    loaded = ResearchMemoryStore(tmp_path)
    assert not loaded.list_memory()
    assert not loaded.to_prompt_block(query="Falcon")
    replacement = loaded.record_memory(fields)
    assert replacement["memory_id"] != original["memory_id"]
    assert loaded.list_memory() == [replacement]


def test_free_form_evidence_cannot_promote_itself(tmp_path):
    store = ResearchMemoryStore(tmp_path)
    forged = dict(kind="claim", content="Unreviewed", origin="verified_workflow",
                  source_refs=["claim:a"], source_proofs=[{"chunk_id": "bogus"}], status="verified")
    record = store.record_evidence(forged)
    assert record["status"] == "tentative"
    assert "source_proofs" not in record
    assert store.record_memory(dict(forged, kind="verified_knowledge"))["status"] != "verified"


def test_memory_queries_combine_relevance_with_task_and_tag(tmp_path):
    store = ResearchMemoryStore(tmp_path)
    for topic in ("robotics", "biology"):
        store.record_memory({"kind": "direction", "content": topic, "tags": ["plans"]})
        store.record_evidence({"kind": "claim", "content": topic, "task_id": "a"})
        store.record_evidence({"kind": "claim", "content": topic, "task_id": "b"})
    assert [m["content"] for m in store.search_memory("biology", tag="plans")] == ["biology"]
    assert not store.search_memory("biology", tag="another")
    assert [e["task_id"] for e in store.search_evidence("biology", task_id="a")] == ["a"]


def test_workflow_dedup_uses_content_and_all_active_rows(tmp_path):
    store = ResearchMemoryStore(tmp_path)
    for evidence, kind in [(False, "open_question"), (True, "conflict")]:
        item = {"kind": kind, "content": "One finding", "source_refs": ["run:same"]}
        first, changed = store.record_workflow_entry(item, evidence=evidence)
        assert changed
        other, changed = store.record_workflow_entry(dict(item, content="Another finding"), evidence=evidence)
        assert changed and first != other
        path = tmp_path / ("research/evidence/evidence.jsonl" if evidence else "research/memory/memory.jsonl")
        with path.open("a") as handle:
            for i in range(205):
                handle.write(json.dumps({"kind": kind, "content": f"newer {i}", "created_at": "9999"}) + "\n")
        loaded = ResearchMemoryStore(tmp_path)
        repeated, changed = loaded.record_workflow_entry(item, evidence=evidence)
        assert not changed and repeated == first
        assert len(path.read_text().splitlines()) == 207


def test_agent_memory_and_evidence_share_provenance_without_cross_writes(tmp_path):
    from ggbot.bus.events import ToolCall
    from ggbot.research.memory_tools import create_research_memory_tools
    from ggbot.tools.registry import ToolRegistry

    store = ResearchMemoryStore(tmp_path)
    registry = ToolRegistry()
    registry.register_many(create_research_memory_tools(store))
    ctx = ToolContext(tmp_path, session_key="webui:test")
    for layer, kind in [("memory", "decision"), ("evidence", "quote")]:
        args = {"kind": kind, "content": "benchmark", "source_refs": ["paper:a"]}
        call = ToolCall("save", f"research_{layer}_record", args)
        result = asyncio.run(registry.execute(call, ctx))
        assert not result.is_error
        assert json.loads(result.output)["source_refs"] == ["paper:a", "session:webui:test"]
        assert not registry.validate(ToolCall("mix", call.name, dict(args, retire_id="abc")))[0]
        assert not registry.validate(ToolCall("promote", call.name, dict(args, status="verified")))[0]
        query = ToolCall("read", f"research_{layer}_list", {"query": "benchmark"})
        assert [item["kind"] for item in json.loads(asyncio.run(registry.execute(query, ctx)).output)] == [kind]
