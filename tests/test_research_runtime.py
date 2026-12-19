"""Tests for research runtime assembly behavior."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ggbot.cron import CronManager
from ggbot.research.runtime import (
    _notify_paper_batch_completion,
    _register_conversation_memory,
    _register_paper_tools,
    _remove_default_watcher_cron,
)


def test_local_hash_runtime_ingests_and_searches_without_semantic_models(tmp_path: Path, monkeypatch):
    import builtins
    from ggbot.config import GGBotConfig
    from ggbot.tools.registry import ToolRegistry

    original_import = builtins.__import__

    def no_optional_models(name, *args, **kwargs):
        if name.split(".")[0] in {"sentence_transformers", "chromadb"}:
            raise AssertionError("Local hash retrieval must not load a semantic model or Chroma")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_optional_models)
    config = GGBotConfig.model_validate({"tools": {"workspace": str(tmp_path)}})
    config.research.embedding_provider = "local_hash"
    config.research.vector_store_provider = "local_jsonl"
    config.research.metadata_model_enabled = False
    gateway = SimpleNamespace(agent_loop=SimpleNamespace(
        config=config, tool_registry=ToolRegistry(), provider=None,
    ))
    _register_paper_tools(gateway, tmp_path, config)

    async def run():
        await gateway._rag_client.ingest_text("Offline retrieval works.", document_id="offline")
        return await gateway._rag_client.search("retrieval")

    hits = asyncio.run(run())
    assert [hit.document_id for hit in hits] == ["offline"]
    assert gateway._paper_batch_ingest_service is not None


class DummyGateway:
    def __init__(self, workspace: Path) -> None:
        self.cron_manager = CronManager(workspace)
        self.notifications: list[dict[str, Any]] = []

    async def notify_session(self, session_key: str, text: str, **kwargs: Any) -> bool:
        self.notifications.append(
            {"session_key": session_key, "text": text, **kwargs}
        )
        return True


def test_conversation_memory_reflection_is_wired_from_research_config(tmp_path: Path):
    profile = SimpleNamespace()
    memory = SimpleNamespace()
    provider = SimpleNamespace()
    agent_loop = SimpleNamespace(provider=provider)
    config = SimpleNamespace(research=SimpleNamespace(
        conversation_memory_enabled=True,
        conversation_memory_model="memory-model",
        conversation_memory_recent_messages=8,
        conversation_memory_max_source_chars=9000,
        conversation_memory_max_items=4,
        conversation_memory_min_source_chars=40,
    ))

    _register_conversation_memory(
        agent_loop,
        profile=profile,
        memory_store=memory,
        config=config,
    )

    sedimenter = agent_loop.conversation_memory_sedimenter
    assert sedimenter.provider is provider
    assert sedimenter.profile is profile
    assert sedimenter.memory_store is memory
    assert sedimenter.model == "memory-model"
    assert sedimenter.recent_messages == 8


def test_conversation_memory_reflection_can_be_disabled():
    agent_loop = SimpleNamespace(provider=SimpleNamespace())
    config = SimpleNamespace(research=SimpleNamespace(conversation_memory_enabled=False))

    _register_conversation_memory(
        agent_loop,
        profile=SimpleNamespace(),
        memory_store=SimpleNamespace(),
        config=config,
    )

    assert agent_loop.conversation_memory_sedimenter is None


def test_default_watcher_cron_is_removed(tmp_path: Path):
    gateway = DummyGateway(tmp_path)
    default_job = gateway.cron_manager.add_job(
        chat_id="research",
        channel="webui",
        text="Run watcher_fetch to check for new research papers",
        interval_seconds=3600,
    )
    manual_job = gateway.cron_manager.add_job(
        chat_id="paper-review",
        channel="webui",
        text="Run watcher_fetch to check for constrained papers",
        interval_seconds=3600,
    )

    _remove_default_watcher_cron(gateway)

    assert gateway.cron_manager.get_job(default_job.job_id) is None
    assert gateway.cron_manager.get_job(manual_job.job_id) is not None


def test_paper_batch_completion_returns_compact_summary_to_origin(tmp_path: Path):
    gateway = DummyGateway(tmp_path)
    job = {
        "batch_id": "batch_123",
        "status": "completed_with_errors",
        "origin": {
            "session_key": "webui:chat-1",
            "channel": "webui",
        },
        "summary": {
            "total": 3,
            "imported": 1,
            "duplicates": 1,
            "failed": 1,
        },
        "items": [
            {
                "status": "imported",
                "source_filename": "good.md",
                "rag": {"indexed": True},
            },
            {
                "status": "duplicate",
                "source_filename": "duplicate.md",
                "rag": {"duplicate": True},
            },
            {
                "status": "failed",
                "source_filename": "bad.md",
                "error": "download failed",
                "rag": {},
            },
        ],
    }

    delivered = asyncio.run(_notify_paper_batch_completion(gateway, job))

    assert delivered is True
    assert len(gateway.notifications) == 1
    notification = gateway.notifications[0]
    assert notification["session_key"] == "webui:chat-1"
    assert notification["channel_name"] == "webui"
    assert notification["event_id"] == "paper_batch:batch_123:completed"
    assert "Original batch run finished" in notification["text"]
    assert "Imported: 1" in notification["text"]
    assert "Duplicates: 1" in notification["text"]
    assert "bad.md: download failed" in notification["text"]
    assert notification["metadata"]["presentation"] == "collapsed_process_detail"
    assert notification["metadata"]["batch_summary"] == {
        "total": 3,
        "imported": 1,
        "duplicates": 1,
        "failed": 1,
    }
    assert notification["metadata"]["batch_items"] == [
        {
            "status": "duplicate",
            "source": "duplicate.md",
            "title": "",
            "reason": "unknown",
        },
        {
            "status": "failed",
            "source": "bad.md",
            "title": "",
            "reason": "download failed",
        },
    ]


def test_paper_batch_completion_matches_chinese_origin_language(tmp_path: Path):
    gateway = DummyGateway(tmp_path)
    session = SimpleNamespace(
        messages=[SimpleNamespace(role="user", content="请批量导入这些文章")]
    )
    gateway.agent_loop = SimpleNamespace(
        session_manager=SimpleNamespace(get=lambda session_key: session)
    )
    job = {
        "batch_id": "batch_zh",
        "status": "completed",
        "origin": {
            "session_key": "webui:chat-zh",
            "channel": "webui",
        },
        "summary": {
            "total": 2,
            "imported": 2,
            "duplicates": 0,
            "failed": 0,
        },
        "items": [],
    }

    delivered = asyncio.run(_notify_paper_batch_completion(gateway, job))

    assert delivered is True
    assert gateway.notifications[0]["text"].startswith("文章批量导入已完成。")
    assert "- 已导入：2" in gateway.notifications[0]["text"]
