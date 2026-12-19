"""Tests for ordinary-conversation research memory reflection."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ggbot.bus.events import AgentMessage, ChatResponse, MessageRole
from ggbot.research.conversation_memory import ConversationResearchMemorySedimenter
from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.profile import ResearchProfile


class ReflectionProvider:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[list[AgentMessage]] = []

    async def chat(self, messages, **kwargs):
        self.calls.append(list(messages))
        return ChatResponse(content=json.dumps(self.payload, ensure_ascii=False))


def test_conversation_reflection_updates_all_research_layers(tmp_path: Path):
    profile = ResearchProfile(tmp_path / "research" / "profile" / "profile.yaml")
    memory = ResearchMemoryStore(tmp_path)
    provider = ReflectionProvider({
        "research_relevant": True,
        "session_summary": "正在设计分层科研记忆，并计划比较不同召回策略。",
        "profile_updates": {
            "interests": ["agent memory"],
            "keywords": ["hierarchical memory"],
            "preferred_methods": ["ablation study"],
            "active_projects": [{
                "name": "Layered Research Memory",
                "description": "connect session reflection and AgentTeam evidence",
                "status": "active",
            }],
        },
        "memories": [
            {
                "kind": "research_profile",
                "content": "Model-authored duplicate profile record.",
            },
            {
                "kind": "read_paper",
                "content": "Discussed MemGPT's tiered memory and its relevance to long sessions.",
                "tags": ["MemGPT", "memory"],
                "source_refs": ["arxiv:2310.08560"],
                "confidence": "high",
            },
            {
                "kind": "experiment_plan",
                "content": "Compare recency-only retrieval with relevance-ranked retrieval.",
                "tags": ["retrieval", "ablation"],
            },
        ],
        "shared_evidence": [
            {
                "kind": "paper_metadata",
                "content": "Model-authored paper metadata must be ignored.",
            },
            {
                "kind": "agent_observation",
                "content": "The current profile file was loaded but had no automatic update path.",
                "tags": ["profile"],
                "status": "observed",
                "confidence": "high",
            },
        ],
    })
    sedimenter = ConversationResearchMemorySedimenter(
        provider=provider,
        memory_store=memory,
        profile=profile,
        min_source_chars=1,
    )
    messages = [
        AgentMessage(
            role=MessageRole.USER,
            content="我的研究方向是 agent memory。我们讨论一下 MemGPT，并设计会话科研记忆与消融实验。",
        ),
        AgentMessage(
            role=MessageRole.ASSISTANT,
            content="可以把画像、会话、论文 RAG 和共享证据分层。",
        ),
    ]

    result = asyncio.run(sedimenter.sediment(
        session_key="webui:research-1",
        messages=messages,
        previous_summary="",
        turn_ref="session:webui:research-1:turn:1",
    ))

    assert result.processed is True
    assert result.session_summary.startswith("正在设计")
    assert profile.interests == ["agent memory"]
    assert len(memory.list_memory(kind="research_profile")) == 1
    assert len(memory.list_memory(kind="read_paper")) == 1
    assert len(memory.list_memory(kind="experiment_plan")) == 1
    evidence = memory.list_evidence(kind="agent_observation")
    assert len(evidence) == 1
    assert memory.list_evidence(kind="paper_metadata") == []
    assert evidence[0]["session_key"] == "webui:research-1"
    assert "session:webui:research-1:turn:1" in evidence[0]["source_refs"]
    prompt = provider.calls[0][0].content
    assert "Never infer it from a paper reading-status field" in prompt
    assert "Paper text/chunks stay in paper RAG" in prompt


def test_non_research_chitchat_skips_reflection_model(tmp_path: Path):
    profile = ResearchProfile(tmp_path / "profile.yaml")
    memory = ResearchMemoryStore(tmp_path)
    provider = ReflectionProvider({"research_relevant": True})
    sedimenter = ConversationResearchMemorySedimenter(
        provider=provider,
        memory_store=memory,
        profile=profile,
        min_source_chars=1,
    )

    result = asyncio.run(sedimenter.sediment(
        session_key="webui:chat",
        messages=[
            AgentMessage(role=MessageRole.USER, content="你好，今天天气不错。"),
            AgentMessage(role=MessageRole.ASSISTANT, content="是的，祝你今天愉快。"),
        ],
        turn_ref="session:webui:chat:turn:1",
    ))

    assert result.processed is False
    assert result.reason == "not_research_relevant"
    assert provider.calls == []


def test_assistant_suggestion_cannot_set_profile_or_verify_a_claim(tmp_path):
    profile = ResearchProfile(tmp_path / "research/profile/profile.yaml")
    memory = ResearchMemoryStore(tmp_path)
    provider = ReflectionProvider({
        "research_relevant": True,
        "profile_updates": {"interests": ["spectroscopy"]},
        "memories": [{"kind": "verified_knowledge", "status": "verified", "content": "Suggested."}],
        "shared_evidence": [{"kind": "claim", "status": "verified", "content": "Suggested."}],
    })
    worker = ConversationResearchMemorySedimenter(provider=provider, profile=profile,
                                                 memory_store=memory, min_source_chars=1)
    asyncio.run(worker.sediment(
        session_key="cli:demo", turn_ref="session:cli:demo:turn:1", messages=[
            AgentMessage(role=MessageRole.USER, content="Propose an experiment."),
            AgentMessage(role=MessageRole.ASSISTANT, content="Consider spectroscopy."),
        ],
    ))
    assert not profile.interests and not memory.list_memory()
    assert all(item["status"] != "verified" for item in memory.list_evidence())
