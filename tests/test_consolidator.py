"""Tests for ggbot.memory.consolidator"""

from __future__ import annotations

from pathlib import Path

import pytest

from ggbot.bus.events import AgentMessage, ChatResponse, MessageRole
from ggbot.memory.consolidator import Consolidator, CHARS_PER_TOKEN
from ggbot.providers.base import LLMProvider
from ggbot.session.session import Session
from ggbot.session.store import MemoryStore


class SummaryMockProvider(LLMProvider):
    """A mock provider that returns a fixed summary."""

    def __init__(self, summary: str = "Summary of old conversation.") -> None:
        self.summary = summary
        self.calls: list[list[AgentMessage]] = []

    @property
    def name(self) -> str:
        return "summary-mock"

    async def chat(self, messages, tools=None, model=None,
                   temperature=0.7, max_tokens=None, on_delta=None):
        self.calls.append(list(messages))
        return ChatResponse(content=self.summary, finish_reason="stop")


class BrokenProvider(LLMProvider):
    """Always raises an exception."""

    @property
    def name(self) -> str:
        return "broken"

    async def chat(self, messages, **kwargs):
        raise RuntimeError("network down")


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path)


@pytest.fixture
def provider() -> SummaryMockProvider:
    return SummaryMockProvider()


@pytest.fixture
def consolidator(provider: SummaryMockProvider, store: MemoryStore) -> Consolidator:
    # context_budget * buffer_ratio = 200 * 0.85 = 170 char threshold
    # keep_recent_tokens = 20 tokens = ~60 chars to keep intact
    return Consolidator(
        provider=provider,
        store=store,
        context_budget=400,          # low enough to trigger with test messages
        keep_recent_tokens=20,        # keep ~60 chars of recent messages
        buffer_ratio=0.85,
    )


# ---------------------------------------------------------------------------
# Consolidation logic
# ---------------------------------------------------------------------------

class TestConsolidation:
    @pytest.mark.asyncio
    async def test_consolidates_when_over_budget(
        self, consolidator: Consolidator, store: MemoryStore
    ):
        session = Session(session_key="budget_test")
        # Each message ~50 chars → ~16 tokens each with CHARS_PER_TOKEN=3
        for i in range(20):
            session.messages.append(
                AgentMessage(role=MessageRole.USER, content=f"Question {i} " * 5)
            )
            session.messages.append(
                AgentMessage(role=MessageRole.ASSISTANT, content=f"Answer {i} " * 5)
            )
        store.save(session)

        result = await consolidator.consolidate_if_needed(session)
        assert result is True
        # Should have summary + recent messages (fewer than before)
        assert len(session.messages) < 40
        assert session.messages[0].role == MessageRole.SYSTEM
        assert "conversation_summary" in session.messages[0].content

    @pytest.mark.asyncio
    async def test_no_consolidation_when_under_budget(
        self, consolidator: Consolidator
    ):
        session = Session(session_key="under")
        session.messages = [
            AgentMessage(role=MessageRole.USER, content="hi"),
        ]
        result = await consolidator.consolidate_if_needed(session)
        assert result is False
        assert len(session.messages) == 1

    @pytest.mark.asyncio
    async def test_keeps_recent_tokens(
        self, consolidator: Consolidator, store: MemoryStore
    ):
        session = Session(session_key="keep_test")
        for i in range(8):
            session.messages.append(
                AgentMessage(role=MessageRole.USER, content=f"Q{i} " * 20)
            )
            session.messages.append(
                AgentMessage(role=MessageRole.ASSISTANT, content=f"A{i} " * 20)
            )
        store.save(session)

        await consolidator.consolidate_if_needed(session)
        # Should keep the most recent ~20 tokens (~60 chars)
        contents = [m.content for m in session.messages]
        assert any("Q7" in c for c in contents), "Most recent Q should be kept"
        assert any("A7" in c for c in contents), "Most recent A should be kept"
        assert any("Q6" in c for c in contents), "Second recent Q should be kept"

    @pytest.mark.asyncio
    async def test_archives_raw_before_consolidation(
        self, consolidator: Consolidator, store: MemoryStore
    ):
        session = Session(session_key="archive_test")
        # Generate enough content to exceed the 340-token budget threshold
        # fixture: context_budget=400, buffer=0.85 → threshold=340 tokens
        # Each line ~60 chars → ~20 tokens.  We need >17 entries.
        for i in range(25):
            session.messages.append(
                AgentMessage(role=MessageRole.USER, content=f"Q{i} " * 20)
            )
            session.messages.append(
                AgentMessage(role=MessageRole.ASSISTANT, content=f"A{i} " * 20)
            )
        store.save(session)

        await consolidator.consolidate_if_needed(session)
        # Archive should exist
        archive_dir = store.archive_dir / "archive_test"
        assert archive_dir.exists()
        archives = list(archive_dir.glob("*_pre_consolidation.jsonl"))
        assert len(archives) == 1

    @pytest.mark.asyncio
    async def test_summary_failure_falls_back_to_raw(
        self, store: MemoryStore
    ):
        consolidator = Consolidator(
            provider=BrokenProvider(),
            store=store,
            context_budget=100,
            keep_recent_tokens=10,
            buffer_ratio=0.85,
        )
        session = Session(session_key="fail_test")
        session.messages = [
            AgentMessage(role=MessageRole.USER, content="msg " * 60),
            AgentMessage(role=MessageRole.ASSISTANT, content="ans " * 60),
        ]
        store.save(session)

        result = await consolidator.consolidate_if_needed(session)
        assert result is True  # It tried
        # Raw archive should exist
        archive_dir = store.archive_dir / "fail_test"
        assert archive_dir.exists()
        # Session should still have original messages (summary failed)
        assert len(session.messages) == 2

    @pytest.mark.asyncio
    async def test_summary_includes_key_facts(
        self, consolidator: Consolidator, provider: SummaryMockProvider
    ):
        session = Session(session_key="facts")
        for i in range(6):
            session.messages.append(
                AgentMessage(
                    role=MessageRole.USER,
                    content=f"Question {i}: My name is Alice. " * 10,
                )
            )
            session.messages.append(
                AgentMessage(
                    role=MessageRole.ASSISTANT,
                    content=f"Answer {i}: Nice to meet you Alice. " * 10,
                )
            )
        await consolidator.consolidate_if_needed(session)
        assert len(provider.calls) >= 1
        prompt = provider.calls[0]
        assert any("Alice" in (m.content or "") for m in prompt)

    def test_estimate_tokens(self, consolidator: Consolidator):
        msgs = [
            AgentMessage(role=MessageRole.USER, content="a" * 600),
        ]
        assert consolidator._estimate_tokens(msgs) == 200  # 600/3

    def test_find_keep_index(self, consolidator: Consolidator):
        # Each msg ~40 chars → ~13 tokens. keep_recent_tokens=20 → keep last 2 msgs
        msgs = [
            AgentMessage(role=MessageRole.USER, content="q0" * 20),    # 40 chars
            AgentMessage(role=MessageRole.ASSISTANT, content="a0" * 20), # 40 chars
            AgentMessage(role=MessageRole.USER, content="q1" * 20),
            AgentMessage(role=MessageRole.ASSISTANT, content="a1" * 20),
            AgentMessage(role=MessageRole.USER, content="q2" * 20),
            AgentMessage(role=MessageRole.ASSISTANT, content="a2" * 20),
        ]
        idx = consolidator._find_keep_index(msgs)
        # keep_recent_tokens=20, each msg ~40/3=13 tokens
        # Walk backward: a2(13) + q2(13) = 26 >= 20 → stops after q2 → idx=4
        # idx=4 → keeps q2/a2 (26 tokens >= 20)
        assert idx == 4, f"Expected idx=4, got idx={idx}"
        assert msgs[idx].content == "q2" * 20
