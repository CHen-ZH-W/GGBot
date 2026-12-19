"""Tests for ggbot.memory.consolidator"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ggbot.bus.events import AgentMessage, ChatResponse, MessageRole, ToolCall
from ggbot.memory.consolidator import Consolidator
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
    # context_budget * buffer_ratio = 400 * 0.85 = 340 estimated-token threshold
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
        # Enough serialized content to exceed the 340 estimated-token threshold.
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
        # Projection shrinks, raw transcripts remain available.
        assert len(session.messages) == 40
        assert len(session.context_messages()) < 40
        assert session.context_messages()[0].role == MessageRole.SYSTEM
        assert session.context_messages()[0].metadata["history_checkpoint"]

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
        archive_dir = store._archive_session_dir("archive_test")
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
        assert result is False
        # Raw archive should exist
        archive_dir = store._archive_session_dir("fail_test")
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
        assert consolidator._estimate_tokens(msgs) == 154  # 600 UTF-8 bytes / 4 + overhead

    def test_estimate_tokens_is_utf8_aware_for_chinese(
        self,
        consolidator: Consolidator,
    ):
        message = AgentMessage(role=MessageRole.USER, content="研究" * 100)

        assert consolidator._estimate_tokens([message]) == 154

    @pytest.mark.asyncio
    async def test_summary_excludes_private_provider_fields(self, consolidator, provider):
        message = AgentMessage(
            role=MessageRole.ASSISTANT, content="The result", reasoning="private-test-field",
        )
        await consolidator._generate_summary([message], "test")
        prompt = provider.calls[0][-1].content
        assert "The result" in prompt and "private-test-field" not in prompt

    def test_estimate_tokens_includes_reasoning_and_tool_arguments(
        self,
        consolidator: Consolidator,
    ):
        message = AgentMessage(
            role=MessageRole.ASSISTANT,
            content="",
            reasoning="r" * 60,
            tool_calls=[
                ToolCall(
                    id="call-1",
                    name="paper_read",
                    arguments={"query": "important formula " * 30},
                )
            ],
        )

        assert consolidator._estimate_tokens([message]) > 150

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

    def test_find_keep_index_never_splits_tool_exchange(
        self,
        consolidator: Consolidator,
    ):
        msgs = [
            AgentMessage(role=MessageRole.USER, content="old" * 100),
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=[ToolCall(id="c1", name="paper_read", arguments={})],
            ),
            AgentMessage(
                role=MessageRole.TOOL,
                content="evidence" * 20,
                tool_call_id="c1",
                name="paper_read",
            ),
        ]

        idx = consolidator._find_keep_index(msgs)

        assert idx == 1
        assert msgs[idx].role == MessageRole.ASSISTANT

    def test_projected_request_triggers_compaction_before_runtime_trim(
        self,
        consolidator: Consolidator,
        provider: SummaryMockProvider,
    ):
        session = Session(session_key="projected")
        session.messages = [
            AgentMessage(role=MessageRole.USER, content="old question " * 8),
            AgentMessage(role=MessageRole.ASSISTANT, content="old answer " * 8),
        ]
        projected = [
            *session.messages,
            AgentMessage(role=MessageRole.SYSTEM, content="dynamic context " * 100),
            AgentMessage(role=MessageRole.USER, content="current question"),
        ]

        result = asyncio.run(
            consolidator.consolidate_if_needed(
                session,
                projected_messages=projected,
            )
        )

        assert result is True
        assert provider.calls
        assert session.context_messages()[0].metadata["history_checkpoint"]

    def test_force_consolidates_even_below_threshold(
        self,
        consolidator: Consolidator,
        provider: SummaryMockProvider,
    ):
        session = Session(
            session_key="forced",
            messages=[
                AgentMessage(role=MessageRole.USER, content="short question"),
                AgentMessage(role=MessageRole.ASSISTANT, content="short answer"),
            ],
        )

        result = asyncio.run(
            consolidator.consolidate_if_needed(session, force=True)
        )

        assert result is True
        assert provider.calls
        assert session.context_messages()[0].metadata["history_checkpoint"]

    def test_compaction_excludes_orphan_tool_results_from_projection(
        self,
        consolidator: Consolidator,
    ):
        session = Session(
            session_key="orphan-during-compaction",
            messages=[
                AgentMessage(role=MessageRole.USER, content="old question " * 30),
                AgentMessage(role=MessageRole.USER, content="current question"),
                AgentMessage(
                    role=MessageRole.TOOL,
                    content="orphan evidence",
                    tool_call_id="missing-call",
                    name="paper_read",
                ),
            ],
        )

        result = asyncio.run(
            consolidator.consolidate_if_needed(session, force=True)
        )

        assert result is True
        assert all(message.role != MessageRole.TOOL for message in session.context_messages())
        assert session.messages[-1].content == "orphan evidence"

    def test_summary_excerpt_preserves_tail_evidence(self, consolidator: Consolidator):
        text = "head-fact " + ("x" * 1000) + " tail-fact"

        excerpt = consolidator._balanced_excerpt(text, 120)

        assert excerpt.startswith("head-fact")
        assert excerpt.endswith("tail-fact")


@pytest.mark.asyncio
async def test_repeated_checkpoint_reloads_preserve_raw_history_and_command_gaps(consolidator, store):
    session = Session(session_key="persisted")
    for index in range(2):
        session.messages.extend([
            AgentMessage(role=MessageRole.USER, content="research question " * 40),
            AgentMessage(role=MessageRole.ASSISTANT, content="answer " * 30),
            AgentMessage(role=MessageRole.USER, content="/status", metadata={"_is_command": True}),
            AgentMessage(role=MessageRole.USER, content=f"latest-{index}"),
        ])
        assert await consolidator.consolidate_if_needed(session, force=True)
        session = store.load("persisted")
        assert len(session.messages) == (index + 1) * 4
        projected = session.context_messages()
        assert sum(bool(m.metadata.get("history_checkpoint")) for m in projected) == 1
        assert projected[-1].content == f"latest-{index}"
        assert all(m.content != "/status" for m in projected)
