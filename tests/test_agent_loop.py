"""Agent turns, status and command routing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ggbot.agent.loop import AgentLoop
from ggbot.bus.events import (
    AgentMessage,
    ChatResponse,
    InboundMessage,
    MessageRole,
    OutboundMessageType,
    ToolCall,
)
from ggbot.providers.base import LLMProvider
from ggbot.research.papers.index_tools import PaperRAGMaintainTool
from ggbot.research.papers.ingest_tools import PaperIngestTool
from ggbot.research.papers.store import PaperStore
from tests.agent_loop_fixtures import DelayProvider, MockProvider


class TestBasicFlow:
    @pytest.mark.asyncio
    async def test_citations_follow_each_reply_through_persistence(self, agent_loop, reply, collected):
        from ggbot.research.papers import Paper
        from ggbot.research.papers.tools import PaperReadTool, PaperSearchTool
        from ggbot.research.rag.client import RAGClient

        workspace = agent_loop.config.workspace_path
        store = PaperStore(workspace)
        rag = RAGClient(workspace=workspace)
        rag.retrieval_mode = "bm25"
        for paper_id, title, passage in [("alpha", "Orchards", "The orchard grows apples."),
                                        ("beta", "Oceans", "The ocean contains kelp.")]:
            path = workspace / f"{paper_id}.md"
            path.write_text(passage)
            store.add(Paper(paper_id=paper_id, title=title, pdf_path=str(path)))
            await rag.ingest_text(passage, document_id=paper_id, title=title)
        agent_loop.tool_registry.register_many([PaperSearchTool(store, rag), PaperReadTool(store, rag)])
        agent_loop.provider = MockProvider([
            ChatResponse(content="Apples [1]. A missing source [99]."),
            ChatResponse(tool_calls=[ToolCall(id="read", name="paper_read", arguments={"paper_id": "beta"})]),
            ChatResponse(content="Kelp [1]."),
        ])
        for question in ["Search the paper library for orchard.", "Read beta."]:
            await agent_loop.run_once(InboundMessage(text=question, channel="webui", chat_id="cited"), reply)
        saved = agent_loop.session_manager.store.load("webui:cited")
        delivered = [msg.metadata["citations"] for msg in collected if msg.metadata.get("citations")]
        persisted = [msg.metadata["citations"] for msg in saved.messages if msg.metadata.get("citations")]
        assert delivered == persisted and len(persisted) == 2
        assert [list(mapping) for mapping in persisted] == [["1"], ["1"]]
        assert [mapping["1"]["paper_id"] for mapping in persisted] == ["alpha", "beta"]
        assert "apples" in persisted[0]["1"]["excerpt"] and "kelp" in persisted[1]["1"]["excerpt"]
        assert "Source [1]" in agent_loop.provider.calls[0][-2].content
        assert agent_loop.provider.calls[0][-1].content == "Search the paper library for orchard."
        assert persisted[1]["1"]["url"] == "/api/research/papers/beta/file"

    @pytest.mark.asyncio
    async def test_single_turn(self, agent_loop: AgentLoop, reply, collected: list):
        agent_loop.provider = MockProvider([ChatResponse(content="Hello!")])
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        await agent_loop.run_once(inbound, reply)
        assert len(collected) == 1
        assert collected[0].text == "Hello!"
        assert collected[0].message_type == OutboundMessageType.TEXT

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text",
        ["帮我导入这篇论文，再解释它为什么有效", "导入这篇论文，然后分析实验结果"],
    )
    async def test_chat_can_ingest_a_paper_and_discuss_it(
        self,
        agent_loop: AgentLoop,
        reply,
        tmp_path: Path,
        text: str,
    ):
        source = tmp_path / "method.md"
        source.write_text("# Method\n\nThe method combines two estimates.", encoding="utf-8")
        workspace = agent_loop.config.workspace_path
        agent_loop.tool_registry.register(PaperIngestTool(PaperStore(workspace)))
        provider = MockProvider([
            ChatResponse(tool_calls=[ToolCall("select", "select_tools", {"group": "library"})]),
            ChatResponse(tool_calls=[ToolCall(
                id="ingest",
                name="paper_ingest",
                arguments={"pdf_path": str(source), "title": "Method"},
            )]),
            ChatResponse(content="两次估计的结果被合并。"),
        ])
        agent_loop.provider = provider

        await agent_loop.run_once(InboundMessage(text=text, channel="webui", chat_id="paper"), reply)

        papers = PaperStore(workspace).list()
        assert [paper.title for paper in papers] == ["Method"]
        assert Path(papers[0].pdf_path).read_bytes() == source.read_bytes()
        assert any(
            message.role == MessageRole.TOOL and papers[0].paper_id in message.content
            for message in provider.calls[2]
        )

    @pytest.mark.asyncio
    async def test_full_rebuild_confirmation_applies_only_to_current_turn(
        self, agent_loop: AgentLoop, reply,
    ):
        rag = AsyncMock()
        rag.rebuild_vector_index.return_value = {
            "rebuilt": True, "indexed": 0, "count": 0, "failed": 0,
        }
        tool = PaperRAGMaintainTool(PaperStore(agent_loop.config.workspace_path), rag)
        agent_loop.tool_registry.register(tool)

        for text in ("确认执行全库重建", "检查全库重建状态"):
            agent_loop.provider = MockProvider([
                ChatResponse(tool_calls=[ToolCall("select", "select_tools", {"group": "index"})]),
                ChatResponse(tool_calls=[
                    ToolCall(id="reindex", name=tool.name, arguments={"action": "reindex", "all": True}),
                ]),
                ChatResponse(content="完成。"),
            ])
            inbound = InboundMessage(text=text, channel="webui", chat_id="rebuild")
            await agent_loop.run_once(inbound, reply)
            rag.rebuild_vector_index.assert_awaited_once_with(
                collection=None, refresh_embeddings=False, papers=[],
            )

    def test_goal_nudge_is_explicitly_read_only_and_toolless(
        self,
        agent_loop: AgentLoop,
    ):
        inbound = InboundMessage(
            text=(
                "[heartbeat] Active goal reminder: finish the report\n"
                "Please update progress or mark complete."
            ),
            channel="webui",
            chat_id="goal-nudge",
            metadata={"is_heartbeat": True, "goal_nudge": True},
        )

        assert AgentLoop._mutation_scope_for_inbound(inbound) == "read_only"
        assert agent_loop._tool_registry_for_run(inbound).list_tools() == []

    @pytest.mark.asyncio
    async def test_session_persisted(self, agent_loop: AgentLoop, reply, collected: list):
        agent_loop.provider = MockProvider([ChatResponse(content="OK")])
        inbound = InboundMessage(text="save me", channel="cli", chat_id="t1")
        await agent_loop.run_once(inbound, reply)

        # Session should be saved
        session = agent_loop.session_manager.get("cli:t1")
        assert session is not None
        assert len(session.messages) >= 2  # user + assistant


    @pytest.mark.asyncio
    async def test_multi_turn_same_session(self, agent_loop: AgentLoop, reply, collected: list):
        agent_loop.provider = MockProvider([
            ChatResponse(content="First."),
            ChatResponse(content="Second."),
        ])
        await agent_loop.run_once(
            InboundMessage(text="msg1", channel="cli", chat_id="t1"), reply
        )
        await agent_loop.run_once(
            InboundMessage(text="msg2", channel="cli", chat_id="t1"), reply
        )
        assert len(collected) == 2
        assert collected[0].text == "First."
        assert collected[1].text == "Second."

        # History should contain both conversations
        session = agent_loop.session_manager.get("cli:t1")
        assert len(session.messages) >= 4

    def test_runner_uses_gateway_context_budget(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        async def run() -> None:
            agent_loop.consolidator = None
            agent_loop.config.gateway.context_budget = 680
            agent_loop.config.gateway.buffer_ratio = 0.5
            provider = MockProvider([ChatResponse(content="done")])
            agent_loop.provider = provider

            session = agent_loop.session_manager.create_or_load(
                "cli:configured-budget",
                channel="cli",
            )
            agent_loop.session_manager.append_message(
                session,
                AgentMessage(role=MessageRole.USER, content="old-user-context " * 200),
            )
            agent_loop.session_manager.append_message(
                session,
                AgentMessage(
                    role=MessageRole.ASSISTANT,
                    content="old-assistant-context " * 200,
                ),
            )

            await agent_loop.run_once(
                InboundMessage(
                    text="current request",
                    channel="cli",
                    chat_id="configured-budget",
                ),
                reply,
            )

            sent_contents = [message.content for message in provider.calls[0]]
            assert "current request" in sent_contents
            assert not any("old-user-context" in content for content in sent_contents)
            assert not any("old-assistant-context" in content for content in sent_contents)

        asyncio.run(run())

    def test_background_message_is_durable_and_idempotent(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        async def run() -> None:
            agent_loop.provider = MockProvider([ChatResponse(content="Foreground done.")])
            await agent_loop.run_once(
                InboundMessage(text="start background work", channel="cli", chat_id="notify"),
                reply,
            )

            first = await agent_loop.append_background_message(
                "cli:notify",
                "Background work completed.",
                event_id="job:1:completed",
                metadata={"background_event": "job_completed"},
            )
            second = await agent_loop.append_background_message(
                "cli:notify",
                "Background work completed.",
                event_id="job:1:completed",
                metadata={"background_event": "job_completed"},
            )

            persisted = agent_loop.session_manager.store.load("cli:notify")
            assert first is True
            assert second is True
            assert persisted is not None
            assert [message.content for message in persisted.messages].count(
                "Background work completed."
            ) == 1
            assert persisted.messages[-1].metadata["background_event_id"] == "job:1:completed"

        asyncio.run(run())

    def test_background_message_waits_for_foreground_turn(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        async def run() -> None:
            started = asyncio.Event()
            release = asyncio.Event()

            class BlockingProvider(LLMProvider):
                @property
                def name(self) -> str:
                    return "blocking"

                async def chat(self, messages, **kwargs):
                    started.set()
                    await release.wait()
                    return ChatResponse(content="Foreground done.")

            agent_loop.provider = BlockingProvider()
            foreground = asyncio.create_task(
                agent_loop.run_once(
                    InboundMessage(text="start import", channel="cli", chat_id="ordered"),
                    reply,
                )
            )
            await asyncio.wait_for(started.wait(), timeout=1.0)
            background = asyncio.create_task(
                agent_loop.append_background_message(
                    "cli:ordered",
                    "Batch completed.",
                    event_id="batch:ordered:completed",
                )
            )
            await asyncio.sleep(0)
            assert background.done() is False

            release.set()
            await asyncio.wait_for(foreground, timeout=1.0)
            assert await asyncio.wait_for(background, timeout=1.0) is True
            persisted = agent_loop.session_manager.store.load("cli:ordered")
            assert persisted is not None
            assert [message.content for message in persisted.messages][-2:] == [
                "Foreground done.",
                "Batch completed.",
            ]

        asyncio.run(run())

    def test_completed_turn_reflects_after_reply_and_persists_session_summary(
        self,
        agent_loop: AgentLoop,
        reply,
        collected: list,
    ):
        class ReflectionResult:
            session_summary = "本会话正在比较分层记忆方案。"

        class FakeSedimenter:
            def __init__(self) -> None:
                self.calls = []

            async def sediment(self, **kwargs):
                assert len(collected) == 1  # foreground answer was delivered first
                self.calls.append(kwargs)
                return ReflectionResult()

        async def run() -> None:
            sedimenter = FakeSedimenter()
            agent_loop.conversation_memory_sedimenter = sedimenter
            agent_loop.provider = MockProvider([
                ChatResponse(content="我们可以设计画像、会话、RAG 和共享证据四层。"),
            ])
            await agent_loop.run_once(
                InboundMessage(
                    text="讨论一下科研分层记忆方案",
                    channel="webui",
                    chat_id="reflection",
                    timestamp=1.0,
                ),
                reply,
            )

            await agent_loop.reflections.drain()
            session = agent_loop.session_manager.get("webui:reflection")
            assert session is not None
            assert session.metadata["session_summary"] == "本会话正在比较分层记忆方案。"
            assert session.metadata["research_memory_last_turn_ref"].endswith(":1000")
            assert len(sedimenter.calls) == 1

        asyncio.run(run())


class TestCommands:
    @pytest.mark.asyncio
    async def test_status_command(self, agent_loop: AgentLoop, reply, collected: list):
        # First create a session
        agent_loop.provider = MockProvider([ChatResponse(content="hi")])
        await agent_loop.run_once(
            InboundMessage(text="hello", channel="cli", chat_id="t1"), reply
        )
        collected.clear()

        await agent_loop.run_once(
            InboundMessage(text="/status", channel="cli", chat_id="t1"), reply
        )
        assert len(collected) == 1
        assert "Session:" in collected[0].text

    @pytest.mark.asyncio
    async def test_goal_command(self, agent_loop: AgentLoop, reply, collected: list):
        await agent_loop.run_once(
            InboundMessage(text="/goal learn python", channel="cli", chat_id="t1"), reply
        )
        assert len(collected) == 1
        assert "Goal set: learn python" in collected[0].text

        # Check it persisted (new GoalManager uses "active_goal")
        session = agent_loop.session_manager.get("cli:t1")
        assert session.metadata.get("active_goal") == "learn python"

    @pytest.mark.asyncio
    async def test_new_command(self, agent_loop: AgentLoop, reply, collected: list):
        await agent_loop.run_once(
            InboundMessage(text="/new", channel="cli", chat_id="t1"), reply
        )
        assert "New session" in collected[0].text

    @pytest.mark.asyncio
    async def test_unknown_command_treated_as_text(self, agent_loop: AgentLoop, reply, collected: list):
        """Unknown /command is treated as normal text (not a command)."""
        agent_loop.provider = MockProvider([ChatResponse(content="Got it.")])
        await agent_loop.run_once(
            InboundMessage(text="/foobar", channel="cli", chat_id="t1"), reply
        )
        # Should go to LLM as normal text, not return "unknown command"
        assert collected[0].text == "Got it."


class TestPriorityCommands:
    @pytest.mark.asyncio
    async def test_stop_is_priority_bypasses_lock(self, agent_loop: AgentLoop, reply, collected: list):
        """/stop should work even when another message holds the lock."""
        # Start a slow task
        agent_loop.provider = DelayProvider(delay=0.1)
        task = asyncio.create_task(
            agent_loop.run_once(
                InboundMessage(text="slow", channel="cli", chat_id="prio"), reply
            )
        )
        # Give it time to acquire the lock
        await asyncio.sleep(0.02)

        # /stop should still execute (priority, no lock needed)
        await agent_loop.run_once(
            InboundMessage(text="/stop", channel="cli", chat_id="prio"), reply
        )
        assert any("stop requested" in m.text.lower() for m in collected)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    @pytest.mark.asyncio
    async def test_command_recorded_but_not_in_history(self, agent_loop: AgentLoop, reply, collected: list):
        """Command interaction should be saved but filtered from LLM history."""
        agent_loop.provider = MockProvider([ChatResponse(content="Next")])
        await agent_loop.run_once(
            InboundMessage(text="/goal test-goal", channel="cli", chat_id="rec"), reply
        )

        # Session should have the command recorded
        session = agent_loop.session_manager.get("cli:rec")
        assert any("/goal" in m.content for m in session.messages)
        assert any("Goal set" in m.content for m in session.messages)

        # But history should NOT have the command
        history = agent_loop.session_manager.get_history(session)
        assert not any("/goal" in m.content for m in history)
        assert not any("Goal set" in m.content for m in history)

    @pytest.mark.asyncio
    async def test_model_command(self, agent_loop: AgentLoop, reply, collected: list):
        await agent_loop.run_once(
            InboundMessage(text="/model", channel="cli", chat_id="mod"), reply
        )
        assert "Current model:" in collected[0].text

    @pytest.mark.asyncio
    async def test_history_command(self, agent_loop: AgentLoop, reply, collected: list):
        # Seed some messages
        agent_loop.provider = MockProvider([ChatResponse(content="A1")])
        await agent_loop.run_once(
            InboundMessage(text="msg1", channel="cli", chat_id="hist"), reply
        )
        collected.clear()
        await agent_loop.run_once(
            InboundMessage(text="/history 5", channel="cli", chat_id="hist"), reply
        )
        assert "Last" in collected[0].text
        assert "[user]" in collected[0].text


class TestStatus:
    @pytest.mark.asyncio
    async def test_status_transitions(self, agent_loop: AgentLoop, reply, collected: list):
        agent_loop.provider = DelayProvider(delay=0.01)
        inbound = InboundMessage(text="hi", channel="cli", chat_id="st")

        # Before run
        status = agent_loop.get_session_status("cli:st")
        assert status["status"] == "IDLE"

        await agent_loop.run_once(inbound, reply)

        # After run
        status = agent_loop.get_session_status("cli:st")
        assert status["status"] == "IDLE"
        # Should have recorded phases
        assert "current_phase" in status
