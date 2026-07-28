"""Integration tests for ggbot.core.agent_loop"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ggbot.agent.context import ContextBuilder
from ggbot.agent.loop import AgentLoop
from ggbot.bus.events import (
    AgentMessage,
    ChatResponse,
    InboundMessage,
    MessageRole,
    OutboundMessage,
    OutboundMessageType,
)
from ggbot.config import GGBotConfig
from ggbot.memory.consolidator import Consolidator
from ggbot.providers.base import LLMProvider
from ggbot.session.manager import SessionManager
from ggbot.session.store import MemoryStore
from ggbot.tools.base import Tool
from ggbot.tools.registry import ToolRegistry

# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------

class MockProvider(LLMProvider):
    """Returns fixed responses."""

    def __init__(self, responses: list[ChatResponse] | None = None) -> None:
        self.responses = responses or []
        self.call_index = 0
        self.calls: list[list[Any]] = []
        self.tool_schemas: list[list[str]] = []

    @property
    def name(self) -> str:
        return "mock"

    async def chat(self, messages, tools=None, model=None, temperature=0.7, max_tokens=None, on_delta=None):
        self.calls.append(list(messages))
        self.tool_schemas.append([tool["name"] for tool in (tools or [])])
        if self.call_index >= len(self.responses):
            return ChatResponse(content="default", finish_reason="stop")
        resp = self.responses[self.call_index]
        self.call_index += 1
        return resp


class EchoTool(Tool):
    @property
    def name(self) -> str:
        return "echo"

    @property
    def description(self) -> str:
        return "Echo"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }

    async def execute(self, arguments, ctx):
        from ggbot.bus.events import ToolResult
        return ToolResult(tool_call_id="", name="echo", output=arguments["text"], is_error=False)


class NamedReadOnlyTool(Tool):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"{self._name} test tool"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments, ctx):
        from ggbot.bus.events import ToolResult
        return ToolResult(tool_call_id="", name=self.name, output="ok", is_error=False)


@pytest.fixture
def config(tmp_path: Path) -> GGBotConfig:
    cfg = GGBotConfig()
    cfg.tools.workspace = str(tmp_path / "ws")
    return cfg


@pytest.fixture
def agent_loop(config: GGBotConfig) -> AgentLoop:
    store = MemoryStore(config.workspace_path)
    session_manager = SessionManager(store)
    context_builder = ContextBuilder(config)
    provider = MockProvider()
    tool_registry = ToolRegistry(config.tools)
    tool_registry.register(EchoTool())
    consolidator = Consolidator(provider=provider, store=store, context_budget=200000, keep_recent_tokens=20000)

    loop = AgentLoop(
        config=config,
        session_manager=session_manager,
        context_builder=context_builder,
        provider=provider,
        tool_registry=tool_registry,
        consolidator=consolidator,
    )
    return loop


@pytest.fixture
def collected() -> list[OutboundMessage]:
    return []


@pytest.fixture
def reply(collected: list) -> Any:
    async def _reply(msg: OutboundMessage) -> None:
        collected.append(msg)
    return _reply


# ---------------------------------------------------------------------------
# Basic flow
# ---------------------------------------------------------------------------

class TestBasicFlow:
    @pytest.mark.asyncio
    async def test_single_turn(self, agent_loop: AgentLoop, reply, collected: list):
        agent_loop.provider = MockProvider([ChatResponse(content="Hello!")])
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        await agent_loop.run_once(inbound, reply)
        assert len(collected) == 1
        assert collected[0].text == "Hello!"
        assert collected[0].message_type == OutboundMessageType.TEXT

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


class TestToolExposure:
    async def _simple_trend_question_hides_slow_research_tools(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        provider = MockProvider([ChatResponse(content="直接回答")])
        agent_loop.provider = provider
        agent_loop.tool_registry.register_many([
            NamedReadOnlyTool("web_search"),
            NamedReadOnlyTool("web_fetch"),
            NamedReadOnlyTool("paper_search"),
            NamedReadOnlyTool("research_memory_list"),
        ])

        await agent_loop.run_once(
            InboundMessage(text="分析一下agent目前的发展趋势", channel="webui", chat_id="trend"),
            reply,
        )

        names = set(provider.tool_schemas[0])
        assert "echo" in names
        assert "web_search" not in names
        assert "web_fetch" not in names
        assert "paper_search" not in names
        assert "research_memory_list" not in names

    def test_simple_trend_question_hides_slow_research_tools_sync(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        asyncio.run(self._simple_trend_question_hides_slow_research_tools(agent_loop, reply))

    async def _explicit_search_request_exposes_research_tools(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        provider = MockProvider([ChatResponse(content="搜索回答")])
        agent_loop.provider = provider
        agent_loop.tool_registry.register_many([
            NamedReadOnlyTool("web_search"),
            NamedReadOnlyTool("paper_search"),
            NamedReadOnlyTool("research_memory_list"),
        ])

        await agent_loop.run_once(
            InboundMessage(text="联网搜索一下 agent 最新发展趋势", channel="webui", chat_id="search"),
            reply,
        )

        names = set(provider.tool_schemas[0])
        assert "web_search" in names
        assert "paper_search" in names
        assert "research_memory_list" in names

    def test_explicit_search_request_exposes_research_tools(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        asyncio.run(self._explicit_search_request_exposes_research_tools(agent_loop, reply))

    async def _failed_article_reimport_exposes_paper_tools(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        provider = MockProvider([ChatResponse(content="开始重新导入")])
        agent_loop.provider = provider
        agent_loop.tool_registry.register_many([
            NamedReadOnlyTool("web_fetch"),
            NamedReadOnlyTool("paper_ingest"),
            NamedReadOnlyTool("paper_batch_ingest"),
        ])

        await agent_loop.run_once(
            InboundMessage(
                text="导入失败的文章还有因为错误没成功导入的文章都需要重新导入",
                channel="webui",
                chat_id="failed-article-reimport",
            ),
            reply,
        )

        names = set(provider.tool_schemas[0])
        assert "web_fetch" in names
        assert "paper_ingest" in names
        assert "paper_batch_ingest" in names

    def test_failed_article_reimport_exposes_paper_tools(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        asyncio.run(self._failed_article_reimport_exposes_paper_tools(agent_loop, reply))

    @pytest.mark.parametrize(
        "text",
        [
            "帮我改写这篇文章，让表达更简洁",
            "导入 Python 配置文件",
        ],
    )
    def test_non_research_article_or_import_wording_stays_gated(self, text: str):
        inbound = InboundMessage(text=text, channel="webui", chat_id="ordinary")

        assert AgentLoop._should_expose_research_tools(inbound) is False

    async def _research_followup_inherits_recent_tool_exposure(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        provider = MockProvider([
            ChatResponse(content="三篇论文仍需重新导入。"),
            ChatResponse(content="继续处理。"),
            ChatResponse(content="普通回答。"),
        ])
        agent_loop.provider = provider
        agent_loop.tool_registry.register_many([
            NamedReadOnlyTool("web_fetch"),
            NamedReadOnlyTool("paper_batch_ingest"),
        ])
        chat_id = "research-followup"

        await agent_loop.run_once(
            InboundMessage(
                text="检查这三篇论文为什么没有导入",
                channel="webui",
                chat_id=chat_id,
            ),
            reply,
        )
        await agent_loop.run_once(
            InboundMessage(
                text="好的，再试一次",
                channel="webui",
                chat_id=chat_id,
            ),
            reply,
        )
        await agent_loop.run_once(
            InboundMessage(
                text="讲个普通的 Python 列表示例",
                channel="webui",
                chat_id=chat_id,
            ),
            reply,
        )

        assert "paper_batch_ingest" in set(provider.tool_schemas[0])
        assert "paper_batch_ingest" in set(provider.tool_schemas[1])
        assert "paper_batch_ingest" not in set(provider.tool_schemas[2])

    def test_research_followup_inherits_recent_tool_exposure(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        asyncio.run(self._research_followup_inherits_recent_tool_exposure(agent_loop, reply))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Stop / cancellation
# ---------------------------------------------------------------------------

class TestStop:
    @pytest.mark.asyncio
    async def test_stop_sets_flag(self, agent_loop: AgentLoop):
        agent_loop.request_stop("cli:t1")
        assert "cli:t1" in agent_loop._stop_flags

    @pytest.mark.asyncio
    async def test_stop_before_run(self, agent_loop: AgentLoop, reply, collected: list):
        agent_loop.request_stop("cli:t1")
        agent_loop.provider = MockProvider([ChatResponse(content="should not see")])
        await agent_loop.run_once(
            InboundMessage(text="hi", channel="cli", chat_id="t1"), reply
        )
        assert "Stopped" in collected[0].text or "stopped" in collected[0].text.lower()


# ---------------------------------------------------------------------------
# Session serialisation (different sessions concurrent)
# ---------------------------------------------------------------------------

class TestSessionConcurrency:
    @pytest.mark.asyncio
    async def test_different_sessions_dont_block(self, agent_loop: AgentLoop, reply, collected: list):
        """Two different sessions should be able to run concurrently."""
        delay_provider = DelayProvider(delay=0.05)
        agent_loop.provider = delay_provider

        async def run_for(chat_id: str):
            await agent_loop.run_once(
                InboundMessage(text="hi", channel="cli", chat_id=chat_id), reply
            )

        # Run both concurrently
        await asyncio.gather(run_for("s1"), run_for("s2"))
        assert len(collected) == 2

    @pytest.mark.asyncio
    async def test_same_session_is_serial(self, agent_loop: AgentLoop, reply, collected: list):
        """Same session should process messages one at a time."""
        delay_provider = DelayProvider(delay=0.05)
        agent_loop.provider = delay_provider

        async def run_seq():
            for i in range(3):
                await agent_loop.run_once(
                    InboundMessage(text=f"msg{i}", channel="cli", chat_id="seq"), reply
                )

        await run_seq()
        assert len(collected) == 3


class DelayProvider(LLMProvider):
    """Provider with a small delay to test concurrency."""

    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay

    @property
    def name(self) -> str:
        return "delay"

    async def chat(self, messages, **kwargs):
        await asyncio.sleep(self.delay)
        return ChatResponse(content="delayed", finish_reason="stop")


# ---------------------------------------------------------------------------
# Checkpoint / persistence
# ---------------------------------------------------------------------------

class TestCheckpoint:
    @pytest.mark.asyncio
    async def test_user_message_checkpointed(self, agent_loop: AgentLoop, reply, collected: list):
        """Even if RUN fails, the user message should be persisted."""
        agent_loop.provider = BrokenProvider()
        inbound = InboundMessage(text="important", channel="cli", chat_id="ck")
        try:
            await agent_loop.run_once(inbound, reply)
        except Exception:
            pass

        session = agent_loop.session_manager.get("cli:ck")
        assert session is not None
        # User message should be saved
        user_msgs = [m for m in session.messages if m.role == MessageRole.USER]
        assert len(user_msgs) == 1
        assert user_msgs[0].content == "important"

    @pytest.mark.asyncio
    async def test_runtime_context_stripped_on_save(self, agent_loop: AgentLoop, reply, collected: list):
        """Runtime context should not be persisted into session history."""
        agent_loop.provider = MockProvider([ChatResponse(content="ok")])
        await agent_loop.run_once(
            InboundMessage(text="test", channel="cli", chat_id="rt"), reply
        )
        session = agent_loop.session_manager.get("cli:rt")
        for msg in session.messages:
            assert "<runtime_context" not in msg.content

    def test_tool_round_is_checkpointed_while_next_model_call_is_running(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        async def run() -> None:
            second_call_started = asyncio.Event()
            release_second_call = asyncio.Event()

            class BlockingSecondCallProvider(LLMProvider):
                def __init__(self) -> None:
                    self.calls = 0

                @property
                def name(self) -> str:
                    return "blocking-checkpoint"

                async def chat(self, messages, **kwargs):
                    self.calls += 1
                    if self.calls == 1:
                        from ggbot.bus.events import ToolCall

                        return ChatResponse(
                            content=None,
                            tool_calls=[
                                ToolCall(
                                    id="checkpoint-tool",
                                    name="echo",
                                    arguments={"text": "durable tool result"},
                                )
                            ],
                            finish_reason="tool_calls",
                        )
                    second_call_started.set()
                    await release_second_call.wait()
                    return ChatResponse(content="all done")

            agent_loop.provider = BlockingSecondCallProvider()
            inbound = InboundMessage(
                text="run a durable tool round",
                channel="cli",
                chat_id="checkpoint-running",
            )
            task = asyncio.create_task(agent_loop.run_once(inbound, reply))
            await asyncio.wait_for(second_call_started.wait(), timeout=1.0)

            on_disk = agent_loop.session_manager.store.load("cli:checkpoint-running")
            assert on_disk is not None
            assert [message.role for message in on_disk.messages] == [
                MessageRole.USER,
                MessageRole.ASSISTANT,
                MessageRole.TOOL,
            ]
            assert on_disk.messages[-1].content == "durable tool result"

            release_second_call.set()
            await asyncio.wait_for(task, timeout=1.0)
            completed = agent_loop.session_manager.store.load("cli:checkpoint-running")
            assert completed is not None
            assert [message.content for message in completed.messages].count("durable tool result") == 1
            assert completed.messages[-1].content == "all done"

        asyncio.run(run())

    @pytest.mark.asyncio
    async def test_background_run_is_ephemeral_and_context_free(
        self,
        agent_loop: AgentLoop,
        reply,
        collected: list,
    ):
        existing = agent_loop.session_manager.create_or_load("webui:watcher-bg", channel="webui")
        agent_loop.session_manager.append_message(
            existing,
            AgentMessage(role=MessageRole.USER, content="previous watcher context"),
        )
        initial_count = len(existing.messages)
        stream_log: list[str] = []

        async def on_stream(text: str, session_key: str = ""):
            stream_log.append(text)

        provider = MockProvider([
            ChatResponse(content="background done", reasoning="hidden reasoning"),
        ])
        agent_loop.provider = provider
        agent_loop.register_callbacks(on_stream=on_stream)

        await agent_loop.run_once(
            InboundMessage(
                text="run watcher once",
                channel="webui",
                chat_id="watcher-bg",
                metadata={"background_run": True},
            ),
            reply,
        )

        assert collected == []
        assert stream_log == []
        assert len(agent_loop.session_manager.get("webui:watcher-bg").messages) == initial_count
        assert provider.calls
        assert not any("previous watcher context" in msg.content for msg in provider.calls[-1])

    @pytest.mark.asyncio
    async def test_background_run_does_not_create_session(
        self,
        agent_loop: AgentLoop,
        reply,
        collected: list,
    ):
        provider = MockProvider([ChatResponse(content="background done")])
        agent_loop.provider = provider

        await agent_loop.run_once(
            InboundMessage(
                text="generate report",
                channel="webui",
                chat_id="watcher-report-daily",
                metadata={"background_run": True},
            ),
            reply,
        )

        assert collected == []
        assert agent_loop.session_manager.get("webui:watcher-report-daily") is None


class BrokenProvider(LLMProvider):
    @property
    def name(self) -> str:
        return "broken"

    async def chat(self, messages, **kwargs):
        raise RuntimeError("boom")


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

class TestCallbacks:
    def test_progress_callback_failure_does_not_abort_run(
        self,
        agent_loop: AgentLoop,
        reply,
        collected: list,
    ):
        async def run() -> None:
            async def failing_progress(text: str, session_key: str = "") -> None:
                raise RuntimeError("websocket disconnected")

            agent_loop.register_callbacks(on_progress=failing_progress)
            agent_loop.provider = MockProvider([ChatResponse(content="completed answer")])
            await agent_loop.run_once(
                InboundMessage(text="test", channel="webui", chat_id="callback-failure"),
                reply,
            )

        asyncio.run(run())

        assert [message.text for message in collected] == ["completed answer"]
        session = agent_loop.session_manager.get("webui:callback-failure")
        assert session is not None
        assert session.messages[-1].content == "completed answer"

    @pytest.mark.asyncio
    async def test_progress_callback(self, agent_loop: AgentLoop, reply, collected: list):
        progress_log: list[str] = []

        async def on_progress(text: str, session_key: str = ""):
            progress_log.append(text)

        agent_loop.register_callbacks(on_progress=on_progress)
        agent_loop.provider = MockProvider([
            ChatResponse(content="ok"),
        ])
        await agent_loop.run_once(
            InboundMessage(text="test", channel="cli", chat_id="cb"), reply
        )
        # after_iteration fires → progress
        assert len(progress_log) >= 1

    async def _reasoning_is_not_forwarded_to_visible_stream(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        stream_log: list[str] = []

        async def on_stream(text: str):
            stream_log.append(text)

        class StreamingReasoningProvider(MockProvider):
            async def chat(
                self,
                messages,
                tools=None,
                model=None,
                temperature=0.7,
                max_tokens=None,
                on_delta=None,
            ):
                if on_delta:
                    await on_delta("visible answer")
                return ChatResponse(
                    content="visible answer",
                    reasoning="private chain of thought",
                )

        agent_loop.register_callbacks(on_stream=on_stream)
        agent_loop.provider = StreamingReasoningProvider()
        await agent_loop.run_once(
            InboundMessage(text="test", channel="cli", chat_id="st"), reply
        )
        assert stream_log == ["visible answer"]
        assert all("private chain of thought" not in text for text in stream_log)

    def test_reasoning_is_not_forwarded_to_visible_stream(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        asyncio.run(
            self._reasoning_is_not_forwarded_to_visible_stream(agent_loop, reply)
        )


# ---------------------------------------------------------------------------
# Error recovery
# ---------------------------------------------------------------------------

class TestErrorRecovery:
    @pytest.mark.asyncio
    async def test_provider_error_returned_to_user(self, agent_loop: AgentLoop, reply, collected: list):
        agent_loop.provider = BrokenProvider()
        await agent_loop.run_once(
            InboundMessage(text="fail", channel="cli", chat_id="err"), reply
        )
        assert len(collected) == 1
        assert collected[0].message_type == OutboundMessageType.ERROR
        assert "boom" in collected[0].text

    @pytest.mark.asyncio
    async def test_max_iterations_reported(self, agent_loop: AgentLoop, reply, collected: list):
        agent_loop.provider = MockProvider([
            ChatResponse(content=None, tool_calls=[], finish_reason="stop")
            for _ in range(15)
        ])
        agent_loop.config.agents.max_iterations = 2
        await agent_loop.run_once(
            InboundMessage(text="loop", channel="cli", chat_id="mi"), reply
        )
        # The result may be empty if provider returns nothing, but no error
        assert len(collected) == 1


# ---------------------------------------------------------------------------
# Status tracking
# ---------------------------------------------------------------------------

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
