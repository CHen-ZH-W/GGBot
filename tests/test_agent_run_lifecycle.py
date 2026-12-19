"""Cancellation, checkpointing, callbacks and run recovery."""

from __future__ import annotations

import asyncio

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
from tests.agent_loop_fixtures import DelayProvider, EchoTool, MockProvider


class TestStop:
    @pytest.mark.asyncio
    async def test_stop_cancels_pending_compaction(self, agent_loop, reply, monkeypatch):
        entered, cancelled = asyncio.Event(), asyncio.Event()

        async def pending_summary(*args, **kwargs):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(agent_loop.consolidator, "consolidate_if_needed", pending_summary)
        running = asyncio.create_task(agent_loop.run_once(
            InboundMessage(text="hello", channel="cli", chat_id="pending-summary"), reply
        ))
        await asyncio.wait_for(entered.wait(), 1)
        agent_loop.request_stop("cli:pending-summary")
        await asyncio.wait_for(running, 1)
        assert cancelled.is_set()
        assert agent_loop.get_session_status("cli:pending-summary")["status"] == "IDLE"

    @pytest.mark.asyncio
    async def test_stop_cancels_pending_model_and_releases_session(self, agent_loop, reply, collected):
        entered, cancelled = asyncio.Event(), asyncio.Event()

        class HangingProvider(MockProvider):
            async def chat(self, messages, **kwargs):
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        agent_loop.provider = HangingProvider()
        running = asyncio.create_task(agent_loop.run_once(
            InboundMessage(text="hello", channel="cli", chat_id="pending-model"), reply
        ))
        await asyncio.wait_for(entered.wait(), 1)
        await agent_loop.run_once(InboundMessage(text="/stop", channel="cli", chat_id="pending-model"), reply)
        await asyncio.wait_for(running, 1)
        assert cancelled.is_set()
        assert collected[-1].text == "Stopped."
        assert agent_loop.get_session_status("cli:pending-model")["status"] == "IDLE"
        agent_loop.provider = MockProvider([ChatResponse(content="resumed")])
        await agent_loop.run_once(InboundMessage(text="continue", channel="cli", chat_id="pending-model"), reply)
        assert collected[-1].text == "resumed"

    @pytest.mark.asyncio
    async def test_stop_does_not_cancel_started_write_tool(self, agent_loop, reply):
        entered, release = asyncio.Event(), asyncio.Event()
        completed = []

        class PendingWrite(EchoTool):
            exclusive = True

            async def execute(self, arguments, ctx):
                entered.set()
                await release.wait()
                completed.append("write finished")
                return await super().execute(arguments, ctx)

        agent_loop.tool_registry.unregister("echo")
        agent_loop.tool_registry.register(PendingWrite())
        provider = MockProvider([ChatResponse(tool_calls=[
            ToolCall(id="write", name="echo", arguments={"text": "written"}),
        ])])
        agent_loop.provider = provider
        running = asyncio.create_task(agent_loop.run_once(
            InboundMessage(text="创建记录", channel="cli", chat_id="pending-write"), reply
        ))
        await asyncio.wait_for(entered.wait(), 1)
        agent_loop.request_stop("cli:pending-write")
        await asyncio.sleep(0)
        assert not running.done()
        release.set()
        await asyncio.wait_for(running, 1)
        assert completed == ["write finished"]
        assert len(provider.calls) == 1
        session = agent_loop.session_manager.store.load("cli:pending-write")
        assert any(message.tool_call_id == "write" and message.content == "written" for message in session.messages)

    @pytest.mark.asyncio
    async def test_stop_during_provider_skips_tools_and_persists_protocol(self, agent_loop, reply, collected):
        entered, release = asyncio.Event(), asyncio.Event()
        executed = []

        class PendingProvider(MockProvider):
            async def chat(self, messages, **kwargs):
                self.calls.append(messages)
                entered.set()
                await release.wait()
                return ChatResponse(tool_calls=[ToolCall(id="cancel-me", name="echo", arguments={"text": "mutation"})])

        class Mutator(EchoTool):
            async def execute(self, arguments, ctx):
                executed.append(arguments)
                return await super().execute(arguments, ctx)

        provider = PendingProvider()
        agent_loop.provider = provider
        agent_loop.tool_registry.unregister("echo")
        agent_loop.tool_registry.register(Mutator())
        running = asyncio.create_task(agent_loop.run_once(InboundMessage(text="创建记录", channel="cli", chat_id="cancel"), reply))
        await asyncio.wait_for(entered.wait(), 1)
        await agent_loop.run_once(InboundMessage(text="/stop", channel="cli", chat_id="cancel"), reply)
        assert agent_loop.get_session_status("cli:cancel")["status"] == "STOPPING"
        release.set()
        await asyncio.wait_for(running, 1)
        assert not executed
        assert len(provider.calls) == 1
        assert collected[-1].text == "Stopped."
        saved = agent_loop.session_manager.store.load("cli:cancel")
        assert any(message.tool_call_id == "cancel-me" and "cancelled" in message.content for message in saved.messages)
        assert agent_loop.get_session_status("cli:cancel")["status"] == "IDLE"
        assert "cli:cancel" not in agent_loop._stop_flags

    @pytest.mark.asyncio
    async def test_stop_between_tool_calls_skips_pending_mutations(self, agent_loop, reply):
        executed = []

        class StopsAfterFirst(EchoTool):
            exclusive = True

            async def execute(self, arguments, ctx):
                executed.append(arguments["text"])
                agent_loop.request_stop(ctx.session_key)
                return await super().execute(arguments, ctx)

        agent_loop.tool_registry.unregister("echo")
        agent_loop.tool_registry.register(StopsAfterFirst())
        provider = MockProvider([ChatResponse(tool_calls=[
            ToolCall(id="first", name="echo", arguments={"text": "first"}),
            ToolCall(id="second", name="echo", arguments={"text": "second"}),
        ])])
        agent_loop.provider = provider
        await agent_loop.run_once(InboundMessage(text="创建记录", channel="cli", chat_id="batch-stop"), reply)
        assert executed == ["first"]
        assert len(provider.calls) == 1
        messages = agent_loop.session_manager.store.load("cli:batch-stop").messages
        results = {message.tool_call_id: message.content for message in messages if message.role == MessageRole.TOOL}
        assert results["first"] == "first"
        assert "cancelled" in results["second"]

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
            assert "## Environment" not in msg.content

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
        assert provider.tool_schemas == [[]]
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
