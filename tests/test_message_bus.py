"""Tests for ggbot.core.message_bus"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from ggbot.bus.events import (
    InboundMessage,
    OutboundMessage,
    OutboundMessageType,
)
from ggbot.bus.queue import MessageBus


@pytest.fixture
def collected() -> list[OutboundMessage]:
    """Shared list to collect outbound messages in tests."""
    return []


@pytest.fixture
def bus(collected: list[OutboundMessage]) -> MessageBus:
    """MessageBus with a simple echo agent and a registered cli callback."""
    bus = MessageBus()

    async def echo_agent(msg: InboundMessage, reply: Any) -> None:
        await reply(
            OutboundMessage.from_inbound(msg, text=f"echo:{msg.text}")
        )

    bus.agent_runner = echo_agent
    bus.register_channel("cli", lambda out: collected.append(out))
    return bus


class TestSessionKey:
    def test_default_session_key(self):
        msg = InboundMessage(text="hi", channel="cli", chat_id="tty1")
        assert msg.derive_session_key() == "cli:tty1"

    def test_custom_session_key(self):
        msg = InboundMessage(
            text="hi",
            channel="webui",
            chat_id="ws-1",
            session_key="my_custom_session",
        )
        assert msg.derive_session_key() == "my_custom_session"


class TestBasicRouting:
    @pytest.mark.asyncio
    async def test_single_message(self, bus: MessageBus, collected: list):
        await bus.start()
        await bus.publish(InboundMessage(text="hello", channel="cli", chat_id="tty1"))
        # Give the async worker a moment to process
        await asyncio.sleep(0.05)
        assert len(collected) == 1
        assert collected[0].text == "echo:hello"
        assert collected[0].session_key == "cli:tty1"
        assert collected[0].channel == "cli"
        assert collected[0].chat_id == "tty1"
        await bus.stop()

    @pytest.mark.asyncio
    async def test_multiple_messages_same_session(self, bus: MessageBus, collected: list):
        await bus.start()
        for i in range(3):
            await bus.publish(
                InboundMessage(text=f"msg{i}", channel="cli", chat_id="tty1")
            )
        await asyncio.sleep(0.1)
        assert len(collected) == 3
        assert collected[2].text == "echo:msg2"
        await bus.stop()

    @pytest.mark.asyncio
    async def test_different_sessions(self, bus: MessageBus, collected: list):
        await bus.start()
        await bus.publish(InboundMessage(text="a", channel="cli", chat_id="tty1"))
        await bus.publish(InboundMessage(text="b", channel="cli", chat_id="tty2"))
        await asyncio.sleep(0.1)
        assert len(collected) == 2
        keys = {m.session_key for m in collected}
        assert keys == {"cli:tty1", "cli:tty2"}
        await bus.stop()


class TestMultiChannel:
    @pytest.mark.asyncio
    async def test_channel_isolation(self, collected: list):
        bus = MessageBus()
        cli_out: list[OutboundMessage] = []
        api_out: list[OutboundMessage] = []

        async def agent(msg: InboundMessage, reply: Any) -> None:
            await reply(OutboundMessage.from_inbound(msg, text=f"[{msg.channel}] {msg.text}"))

        bus.agent_runner = agent
        bus.register_channel("cli", lambda out: cli_out.append(out))
        bus.register_channel("api", lambda out: api_out.append(out))

        await bus.start()
        await bus.publish(InboundMessage(text="cli-msg", channel="cli", chat_id="t1"))
        await bus.publish(InboundMessage(text="api-msg", channel="api", chat_id="r1"))
        await asyncio.sleep(0.1)

        assert len(cli_out) == 1
        assert len(api_out) == 1
        assert cli_out[0].channel == "cli"
        assert api_out[0].channel == "api"
        await bus.stop()


class TestNoAgentRunner:
    @pytest.mark.asyncio
    async def test_echo_fallback(self, collected: list):
        bus = MessageBus()  # no agent_runner
        bus.register_channel("cli", lambda out: collected.append(out))
        await bus.start()
        await bus.publish(InboundMessage(text="fallback", channel="cli", chat_id="t1"))
        await asyncio.sleep(0.05)
        assert len(collected) == 1
        assert "[echo]" in collected[0].text
        await bus.stop()


class TestAgentError:
    @pytest.mark.asyncio
    async def test_agent_exception_returns_error(self, collected: list):
        bus = MessageBus()

        async def broken_agent(msg: InboundMessage, reply: Any) -> None:
            raise RuntimeError("boom")

        bus.agent_runner = broken_agent
        bus.register_channel("cli", lambda out: collected.append(out))
        await bus.start()
        await bus.publish(InboundMessage(text="x", channel="cli", chat_id="t1"))
        await asyncio.sleep(0.05)
        assert len(collected) == 1
        assert collected[0].message_type == OutboundMessageType.ERROR
        assert "boom" in collected[0].text
        await bus.stop()


class TestLifecycle:
    @pytest.mark.asyncio
    async def test_stop_clears_sessions(self, bus: MessageBus, collected: list):
        await bus.start()
        await bus.publish(InboundMessage(text="hi", channel="cli", chat_id="t1"))
        await asyncio.sleep(0.05)
        assert len(bus.list_sessions()) >= 0
        await bus.stop()
        assert len(bus.list_sessions()) == 0

    @pytest.mark.asyncio
    async def test_publish_after_stop_dropped(self, bus: MessageBus):
        await bus.start()
        await bus.stop()
        # Should not raise; message is dropped
        await bus.publish(InboundMessage(text="late", channel="cli", chat_id="t1"))
        assert len(bus.list_sessions()) == 0


class TestSessionLimit:
    @pytest.mark.asyncio
    async def test_max_sessions(self, collected: list):
        bus = MessageBus(max_concurrent_sessions=2)
        bus.register_channel("cli", lambda out: collected.append(out))
        await bus.start()

        for i in range(5):
            await bus.publish(
                InboundMessage(text=f"m{i}", channel="cli", chat_id=f"t{i}")
            )
        await asyncio.sleep(0.1)

        # The first 2 should have sessions, the rest get error responses
        error_msgs = [m for m in collected if m.message_type == OutboundMessageType.ERROR]
        assert len(error_msgs) >= 3  # 5 - 2 = 3 dropped
        assert "limit reached" in error_msgs[0].text.lower()
        await bus.stop()


class TestIntrospection:
    @pytest.mark.asyncio
    async def test_list_sessions(self, bus: MessageBus):
        await bus.start()
        await bus.publish(InboundMessage(text="a", channel="cli", chat_id="t1"))
        await bus.publish(InboundMessage(text="b", channel="cli", chat_id="t2"))
        await asyncio.sleep(0.05)
        sessions = bus.list_sessions()
        assert len(sessions) == 2
        keys = {s["session_key"] for s in sessions}
        assert keys == {"cli:t1", "cli:t2"}
        await bus.stop()

    @pytest.mark.asyncio
    async def test_close_session(self, bus: MessageBus):
        await bus.start()
        await bus.publish(InboundMessage(text="a", channel="cli", chat_id="t1"))
        await asyncio.sleep(0.05)
        assert len(bus.list_sessions()) == 1
        closed = await bus.close_session("cli:t1")
        assert closed is True
        assert len(bus.list_sessions()) == 0
        # Idempotent
        closed2 = await bus.close_session("cli:t1")
        assert closed2 is False
        await bus.stop()


class TestNoCallback:
    @pytest.mark.asyncio
    async def test_unregistered_channel_warns(self, collected: list):
        bus = MessageBus()

        async def agent(msg: InboundMessage, reply: Any) -> None:
            await reply(OutboundMessage.from_inbound(msg, text="ok"))

        bus.agent_runner = agent
        # Note: we do NOT register a callback for "cli"
        await bus.start()
        await bus.publish(InboundMessage(text="orphan", channel="cli", chat_id="t1"))
        await asyncio.sleep(0.05)
        # No crash, but nothing collected
        assert len(collected) == 0
        await bus.stop()


@pytest.mark.asyncio
async def test_capacity_only_evicts_idle_session_and_reuses_slot():
    bus = MessageBus(max_concurrent_sessions=1)
    entered = asyncio.Event()
    release = asyncio.Event()
    completed = asyncio.Event()
    calls = []

    async def run(message, reply):
        calls.append(message.text)
        entered.set()
        await release.wait()
        completed.set()

    bus.agent_runner = run
    first = InboundMessage(text="first", channel="cli", chat_id="1")
    second = InboundMessage(text="second", channel="cli", chat_id="2")
    try:
        assert await bus.publish(first)
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert not await bus.publish(second)
        release.set()
        await asyncio.wait_for(completed.wait(), timeout=1)
        completed.clear()
        assert await bus.publish(second)
        await asyncio.wait_for(completed.wait(), timeout=1)
        assert calls == ["first", "second"]
    finally:
        await bus.stop()
