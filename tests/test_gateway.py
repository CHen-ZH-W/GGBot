"""Tests for ggbot.core.gateway"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from ggbot.bus.events import InboundMessage, OutboundMessage
from ggbot.bus.queue import MessageBus
from ggbot.channels.base import BaseChannel, GatewayProtocol
from ggbot.gateway import Gateway

# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------

class MockAgentLoop:
    """Minimal mock for AgentLoop."""

    def __init__(self) -> None:
        self.runs: list[tuple[InboundMessage, Any]] = []
        self.background_messages: list[dict[str, Any]] = []
        self._stream_cb: Any = None
        import tempfile
        from pathlib import Path
        self._tmp_dir = tempfile.mkdtemp(prefix="ggbot_test_")
        self.config = type("Config", (), {"workspace_path": Path(self._tmp_dir)})()
        self.session_manager = type(
            "SM", (), {"_cache": {}}
        )()

    def register_callbacks(self, *, on_stream: Any = None, **kwargs: Any) -> None:
        self._stream_cb = on_stream

    async def run_once(self, inbound: InboundMessage, reply: Any) -> None:
        self.runs.append((inbound, reply))
        # Simulate a final response
        await reply(OutboundMessage.from_inbound(inbound, "done"))

    async def simulate_stream(self, text: str, session_key: str) -> None:
        if self._stream_cb is not None:
            await self._stream_cb(text, session_key)

    async def append_background_message(
        self,
        session_key: str,
        text: str,
        **kwargs: Any,
    ) -> bool:
        self.background_messages.append(
            {"session_key": session_key, "text": text, **kwargs}
        )
        return True


class MockChannel(BaseChannel):
    """Mock channel for gateway tests."""

    name = "mock"

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[OutboundMessage] = []
        self.deltas: list[OutboundMessage] = []
        self._started = False

    async def start(self, gateway: GatewayProtocol) -> None:
        await super().start(gateway)
        self._started = True

    async def stop(self) -> None:
        self._started = False

    async def send(self, message: OutboundMessage) -> None:
        self.sent.append(message)

    async def send_delta(self, message: OutboundMessage) -> None:
        self.deltas.append(message)


class FlakyDeltaChannel(MockChannel):
    def __init__(self) -> None:
        super().__init__()
        self.failures_remaining = 1

    async def send_delta(self, message: OutboundMessage) -> None:
        if self.failures_remaining:
            self.failures_remaining -= 1
            raise RuntimeError("temporary websocket delivery failure")
        await super().send_delta(message)


class BlockingFlakyDeltaChannel(MockChannel):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def send_delta(self, message: OutboundMessage) -> None:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await self.release.wait()
            raise RuntimeError("first delivery failed")
        await super().send_delta(message)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def agent_loop() -> MockAgentLoop:
    return MockAgentLoop()


@pytest.fixture
def message_bus() -> MessageBus:
    return MessageBus()


@pytest.fixture
def gateway(agent_loop: MockAgentLoop, message_bus: MessageBus) -> Gateway:
    return Gateway(agent_loop, message_bus, delta_debounce_ms=50.0)


@pytest.fixture
def mock_channel() -> MockChannel:
    return MockChannel()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLifecycle:
    @pytest.mark.asyncio
    async def test_paper_batches_resume_and_checkpoint_on_gateway_lifecycle(self, gateway, mock_channel):
        calls = []

        class Batches:
            async def recover_pending(self):
                assert mock_channel._started
                calls.append("resume")

            async def shutdown(self):
                assert mock_channel._started
                calls.append("checkpoint")

        gateway._paper_batch_ingest_service = Batches()
        gateway.register_channel(mock_channel)
        await gateway.start()
        await gateway.stop()
        assert calls == ["resume", "checkpoint"]

    @pytest.mark.asyncio
    async def test_start_registers_channels(self, gateway: Gateway, mock_channel: MockChannel):
        gateway.register_channel(mock_channel)
        await gateway.start()
        assert mock_channel._started
        assert mock_channel._gateway is gateway
        await gateway.stop()

    @pytest.mark.asyncio
    async def test_stop_flushes_deltas(self, gateway: Gateway, mock_channel: MockChannel):
        gateway.register_channel(mock_channel)
        await gateway.start()

        # Inject a delta directly
        gateway._delta_buffers["mock:c1"] = "hello"
        await gateway.stop()
        assert len(mock_channel.deltas) == 1
        assert mock_channel.deltas[0].text == "hello"


class TestAuthorization:
    def test_cli_always_authorized(self, gateway: Gateway):
        assert gateway.is_authorized("cli", "anyone")
        assert gateway.is_authorized("cli", "")

    def test_unauthorized_sender(self, gateway: Gateway):
        assert not gateway.is_authorized("slack", "user1")

    def test_authorize(self, gateway: Gateway):
        gateway.authorize("slack", "user1")
        assert gateway.is_authorized("slack", "user1")
        assert not gateway.is_authorized("slack", "user2")

    def test_revoke(self, gateway: Gateway):
        gateway.authorize("slack", "user1")
        gateway.revoke("slack", "user1")
        assert not gateway.is_authorized("slack", "user1")

    def test_request_pairing(self, gateway: Gateway):
        gateway.request_pairing("slack", "user1", {"ip": "1.2.3.4"})
        pending = gateway.list_pending_pairing("slack")
        assert len(pending) == 1
        assert pending[0]["sender_id"] == "user1"
        assert pending[0]["metadata"]["ip"] == "1.2.3.4"

    def test_authorize_removes_from_pending(self, gateway: Gateway):
        gateway.request_pairing("slack", "user1", {})
        gateway.authorize("slack", "user1")
        assert len(gateway.list_pending_pairing("slack")) == 0
        assert "user1" in gateway.list_authorized("slack")["slack"]


class TestBackgroundNotifications:
    def test_notification_is_persisted_before_live_delivery(
        self,
        gateway: Gateway,
        mock_channel: MockChannel,
    ):
        async def run() -> None:
            gateway.register_channel(mock_channel)

            delivered = await gateway.notify_session(
                "mock:paper-chat",
                "Paper batch completed.",
                channel_name="mock",
                event_id="paper_batch:batch_1:completed",
                metadata={"batch_id": "batch_1"},
            )

            assert delivered is True
            assert gateway.agent_loop.background_messages == [
                {
                    "session_key": "mock:paper-chat",
                    "text": "Paper batch completed.",
                    "metadata": {"batch_id": "batch_1"},
                    "event_id": "paper_batch:batch_1:completed",
                }
            ]
            assert len(mock_channel.sent) == 1
            assert mock_channel.sent[0].chat_id == "paper-chat"
            assert mock_channel.sent[0].text == "Paper batch completed."

        asyncio.run(run())


class TestAgentRunner:
    @pytest.mark.asyncio
    async def test_stop_bypasses_blocked_delta_delivery(self, gateway):
        from ggbot.command.router import CommandRouter

        entered, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class SlowChannel(MockChannel):
            async def send_delta(self, message):
                entered.set()
                await release.wait()
                await super().send_delta(message)

        channel = SlowChannel()
        async def run_once(inbound, reply):
            assert inbound.text == "/stop"
            stopped.set()
            await reply(OutboundMessage(text="stopped"))

        gateway.agent_loop.command_router = CommandRouter()
        gateway.agent_loop.command_router.register_priority("stop", run_once)
        gateway.agent_loop.run_once = run_once
        gateway.register_channel(channel)
        await gateway.start()
        gateway._delta_buffers["mock:c1"] = "earlier stream"
        flushing = asyncio.create_task(gateway._flush_delta("mock:c1"))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            await asyncio.wait_for(gateway.publish(InboundMessage(
                text="/stop", channel="mock", chat_id="c1",
            )), 1)
            assert stopped.is_set()
            assert not flushing.done()
            assert not release.is_set()
            assert channel.sent[-1].text == "stopped"
        finally:
            release.set()
            await flushing
            await gateway.stop()

    @pytest.mark.asyncio
    async def test_stop_bypasses_blocked_session_queue(self, gateway, mock_channel):
        from ggbot.command.router import CommandRouter

        started = asyncio.Event()
        release = asyncio.Event()
        stopped = asyncio.Event()

        async def run_once(inbound, reply):
            if inbound.text == "/stop":
                stopped.set()
                await reply(OutboundMessage(text="stopped"))
            else:
                started.set()
                await release.wait()

        gateway.agent_loop.command_router = CommandRouter()
        gateway.agent_loop.command_router.register_priority("stop", run_once)
        gateway.agent_loop.run_once = run_once
        gateway.register_channel(mock_channel)
        await gateway.start()
        try:
            await gateway.publish(InboundMessage(text="long work", channel="mock", chat_id="c1"))
            await asyncio.wait_for(started.wait(), timeout=1)
            await asyncio.wait_for(gateway.publish(InboundMessage(
                text="/stop", channel="mock", chat_id="c1",
            )), timeout=1)
            assert stopped.is_set()
            assert not release.is_set()
            assert mock_channel.sent[-1].text == "stopped"
            assert mock_channel.sent[-1].session_key == "mock:c1"
        finally:
            release.set()
            await gateway.stop()

    @pytest.mark.asyncio
    async def test_runs_agent_loop(self, gateway: Gateway, mock_channel: MockChannel):
        gateway.register_channel(mock_channel)
        await gateway.start()

        inbound = InboundMessage(text="hi", channel="mock", chat_id="c1")
        await gateway.publish(inbound)
        await asyncio.sleep(0.05)

        assert len(gateway.agent_loop.runs) == 1
        assert gateway.agent_loop.runs[0][0].text == "hi"

        await gateway.stop()

    @pytest.mark.asyncio
    async def test_replies_routed_to_channel(self, gateway: Gateway, mock_channel: MockChannel):
        gateway.register_channel(mock_channel)
        await gateway.start()

        inbound = InboundMessage(text="hi", channel="mock", chat_id="c1")
        await gateway.publish(inbound)
        await asyncio.sleep(0.05)

        assert len(mock_channel.sent) == 1
        assert mock_channel.sent[0].text == "done"
        await gateway.stop()


class TestDeltaMerging:
    def test_failed_delta_is_retained_and_retryable(
        self,
        gateway: Gateway,
    ):
        async def run() -> None:
            channel = FlakyDeltaChannel()
            gateway.register_channel(channel)
            gateway._delta_buffers["mock:c1"] = "retained text"

            await gateway._flush_delta("mock:c1")
            assert gateway._delta_buffers["mock:c1"] == "retained text"

            await gateway._flush_delta("mock:c1")
            assert "mock:c1" not in gateway._delta_buffers
            assert [message.text for message in channel.deltas] == ["retained text"]

        asyncio.run(run())

    def test_timer_flush_failure_is_retrieved_and_retained(
        self,
        gateway: Gateway,
    ):
        async def run() -> None:
            channel = FlakyDeltaChannel()
            gateway.register_channel(channel)
            await gateway._on_stream("buffer me", "mock:c1")
            await asyncio.sleep(0.1)

            assert gateway._delta_buffers["mock:c1"] == "buffer me"
            assert not gateway._delta_flush_tasks

        asyncio.run(run())

    def test_overlapping_flushes_preserve_delta_order(
        self,
        gateway: Gateway,
    ):
        async def run() -> None:
            channel = BlockingFlakyDeltaChannel()
            gateway.register_channel(channel)
            gateway._delta_buffers["mock:c1"] = "A"

            first = asyncio.create_task(gateway._flush_delta("mock:c1"))
            await channel.started.wait()
            gateway._delta_buffers["mock:c1"] = "B"
            second = asyncio.create_task(gateway._flush_delta("mock:c1"))

            channel.release.set()
            await asyncio.gather(first, second)

            assert "mock:c1" not in gateway._delta_buffers
            assert [message.text for message in channel.deltas] == ["AB"]

        asyncio.run(run())

    @pytest.mark.asyncio
    async def test_delta_buffered_and_flushed(self, gateway: Gateway, mock_channel: MockChannel):
        gateway.register_channel(mock_channel)
        await gateway.start()

        # Simulate streaming tokens
        await gateway._on_stream("Hel", "mock:c1")
        await gateway._on_stream("lo ", "mock:c1")
        await gateway._on_stream("world", "mock:c1")

        # Should not have sent yet (throttled)
        assert len(mock_channel.deltas) == 0

        # Wait for the throttle window
        await asyncio.sleep(0.1)
        assert len(mock_channel.deltas) == 1
        assert mock_channel.deltas[0].text == "Hello world"
        assert mock_channel.deltas[0].metadata.get("is_delta") is True

        await gateway.stop()

    @pytest.mark.asyncio
    async def test_continuous_delta_stream_flushes_periodically(
        self,
        gateway: Gateway,
        mock_channel: MockChannel,
    ):
        gateway.register_channel(mock_channel)
        await gateway.start()

        await gateway._on_stream("A", "mock:c1")
        await asyncio.sleep(0.06)
        await gateway._on_stream("B", "mock:c1")
        await asyncio.sleep(0.06)

        assert len(mock_channel.deltas) >= 2
        assert "".join(delta.text for delta in mock_channel.deltas) == "AB"

        await gateway.stop()

    @pytest.mark.asyncio
    async def test_delta_per_session(self, gateway: Gateway, mock_channel: MockChannel):
        gateway.register_channel(mock_channel)
        await gateway.start()

        await gateway._on_stream("A", "mock:c1")
        await gateway._on_stream("B", "mock:c2")

        await asyncio.sleep(0.1)
        assert len(mock_channel.deltas) == 2
        texts = {d.text for d in mock_channel.deltas}
        assert texts == {"A", "B"}

        await gateway.stop()

    @pytest.mark.asyncio
    async def test_flush_on_run_start(self, gateway: Gateway, mock_channel: MockChannel):
        gateway.register_channel(mock_channel)
        await gateway.start()

        gateway._delta_buffers["mock:c1"] = "previously buffered"
        # Publishing will trigger _flush_delta via _agent_runner
        inbound = InboundMessage(text="hi", channel="mock", chat_id="c1")
        await gateway.publish(inbound)
        await asyncio.sleep(0.05)

        # The buffered delta should have been flushed before the run
        assert any(d.text == "previously buffered" for d in mock_channel.deltas)

        await gateway.stop()
