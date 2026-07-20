"""Tests for ggbot.channels.base"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from ggbot.bus.events import InboundMessage, OutboundMessage
from ggbot.channels.base import BaseChannel, GatewayProtocol

# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------

class MockGateway(GatewayProtocol):
    """A mock gateway for testing channels."""

    def __init__(self) -> None:
        self.published: list[InboundMessage] = []
        self.pairing_requests: list[tuple[str, str, dict]] = []
        self._authorized: dict[str, set[str]] = {}

    async def publish(self, inbound: InboundMessage) -> None:
        self.published.append(inbound)

    def is_authorized(self, channel: str, sender_id: str) -> bool:
        return sender_id in self._authorized.get(channel, set())

    def authorize(self, channel: str, sender_id: str) -> None:
        self._authorized.setdefault(channel, set()).add(sender_id)

    def request_pairing(
        self, channel: str, sender_id: str, metadata: dict[str, Any]
    ) -> None:
        self.pairing_requests.append((channel, sender_id, metadata))


class TestChannel(BaseChannel):
    """Concrete channel for testing."""

    name = "test"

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


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBaseChannel:
    def test_name_required(self):
        with pytest.raises(ValueError, match="name"):
            class BadChannel(BaseChannel):
                pass

    def test_default_config(self):
        assert TestChannel.default_config() == {}

    def test_start_saves_gateway(self):
        gw = MockGateway()
        ch = TestChannel()
        asyncio.run(ch.start(gw))
        assert ch._gateway is gw
        assert ch._started

    def test_stop(self):
        gw = MockGateway()
        ch = TestChannel()
        asyncio.run(ch.start(gw))
        asyncio.run(ch.stop())
        assert not ch._started

    def test_send_delta_default_delegates_to_send(self):
        """BaseChannel.send_delta default impl calls send()."""

        class SimpleChannel(BaseChannel):
            name = "simple"

            async def start(self, gateway: GatewayProtocol) -> None:
                await super().start(gateway)

            async def stop(self) -> None:
                pass

            async def send(self, message: OutboundMessage) -> None:
                self.sent.append(message)

        ch = SimpleChannel()
        ch.sent = []
        msg = OutboundMessage(text="hi")
        asyncio.run(ch.send_delta(msg))
        assert ch.sent == [msg]


class TestHandleMessage:
    def test_unauthorized_triggers_pairing(self):
        gw = MockGateway()
        ch = TestChannel()
        asyncio.run(ch.start(gw))

        ch._handle_message("user1", "chat1", "hello")
        # Give async tasks a tick
        asyncio.run(asyncio.sleep(0.01))

        assert len(gw.pairing_requests) == 1
        assert gw.pairing_requests[0] == ("test", "user1", {})
        assert len(gw.published) == 0

    def test_authorized_publishes(self):
        gw = MockGateway()
        gw.authorize("test", "user1")
        ch = TestChannel()

        async def _run():
            await ch.start(gw)
            ch._handle_message("user1", "chat1", "hello", metadata={"foo": "bar"})
            await asyncio.sleep(0.01)

        asyncio.run(_run())

        assert len(gw.published) == 1
        assert gw.published[0].text == "hello"
        assert gw.published[0].channel == "test"
        assert gw.published[0].chat_id == "chat1"
        assert gw.published[0].user_id == "user1"
        assert gw.published[0].metadata["foo"] == "bar"

    def test_media_passed_through(self):
        gw = MockGateway()
        gw.authorize("test", "user1")
        ch = TestChannel()

        async def _run():
            await ch.start(gw)
            ch._handle_message(
                "user1", "chat1", "pic", media=[{"type": "image", "url": "http://x"}]
            )
            await asyncio.sleep(0.01)

        asyncio.run(_run())

        assert gw.published[0].metadata["media"] == [{"type": "image", "url": "http://x"}]

    def test_before_start_warns(self, caplog):
        ch = TestChannel()
        with caplog.at_level("WARNING"):
            ch._handle_message("u", "c", "hello")
        assert "before start" in caplog.text.lower()
