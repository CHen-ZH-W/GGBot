"""Tests for ggbot.channels.cli_channel"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from ggbot.bus.events import InboundMessage, OutboundMessage, OutboundMessageType
from ggbot.channels.base import GatewayProtocol
from ggbot.channels.cli_channel import CLIChannel


class MockGateway(GatewayProtocol):
    """Mock gateway for CLI tests."""

    def __init__(self) -> None:
        self.published: list[InboundMessage] = []

    async def publish(self, inbound: InboundMessage) -> None:
        self.published.append(inbound)

    def is_authorized(self, channel: str, sender_id: str) -> bool:
        return True

    def request_pairing(
        self, channel: str, sender_id: str, metadata: dict[str, Any]
    ) -> None:
        pass


def make_mock_gateway() -> MockGateway:
    return MockGateway()


@pytest.fixture
def cli() -> CLIChannel:
    return CLIChannel()


@pytest.fixture
def mock_gw() -> MockGateway:
    return MockGateway()


class TestSend:
    @pytest.mark.asyncio
    async def test_send_text(self, cli: CLIChannel, capsys):
        await cli.start(make_mock_gateway())
        await cli.send(OutboundMessage(text="hello", message_type=OutboundMessageType.TEXT))
        captured = capsys.readouterr()
        assert captured.out.strip() == "hello"

    @pytest.mark.asyncio
    async def test_send_error_prefix(self, cli: CLIChannel, capsys):
        await cli.start(make_mock_gateway())
        await cli.send(OutboundMessage(text="oops", message_type=OutboundMessageType.ERROR))
        captured = capsys.readouterr()
        assert captured.out.strip() == "[ERROR] oops"

    @pytest.mark.asyncio
    async def test_send_system_prefix(self, cli: CLIChannel, capsys):
        await cli.start(make_mock_gateway())
        await cli.send(OutboundMessage(text="sys", message_type=OutboundMessageType.SYSTEM))
        captured = capsys.readouterr()
        assert captured.out.strip() == "[SYSTEM] sys"

    @pytest.mark.asyncio
    async def test_send_delta_no_newline(self, cli: CLIChannel, capsys):
        await cli.start(make_mock_gateway())
        await cli.send_delta(OutboundMessage(text="tok"))
        captured = capsys.readouterr()
        assert captured.out == "tok"


class TestLifecycle:
    @pytest.mark.asyncio
    async def test_start_stop(self, cli: CLIChannel, mock_gw: MockGateway):
        await cli.start(mock_gw)
        assert cli._running
        assert cli._gateway is mock_gw
        await cli.stop()
        assert not cli._running


class TestRunSingle:
    @pytest.mark.asyncio
    async def test_run_single_publishes(self, cli: CLIChannel, mock_gw: MockGateway):
        await cli.start(mock_gw)
        await cli.run_single("hello world")
        await asyncio.sleep(0.05)
        assert len(mock_gw.published) == 1
        assert mock_gw.published[0].text == "hello world"
        assert mock_gw.published[0].channel == "cli"
        assert mock_gw.published[0].user_id == "cli_user"

    @pytest.mark.asyncio
    async def test_run_single_custom_chat_id(self, cli: CLIChannel, mock_gw: MockGateway):
        await cli.start(mock_gw)
        await cli.run_single("hi", chat_id="my-chat")
        await asyncio.sleep(0.05)
        assert mock_gw.published[0].chat_id == "my-chat"


class TestConfig:
    def test_default_config(self):
        assert CLIChannel.default_config() == {"color": True}

    def test_name(self):
        assert CLIChannel.name == "cli"
