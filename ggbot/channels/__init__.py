"""Channels — entry points for external users."""

from ggbot.channels.base import BaseChannel, GatewayProtocol
from ggbot.channels.cli_channel import CLIChannel
from ggbot.channels.http_channel import HTTPChannel

__all__ = ["BaseChannel", "CLIChannel", "HTTPChannel", "GatewayProtocol"]
