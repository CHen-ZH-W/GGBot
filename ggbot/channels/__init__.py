"""Channels — entry points for external users."""

from ggbot.channels.base import BaseChannel, GatewayProtocol
from ggbot.channels.http_channel import HTTPChannel

__all__ = ["BaseChannel", "HTTPChannel", "GatewayProtocol"]
