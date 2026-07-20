"""Gateway — manages channels, authorization, and outbound delta merging.

The Gateway sits between the ``MessageBus`` and the outside world.  It:

1. Owns one or more ``BaseChannel`` instances.
2. Acts as the ``agent_runner`` for the ``MessageBus``.
3. Buffers stream deltas per session and flushes them on a debounce timer.
4. Maintains a pairing / authorization registry per channel.
5. Optionally manages an ``MCPClient`` lifecycle for external tool servers.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from ggbot.agent.loop import AgentLoop
from ggbot.bus.events import InboundMessage, OutboundMessage, OutboundMessageType
from ggbot.bus.queue import ChannelCallback, MessageBus
from ggbot.channels.base import BaseChannel
from ggbot.cron import CronManager
from ggbot.heartbeat import Heartbeat

logger = logging.getLogger(__name__)


class Gateway:
    """Central coordinator for channels and the agent loop."""

    def __init__(
        self,
        agent_loop: AgentLoop,
        message_bus: MessageBus,
        *,
        delta_debounce_ms: float = 100.0,
        heartbeat_interval_sec: float = 60.0,
        mcp_client: Any | None = None,
    ) -> None:
        self.agent_loop = agent_loop
        self.message_bus = message_bus
        self.delta_debounce_ms = delta_debounce_ms
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.mcp_client = mcp_client

        self.channels: dict[str, BaseChannel] = {}

        # Authorization: channel_name -> set(sender_id)
        self.authorized_senders: dict[str, set[str]] = {}

        # Pending pairing requests: channel_name -> list[dict]
        self.pending_pairing: dict[str, list[dict[str, Any]]] = {}

        # Delta merging: session_key -> accumulated text
        self._delta_buffers: dict[str, str] = {}
        self._delta_timers: dict[str, asyncio.TimerHandle] = {}

        # Cron + Heartbeat
        self.cron_manager = CronManager(agent_loop.config.workspace_path)
        self.heartbeat = Heartbeat(interval_sec=heartbeat_interval_sec)

    # ------------------------------------------------------------------
    # Channel management
    # ------------------------------------------------------------------

    def register_channel(self, channel: BaseChannel) -> None:
        """Register a channel."""
        if not channel.name:
            raise ValueError("Channel must have a name")
        self.channels[channel.name] = channel
        logger.info("Registered channel %r", channel.name)

    async def start(self) -> None:
        """Start the gateway, message bus, heartbeat, and all channels."""
        # Wire agent loop → message bus
        self.message_bus.agent_runner = self._agent_runner

        # Register channel callbacks on the bus
        for name, channel in self.channels.items():
            self.message_bus.register_channel(name, channel.send)
            await channel.start(self)

        await self.message_bus.start()

        # Register stream callback on agent loop (backward-compatible)
        self.agent_loop.register_callbacks(on_stream=self._on_stream)

        # Start MCP client and register tools (before heartbeat to allow
        # cron-triggered agent runs to access MCP tools).
        if self.mcp_client is not None:
            try:
                await self.mcp_client.start()
                mcp_tools = self.mcp_client.get_tools()
                self.agent_loop.tool_registry.register_many(mcp_tools)
                logger.info("MCP client started with %d tool(s)", len(mcp_tools))
            except Exception:
                logger.exception("Failed to start MCP client; continuing without MCP tools")

        # Start heartbeat
        self.heartbeat.start(
            self,
            cron_manager=self.cron_manager,
            session_manager=self.agent_loop.session_manager,
        )

        logger.info("Gateway started with %d channel(s)", len(self.channels))

    async def stop(self) -> None:
        """Stop all channels, heartbeat, MCP client, and the message bus."""
        # Flush all pending deltas
        for session_key in list(self._delta_buffers.keys()):
            await self._flush_delta(session_key)

        await self.heartbeat.stop()

        for channel in self.channels.values():
            await channel.stop()

        # Stop MCP client after channels (so in-flight tool calls can finish)
        if self.mcp_client is not None:
            await self.mcp_client.stop()
            logger.info("MCP client stopped")

        await self.message_bus.stop()
        logger.info("Gateway stopped")

    # ------------------------------------------------------------------
    # MessageBus integration
    # ------------------------------------------------------------------

    async def publish(self, inbound: InboundMessage) -> None:
        """Publish an inbound message to the bus."""
        await self.message_bus.publish(inbound)

    async def _agent_runner(
        self,
        inbound: InboundMessage,
        reply: ChannelCallback,
    ) -> None:
        """Adapter between MessageBus and AgentLoop."""
        session_key = inbound.derive_session_key()
        # Flush any stale delta for this session before starting
        await self._flush_delta(session_key)

        try:
            await self.agent_loop.run_once(inbound, reply)
        finally:
            # Flush remaining delta after run completes
            await self._flush_delta(session_key)

    # ------------------------------------------------------------------
    # Stream delta merging
    # ------------------------------------------------------------------

    async def _on_stream(self, text: str, session_key: str = "") -> None:
        """Callback registered with AgentLoop for streaming tokens."""
        if not session_key:
            return

        self._delta_buffers[session_key] = self._delta_buffers.get(session_key, "") + text

        # Throttle flushes instead of debouncing them. Debounce waits for a
        # pause in token arrival, which makes fast model output appear as one
        # delayed jump in the WebUI.
        if session_key in self._delta_timers:
            return

        loop = asyncio.get_event_loop()
        self._delta_timers[session_key] = loop.call_later(
            self.delta_debounce_ms / 1000.0,
            lambda sk=session_key: asyncio.create_task(self._flush_delta(sk)),
        )

    async def _flush_delta(self, session_key: str) -> None:
        """Send accumulated delta text to the appropriate channel."""
        if session_key not in self._delta_buffers:
            return

        text = self._delta_buffers.pop(session_key)
        self._delta_timers.pop(session_key, None)

        if not text:
            return

        channel_name, _, chat_id = session_key.partition(":")
        channel = self.channels.get(channel_name)
        if channel is None:
            logger.warning("No channel %r for delta flush", channel_name)
            return

        msg = OutboundMessage(
            text=text,
            message_type=OutboundMessageType.TEXT,
            session_key=session_key,
            channel=channel_name,
            chat_id=chat_id,
            metadata={"is_delta": True},
        )
        await channel.send_delta(msg)

    # ------------------------------------------------------------------
    # Authorization / Pairing
    # ------------------------------------------------------------------

    def is_authorized(self, channel: str, sender_id: str) -> bool:
        """Check if a sender is authorized on a channel.

        The ``cli`` channel is always authorized.
        """
        if channel == "cli":
            return True
        return sender_id in self.authorized_senders.get(channel, set())

    def request_pairing(
        self,
        channel: str,
        sender_id: str,
        metadata: dict[str, Any],
    ) -> None:
        """Record a pairing request from an unauthorized sender."""
        logger.info("Pairing requested: channel=%s sender=%s", channel, sender_id)
        self.pending_pairing.setdefault(channel, []).append(
            {
                "sender_id": sender_id,
                "metadata": metadata,
                "requested_at": time.time(),
            }
        )

    def authorize(self, channel: str, sender_id: str) -> bool:
        """Authorize a sender on a channel."""
        self.authorized_senders.setdefault(channel, set()).add(sender_id)
        # Remove from pending
        pending = self.pending_pairing.get(channel, [])
        self.pending_pairing[channel] = [
            p for p in pending if p["sender_id"] != sender_id
        ]
        logger.info("Authorized %s on %s", sender_id, channel)
        return True

    def revoke(self, channel: str, sender_id: str) -> bool:
        """Revoke authorization for a sender."""
        revoked = self.authorized_senders.get(channel, set()).discard(sender_id)
        _ = revoked  # discard returns None; we just want the side effect
        logger.info("Revoked %s on %s", sender_id, channel)
        return True

    def list_pending_pairing(self, channel: str | None = None) -> list[dict[str, Any]]:
        """List pending pairing requests."""
        if channel is not None:
            return [
                {"channel": channel, **p}
                for p in self.pending_pairing.get(channel, [])
            ]
        result: list[dict[str, Any]] = []
        for ch, requests in self.pending_pairing.items():
            for req in requests:
                result.append({"channel": ch, **req})
        return result

    def list_authorized(self, channel: str | None = None) -> dict[str, list[str]]:
        """Return authorized senders per channel."""
        if channel is not None:
            return {channel: list(self.authorized_senders.get(channel, set()))}
        return {
            ch: list(senders)
            for ch, senders in self.authorized_senders.items()
        }
