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
        self._delta_flush_tasks: set[asyncio.Task[None]] = set()
        self._delta_flush_locks: dict[str, asyncio.Lock] = {}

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

        # Resume interrupted paper imports only after channels and tools are ready.
        batch_service = getattr(self, "_paper_batch_ingest_service", None)
        recover_batches = getattr(batch_service, "recover_pending", None)
        if callable(recover_batches):
            await recover_batches()

        # Start heartbeat
        self.heartbeat.start(
            self,
            cron_manager=self.cron_manager,
            session_manager=self.agent_loop.session_manager,
        )

        logger.info("Gateway started with %d channel(s)", len(self.channels))

    async def stop(self) -> None:
        """Stop all channels, heartbeat, MCP client, and the message bus."""
        for timer in self._delta_timers.values():
            timer.cancel()
        self._delta_timers.clear()
        if self._delta_flush_tasks:
            await asyncio.gather(*tuple(self._delta_flush_tasks), return_exceptions=True)

        # Flush all pending deltas
        for session_key in list(self._delta_buffers.keys()):
            await self._flush_delta(session_key)

        await self.heartbeat.stop()

        batch_service = getattr(self, "_paper_batch_ingest_service", None)
        shutdown_batches = getattr(batch_service, "shutdown", None)
        if callable(shutdown_batches):
            await shutdown_batches()

        for channel in self.channels.values():
            await channel.stop()

        # Stop MCP client after channels (so in-flight tool calls can finish)
        if self.mcp_client is not None:
            await self.mcp_client.stop()
            logger.info("MCP client stopped")

        await self.message_bus.stop()
        reflections = getattr(self.agent_loop, "reflections", None)
        if reflections is not None:
            await reflections.drain(cancel=True)
        logger.info("Gateway stopped")

    # ------------------------------------------------------------------
    # MessageBus integration
    # ------------------------------------------------------------------

    async def publish(self, inbound: InboundMessage) -> bool:
        """Publish an inbound message to the bus."""
        background_runs = getattr(self, "_background_run_manager", None)
        prepare = getattr(background_runs, "prepare_message", None)
        if callable(prepare):
            inbound = prepare(inbound)
            if inbound is None:
                logger.info("Suppressed duplicate durable background delivery")
                return False
        command_router = getattr(self.agent_loop, "command_router", None)
        if command_router is not None and command_router.is_priority(inbound.text):
            await self.message_bus.dispatch_priority(inbound)
            return True
        admitted = await self.message_bus.publish(inbound)
        if (admitted is False and inbound.metadata.get("background_execution_id")
                and callable(getattr(background_runs, "delivery_rejected", None))):
            background_runs.delivery_rejected(inbound, "Message bus is busy or stopped")
        return admitted is not False

    async def notify_session(
        self,
        session_key: str,
        text: str,
        *,
        channel_name: str = "",
        metadata: dict[str, Any] | None = None,
        event_id: str = "",
    ) -> bool:
        """Persist and deliver a background event to its originating session."""
        append_message = getattr(self.agent_loop, "append_background_message", None)
        if not callable(append_message):
            logger.warning(
                "Cannot persist background notification for %s: unsupported agent loop",
                session_key,
            )
            return False
        persisted = await append_message(
            session_key,
            text,
            metadata=metadata,
            event_id=event_id,
        )
        if not persisted:
            logger.warning(
                "Cannot persist background notification for missing session %s",
                session_key,
            )
            return False

        derived_channel, separator, derived_chat_id = session_key.partition(":")
        target_channel_name = channel_name or derived_channel
        chat_id = derived_chat_id if separator else session_key
        channel = self.channels.get(target_channel_name)
        if channel is None:
            logger.info(
                "Background notification for %s persisted without live channel delivery",
                session_key,
            )
            return True
        try:
            await channel.send(
                OutboundMessage(
                    text=text,
                    message_type=OutboundMessageType.TEXT,
                    session_key=session_key,
                    channel=target_channel_name,
                    chat_id=chat_id,
                    metadata=dict(metadata or {}),
                )
            )
        except Exception:
            # The durable session message remains available after reconnect.
            logger.exception(
                "Live background notification delivery failed for %s",
                session_key,
            )
        return True

    async def _agent_runner(
        self,
        inbound: InboundMessage,
        reply: ChannelCallback,
    ) -> None:
        """Adapter between MessageBus and AgentLoop."""
        command_router = getattr(self.agent_loop, "command_router", None)
        if command_router is not None and command_router.is_priority(inbound.text):
            # Control requests must reach the loop even when an earlier stream
            # delivery is blocked. Existing flush tasks own their own cleanup.
            await self.agent_loop.run_once(inbound, reply)
            return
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
            self._start_delta_flush,
            session_key,
        )

    def _start_delta_flush(self, session_key: str) -> None:
        """Run a timer-triggered flush and always retrieve its result."""
        task = asyncio.create_task(
            self._flush_delta(session_key),
            name=f"delta-flush:{session_key}",
        )
        self._delta_flush_tasks.add(task)
        task.add_done_callback(self._finish_delta_flush)

    def _finish_delta_flush(self, task: asyncio.Task[None]) -> None:
        self._delta_flush_tasks.discard(task)
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Unexpected delta flush task failure")

    async def _flush_delta(self, session_key: str) -> None:
        """Send accumulated delta text to the appropriate channel."""
        lock = self._delta_flush_locks.setdefault(session_key, asyncio.Lock())
        async with lock:
            await self._flush_delta_locked(session_key)

    async def _flush_delta_locked(self, session_key: str) -> None:
        """Flush one session while preserving delta order across retries."""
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
        try:
            await channel.send_delta(msg)
        except asyncio.CancelledError:
            self._restore_delta(session_key, text)
            raise
        except Exception:
            self._restore_delta(session_key, text)
            logger.exception(
                "Delta delivery failed for %s; buffered text retained",
                session_key,
            )

    def _restore_delta(self, session_key: str, text: str) -> None:
        """Put an undelivered chunk back before newer buffered text."""
        self._delta_buffers[session_key] = text + self._delta_buffers.get(
            session_key,
            "",
        )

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
