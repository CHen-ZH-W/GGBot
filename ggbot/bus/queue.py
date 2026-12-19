"""Asynchronous MessageBus for ggbot.

Decouples external channels from the agent core.  Channels enqueue
InboundMessage objects; the bus routes them to the correct agent session and
delivers OutboundMessage objects back to the originating channel via a
per-channel callback.

No platform SDK logic lives here.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any

from ggbot.bus.events import InboundMessage, OutboundMessage, OutboundMessageType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

ChannelCallback = Callable[[OutboundMessage], Awaitable[None]]
AgentRunner = Callable[[InboundMessage, ChannelCallback], Awaitable[None]]


# ---------------------------------------------------------------------------
# Session state kept inside the bus
# ---------------------------------------------------------------------------


@dataclass
class _SessionState:
    """Internal mutable state for an active session."""

    session_key: str
    channel: str
    queue: asyncio.Queue[InboundMessage] = field(default_factory=asyncio.Queue)
    task: asyncio.Task[None] | None = None
    busy: bool = False
    created_at: float = field(default_factory=time.monotonic)


# ---------------------------------------------------------------------------
# MessageBus
# ---------------------------------------------------------------------------


class MessageBus:
    """Routes messages between channels and agent sessions.

    Usage::

        bus = MessageBus(agent_runner=my_agent_runner)
        await bus.start()

        # From a channel
        await bus.publish(InboundMessage(text="hi", channel="cli", chat_id="tty1"))

        # Register a callback to receive outbound messages
        bus.register_channel("cli", my_cli_callback)

    When *publish* is called the bus:

    1. Derives ``session_key`` (default ``{channel}:{chat_id}``).
    2. Creates a new session + background task if the key does not exist.
    3. Puts the message onto that session's internal queue.
    4. The background task pulls messages and passes them to *agent_runner*.
    """

    def __init__(
        self,
        agent_runner: AgentRunner | None = None,
        max_concurrent_sessions: int = 100,
    ) -> None:
        self.agent_runner = agent_runner
        self.max_concurrent_sessions = max_concurrent_sessions

        # channel_id -> callback
        self._callbacks: dict[str, ChannelCallback] = {}

        # session_key -> _SessionState
        self._sessions: dict[str, _SessionState] = {}

        self._shutdown_event = asyncio.Event()
        self._shutdown = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the bus.  Currently a no-op (sessions are created lazily)."""
        logger.info("MessageBus started")

    async def stop(self) -> None:
        """Gracefully stop all sessions and clear state."""
        self._shutdown = True
        self._shutdown_event.set()

        # Cancel all session tasks
        for state in list(self._sessions.values()):
            if state.task is not None and not state.task.done():
                state.task.cancel()
                try:
                    await state.task
                except asyncio.CancelledError:
                    pass

        self._sessions.clear()
        logger.info("MessageBus stopped")

    # ------------------------------------------------------------------
    # Channel registration
    # ------------------------------------------------------------------

    def register_channel(self, channel: str, callback: ChannelCallback) -> None:
        """Register a callback for outbound messages to *channel*."""
        self._callbacks[channel] = callback
        logger.debug("Registered callback for channel %r", channel)

    def unregister_channel(self, channel: str) -> None:
        """Remove a channel callback."""
        self._callbacks.pop(channel, None)
        logger.debug("Unregistered callback for channel %r", channel)

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    async def publish(self, message: InboundMessage) -> bool:
        """Publish an inbound message to the appropriate session.

        Creates the session lazily if it does not yet exist.
        """
        if self._shutdown:
            logger.warning("Bus is shutdown, dropping message from %s", message.channel)
            return False

        session_key = message.derive_session_key()
        state = self._sessions.get(session_key)

        if state is None:
            # No await between checking idleness and withdrawing the worker.
            # asyncio.timeout keeps queue.get() in this task, so there is no
            # interval where a dequeued message is unaccounted for.
            if len(self._sessions) >= self.max_concurrent_sessions:
                idle = next((s for s in self._sessions.values()
                             if not s.busy and s.queue.empty()), None)
                if idle is not None:
                    self._sessions.pop(idle.session_key)
                    if idle.task is not None:
                        idle.task.cancel()
            if len(self._sessions) >= self.max_concurrent_sessions:
                logger.error("Max concurrent sessions reached, dropping %s", session_key)
                await self._send_to_channel(
                    OutboundMessage(
                        text="Session limit reached. Please try again later.",
                        message_type=OutboundMessageType.ERROR,
                        session_key=session_key,
                        channel=message.channel,
                        chat_id=message.chat_id,
                    )
                )
                return False

            state = _SessionState(
                session_key=session_key,
                channel=message.channel,
            )
            self._sessions[session_key] = state
            state.task = asyncio.create_task(
                self._session_worker(state),
                name=f"session:{session_key}",
            )
            logger.info("Created session %s", session_key)

        state.queue.put_nowait(message)
        logger.debug("Published message to %s (queue size=%d)", session_key, state.queue.qsize())
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def dispatch_priority(self, message: InboundMessage) -> None:
        """Dispatch a control command without waiting behind a session run.

        The caller must classify commands through the agent's command router;
        ordinary conversation messages must continue through ``publish``.
        """
        if self._shutdown or self.agent_runner is None:
            return

        async def reply(out: OutboundMessage) -> None:
            out = replace(
                out, session_key=out.session_key or message.derive_session_key(),
                channel=out.channel or message.channel,
                chat_id=out.chat_id or message.chat_id,
            )
            await self._send_to_channel(out)

        try:
            await self.agent_runner(message, reply)
        except Exception as exc:
            logger.exception("Priority command failed for %s", message.derive_session_key())
            await self._send_to_channel(OutboundMessage.from_inbound(
                message, text=f"Internal error: {exc}",
                message_type=OutboundMessageType.ERROR,
            ))

    async def _session_worker(self, state: _SessionState) -> None:
        """Background task: consume messages from a session queue."""
        logger.info("Session worker started for %s", state.session_key)
        try:
            while not self._shutdown:
                state.busy = False
                try:
                    async with asyncio.timeout(60):
                        message = await state.queue.get()
                except TimeoutError:
                    if state.queue.empty():
                        break
                    continue
                state.busy = True

                if self.agent_runner is None:
                    logger.warning("No agent_runner configured, echoing back")
                    await self._send_to_channel(
                        OutboundMessage.from_inbound(
                            message,
                            text=f"[echo] {message.text}",
                        )
                    )
                    continue

                # Create a bound callback that carries channel info
                async def callback(out: OutboundMessage) -> None:
                    # Ensure routing fields are filled even if the runner forgot
                    if not out.session_key:
                        out = OutboundMessage(
                            text=out.text,
                            message_type=out.message_type,
                            session_key=state.session_key,
                            channel=state.channel,
                            chat_id=message.chat_id,
                            reply_to=out.reply_to,
                            timestamp=out.timestamp,
                            metadata=out.metadata,
                        )
                    await self._send_to_channel(out)

                try:
                    await self.agent_runner(message, callback)
                except Exception as exc:
                    logger.exception("Agent runner failed for %s", state.session_key)
                    await self._send_to_channel(
                        OutboundMessage.from_inbound(
                            message,
                            text=f"Internal error: {exc}",
                            message_type=OutboundMessageType.ERROR,
                        )
                    )
        except asyncio.CancelledError:
            logger.info("Session worker cancelled for %s", state.session_key)
            raise
        finally:
            if self._sessions.get(state.session_key) is state:
                self._sessions.pop(state.session_key)
            logger.info("Session worker ended for %s", state.session_key)

    async def _send_to_channel(self, message: OutboundMessage) -> None:
        """Deliver an outbound message via the registered channel callback."""
        callback = self._callbacks.get(message.channel)
        if callback is None:
            logger.warning(
                "No callback registered for channel %r, dropping message",
                message.channel,
            )
            return
        try:
            if asyncio.iscoroutinefunction(callback):
                await callback(message)
            else:
                callback(message)
        except Exception:
            logger.exception("Channel callback failed for %s", message.channel)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return a snapshot of active sessions for /status commands."""
        return [
            {
                "session_key": s.session_key,
                "channel": s.channel,
                "queue_size": s.queue.qsize(),
                "created_at": s.created_at,
                "has_task": s.task is not None and not s.task.done(),
            }
            for s in self._sessions.values()
        ]

    async def close_session(self, session_key: str) -> bool:
        """Close a specific session.  Returns True if it existed."""
        state = self._sessions.pop(session_key, None)
        if state is None:
            return False
        if state.task is not None and not state.task.done():
            state.task.cancel()
            try:
                await state.task
            except asyncio.CancelledError:
                pass
        logger.info("Closed session %s", session_key)
        return True
