"""BaseChannel — abstract base class for all ggbot channels.

A channel is an entry point that connects the agent to an external platform
(CLI, Slack, Telegram, WebSocket, etc.).  It is responsible for:

1. Listening to the platform and receiving messages.
2. Converting platform-native events into ``InboundMessage``.
3. Sending ``OutboundMessage`` (and optional stream deltas) back.

A channel **must not** contain agent logic or call the LLM directly.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

from ggbot.bus.events import InboundMessage, OutboundMessage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol for the gateway reference (avoids circular imports)
# ---------------------------------------------------------------------------


@runtime_checkable
class GatewayProtocol(Protocol):
    """Minimal interface a channel needs from its gateway."""

    async def publish(self, inbound: InboundMessage) -> None: ...

    def is_authorized(self, channel: str, sender_id: str) -> bool: ...

    def request_pairing(
        self, channel: str, sender_id: str, metadata: dict[str, Any]
    ) -> None: ...


# ---------------------------------------------------------------------------
# BaseChannel
# ---------------------------------------------------------------------------


class BaseChannel(ABC):
    """Abstract base class for a ggbot chat channel plugin.

    Subclasses must set ``name`` to a platform-unique lowercase identifier.
    """

    name: str = ""  # override in subclass

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not cls.name:
            raise ValueError(
                f"Channel subclass {cls.__name__} must define a non-empty 'name'"
            )

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self._gateway: GatewayProtocol | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @abstractmethod
    async def start(self, gateway: GatewayProtocol) -> None:
        """Connect to the platform and start listening.

        *gateway* is the parent ``Gateway`` instance that handles routing
        and authorization.
        """
        self._gateway = gateway

    @abstractmethod
    async def stop(self) -> None:
        """Disconnect from the platform and clean up."""

    # ------------------------------------------------------------------
    # Sending
    # ------------------------------------------------------------------

    @abstractmethod
    async def send(self, message: OutboundMessage) -> None:
        """Send a complete outbound message to the platform."""

    async def send_delta(self, message: OutboundMessage) -> None:
        """Send a stream delta (partial update) to the platform.

        The default implementation delegates to ``send()``.  Platforms that
        support true streaming (e.g. Slack block-kit updates, WebSocket)
        should override this.
        """
        await self.send(message)

    # ------------------------------------------------------------------
    # Receiving
    # ------------------------------------------------------------------

    def _handle_message(
        self,
        sender_id: str,
        chat_id: str,
        content: str,
        *,
        media: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Called by the subclass when a new message arrives from the platform.

        This method checks authorization, constructs an ``InboundMessage``,
        and forwards it to the gateway.
        """
        if self._gateway is None:
            logger.warning("Channel %r received message before start()", self.name)
            return

        # Authorization check
        if not self._gateway.is_authorized(self.name, sender_id):
            logger.info(
                "Unauthorized sender %r on channel %r, requesting pairing",
                sender_id,
                self.name,
            )
            self._gateway.request_pairing(
                self.name,
                sender_id,
                metadata or {},
            )
            return

        inbound = InboundMessage(
            text=content,
            channel=self.name,
            chat_id=chat_id,
            user_id=sender_id,
            metadata={
                "media": media or [],
                **(metadata or {}),
            },
        )
        # Use asyncio.create_task so the channel listener isn't blocked
        import asyncio

        asyncio.create_task(self._gateway.publish(inbound))

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        """Return default configuration for this channel."""
        return {}
