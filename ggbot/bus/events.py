"""Unified message protocol for ggbot.

All external channels (CLI, API, WebSocket, chat platforms) convert their
native events into InboundMessage. All agent outputs are converted into
OutboundMessage before being routed back to the originating channel.

This module contains NO platform SDK logic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MessageRole(Enum):
    """Roles in a conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class OutboundMessageType(Enum):
    """Types of outbound messages."""

    TEXT = "text"
    TOOL_RESULT = "tool_result"
    ERROR = "error"
    SYSTEM = "system"
    TYPING = "typing"


# ---------------------------------------------------------------------------
# InboundMessage — input from any channel
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InboundMessage:
    """A message arriving from an external channel.

    Attributes:
        text: The raw text payload from the user.
        channel: Identifier for the source channel (e.g. "cli", "webui",
            "telegram", "slack", "feishu", "api").
        chat_id: Channel-specific conversation identifier.  For CLI this can
            be the TTY name; for chat platforms it is the chat / thread id.
        session_key: Optional override for the session key.  When *None* the
            bus will derive it as ``"{channel}:{chat_id}"``.
        user_id: Optional user identifier supplied by the channel.
        message_id: Optional unique message id from the channel.
        timestamp: Unix timestamp (seconds with fractional part).
        metadata: Extra channel-specific data that the agent or tools may
            need (e.g. reply-to id, file attachments, web socket connection
            handle stored as a weak-ref, etc.).
    """

    text: str
    channel: str
    chat_id: str
    session_key: str | None = None
    user_id: str | None = None
    message_id: str | None = None
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def derive_session_key(self) -> str:
        """Return the canonical session key for this message."""
        if self.session_key is not None:
            return self.session_key
        return f"{self.channel}:{self.chat_id}"


# ---------------------------------------------------------------------------
# OutboundMessage — output back to a channel
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OutboundMessage:
    """A message produced by the agent destined for a channel.

    Attributes:
        text: Text payload to display to the user.
        message_type: Semantic type of the message.
        session_key: The session this message belongs to.
        channel: Target channel identifier (copied from the inbound message).
        chat_id: Target chat / thread id (copied from the inbound message).
        reply_to: Optional id of the inbound message this replies to.
        timestamp: Unix timestamp.
        metadata: Channel-specific routing hints (e.g. keyboard markup,
            webhook url, stream flag, etc.).
    """

    text: str
    message_type: OutboundMessageType = OutboundMessageType.TEXT
    session_key: str = ""
    channel: str = ""
    chat_id: str = ""
    reply_to: str | None = None
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_inbound(
        cls,
        inbound: InboundMessage,
        text: str,
        message_type: OutboundMessageType = OutboundMessageType.TEXT,
        metadata: dict[str, Any] | None = None,
    ) -> OutboundMessage:
        """Convenience factory that copies routing fields from an inbound msg."""
        return cls(
            text=text,
            message_type=message_type,
            session_key=inbound.derive_session_key(),
            channel=inbound.channel,
            chat_id=inbound.chat_id,
            reply_to=inbound.message_id,
            metadata=metadata or {},
        )


# ---------------------------------------------------------------------------
# Internal message types used inside the agent
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Attachment:
    """A multimodal attachment (image, etc.) for a message."""

    type: str  # e.g. "image_url"
    url: str   # data URL or http URL


@dataclass(frozen=True, slots=True)
class AgentMessage:
    """A single turn inside the agent's context window.

    This is intentionally kept simple (role + content) so that it can be
    serialised into any provider format without carrying provider-specific
    baggage.
    """

    role: MessageRole
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None  # tool name when role == TOOL
    attachments: list[Attachment] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Provider reasoning is normally private, but some thinking-mode APIs
    # require it to be replayed after an assistant tool call.  Keep it on the
    # internal message so the provider can satisfy that wire contract without
    # exposing it as user-visible content.  This field stays last to preserve
    # compatibility with callers using the older positional constructor.
    reasoning: str | None = None


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool call request produced by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Result of executing a tool call."""

    tool_call_id: str
    name: str
    output: str
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class ChatResponse:
    """Normalised response returned by any LLMProvider."""

    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    # Some tool-enabled protocols require replay even on a text-only answer.
    replay_reasoning: bool = False
