"""Session data model."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ggbot.bus.events import AgentMessage, MessageRole


@dataclass
class Session:
    """A conversation session.

    Attributes:
        session_key: Canonical identifier (e.g. "cli:tty1").
        channel: Source channel name.
        created_at: Unix timestamp when the session was created.
        updated_at: Unix timestamp of the last modification.
        metadata: Arbitrary session-level metadata (user goals, tags, etc.).
        messages: Conversation history.
    """

    session_key: str
    channel: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    messages: list[AgentMessage] = field(default_factory=list)

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return the metadata line for JSONL storage."""
        return {
            "_type": "metadata",
            "session_key": self.session_key,
            "channel": self.channel,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_metadata_dict(cls, data: dict[str, Any]) -> Session:
        """Reconstruct a Session from a metadata dict (messages are empty)."""
        return cls(
            session_key=data["session_key"],
            channel=data.get("channel", ""),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            metadata=data.get("metadata", {}),
            messages=[],
        )

    def context_messages(self) -> list[AgentMessage]:
        """Project an optional summary over the original, append-only history."""
        from ggbot.memory.context_budget import sanitize_tool_protocol

        checkpoint = self.metadata.get("history_checkpoint")
        offset = 0
        messages = []
        if isinstance(checkpoint, dict):
            covered = checkpoint.get("covered")
            summary = checkpoint.get("summary")
            if (type(covered) is int and 0 < covered <= len(self.messages)
                    and isinstance(summary, str) and summary.strip()):
                offset = covered
                messages.append(AgentMessage(
                    role=MessageRole.SYSTEM, content="## Earlier conversation\n" + summary,
                    metadata={"history_checkpoint": True},
                ))
        messages.extend(m for m in self.messages[offset:] if not m.metadata.get("_is_command"))
        return sanitize_tool_protocol(messages)

    def touch(self) -> None:
        """Bump ``updated_at`` to the current time."""
        self.updated_at = time.time()
