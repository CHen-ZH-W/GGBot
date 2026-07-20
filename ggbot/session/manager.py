"""SessionManager — manages the lifecycle of conversation sessions.

Handles creation, loading, saving, and safe history retrieval with
orphaned-tool-result filtering.
"""

from __future__ import annotations

import logging
from typing import Any

from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.session.session import Session
from ggbot.session.store import MemoryStore

logger = logging.getLogger(__name__)


class SessionManager:
    """Manages sessions backed by a MemoryStore."""

    def __init__(self, store: MemoryStore, *, default_metadata: dict[str, Any] | None = None) -> None:
        self.store = store
        self._cache: dict[str, Session] = {}
        self.default_metadata = default_metadata or {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def create_or_load(self, session_key: str, channel: str = "") -> Session:
        """Return an existing session or create a new one."""
        if session_key in self._cache:
            return self._cache[session_key]

        loaded = self.store.load(session_key)
        if loaded is not None:
            self._cache[session_key] = loaded
            logger.info("Loaded session %s (%d messages)", session_key, len(loaded.messages))
            return loaded

        session = Session(session_key=session_key, channel=channel)
        # Inject default metadata (e.g., skills_summary)
        if self.default_metadata:
            for k, v in self.default_metadata.items():
                session.metadata.setdefault(k, v)
        self._cache[session_key] = session
        self.store.save(session)
        logger.info("Created new session %s", session_key)
        return session

    def save(self, session: Session, *, fsync: bool = True) -> None:
        """Persist a session immediately."""
        session.touch()
        self.store.save(session, fsync=fsync)
        self._cache[session.session_key] = session

    def get(self, session_key: str) -> Session | None:
        """Return a cached session, or load from disk."""
        if session_key in self._cache:
            return self._cache[session_key]
        return self.store.load(session_key)

    def close(self, session_key: str) -> bool:
        """Remove a session from the in-memory cache (does NOT delete disk)."""
        return self._cache.pop(session_key, None) is not None

    def delete(self, session_key: str) -> bool:
        """Delete a session from disk and cache."""
        self._cache.pop(session_key, None)
        return self.store.delete(session_key)

    # ------------------------------------------------------------------
    # History helpers
    # ------------------------------------------------------------------

    def append_message(self, session: Session, message: AgentMessage, *, auto_save: bool = True) -> None:
        """Append a message to a session and optionally save."""
        session.messages.append(message)
        if auto_save:
            self.save(session)

    def get_history(self, session: Session) -> list[AgentMessage]:
        """Return the conversation history cleaned for LLM consumption.

        Filters out:
        - Command interactions (messages tagged ``_is_command=True``).
        - Orphaned tool results (``role=tool`` before any assistant).
        """
        msgs = session.messages

        # 1. Strip leading orphaned tool results
        start = 0
        for i, msg in enumerate(msgs):
            if msg.role != MessageRole.TOOL:
                start = i
                break

        # 2. Filter out command-tagged messages
        filtered = [
            m for m in msgs[start:]
            if not m.metadata.get("_is_command", False)
        ]
        return filtered

    def list_active_sessions(self) -> list[dict[str, Any]]:
        """Return metadata for all sessions on disk."""
        result: list[dict[str, Any]] = []
        for key in self.store.list_sessions():
            session = self.store.load(key)
            if session:
                result.append({
                    "session_key": session.session_key,
                    "channel": session.channel,
                    "created_at": session.created_at,
                    "updated_at": session.updated_at,
                    "message_count": len(session.messages),
                })
        return result
