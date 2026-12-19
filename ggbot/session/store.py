"""MemoryStore — atomic JSONL persistence for sessions.

Format::

    {"_type":"metadata", "session_key":"...", ...}
    {"role":"user", "content":"hi", ...}
    {"role":"assistant", "content":"hello", ...}

Each session is stored in ``workspace/sessions/v2/{safe_key}.jsonl``.
Legacy files are read only after their metadata proves the requested identity.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from ggbot.bus.events import AgentMessage, MessageRole, ToolCall
from ggbot.session.session import Session

logger = logging.getLogger(__name__)


def _legacy_safe_key(session_key: str) -> str:
    """Previous lossy encoding, used only for identity-checked migration."""
    # Replace filesystem-dangerous characters
    safe = re.sub(r'[\\/:*?"<>|]', "_", session_key)
    # Limit length
    if len(safe) > 200:
        import hashlib

        safe = safe[:150] + "_" + hashlib.sha256(safe.encode()).hexdigest()[:16]
    return safe


def _safe_key(session_key: str) -> str:
    """Stable bounded filename derived from the complete original identity."""
    import hashlib

    return "v2_" + hashlib.sha256(session_key.encode("utf-8")).hexdigest()


def _message_to_dict(msg: AgentMessage) -> dict[str, Any]:
    """Serialise an AgentMessage to a plain dict."""
    data: dict[str, Any] = {
        "role": msg.role.value,
        "content": msg.content,
    }
    if msg.reasoning:
        data["reasoning_content"] = msg.reasoning
    if msg.tool_calls:
        data["tool_calls"] = [
            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
            for tc in msg.tool_calls
        ]
    if msg.tool_call_id:
        data["tool_call_id"] = msg.tool_call_id
    if msg.name:
        data["name"] = msg.name
    if msg.attachments:
        data["attachments"] = [
            {"type": att.type, "url": att.url} for att in msg.attachments
        ]
    if msg.timestamp:
        data["timestamp"] = msg.timestamp
    if msg.metadata:
        data["metadata"] = msg.metadata
    return data


def _dict_to_message(data: dict[str, Any]) -> AgentMessage | None:
    """Deserialise a dict to an AgentMessage.

    Returns *None* if the dict is malformed.
    """
    try:
        role = MessageRole(data["role"])
        content = data.get("content", "")
        tool_calls = []
        for tc in data.get("tool_calls", []):
            tool_calls.append(
                ToolCall(
                    id=tc["id"],
                    name=tc["name"],
                    arguments=tc.get("arguments", {}),
                )
            )
        attachments = []
        for att in data.get("attachments", []):
            from ggbot.bus.events import Attachment

            attachments.append(Attachment(type=att["type"], url=att["url"]))
        return AgentMessage(
            role=role,
            content=content,
            reasoning=data.get("reasoning_content") or data.get("reasoning"),
            tool_calls=tool_calls,
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
            attachments=attachments,
            timestamp=data.get("timestamp", 0.0),
            metadata=data.get("metadata", {}),
        )
    except Exception as exc:
        logger.warning("Failed to parse message dict: %s", exc)
        return None


class MemoryStore:
    """Atomic JSONL store for conversation sessions."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.sessions_dir = self.base_dir / "sessions"
        self.versioned_sessions_dir = self.sessions_dir / "v2"
        self.archive_dir = self.base_dir / "archive"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.versioned_sessions_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------

    def _session_path(self, session_key: str) -> Path:
        return self.versioned_sessions_dir / f"{_safe_key(session_key)}.jsonl"

    def _archive_session_dir(self, session_key: str) -> Path:
        return self.archive_dir / "v2" / _safe_key(session_key)

    def _legacy_session_path(self, session_key: str) -> Path:
        return self.sessions_dir / f"{_legacy_safe_key(session_key)}.jsonl"

    @staticmethod
    def _stored_key(path: Path) -> str | None:
        try:
            with path.open(encoding="utf-8") as stream:
                metadata = json.loads(stream.readline())
            if isinstance(metadata, dict) and metadata.get("_type") == "metadata":
                key = metadata.get("session_key")
                return key if isinstance(key, str) else None
        except (OSError, ValueError):
            pass
        return None

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save(self, session: Session, *, fsync: bool = True) -> Path:
        """Persist *session* atomically using a temp file + ``os.replace``.

        Returns the path written.
        """
        path = self._session_path(session.session_key)
        tmp_path = path.with_suffix(".jsonl.tmp")

        lines: list[str] = []
        # Metadata line
        lines.append(json.dumps(session.to_metadata_dict(), ensure_ascii=False))
        # Message lines
        for msg in session.messages:
            lines.append(json.dumps(_message_to_dict(msg), ensure_ascii=False))

        # Atomic write
        tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if fsync:
            _fsync_path(tmp_path)
        os.replace(str(tmp_path), str(path))
        if fsync:
            _fsync_path(path)

        # Migrate only a legacy file whose metadata proves it belongs to this
        # key. A colliding legacy file must remain untouched for its owner.
        legacy_path = self._legacy_session_path(session.session_key)
        if legacy_path != path and self._stored_key(legacy_path) == session.session_key:
            legacy_path.unlink(missing_ok=True)

        logger.debug("Saved session %s (%d messages)", session.session_key, len(session.messages))
        return path

    def load(self, session_key: str) -> Session | None:
        """Load a session from disk.

        Returns *None* if the file does not exist.
        """
        path = self._session_path(session_key)
        if not path.exists():
            path = self._legacy_session_path(session_key)
            if self._stored_key(path) != session_key:
                return None
        return self._load_from_path(path, session_key)

    def _load_from_path(self, path: Path, session_key: str) -> Session | None:
        """Parse a JSONL file, repairing if necessary."""
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            logger.error("Cannot read session file %s: %s", path, exc)
            return None

        lines = text.splitlines()
        if not lines:
            logger.warning("Empty session file: %s", path)
            return None

        # Parse metadata
        try:
            meta = json.loads(lines[0])
            if meta.get("_type") != "metadata":
                logger.warning("Session file missing metadata header: %s", path)
                session = Session(session_key=session_key)
            else:
                if meta.get("session_key") != session_key:
                    logger.error("Session identity mismatch in %s; refusing to load", path)
                    return None
                session = Session.from_metadata_dict(meta)
        except json.JSONDecodeError as exc:
            logger.warning("Corrupt metadata in %s: %s", path, exc)
            session = Session(session_key=session_key)

        # Parse messages
        for i, line in enumerate(lines[1:], start=2):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                msg = _dict_to_message(data)
                if msg is not None:
                    session.messages.append(msg)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping corrupt line %d in %s: %s", i, path, exc)
                continue

        return session

    # ------------------------------------------------------------------
    # Repair
    # ------------------------------------------------------------------

    def repair(self, session_key: str) -> Session | None:
        """Attempt to repair a corrupted session file.

        Reads the existing file, drops unparseable lines, and rewrites it.
        """
        session = self.load(session_key)
        if session is None:
            return None

        # Rewrite clean file
        self.save(session)
        logger.info("Repaired session file for %s", session_key)
        return session

    # ------------------------------------------------------------------
    # Archive
    # ------------------------------------------------------------------

    def archive_raw(self, session: Session, suffix: str = "raw") -> Path:
        """Write the full session as a raw archive (no summarisation)."""
        dir_path = self._archive_session_dir(session.session_key)
        dir_path.mkdir(parents=True, exist_ok=True)
        import time

        # Nanosecond resolution prevents a heartbeat and an explicit /dream
        # from overwriting each other's safety archive within the same second.
        ts = str(time.time_ns())
        path = dir_path / f"{ts}_{suffix}.jsonl"

        lines: list[str] = []
        lines.append(json.dumps(session.to_metadata_dict(), ensure_ascii=False))
        for msg in session.messages:
            lines.append(json.dumps(_message_to_dict(msg), ensure_ascii=False))

        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Archived raw session %s to %s", session.session_key, path)
        return path

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def list_sessions(self) -> list[str]:
        """Return all session keys found on disk."""
        keys: set[str] = set()
        for p in (*self.sessions_dir.glob("*.jsonl"), *self.versioned_sessions_dir.glob("*.jsonl")):
            key = self._stored_key(p)
            if key is not None and p in (self._session_path(key), self._legacy_session_path(key)):
                keys.add(key)
        return sorted(keys)

    def delete(self, session_key: str) -> bool:
        """Delete a session file. Returns True if it existed."""
        deleted = False
        for path in (self._session_path(session_key), self._legacy_session_path(session_key)):
            if self._stored_key(path) == session_key:
                path.unlink(missing_ok=True)
                deleted = True
        return deleted


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fsync_path(path: Path) -> None:
    """Call fsync on a file to flush to storage."""
    try:
        with open(path, "rb") as f:
            os.fsync(f.fileno())
    except OSError:
        pass
