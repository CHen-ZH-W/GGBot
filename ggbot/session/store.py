"""MemoryStore — atomic JSONL persistence for sessions.

Format::

    {"_type":"metadata", "session_key":"...", ...}
    {"role":"user", "content":"hi", ...}
    {"role":"assistant", "content":"hello", ...}

Each session is stored in ``workspace/sessions/{safe_key}.jsonl``.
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


def _safe_key(session_key: str) -> str:
    """Make a session key safe for use as a file name."""
    # Replace filesystem-dangerous characters
    safe = re.sub(r'[\\/:*?"<>|]', "_", session_key)
    # Limit length
    if len(safe) > 200:
        import hashlib

        safe = safe[:150] + "_" + hashlib.sha256(safe.encode()).hexdigest()[:16]
    return safe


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
        self.archive_dir = self.base_dir / "archive"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------

    def _session_path(self, session_key: str) -> Path:
        return self.sessions_dir / f"{_safe_key(session_key)}.jsonl"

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

        logger.debug("Saved session %s (%d messages)", session.session_key, len(session.messages))
        return path

    def load(self, session_key: str) -> Session | None:
        """Load a session from disk.

        Returns *None* if the file does not exist.
        """
        path = self._session_path(session_key)
        if not path.exists():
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
        path = self._session_path(session_key)
        if not path.exists():
            return None

        session = self._load_from_path(path, session_key)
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
        dir_path = self.archive_dir / _safe_key(session.session_key)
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
        keys: list[str] = []
        for p in self.sessions_dir.glob("*.jsonl"):
            # Best-effort: read first line to get real session_key
            try:
                with open(p, encoding="utf-8") as f:
                    first = f.readline()
                meta = json.loads(first)
                keys.append(meta.get("session_key", p.stem))
            except Exception:
                keys.append(p.stem)
        return keys

    def delete(self, session_key: str) -> bool:
        """Delete a session file. Returns True if it existed."""
        path = self._session_path(session_key)
        if path.exists():
            path.unlink()
            return True
        return False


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
