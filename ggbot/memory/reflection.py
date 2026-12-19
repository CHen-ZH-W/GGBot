"""Session-ordered research memory extraction outside the foreground turn."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from ggbot.session.manager import SessionManager
from ggbot.session.session import Session

logger = logging.getLogger(__name__)


class ReflectionQueue:
    """Store only references to completed turns. A restart resumes on next use."""

    def __init__(self, sessions: SessionManager) -> None:
        self.sessions = sessions
        self._jobs: dict[str, tuple[Session, asyncio.Task]] = {}

    @staticmethod
    def enqueue(session: Session, turn_ref: str) -> None:
        pending = session.metadata.setdefault("pending_reflections", [])
        if not any(item["turn_ref"] == turn_ref for item in pending):
            pending.append({"turn_ref": turn_ref, "through": len(session.messages)})

    def start(self, session: Session, sedimenter: Any) -> None:
        if sedimenter is None or not session.metadata.get("pending_reflections"):
            return
        key = session.session_key
        existing = self._jobs.get(key)
        if existing and not existing[1].done():
            if existing[0] is session:
                return
            existing[1].cancel()
        task = asyncio.create_task(self._consume(session, sedimenter), name=f"reflection:{key}")
        self._jobs[key] = session, task

        def finished(done: asyncio.Task) -> None:
            if key in self._jobs and self._jobs[key][1] is done:
                self._jobs.pop(key)
            if not done.cancelled() and (error := done.exception()):
                logger.error("Failed to persist memory progress for %s", key, exc_info=error)

        task.add_done_callback(finished)

    async def _consume(self, session: Session, sedimenter: Any) -> None:
        key = session.session_key
        while pending := session.metadata.get("pending_reflections"):
            job = pending[0]

            def current() -> bool:
                return (session.metadata.get("pending_reflections") is pending
                        and self.sessions.get(key) is session
                        and 0 < job["through"] <= len(session.messages))

            if not current():
                return
            try:
                result = await sedimenter.sediment(
                    session_key=key, turn_ref=job["turn_ref"],
                    messages=session.messages[:job["through"]],
                    previous_summary=str(session.metadata.get("session_summary", "")),
                    is_current=current,
                )
            except Exception:
                if not current():
                    return
                logger.exception("Research memory extraction failed for %s", key)
                job["failures"] = job.get("failures", 0) + 1
                if job["failures"] < 2:
                    self.sessions.save(session)
                    return
            else:
                if not current():
                    return
                if summary := str(getattr(result, "session_summary", "") or "").strip():
                    session.metadata["session_summary"] = summary
                    session.metadata["research_memory_last_turn_ref"] = job["turn_ref"]
            pending.pop(0)
            if not pending:
                session.metadata.pop("pending_reflections")
            self.sessions.save(session)

    def cancel(self, key: str) -> None:
        if existing := self._jobs.pop(key, None):
            existing[1].cancel()

    async def drain(self, *, cancel: bool = False) -> None:
        tasks = [task for _, task in self._jobs.values()]
        if cancel:
            for task in tasks:
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
