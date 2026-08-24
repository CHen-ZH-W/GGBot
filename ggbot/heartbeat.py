"""Heartbeat — periodic background checker for cron, goals, and dreams.

Runs as an asyncio task inside the Gateway.  On each tick it:

1. Checks cron jobs and executes any that are due.
2. Checks active goals and sends a gentle nudge if stale.
3. Triggers periodic memory consolidation (Dream) if configured.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from ggbot.bus.events import InboundMessage
from ggbot.cron import CronManager
from ggbot.session.goal import GoalManager

logger = logging.getLogger(__name__)


class Heartbeat:
    """Periodic background task runner."""

    def __init__(
        self,
        *,
        interval_sec: float = 60.0,
        goal_nudge_interval_sec: float = 300.0,
        dream_interval_sec: float = 3600.0,
    ) -> None:
        self.interval_sec = interval_sec
        self.goal_nudge_interval_sec = goal_nudge_interval_sec
        self.dream_interval_sec = dream_interval_sec

        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

        # Tracking for goal nudges: session_key -> last_nudge_time
        self._last_goal_nudge: dict[str, float] = {}
        self._last_dream: float = 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(
        self,
        gateway: Any,
        cron_manager: CronManager | None = None,
        session_manager: Any | None = None,
    ) -> None:
        """Start the background heartbeat task."""
        if self._task is not None and not self._task.done():
            logger.warning("Heartbeat already running")
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(
            self._loop(gateway, cron_manager, session_manager),
            name="heartbeat",
        )
        logger.info("Heartbeat started (interval=%.0fs)", self.interval_sec)

    async def stop(self) -> None:
        """Stop the background heartbeat task."""
        self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        logger.info("Heartbeat stopped")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def _loop(
        self,
        gateway: Any,
        cron_manager: CronManager | None,
        session_manager: Any | None,
    ) -> None:
        while not self._stop_event.is_set():
            try:
                await self._tick(gateway, cron_manager, session_manager)
            except Exception:
                logger.exception("Heartbeat tick failed")
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self.interval_sec
                )
            except TimeoutError:
                pass

    async def _tick(
        self,
        gateway: Any,
        cron_manager: CronManager | None,
        session_manager: Any | None,
    ) -> None:
        now = time.time()

        # 1. Cron jobs
        if cron_manager is not None:
            executed = await cron_manager.check_and_execute(gateway)
            if executed:
                logger.debug("Heartbeat executed %d cron job(s)", executed)

        # Durable research retries are independent from Cron delivery.  This
        # also replays attempts that were queued/running when the process died.
        background_runs = getattr(gateway, "_background_run_manager", None)
        retry_due = getattr(background_runs, "retry_due", None)
        if callable(retry_due):
            retried = await retry_due(gateway)
            if retried:
                logger.info("Heartbeat resumed %d durable background run(s)", retried)

        # 2. Goal nudges
        if session_manager is not None:
            await self._check_goals(gateway, session_manager, now)

        # 3. Dream (consolidation)
        if session_manager is not None:
            await self._check_dream(gateway, session_manager, now)

    # ------------------------------------------------------------------
    # Goal nudges
    # ------------------------------------------------------------------

    async def _check_goals(
        self,
        gateway: Any,
        session_manager: Any,
        now: float,
    ) -> None:
        """Send a gentle reminder to sessions with stale active goals."""
        for session_key, session in getattr(session_manager, "_cache", {}).items():
            goal = GoalManager.get_goal(session)
            if goal is None:
                continue
            last_nudge = self._last_goal_nudge.get(session_key, 0)
            if now - last_nudge < self.goal_nudge_interval_sec:
                continue
            self._last_goal_nudge[session_key] = now
            inbound = InboundMessage(
                text=f"[heartbeat] Active goal reminder: {goal}\n"
                     f"Checklist: {GoalManager.get_checklist(session) or '(none)'}\n"
                     f"Please update progress or mark complete.",
                channel=session.channel or "webui",
                chat_id=session_key.split(":", 1)[1] if ":" in session_key else session_key,
                metadata={"is_heartbeat": True, "goal_nudge": True},
            )
            try:
                await gateway.publish(inbound)
                logger.debug("Goal nudge sent to %s", session_key)
            except Exception:
                logger.exception("Goal nudge failed for %s", session_key)

    # ------------------------------------------------------------------
    # Dream
    # ------------------------------------------------------------------

    async def _check_dream(
        self,
        gateway: Any,
        session_manager: Any,
        now: float,
    ) -> None:
        """Trigger consolidation for sessions that need it."""
        if now - self._last_dream < self.dream_interval_sec:
            return
        self._last_dream = now

        consolidator = getattr(gateway, "agent_loop", None)
        if consolidator is not None:
            consolidator = getattr(consolidator, "consolidator", None)

        if consolidator is None:
            return

        for session_key, session in getattr(session_manager, "_cache", {}).items():
            try:
                await consolidator.consolidate_if_needed(session)
                logger.debug("Dream checked for %s", session_key)
            except Exception:
                logger.exception("Dream failed for %s", session_key)
