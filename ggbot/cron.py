"""CronManager — schedules and executes recurring tasks.

Jobs are persisted to ``{workspace}/cron/jobs.json`` so that they
survive restarts.  Each job contains a simple ``interval_seconds``
field (rather than a full cron expression) for simplicity and
reliability.

When a job fires, the manager constructs a synthetic
``InboundMessage`` (with ``role=system`` metadata) and publishes it
through the gateway so that the normal agent loop handles it.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ggbot.bus.events import InboundMessage

logger = logging.getLogger(__name__)


def _resolve_timezone(value: str) -> tzinfo:
    name = str(value or "UTC").strip()
    if name.lower() in {"local", "system"}:
        return datetime.now().astimezone().tzinfo or ZoneInfo("UTC")
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


def _parse_schedule_time(value: str) -> tuple[int, int]:
    try:
        hour, minute = (int(part) for part in str(value).split(":", 1))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError
        return hour, minute
    except (TypeError, ValueError):
        return 9, 0


class CronJob:
    """A single cron job."""

    def __init__(
        self,
        *,
        job_id: str = "",
        chat_id: str = "",
        channel: str = "webui",
        text: str = "",
        interval_seconds: int = 3600,
        enabled: bool = True,
        last_run: float = 0.0,
        next_run: float = 0.0,
        schedule_kind: str = "interval",
        schedule_time: str = "09:00",
        timezone: str = "UTC",
        weekday: int = 0,
        day_of_month: int = 1,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.job_id = job_id or f"cron-{uuid.uuid4().hex[:8]}"
        self.chat_id = chat_id
        self.channel = channel
        self.text = text
        self.interval_seconds = interval_seconds
        self.enabled = enabled
        self.last_run = last_run
        self.schedule_kind = schedule_kind
        self.schedule_time = schedule_time
        self.timezone = timezone
        self.weekday = weekday
        self.day_of_month = day_of_month
        self.metadata = dict(metadata or {})
        self.next_run = next_run or self._calculate_next_run()

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "chat_id": self.chat_id,
            "channel": self.channel,
            "text": self.text,
            "interval_seconds": self.interval_seconds,
            "enabled": self.enabled,
            "last_run": self.last_run,
            "next_run": self.next_run,
            "schedule_kind": self.schedule_kind,
            "schedule_time": self.schedule_time,
            "timezone": self.timezone,
            "weekday": self.weekday,
            "day_of_month": self.day_of_month,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CronJob:
        return cls(
            job_id=data.get("job_id", ""),
            chat_id=data.get("chat_id", ""),
            channel=data.get("channel", "webui"),
            text=data.get("text", ""),
            interval_seconds=data.get("interval_seconds", 3600),
            enabled=data.get("enabled", True),
            last_run=data.get("last_run", 0.0),
            next_run=data.get("next_run", 0.0),
            schedule_kind=data.get("schedule_kind", "interval"),
            schedule_time=data.get("schedule_time", "09:00"),
            timezone=data.get("timezone", "UTC"),
            weekday=data.get("weekday", 0),
            day_of_month=data.get("day_of_month", 1),
            metadata=data.get("metadata", {}) or {},
        )

    def is_due(self, now: float | None = None) -> bool:
        if not self.enabled:
            return False
        now = now or time.time()
        return now >= self.next_run

    def mark_run(self, now: float | None = None) -> None:
        now = now or time.time()
        self.last_run = now
        self.next_run = self._calculate_next_run(now)

    def _calculate_next_run(self, now: float | None = None) -> float:
        """Calculate the next interval or fixed calendar occurrence."""
        now = now or time.time()
        if self.schedule_kind == "interval":
            return now + self.interval_seconds
        tz = _resolve_timezone(self.timezone)
        current = datetime.fromtimestamp(now, tz)
        hour, minute = _parse_schedule_time(self.schedule_time)

        candidate = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if self.schedule_kind == "daily":
            if candidate <= current:
                candidate += timedelta(days=1)
            return candidate.timestamp()
        if self.schedule_kind == "weekly":
            days = (max(0, min(6, self.weekday)) - current.weekday()) % 7
            candidate += timedelta(days=days)
            if candidate <= current:
                candidate += timedelta(days=7)
            return candidate.timestamp()
        if self.schedule_kind == "monthly":
            day = max(1, min(28, self.day_of_month))
            candidate = candidate.replace(day=day)
            if candidate <= current:
                if candidate.month == 12:
                    candidate = candidate.replace(year=candidate.year + 1, month=1)
                else:
                    candidate = candidate.replace(month=candidate.month + 1)
            return candidate.timestamp()
        return now + self.interval_seconds

    def previous_scheduled_run(self, now: float | None = None) -> float:
        """Return the most recent fixed-calendar occurrence at or before now."""
        now = now or time.time()
        if self.schedule_kind == "interval":
            return 0.0
        tz = _resolve_timezone(self.timezone)
        current = datetime.fromtimestamp(now, tz)
        hour, minute = _parse_schedule_time(self.schedule_time)
        candidate = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if self.schedule_kind == "daily":
            if candidate > current:
                candidate -= timedelta(days=1)
            return candidate.timestamp()
        if self.schedule_kind == "weekly":
            days = (current.weekday() - max(0, min(6, self.weekday))) % 7
            candidate -= timedelta(days=days)
            if candidate > current:
                candidate -= timedelta(days=7)
            return candidate.timestamp()
        if self.schedule_kind == "monthly":
            day = max(1, min(28, self.day_of_month))
            candidate = candidate.replace(day=day)
            if candidate > current:
                if candidate.month == 1:
                    candidate = candidate.replace(year=candidate.year - 1, month=12, day=day)
                else:
                    candidate = candidate.replace(month=candidate.month - 1, day=day)
            return candidate.timestamp()
        return 0.0


class CronManager:
    """Manages cron jobs stored in a JSON file."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.jobs: dict[str, CronJob] = {}
        self._path = workspace / "cron" / "jobs.json"
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            for item in data.get("jobs", []):
                job = CronJob.from_dict(item)
                self.jobs[job.job_id] = job
            logger.info("Loaded %d cron job(s)", len(self.jobs))
        except Exception as exc:
            logger.warning("Failed to load cron jobs: %s", exc)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"jobs": [j.to_dict() for j in self.jobs.values()]}
        self._path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add_job(
        self,
        chat_id: str,
        channel: str,
        text: str,
        interval_seconds: int,
        enabled: bool = True,
        schedule_kind: str = "interval",
        schedule_time: str = "09:00",
        timezone: str = "UTC",
        weekday: int = 0,
        day_of_month: int = 1,
        metadata: dict[str, Any] | None = None,
    ) -> CronJob:
        job = CronJob(
            chat_id=chat_id,
            channel=channel,
            text=text,
            interval_seconds=interval_seconds,
            enabled=enabled,
            schedule_kind=schedule_kind,
            schedule_time=schedule_time,
            timezone=timezone,
            weekday=weekday,
            day_of_month=day_of_month,
            metadata=metadata,
        )
        self.jobs[job.job_id] = job
        self._save()
        logger.info("Added cron job %s (%ds)", job.job_id, interval_seconds)
        return job

    def remove_job(self, job_id: str) -> bool:
        if job_id not in self.jobs:
            return False
        del self.jobs[job_id]
        self._save()
        logger.info("Removed cron job %s", job_id)
        return True

    def get_job(self, job_id: str) -> CronJob | None:
        return self.jobs.get(job_id)

    def list_jobs(self) -> list[CronJob]:
        return list(self.jobs.values())

    def enable_job(self, job_id: str, enabled: bool = True) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        job.enabled = enabled
        self._save()
        return True

    def update_job(
        self,
        job_id: str,
        *,
        text: str | None = None,
        enabled: bool | None = None,
        schedule_kind: str | None = None,
        schedule_time: str | None = None,
        timezone: str | None = None,
        weekday: int | None = None,
        day_of_month: int | None = None,
        metadata: dict[str, Any] | None = None,
        recalculate_next_run: bool = True,
    ) -> bool:
        """Update a job and recalculate its next fixed-time occurrence."""
        job = self.jobs.get(job_id)
        if job is None:
            return False
        if text is not None:
            job.text = text
        if enabled is not None:
            job.enabled = enabled
        if schedule_kind is not None:
            job.schedule_kind = schedule_kind
        if schedule_time is not None:
            job.schedule_time = schedule_time
        if timezone is not None:
            job.timezone = timezone
        if weekday is not None:
            job.weekday = weekday
        if day_of_month is not None:
            job.day_of_month = day_of_month
        if metadata is not None:
            job.metadata = dict(metadata)
        if recalculate_next_run:
            job.next_run = job._calculate_next_run()
        self._save()
        return True

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def check_and_execute(self, gateway: Any) -> int:
        """Check all jobs and execute any that are due.

        Returns the number of jobs executed.
        """
        now = time.time()
        executed = 0
        for job in list(self.jobs.values()):
            if not job.is_due(now):
                continue
            scheduled_run = job.next_run
            job.mark_run(now)
            self._save()
            await self._execute_job(job, gateway, scheduled_run=scheduled_run)
            executed += 1
        return executed

    async def _execute_job(
        self,
        job: CronJob,
        gateway: Any,
        *,
        scheduled_run: float | None = None,
    ) -> None:
        """Publish a synthetic inbound message for a cron job."""
        logger.info("Executing cron job %s for %s:%s", job.job_id, job.channel, job.chat_id)
        scheduled_run = scheduled_run or job.last_run or time.time()
        scheduled_run_at = datetime.fromtimestamp(scheduled_run, UTC).isoformat()
        text = (
            job.text
            .replace("{{cron_scheduled_run}}", str(scheduled_run))
            .replace("{{cron_scheduled_run_at}}", scheduled_run_at)
        )
        inbound = InboundMessage(
            text=text,
            channel=job.channel,
            chat_id=job.chat_id,
            metadata={
                **job.metadata,
                "is_cron": True,
                "cron_job_id": job.job_id,
                "cron_scheduled_run": scheduled_run,
                "cron_scheduled_run_at": scheduled_run_at,
            },
        )
        try:
            await gateway.publish(inbound)
        except Exception as exc:
            logger.exception("Cron job %s failed: %s", job.job_id, exc)
