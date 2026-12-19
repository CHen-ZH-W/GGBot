"""Bind Watcher tasks and report schedules to cron and their local timezones."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_WATCHER_TIMEZONE = "local"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def watcher_background_metadata(**extra: Any) -> dict[str, Any]:
    """Metadata for watcher AgentLoop runs that should not create chat history."""
    return {
        "is_watcher": True,
        "background_run": True,
        "ephemeral_session": True,
        "suppress_response": True,
        "suppress_stream": True,
        "suppress_progress": True,
        **extra,
    }


class WatcherSchedules:
    """Bind Watcher tasks and report schedules to cron and their local timezones."""

    def period_bounds(
        self,
        report_type: str,
        period_end: str | None = None,
        *,
        timezone: str | None = None,
    ) -> tuple[str, str]:
        end = (
            datetime.fromisoformat(period_end).date()
            if period_end
            else self._today_date(timezone) - timedelta(days=1)
        )
        if report_type == "daily":
            start = end
        elif report_type == "weekly":
            start = end - timedelta(days=6)
        elif report_type == "monthly":
            start = end.replace(day=1)
        else:
            raise ValueError("report_type must be daily, weekly, or monthly")
        return start.isoformat(), end.isoformat()

    def today(self, timezone: str | None = None) -> str:
        return self._today_date(timezone).isoformat()

    def _timestamp_date(self, value: Any, timezone: str | None = None) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return text[:10]
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        tz = self._timezone_info(timezone or self.default_timezone)
        return parsed.astimezone(tz).date().isoformat()

    @staticmethod
    def monitor_cron_prompt(task: dict[str, Any]) -> str:
        """Stable Cron message; the live cursor is loaded only when the job fires."""
        return (
            f"[Research Watcher scheduled monitor]\nTask ID: {task['task_id']}\n"
            f"First call watcher_monitor_prepare_run with this task ID. Follow the returned "
            f"live coverage window and instructions exactly, then record the outcome as instructed. "
            f"Do not reuse a coverage window from conversation history."
        )

    def _create_monitor_job(self, task: dict[str, Any]) -> str:
        if self.cron_manager is None:
            return ""
        job = self.cron_manager.add_job(
            chat_id=f"watcher-{task['task_id']}",
            channel="webui",
            text=self.monitor_cron_prompt(task),
            interval_seconds=86400 if task["schedule_kind"] == "daily" else 604800,
            enabled=task["enabled"],
            schedule_kind=task["schedule_kind"],
            schedule_time=task["schedule_time"],
            timezone=task["timezone"],
            weekday=task["weekday"],
            metadata=watcher_background_metadata(watcher_task_id=task["task_id"]),
        )
        return job.job_id

    def _sync_monitor_job(
        self,
        task: dict[str, Any],
        *,
        preserve_next_run: bool = False,
        catch_up_missed: bool = False,
        catch_up_after: str = "",
    ) -> None:
        if self.cron_manager is None:
            return
        job_id = task.get("cron_job_id", "")
        if not job_id or self.cron_manager.get_job(job_id) is None:
            task["cron_job_id"] = self._create_monitor_job(task)
            return
        previous_last_run = float(getattr(self.cron_manager.get_job(job_id), "last_run", 0.0) or 0.0)
        self.cron_manager.update_job(
            job_id,
            text=self.monitor_cron_prompt(task),
            enabled=task["enabled"],
            schedule_kind=task["schedule_kind"],
            schedule_time=task["schedule_time"],
            timezone=task["timezone"],
            weekday=task["weekday"],
            metadata=watcher_background_metadata(watcher_task_id=task["task_id"]),
            recalculate_next_run=not preserve_next_run,
        )
        if catch_up_missed:
            self._catch_up_missed_job(job_id, previous_last_run, catch_up_after)

    def _sync_report_job(
        self,
        schedule: dict[str, Any],
        *,
        preserve_next_run: bool = False,
        catch_up_missed: bool = False,
        catch_up_after: str = "",
    ) -> None:
        if self.cron_manager is None:
            return
        report_type = schedule["report_type"]
        job_id = schedule.get("cron_job_id", "")
        kwargs = {
            "text": self.report_prompt(schedule),
            "enabled": schedule["enabled"],
            "schedule_kind": report_type,
            "schedule_time": schedule["schedule_time"],
            "timezone": schedule["timezone"],
            "weekday": schedule["weekday"],
            "day_of_month": schedule["day_of_month"],
            "metadata": watcher_background_metadata(watcher_report_type=report_type),
        }
        if job_id and self.cron_manager.get_job(job_id) is not None:
            previous_last_run = float(getattr(self.cron_manager.get_job(job_id), "last_run", 0.0) or 0.0)
            self.cron_manager.update_job(
                job_id,
                recalculate_next_run=not preserve_next_run,
                **kwargs,
            )
            if catch_up_missed:
                self._catch_up_missed_job(job_id, previous_last_run, catch_up_after)
                self._catch_up_missing_report_job(schedule, catch_up_after)
            return
        job = self.cron_manager.add_job(
            chat_id=f"watcher-report-{report_type}",
            channel="webui",
            interval_seconds=86400,
            **kwargs,
        )
        schedule["cron_job_id"] = job.job_id
        if catch_up_missed:
            self._catch_up_missing_report_job(schedule, catch_up_after)

    def _catch_up_missed_job(
        self,
        job_id: str,
        previous_last_run: float,
        catch_up_after: str = "",
    ) -> None:
        if self.cron_manager is None:
            return
        job = self.cron_manager.get_job(job_id)
        if job is None or not job.enabled:
            return
        missed_at = job.previous_scheduled_run()
        if not missed_at or missed_at <= previous_last_run:
            return
        created_at = self._timestamp_seconds(catch_up_after)
        if created_at and missed_at < created_at:
            return
        if job.next_run <= missed_at:
            return
        job.next_run = missed_at
        self.cron_manager._save()

    def _catch_up_missing_report_job(
        self,
        schedule: dict[str, Any],
        catch_up_after: str = "",
    ) -> None:
        """Retry the latest report slot if Cron fired but no report was saved."""
        if self.cron_manager is None:
            return
        job = self.cron_manager.get_job(str(schedule.get("cron_job_id", "")))
        if job is None or not job.enabled:
            return
        missed_at = job.previous_scheduled_run()
        if not missed_at:
            return
        created_at = self._timestamp_seconds(catch_up_after)
        if created_at and missed_at < created_at:
            return
        period = self._scheduled_report_period(schedule, missed_at)
        if period is None:
            return
        start, end = period
        if self._has_saved_report(
            str(schedule.get("report_type", "")),
            start,
            end,
        ):
            return
        if job.next_run <= missed_at:
            return
        job.next_run = missed_at
        self.cron_manager._save()

    def _scheduled_report_period(
        self,
        schedule: dict[str, Any],
        scheduled_run: float,
    ) -> tuple[str, str] | None:
        report_type = str(schedule.get("report_type", ""))
        if report_type not in {"daily", "weekly", "monthly"}:
            return None
        policy = str(
            schedule.get("period_end_policy")
            or self._default_report_period_end_policy(report_type)
        )
        if policy != "previous_day":
            return None
        timezone = self._coerce_timezone(schedule.get("timezone") or self.default_timezone)
        local_run = datetime.fromtimestamp(scheduled_run, self._timezone_info(timezone))
        period_end = (local_run.date() - timedelta(days=1)).isoformat()
        return self.period_bounds(report_type, period_end, timezone=timezone)

    def _has_saved_report(self, report_type: str, period_start: str, period_end: str) -> bool:
        return any(
            item.get("report_type") == report_type
            and item.get("period_start") == period_start
            and item.get("period_end") == period_end
            for item in self._load_jsonl(self._reports_path)
        )

    @staticmethod
    def _timestamp_seconds(value: Any) -> float:
        text = str(value or "").strip()
        if not text:
            return 0.0
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return 0.0
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()

    @staticmethod
    def _parse_datetime(value: Any) -> datetime | None:
        text = str(value or "").strip()
        if not text or "{{" in text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed

    def _restore_runtime_bindings(self) -> None:
        """Repair missing Cron bindings after restart or manual file recovery."""
        if self.cron_manager is None:
            return
        changed_tasks = False
        for task in self._tasks:
            previous = task.get("cron_job_id", "")
            self._sync_monitor_job(
                task,
                preserve_next_run=True,
                catch_up_missed=True,
                catch_up_after=str(task.get("created_at", "")),
            )
            changed_tasks = changed_tasks or previous != task.get("cron_job_id", "")
        changed_reports = False
        for schedule in self._report_schedules:
            previous = schedule.get("cron_job_id", "")
            self._sync_report_job(
                schedule,
                preserve_next_run=True,
                catch_up_missed=True,
                catch_up_after=str(schedule.get("created_at", "")),
            )
            changed_reports = changed_reports or previous != schedule.get("cron_job_id", "")
        if changed_tasks:
            self._save_list(self._tasks_path, self._tasks)
        if changed_reports:
            self._save_list(self._report_schedules_path, self._report_schedules)

    def _with_cron_state(self, item: dict[str, Any]) -> dict[str, Any]:
        """Attach live Cron state to a persisted watcher item for dashboard rendering."""
        if self.cron_manager is None:
            return item
        job_id = str(item.get("cron_job_id", ""))
        if not job_id:
            return item
        job = self.cron_manager.get_job(job_id)
        if job is None:
            return item
        item["cron_enabled"] = job.enabled
        item["next_run"] = job.next_run
        item["next_run_at"] = self._timestamp_to_iso(job.next_run)
        item["last_run"] = job.last_run
        item["last_run_at"] = self._timestamp_to_iso(job.last_run)
        return item

    def _with_report_schedule_state(self, item: dict[str, Any]) -> dict[str, Any]:
        item = self._with_cron_state(item)
        timezone = str(item.get("timezone", "")) or self.default_timezone
        today = self._today_date(timezone)
        item["due_today"] = self._report_schedule_due_on(item, today)
        execution = item.get("execution", {})
        updated_at = execution.get("updated_at", "") if isinstance(execution, dict) else ""
        item["execution_today"] = bool(updated_at) and (
            self._timestamp_date(updated_at, timezone) == today.isoformat()
        )
        return item

    @staticmethod
    def _report_schedule_due_on(schedule: dict[str, Any], candidate: date) -> bool:
        if not schedule.get("enabled", True):
            return False
        report_type = str(schedule.get("report_type", ""))
        if report_type == "daily":
            return True
        if report_type == "weekly":
            return candidate.weekday() == int(schedule.get("weekday", 0))
        if report_type == "monthly":
            return candidate.day == int(schedule.get("day_of_month", 1))
        return False

    @staticmethod
    def _timestamp_to_iso(value: float | int | str | None) -> str:
        if not value:
            return ""
        try:
            return datetime.fromtimestamp(float(value), UTC).isoformat()
        except (OSError, TypeError, ValueError):
            return ""

    @classmethod
    def _coerce_timezone(cls, value: Any) -> str:
        candidate = str(value or DEFAULT_WATCHER_TIMEZONE).strip() or DEFAULT_WATCHER_TIMEZONE
        if candidate.lower() in {"local", "system"}:
            return "local"
        try:
            ZoneInfo(candidate)
            return candidate
        except ZoneInfoNotFoundError:
            if candidate != DEFAULT_WATCHER_TIMEZONE:
                return cls._coerce_timezone(DEFAULT_WATCHER_TIMEZONE)
            return "UTC"

    @classmethod
    def _timezone_info(cls, value: Any) -> tzinfo:
        timezone = cls._coerce_timezone(value)
        if timezone == "local":
            return datetime.now().astimezone().tzinfo or UTC
        return ZoneInfo(timezone)

    def _today_date(self, timezone: str | None = None) -> date:
        return datetime.now(self._timezone_info(timezone or self.default_timezone)).date()

    def _ensure_default_report_schedules(self) -> bool:
        changed = False
        defaults = {
            "daily": {
                "schedule_time": "00:10",
                "timezone": self.default_timezone,
                "timezone_source": "default",
                "weekday": 6,
                "day_of_month": 1,
                "period_end_policy": "previous_day",
            },
            "weekly": {
                "schedule_time": "00:10",
                "timezone": self.default_timezone,
                "timezone_source": "default",
                "weekday": 0,
                "day_of_month": 1,
                "period_end_policy": "previous_day",
            },
            "monthly": {
                "schedule_time": "00:10",
                "timezone": self.default_timezone,
                "timezone_source": "default",
                "weekday": 6,
                "day_of_month": 1,
                "period_end_policy": "previous_day",
            },
        }
        existing = {item.get("report_type"): item for item in self._report_schedules}
        for report_type, values in defaults.items():
            if report_type in existing:
                continue
            self._report_schedules.append({
                "schedule_id": _id("report_schedule"),
                "report_type": report_type,
                "cron_job_id": "",
                "enabled": True,
                "created_at": _now(),
                "updated_at": _now(),
                "execution": {},
                **values,
            })
            changed = True
        return changed

    @staticmethod
    def _default_report_period_end_policy(report_type: str) -> str:
        if report_type in {"daily", "weekly", "monthly"}:
            return "previous_day"
        return ""

    def _normalise_report_schedules(self) -> bool:
        """Migrate old default schedules so reports summarize completed periods."""
        changed = False
        for schedule in self._report_schedules:
            schedule_changed = False
            recalculate_next_run = False
            report_type = str(schedule.get("report_type", ""))
            if report_type not in {"daily", "weekly", "monthly"}:
                continue
            timezone = str(schedule.get("timezone", "")).strip()
            timezone_source = str(schedule.get("timezone_source", "")).strip()
            if not timezone_source:
                if not timezone or timezone == "UTC":
                    schedule["timezone"] = self.default_timezone
                    schedule["timezone_source"] = "default"
                    recalculate_next_run = True
                else:
                    schedule["timezone"] = self._coerce_timezone(timezone)
                    schedule["timezone_source"] = "user"
                schedule_changed = True
            elif timezone_source == "default" and timezone != self.default_timezone:
                schedule["timezone"] = self.default_timezone
                schedule_changed = True
                recalculate_next_run = True
            if not schedule.get("period_end_policy"):
                schedule["period_end_policy"] = self._default_report_period_end_policy(report_type)
                schedule_changed = True
            if report_type == "daily" and schedule.get("schedule_time") == "23:55":
                schedule["schedule_time"] = "00:10"
                schedule_changed = True
                recalculate_next_run = True
            if (
                report_type == "weekly"
                and schedule.get("schedule_time") == "23:55"
                and int(schedule.get("weekday", 6)) == 6
            ):
                schedule["schedule_time"] = "00:10"
                schedule["weekday"] = 0
                schedule_changed = True
                recalculate_next_run = True
            if schedule_changed:
                schedule["updated_at"] = _now()
                if recalculate_next_run:
                    self._sync_report_job(
                        schedule,
                        catch_up_missed=True,
                        catch_up_after=str(schedule.get("created_at", "")),
                    )
                changed = True
        return changed

    def _normalise_loaded_tasks(self) -> bool:
        """Migrate pre-cursor tasks without losing their historical coverage."""
        changed = False
        for task in self._tasks:
            for legacy_key in ("collection_id", "collection"):
                if legacy_key in task:
                    task.pop(legacy_key, None)
                    changed = True
            recalculate_next_run = False
            timezone = str(task.get("timezone", "")).strip()
            timezone_source = str(task.get("timezone_source", "")).strip()
            if not timezone_source:
                if not timezone or timezone == "UTC":
                    task["timezone"] = self.default_timezone
                    task["timezone_source"] = "default"
                    recalculate_next_run = True
                else:
                    task["timezone"] = self._coerce_timezone(timezone)
                    task["timezone_source"] = "user"
                changed = True
            elif timezone_source == "default" and timezone != self.default_timezone:
                task["timezone"] = self.default_timezone
                changed = True
                recalculate_next_run = True
            if not task.get("start_at"):
                created = task.get("created_at")
                task["start_at"] = self._normalise_timestamp(
                    created,
                    timezone=str(task.get("timezone", self.default_timezone)),
                    default=datetime.now(UTC) - timedelta(hours=int(task.get("lookback_hours", 24))),
                )
                changed = True
            if not task.get("cursor_at"):
                cursor_source = (
                    task.get("last_run_at")
                    if task.get("last_status") == "success"
                    else task["start_at"]
                )
                task["cursor_at"] = self._normalise_timestamp(
                    cursor_source,
                    timezone=str(task.get("timezone", self.default_timezone)),
                )
                changed = True
            if recalculate_next_run:
                self._sync_monitor_job(
                    task,
                    catch_up_missed=True,
                    catch_up_after=str(task.get("created_at", "")),
                )
        return changed

    @staticmethod
    def _normalise_timestamp(
        value: Any,
        *,
        timezone: str,
        default: datetime | None = None,
    ) -> str:
        if value in (None, ""):
            parsed = default or datetime.now(UTC)
        else:
            try:
                parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("start_at/window_end must be an ISO date-time") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=WatcherSchedules._timezone_info(timezone))
        return parsed.astimezone(UTC).isoformat()

    @staticmethod
    def _schedule_kind(value: Any) -> str:
        kind = str(value)
        if kind not in {"daily", "weekly"}:
            raise ValueError("schedule_kind must be daily or weekly")
        return kind
