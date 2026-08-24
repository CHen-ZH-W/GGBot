"""Persistent task, checklist, run, and report state for Research Watcher."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_WATCHER_TIMEZONE = "local"
EMPTY_REPORT_MESSAGE = "No activity in this period. Report was not generated."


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


class WatcherWorkspace:
    """Own the user-facing Watcher state and its Agent/Cron bindings."""

    def __init__(
        self,
        workspace: Path,
        *,
        cron_manager: Any = None,
        paper_store: Any = None,
        session_store: Any = None,
        memory_store: Any = None,
        default_timezone: str = DEFAULT_WATCHER_TIMEZONE,
    ) -> None:
        self.workspace = workspace
        self.cron_manager = cron_manager
        self.paper_store = paper_store
        self.session_store = session_store
        self.memory_store = memory_store
        self.default_timezone = self._coerce_timezone(default_timezone)
        self._dir = workspace / "research" / "watcher"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._tasks_path = self._dir / "monitor_tasks.json"
        self._daily_path = self._dir / "daily_tasks.json"
        self._runs_path = self._dir / "runs.jsonl"
        self._reports_path = self._dir / "reports.jsonl"
        self._report_schedules_path = self._dir / "report_schedules.json"
        self._tasks = self._load_list(self._tasks_path)
        self._daily_tasks = self._load_list(self._daily_path)
        self._report_schedules = self._load_list(self._report_schedules_path)
        if self._normalise_loaded_tasks():
            self._save_list(self._tasks_path, self._tasks)
        changed_reports = self._ensure_default_report_schedules()
        changed_reports = self._normalise_report_schedules() or changed_reports
        if changed_reports:
            self._save_list(self._report_schedules_path, self._report_schedules)
        self._restore_runtime_bindings()

    # ------------------------------------------------------------------
    # Monitor tasks
    # ------------------------------------------------------------------

    def list_monitor_tasks(self) -> list[dict[str, Any]]:
        return [
            self._with_cron_state(dict(item))
            for item in sorted(
                self._tasks,
                key=lambda item: item.get("created_at", ""),
                reverse=True,
            )
        ]

    def get_monitor_task(self, task_id: str) -> dict[str, Any] | None:
        return next((item for item in self._tasks if item.get("task_id") == task_id), None)

    def create_monitor_task(self, data: dict[str, Any]) -> dict[str, Any]:
        title = str(data.get("title", "")).strip()
        prompt = str(data.get("prompt", "")).strip()
        targets = [str(item).strip() for item in data.get("target_urls", []) if str(item).strip()]
        if not title:
            raise ValueError("title is required")
        if not prompt:
            raise ValueError("prompt is required")

        auto_ingest = bool(data.get("auto_ingest", False))
        lookback_hours = max(1, int(data.get("lookback_hours", 24)))
        explicit_timezone = str(data.get("timezone", "")).strip()
        timezone = self._coerce_timezone(explicit_timezone or self.default_timezone)
        default_start = datetime.now(UTC) - timedelta(hours=lookback_hours)
        start_at = self._normalise_timestamp(
            data.get("start_at"),
            timezone=timezone,
            default=default_start,
        )
        task = {
            "task_id": _id("watch"),
            "title": title,
            "target_urls": targets,
            "prompt": prompt,
            "lookback_hours": lookback_hours,
            "start_at": start_at,
            "cursor_at": start_at,
            "schedule_kind": self._schedule_kind(data.get("schedule_kind", "daily")),
            "schedule_time": str(data.get("schedule_time", "09:00")),
            "timezone": timezone,
            "timezone_source": "user" if explicit_timezone else "default",
            "weekday": max(0, min(6, int(data.get("weekday", 0)))),
            "enabled": bool(data.get("enabled", True)),
            "auto_ingest": auto_ingest,
            "cron_job_id": "",
            "last_run_at": "",
            "last_status": "never",
            "last_summary": "",
            "match_count": 0,
            "execution": {},
            "created_at": _now(),
            "updated_at": _now(),
        }
        task["cron_job_id"] = self._create_monitor_job(task)
        self._tasks.append(task)
        self._save_list(self._tasks_path, self._tasks)
        return dict(task)

    def update_monitor_task(self, task_id: str, data: dict[str, Any]) -> dict[str, Any]:
        task = self.get_monitor_task(task_id)
        if task is None:
            raise ValueError("monitor task not found")
        candidate = dict(task)
        for key in ("title", "prompt", "schedule_time", "timezone"):
            if key in data:
                candidate[key] = str(data[key]).strip()
        if "timezone" in data:
            candidate["timezone"] = self._coerce_timezone(candidate.get("timezone", ""))
            candidate["timezone_source"] = "user"
        if "target_urls" in data:
            targets = [str(item).strip() for item in data["target_urls"] if str(item).strip()]
            candidate["target_urls"] = targets
        for key in ("enabled", "auto_ingest"):
            if key in data:
                candidate[key] = bool(data[key])
        if "lookback_hours" in data:
            candidate["lookback_hours"] = max(1, int(data["lookback_hours"]))
        if "start_at" in data:
            start_at = self._normalise_timestamp(
                data["start_at"],
                timezone=str(candidate.get("timezone", self.default_timezone)),
            )
            candidate["start_at"] = start_at
            if not candidate.get("last_run_at"):
                candidate["cursor_at"] = start_at
        if "weekday" in data:
            candidate["weekday"] = max(0, min(6, int(data["weekday"])))
        if "schedule_kind" in data:
            candidate["schedule_kind"] = self._schedule_kind(data["schedule_kind"])
        if not candidate.get("title") or not candidate.get("prompt"):
            raise ValueError("title and prompt are required")
        candidate["updated_at"] = _now()
        self._sync_monitor_job(candidate)
        task.clear()
        task.update(candidate)
        self._save_list(self._tasks_path, self._tasks)
        return dict(task)

    def delete_monitor_task(self, task_id: str) -> bool:
        task = self.get_monitor_task(task_id)
        if task is None:
            return False
        if self.cron_manager is not None and task.get("cron_job_id"):
            self.cron_manager.remove_job(task["cron_job_id"])
        self._tasks = [item for item in self._tasks if item.get("task_id") != task_id]
        self._save_list(self._tasks_path, self._tasks)
        return True

    def record_monitor_run(
        self,
        task_id: str,
        *,
        status: str,
        summary: str,
        matched_items: list[dict[str, Any]] | None = None,
        window_end: str | None = None,
    ) -> dict[str, Any]:
        task = self.get_monitor_task(task_id)
        if task is None:
            raise ValueError("monitor task not found")
        matches = matched_items or []
        current_cursor = str(task.get("cursor_at") or task.get("start_at") or _now())
        covered_until = self._normalise_timestamp(
            window_end,
            timezone="UTC",
            default=datetime.now(UTC),
        )
        now_iso = _now()
        if covered_until > now_iso:
            covered_until = now_iso
        run = {
            "run_id": _id("run"),
            "task_id": task_id,
            "task_title": task["title"],
            "status": status,
            "summary": summary.strip(),
            "matched_items": matches,
            "match_count": len(matches),
            "window_start": current_cursor,
            "window_end": covered_until,
            "created_at": _now(),
        }
        self._append_jsonl(self._runs_path, run)
        task.update({
            "last_run_at": run["created_at"],
            "last_status": status,
            "last_summary": run["summary"],
            "match_count": len(matches),
            "updated_at": run["created_at"],
        })
        if status == "success" and covered_until > current_cursor:
            task["cursor_at"] = covered_until
        self._save_list(self._tasks_path, self._tasks)
        return run

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(reversed(self._load_jsonl(self._runs_path)))[: max(1, limit)]

    def background_checkpoint(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Capture artifact ids so retries require new durable completion."""
        task_id = str(metadata.get("watcher_task_id", "")).strip()
        report_type = str(metadata.get("watcher_report_type", "")).strip()
        if task_id:
            return {
                "run_ids": [
                    str(row.get("run_id", ""))
                    for row in self._load_jsonl(self._runs_path)
                    if row.get("task_id") == task_id
                ]
            }
        if report_type:
            return {
                "report_ids": [
                    str(row.get("report_id", ""))
                    for row in self._load_jsonl(self._reports_path)
                    if row.get("report_type") == report_type
                ]
            }
        return {}

    def background_outcome(
        self,
        metadata: dict[str, Any],
        checkpoint: dict[str, Any],
    ) -> tuple[str, str]:
        """Resolve Agent completion from saved business artifacts."""
        task_id = str(metadata.get("watcher_task_id", "")).strip()
        if task_id:
            baseline = set(checkpoint.get("run_ids", []))
            new_runs = [
                row
                for row in self._load_jsonl(self._runs_path)
                if row.get("task_id") == task_id
                and row.get("run_id") not in baseline
            ]
            if any(row.get("status") == "success" for row in new_runs):
                return "completed", ""
            if new_runs:
                latest = new_runs[-1]
                return "", str(latest.get("summary", "")) or (
                    f"monitor recorded {latest.get('status', 'incomplete')}"
                )
            return "", "monitor ended without watcher_monitor_record_run"

        report_type = str(metadata.get("watcher_report_type", "")).strip()
        if report_type:
            baseline = set(checkpoint.get("report_ids", []))
            new_reports = [
                row
                for row in self._load_jsonl(self._reports_path)
                if row.get("report_type") == report_type
                and row.get("report_id") not in baseline
            ]
            if any(row.get("status") != "skipped" for row in new_reports):
                return "completed", ""
            if new_reports:
                return "completed", EMPTY_REPORT_MESSAGE
            return "", "report ended without watcher_report_save or watcher_report_skip"
        return "", ""

    def update_background_execution(self, record: dict[str, Any]) -> None:
        """Expose persisted retry state through existing Watcher dashboard data."""
        state = {
            "execution_id": str(record.get("execution_id", "")),
            "status": str(record.get("status", "")),
            "attempts": int(record.get("attempts", 0)),
            "max_attempts": int(record.get("max_attempts", 0)),
            "last_error": str(record.get("last_error", "")),
            "completion_detail": str(record.get("completion_detail", "")),
            "next_retry_at": str(record.get("next_retry_at", "")),
            "updated_at": str(record.get("updated_at", "")),
        }
        kind = str(record.get("kind", ""))
        target_id = str(record.get("target_id", ""))
        if kind == "watcher_monitor":
            task = self.get_monitor_task(target_id)
            if task is None:
                return
            task["execution"] = state
            self._save_list(self._tasks_path, self._tasks)
            return
        if kind == "watcher_report":
            schedule = self.get_report_schedule(target_id)
            if schedule is None:
                return
            schedule["execution"] = state
            self._save_list(self._report_schedules_path, self._report_schedules)

    # ------------------------------------------------------------------
    # Daily tasks
    # ------------------------------------------------------------------

    def list_daily_tasks(self, date: str | None = None) -> list[dict[str, Any]]:
        items = self._daily_tasks
        if date:
            items = [item for item in items if item.get("date") == date]
        return sorted(
            items,
            key=lambda item: (
                1 if item.get("status") == "completed" else 0,
                item.get("date", ""),
                item.get("created_at", ""),
            ),
        )

    def create_daily_task(self, data: dict[str, Any]) -> dict[str, Any]:
        title = str(data.get("title", "")).strip()
        if not title:
            raise ValueError("title is required")
        task = {
            "task_id": _id("todo"),
            "title": title,
            "date": str(data.get("date", "")) or self.today(),
            "due_time": "",
            "notes": str(data.get("notes", "")).strip(),
            "status": "completed" if data.get("status") == "completed" else "pending",
            "completed_at": _now() if data.get("status") == "completed" else "",
            "created_at": _now(),
            "updated_at": _now(),
        }
        self._daily_tasks.append(task)
        self._save_list(self._daily_path, self._daily_tasks)
        return dict(task)

    def update_daily_task(self, task_id: str, data: dict[str, Any]) -> dict[str, Any]:
        task = next((item for item in self._daily_tasks if item.get("task_id") == task_id), None)
        if task is None:
            raise ValueError("daily task not found")
        candidate = dict(task)
        for key in ("title", "date", "notes"):
            if key in data:
                candidate[key] = str(data[key]).strip()
        if "due_time" in data:
            candidate["due_time"] = ""
        if "status" in data:
            status = str(data["status"])
            if status not in {"pending", "completed"}:
                raise ValueError("status must be pending or completed")
            candidate["status"] = status
            candidate["completed_at"] = _now() if status == "completed" else ""
        if not candidate.get("title"):
            raise ValueError("title is required")
        candidate["updated_at"] = _now()
        task.clear()
        task.update(candidate)
        self._save_list(self._daily_path, self._daily_tasks)
        return dict(task)

    def delete_daily_task(self, task_id: str) -> bool:
        before = len(self._daily_tasks)
        self._daily_tasks = [item for item in self._daily_tasks if item.get("task_id") != task_id]
        if len(self._daily_tasks) == before:
            return False
        self._save_list(self._daily_path, self._daily_tasks)
        return True

    # ------------------------------------------------------------------
    # Reports and report schedules
    # ------------------------------------------------------------------

    def list_reports(self, report_type: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        reports = [
            item
            for item in self._load_jsonl(self._reports_path)
            if item.get("status") != "skipped"
        ]
        if report_type:
            reports = [item for item in reports if item.get("report_type") == report_type]
        return list(reversed(reports))[: max(1, limit)]

    def save_report(self, data: dict[str, Any]) -> dict[str, Any]:
        report_type = str(data.get("report_type", "daily"))
        if report_type not in {"daily", "weekly", "monthly"}:
            raise ValueError("report_type must be daily, weekly, or monthly")
        content = str(data.get("content", "")).strip()
        if not content:
            raise ValueError("content is required")
        period_end = str(data.get("period_end", "")).strip()
        if not period_end:
            raise ValueError(
                "period_end is required; call watcher_report_prepare_run first "
                "and save the returned period_end"
            )
        start, end = self.period_bounds(report_type, period_end)
        period_start = str(data.get("period_start", "")).strip()
        if period_start and period_start != start:
            raise ValueError(
                f"period_start must match the {report_type} period for period_end={end}: {start}"
            )
        report = {
            "report_id": _id("report"),
            "report_type": report_type,
            "title": self._report_display_title(report_type),
            "period_start": start,
            "period_end": end,
            "content": content,
            "created_at": _now(),
        }
        self._append_jsonl(self._reports_path, report)
        self._sediment_report(report)
        return report

    def skip_report(self, data: dict[str, Any]) -> dict[str, Any]:
        """Persist an invisible successful outcome for a period with no activity."""
        report_type = str(data.get("report_type", "daily"))
        if report_type not in {"daily", "weekly", "monthly"}:
            raise ValueError("report_type must be daily, weekly, or monthly")
        period_end = str(data.get("period_end", "")).strip()
        if not period_end:
            raise ValueError(
                "period_end is required; call watcher_report_prepare_run first "
                "and use the returned period_end"
            )
        timezone = self._coerce_timezone(
            str(data.get("timezone", "")).strip() or self.default_timezone
        )
        context = self.report_context(report_type, period_end, timezone=timezone)
        period_start = str(data.get("period_start", "")).strip()
        if period_start and period_start != context["period_start"]:
            raise ValueError(
                f"period_start must match the {report_type} period for "
                f"period_end={context['period_end']}: {context['period_start']}"
            )
        if any(
            context[name]
            for name in ("monitor_runs", "daily_tasks", "conversations")
        ):
            raise ValueError(
                "report period contains activity; generate and save the report with "
                "watcher_report_save"
            )
        report = {
            "report_id": _id("report"),
            "report_type": report_type,
            "title": self._report_display_title(report_type),
            "period_start": context["period_start"],
            "period_end": context["period_end"],
            "status": "skipped",
            "skip_reason": "no_activity",
            "message": EMPTY_REPORT_MESSAGE,
            "content": "",
            "created_at": _now(),
        }
        self._append_jsonl(self._reports_path, report)
        return report

    @staticmethod
    def _report_display_title(report_type: str) -> str:
        return {
            "daily": "Daily research report",
            "weekly": "Weekly research report",
            "monthly": "Monthly research report",
        }[report_type]

    def _sediment_report(self, report: dict[str, Any]) -> None:
        if self.memory_store is None:
            return
        try:
            self.memory_store.sediment_report(report)
        except Exception:
            # Report display is the primary operation; sedimentation is best-effort.
            pass

    def delete_report(self, report_id: str) -> bool:
        reports = self._load_jsonl(self._reports_path)
        kept = [item for item in reports if item.get("report_id") != report_id]
        if len(kept) == len(reports):
            return False
        self._write_jsonl(self._reports_path, kept)
        return True

    def list_report_schedules(self) -> list[dict[str, Any]]:
        return [
            self._with_report_schedule_state(dict(item))
            for item in sorted(
                self._report_schedules,
                key=lambda item: item.get("report_type", ""),
            )
        ]

    def get_report_schedule(self, report_type: str) -> dict[str, Any] | None:
        return next(
            (item for item in self._report_schedules if item.get("report_type") == report_type),
            None,
        )

    def configure_report_schedule(self, data: dict[str, Any]) -> dict[str, Any]:
        report_type = str(data.get("report_type", "daily"))
        if report_type not in {"daily", "weekly", "monthly"}:
            raise ValueError("report_type must be daily, weekly, or monthly")
        schedule = self.get_report_schedule(report_type)
        if schedule is None:
            schedule = {
                "schedule_id": _id("report_schedule"),
                "report_type": report_type,
                "cron_job_id": "",
                "created_at": _now(),
            }
            self._report_schedules.append(schedule)
        schedule.update({
            "schedule_time": str(data.get("schedule_time", schedule.get("schedule_time", "20:00"))),
            "timezone": self._coerce_timezone(
                str(data.get("timezone", schedule.get("timezone", self.default_timezone)))
            ),
            "timezone_source": "user"
            if str(data.get("timezone", "")).strip()
            else str(schedule.get("timezone_source", "default") or "default"),
            "weekday": max(0, min(6, int(data.get("weekday", schedule.get("weekday", 6))))),
            "day_of_month": max(1, min(28, int(data.get("day_of_month", schedule.get("day_of_month", 1))))),
            "period_end_policy": str(data.get(
                "period_end_policy",
                schedule.get("period_end_policy")
                or self._default_report_period_end_policy(report_type),
            )),
            "enabled": bool(data.get("enabled", schedule.get("enabled", True))),
            "updated_at": _now(),
        })
        self._sync_report_job(schedule)
        self._save_list(self._report_schedules_path, self._report_schedules)
        return dict(schedule)

    def prepare_report_run(
        self,
        report_type: str,
        *,
        scheduled_run_at: str | None = None,
        period_end: str | None = None,
        timezone: str | None = None,
    ) -> dict[str, Any]:
        if report_type not in {"daily", "weekly", "monthly"}:
            raise ValueError("report_type must be daily, weekly, or monthly")
        schedule = self.get_report_schedule(report_type) or {}
        timezone = self._coerce_timezone(
            timezone or schedule.get("timezone") or self.default_timezone
        )
        policy = str(
            schedule.get("period_end_policy")
            or self._default_report_period_end_policy(report_type)
        )
        end = str(period_end or "").strip()
        if not end:
            run_at = self._parse_datetime(scheduled_run_at)
            if run_at is not None and policy == "previous_day":
                end = (
                    run_at.astimezone(self._timezone_info(timezone)).date()
                    - timedelta(days=1)
                ).isoformat()
        context = self.report_context(
            report_type,
            end or None,
            timezone=timezone,
        )
        context["scheduled_run_at"] = str(scheduled_run_at or "").strip()
        context["period_end_policy"] = policy
        context["schedule_id"] = str(schedule.get("schedule_id", ""))
        return context

    def report_context(
        self,
        report_type: str,
        period_end: str | None = None,
        *,
        timezone: str | None = None,
    ) -> dict[str, Any]:
        timezone = self._coerce_timezone(timezone or self.default_timezone)
        start, end = self.period_bounds(report_type, period_end, timezone=timezone)
        daily = [
            item for item in self._daily_tasks
            if start <= str(item.get("date", "")) <= end
        ]
        runs = [
            item for item in self._load_jsonl(self._runs_path)
            if start <= self._timestamp_date(item.get("created_at"), timezone) <= end
        ]
        conversations: list[dict[str, Any]] = []
        if self.session_store is not None:
            for session_key in self.session_store.list_sessions():
                session = self.session_store.load(session_key)
                if session is None:
                    continue
                updated = datetime.fromtimestamp(
                    session.updated_at,
                    self._timezone_info(timezone),
                ).date().isoformat()
                if not (start <= updated <= end):
                    continue
                summary = str(session.metadata.get("session_summary", "")).strip()
                if not summary:
                    snippets = [
                        message.content.strip()
                        for message in session.messages
                        if getattr(message, "content", "").strip()
                        and str(getattr(message.role, "value", message.role)) in {"user", "assistant"}
                    ]
                    summary = "\n".join(snippets[-6:])[-4000:]
                conversations.append({
                    "session_key": session_key,
                    "updated_at": updated,
                    "summary": summary,
                })
        return {
            "report_type": report_type,
            "timezone": timezone,
            "period_start": start,
            "period_end": end,
            "monitor_runs": runs,
            "daily_tasks": daily,
            "conversations": conversations,
        }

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

    # ------------------------------------------------------------------
    # Cron prompts and persistence
    # ------------------------------------------------------------------

    def monitor_prompt(self, task: dict[str, Any]) -> str:
        window_start = str(task.get("cursor_at") or task.get("start_at") or _now())
        window_end = _now()
        collection_rule = (
            "Before ingesting, call paper_collection_list once to inspect the collections that "
            "exist at run time. For each qualifying article independently, choose an existing "
            "collection_id only when its subject clearly matches that collection; otherwise omit "
            "collection_id so the article remains unclassified. Never create, guess, or reuse a "
            "collection merely because another article in this run used it."
            if task.get("auto_ingest")
            else "Do not ingest articles automatically; only record qualifying candidates."
        )
        target_instruction = (
            f"Targets: {json.dumps(task['target_urls'], ensure_ascii=False)}\n"
            f"Use the normal web tools to inspect the targets and verify publication/update timestamps.\n"
            if task.get("target_urls")
            else
            f"No fixed URL was supplied. Execute the recurring research task using the available Agent tools.\n"
        )
        return (
            f"[Research Watcher scheduled monitor]\n"
            f"Task ID: {task['task_id']}\nTitle: {task['title']}\n"
            f"{target_instruction}"
            f"Coverage window: publication/update time must be after {window_start} and at or before "
            f"{window_end}. This window includes downtime since the last successful run.\n"
            f"Qualification prompt: {task['prompt']}\n"
            f"{collection_rule} paper_ingest performs a final "
            f"library duplicate check, so report duplicate outcomes rather than inserting them again. "
            f"Finally call watcher_monitor_record_run with this task ID, a success/partial/failed status, "
            f"window_end='{window_end}', a concise factual summary, and every matched item including "
            f"title, url, and ingest result. Only a success advances the coverage cursor; use partial "
            f"or failed if any target or part of the window was not verified."
        )

    def report_prompt(self, schedule: dict[str, Any]) -> str:
        report_type = schedule["report_type"]
        timezone = self._coerce_timezone(schedule.get("timezone") or self.default_timezone)
        period_end_policy = str(
            schedule.get("period_end_policy")
            or self._default_report_period_end_policy(report_type)
        )
        period_instruction = ""
        if period_end_policy == "previous_day":
            period_instruction = (
                "调用 watcher_report_prepare_run 时必须传入 scheduled_run_at，"
                "后端会按原定触发时间的前一天计算 period_end，用于总结刚刚结束的完整周期。"
            )
        report_guides = {
            "daily": (
                "日报要短，偏执行，重点回答：今天有什么真实进展，明天最该做什么。"
                "推荐结构：# 科研日报 — YYYY-MM-DD；今日概览；研究进展；新发现；"
                "卡点与不确定性；明日建议。明日建议最多 3 条，必须具体可执行。"
            ),
            "weekly": (
                "周报要中等篇幅，偏复盘，重点回答：本周哪些方向有推进，哪些值得继续投入。"
                "推荐结构：# 科研周报 — YYYY-MM-DD 至 YYYY-MM-DD；本周概览；主题/项目进展；"
                "重要发现与阅读队列；卡点与风险；下周计划。可以按项目或主题分组，但只能使用"
                "上下文中真实出现的项目名或主题。"
            ),
            "monthly": (
                "月报可以更完整，偏战略，重点回答：研究方向、项目优先级和沉淀是否需要调整。"
                "推荐结构：# 科研月报 — YYYY-MM；本月概览；方向进展；关键积累；"
                "重要发现与决策记录；风险与卡点；下月重点。需要突出连续性、取舍和可沉淀成果。"
            ),
        }
        return (
            f"[Research Watcher scheduled report]\n"
            f"请生成 {report_type} 科研报告。你是在写给研究者看的工作复盘，不是系统审计日志。"
            f"报告必须使用中文，标题、正文、小节标题、总结、行动项都必须是中文，不要输出英文报告。"
            f"首先调用 watcher_report_prepare_run，参数 report_type='{report_type}', timezone='{timezone}', "
            f"scheduled_run_at='{{{{cron_scheduled_run_at}}}}'。"
            f"{period_instruction}"
            f"报告只能基于 watcher_report_prepare_run 返回的 monitor_runs、daily_tasks 和 conversations 写作。"
            f"调用 watcher_report_save 时必须传入 watcher_report_prepare_run 返回的 timezone、period_start "
            f"和 period_end，不要自行改写保存日期。"
            f"不要调用 watcher_list_sources，不要把默认 watcher_fetch 数据源描述为用户配置的监控器，"
            f"也不要因为存在默认数据源就推断有待拉取论文。不要编造项目名、论文、实验、入库状态或"
            f"用户意图；例如只有上下文明确出现时，才可以写某个项目名。不要输出“数据源概览”“待审核条目”"
            f"“事实 vs 推断”等审计式标题或表格，不要写“今日未执行 watcher_fetch”这类内部状态，"
            f"也不要建议“配置自动日报/周报/月报”，因为报告已由自动计划生成。"
            f"若 monitor_runs、daily_tasks 和 conversations 三者都为空，不要生成报告正文，也不要调用 "
            f"watcher_report_save；请调用 watcher_report_skip，并原样传入 prepare 返回的 report_type、"
            f"timezone、period_start 和 period_end。该周期会作为成功跳过，不显示报告卡片，并提示"
            f"“{EMPTY_REPORT_MESSAGE}”。若任一列表有内容，则围绕研究意义组织报告，保留必要的不确定性，"
            f"但不确定性应写成自然语言的“卡点与不确定性”，不要做事实/推断对照表。"
            f"Markdown 有序列表必须使用递增编号（1.、2.、3.），不要每一项都写成 1.。"
            f"{report_guides.get(report_type, report_guides['daily'])}"
            f"最后必须且只能调用 watcher_report_save 或 watcher_report_skip 其中一个：有内容时保存完整的"
            f"中文 Markdown 报告，无内容时记录成功跳过。"
        )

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
            parsed = parsed.replace(tzinfo=WatcherWorkspace._timezone_info(timezone))
        return parsed.astimezone(UTC).isoformat()

    @staticmethod
    def _schedule_kind(value: Any) -> str:
        kind = str(value)
        if kind not in {"daily", "weekly"}:
            raise ValueError("schedule_kind must be daily or weekly")
        return kind

    @staticmethod
    def _load_list(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    @staticmethod
    def _save_list(path: Path, data: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        except (OSError, json.JSONDecodeError):
            return rows
        return rows

    @staticmethod
    def _append_jsonl(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(data, ensure_ascii=False) + "\n")

    @staticmethod
    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        os.replace(tmp, path)
