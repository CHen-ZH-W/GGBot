"""Agent tools for managing Watcher monitors, daily work, and reports."""

from __future__ import annotations

import json
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.watcher.workspace import WatcherWorkspace
from ggbot.tools.base import Tool, ToolContext


def _result(name: str, value: Any, *, error: bool = False) -> ToolResult:
    output = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return ToolResult(tool_call_id="", name=name, output=output, is_error=error)


class WatcherMonitorCreateTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_monitor_create"

    @property
    def description(self) -> str:
        return (
            "Create a scheduled research monitor through the shared Cron/Agent runtime. "
            "When auto-ingest is enabled, each matched paper is classified independently "
            "against the collections that exist when the monitor runs."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "target_urls": {"type": "array", "items": {"type": "string"}},
                "prompt": {"type": "string", "description": "Exact qualification criteria."},
                "lookback_hours": {"type": "integer", "default": 24},
                "start_at": {
                    "type": "string",
                    "description": (
                        "ISO date-time for the first coverage boundary. If omitted, defaults to "
                        "lookback_hours before creation. Naive values use the task timezone."
                    ),
                },
                "schedule_kind": {"type": "string", "enum": ["daily", "weekly"], "default": "daily"},
                "schedule_time": {"type": "string", "description": "HH:MM local time."},
                "timezone": {"type": "string", "default": self.store.default_timezone},
                "weekday": {"type": "integer", "minimum": 0, "maximum": 6},
                "auto_ingest": {"type": "boolean", "default": False},
                "enabled": {"type": "boolean", "default": True},
            },
            "required": ["title", "prompt"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            return _result(self.name, self.store.create_monitor_task(arguments))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class WatcherMonitorUpdateTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_monitor_update"

    @property
    def description(self) -> str:
        return "Update, enable, or disable a Research Watcher monitor and its Cron binding."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "title": {"type": "string"},
                "target_urls": {"type": "array", "items": {"type": "string"}},
                "prompt": {"type": "string"},
                "lookback_hours": {"type": "integer"},
                "start_at": {"type": "string", "description": "ISO date-time coverage boundary."},
                "schedule_kind": {"type": "string", "enum": ["daily", "weekly"]},
                "schedule_time": {"type": "string"},
                "timezone": {"type": "string"},
                "weekday": {"type": "integer"},
                "auto_ingest": {"type": "boolean"},
                "enabled": {"type": "boolean"},
            },
            "required": ["task_id"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            data = dict(arguments)
            task_id = str(data.pop("task_id"))
            return _result(self.name, self.store.update_monitor_task(task_id, data))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class WatcherMonitorListTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_monitor_list"

    @property
    def description(self) -> str:
        return "List configured monitor tasks and their latest run state."

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return _result(self.name, self.store.list_monitor_tasks())


class WatcherMonitorPrepareRunTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_monitor_prepare_run"

    @property
    def description(self) -> str:
        return (
            "Load a monitor's current persisted cursor and prepare its live catch-up window. "
            "Scheduled monitor runs must call this first so downtime is covered."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"task_id": {"type": "string"}},
            "required": ["task_id"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        task = self.store.get_monitor_task(str(arguments.get("task_id", "")))
        if task is None:
            return _result(self.name, "monitor task not found", error=True)
        return _result(self.name, self.store.monitor_prompt(task))


class WatcherMonitorDeleteTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_monitor_delete"

    @property
    def description(self) -> str:
        return "Delete a monitor task and remove its Cron job."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"task_id": {"type": "string"}},
            "required": ["task_id"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        task_id = str(arguments.get("task_id", ""))
        deleted = self.store.delete_monitor_task(task_id)
        return _result(self.name, {"task_id": task_id, "deleted": deleted}, error=not deleted)


class WatcherMonitorRecordRunTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_monitor_record_run"

    @property
    def description(self) -> str:
        return "Record the final auditable outcome of a scheduled or manual monitor run."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "status": {"type": "string", "enum": ["success", "partial", "failed"]},
                "summary": {"type": "string"},
                "window_end": {
                    "type": "string",
                    "description": "ISO date-time through which every target was successfully checked.",
                },
                "matched_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "url": {"type": "string"},
                            "ingest_result": {"type": "string"},
                        },
                    },
                },
            },
            "required": ["task_id", "status", "summary", "window_end"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run = self.store.record_monitor_run(
                str(arguments["task_id"]),
                status=str(arguments["status"]),
                summary=str(arguments["summary"]),
                matched_items=list(arguments.get("matched_items", [])),
                window_end=str(arguments.get("window_end", "")) or None,
            )
            return _result(self.name, run)
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class WatcherDailyTaskTool(Tool):
    def __init__(self, workspace: WatcherWorkspace, action: str) -> None:
        self.store = workspace
        self.action = action

    @property
    def name(self) -> str:
        return f"watcher_daily_task_{self.action}"

    @property
    def description(self) -> str:
        descriptions = {
            "create": "Create a research checklist item for the current day.",
            "update": "Edit a daily task or mark it pending/completed.",
            "list": "List one day's research tasks and completion state; defaults to today.",
            "delete": "Delete a daily research task.",
        }
        return descriptions[self.action]

    @property
    def parameters(self) -> dict[str, Any]:
        props: dict[str, Any] = {
            "task_id": {"type": "string"},
            "title": {"type": "string"},
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "notes": {"type": "string"},
            "status": {"type": "string", "enum": ["pending", "completed"]},
        }
        required = {
            "create": ["title"],
            "update": ["task_id"],
            "list": [],
            "delete": ["task_id"],
        }[self.action]
        return {"type": "object", "properties": props, "required": required}

    @property
    def read_only(self) -> bool:
        return self.action == "list"

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            if self.action == "create":
                value = self.store.create_daily_task(arguments)
            elif self.action == "update":
                data = dict(arguments)
                value = self.store.update_daily_task(str(data.pop("task_id")), data)
            elif self.action == "delete":
                task_id = str(arguments["task_id"])
                deleted = self.store.delete_daily_task(task_id)
                return _result(self.name, {"task_id": task_id, "deleted": deleted}, error=not deleted)
            else:
                date = str(arguments.get("date", "")).strip() or self.store.today()
                value = self.store.list_daily_tasks(date)
            return _result(self.name, value)
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class WatcherReportContextTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_report_context"

    @property
    def description(self) -> str:
        return (
            "Collect grounded monitor runs, conversation summaries, and daily task outcomes "
            "for a daily, weekly, or monthly research report."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "report_type": {"type": "string", "enum": ["daily", "weekly", "monthly"]},
                "period_end": {"type": "string", "description": "Optional YYYY-MM-DD"},
                "timezone": {"type": "string", "default": self.store.default_timezone},
            },
            "required": ["report_type"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            value = self.store.report_context(
                str(arguments["report_type"]),
                str(arguments.get("period_end", "")) or None,
                timezone=str(arguments.get("timezone", "")) or None,
            )
            return _result(self.name, value)
        except ValueError as exc:
            return _result(self.name, str(exc), error=True)


class WatcherReportPrepareRunTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_report_prepare_run"

    @property
    def description(self) -> str:
        return (
            "Prepare the exact backend-owned date window and grounded context "
            "for a scheduled or manual Watcher report."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "report_type": {"type": "string", "enum": ["daily", "weekly", "monthly"]},
                "scheduled_run_at": {
                    "type": "string",
                    "description": "ISO timestamp of the scheduled Cron slot, if available.",
                },
                "period_end": {
                    "type": "string",
                    "description": "Optional explicit YYYY-MM-DD period end.",
                },
                "timezone": {"type": "string", "default": self.store.default_timezone},
            },
            "required": ["report_type"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            return _result(
                self.name,
                self.store.prepare_report_run(
                    str(arguments["report_type"]),
                    scheduled_run_at=str(arguments.get("scheduled_run_at", "")) or None,
                    period_end=str(arguments.get("period_end", "")) or None,
                    timezone=str(arguments.get("timezone", "")) or None,
                ),
            )
        except ValueError as exc:
            return _result(self.name, str(exc), error=True)


class WatcherReportListTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_report_list"

    @property
    def description(self) -> str:
        return "List saved Watcher reports and current automatic report schedules."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "report_type": {"type": "string", "enum": ["daily", "weekly", "monthly"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 10},
            },
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return _result(self.name, {
            "reports": self.store.list_reports(
                str(arguments.get("report_type", "")) or None,
                max(1, min(30, int(arguments.get("limit", 10)))),
            ),
            "schedules": self.store.list_report_schedules(),
        })


class WatcherReportSaveTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_report_save"

    @property
    def description(self) -> str:
        return "Save a grounded daily, weekly, or monthly report for display in Watcher."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "report_type": {"type": "string", "enum": ["daily", "weekly", "monthly"]},
                "title": {"type": "string"},
                "period_start": {"type": "string"},
                "period_end": {"type": "string"},
                "timezone": {"type": "string", "default": self.store.default_timezone},
                "content": {"type": "string", "description": "Complete Markdown report."},
            },
            "required": ["report_type", "period_end", "content"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            context = self.store.report_context(
                str(arguments.get("report_type", "daily")),
                str(arguments.get("period_end", "")) or None,
                timezone=str(arguments.get("timezone", "")) or None,
            )
            if not any(
                context[name]
                for name in ("monitor_runs", "daily_tasks", "conversations")
            ):
                return _result(self.name, self.store.skip_report(arguments))
            return _result(self.name, self.store.save_report(arguments))
        except ValueError as exc:
            return _result(self.name, str(exc), error=True)


class WatcherReportSkipTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_report_skip"

    @property
    def description(self) -> str:
        return (
            "Record successful report completion without a visible report when the prepared "
            "period has no monitor runs, daily tasks, or conversations."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "report_type": {"type": "string", "enum": ["daily", "weekly", "monthly"]},
                "period_start": {"type": "string"},
                "period_end": {"type": "string"},
                "timezone": {"type": "string", "default": self.store.default_timezone},
            },
            "required": ["report_type", "period_start", "period_end", "timezone"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            return _result(self.name, self.store.skip_report(arguments))
        except ValueError as exc:
            return _result(self.name, str(exc), error=True)


class WatcherReportScheduleTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_report_schedule"

    @property
    def description(self) -> str:
        return "Configure automatic daily, weekly, or monthly report generation through Cron and AgentLoop."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "report_type": {"type": "string", "enum": ["daily", "weekly", "monthly"]},
                "schedule_time": {"type": "string"},
                "timezone": {"type": "string", "default": self.store.default_timezone},
                "weekday": {"type": "integer", "minimum": 0, "maximum": 6},
                "day_of_month": {"type": "integer", "minimum": 1, "maximum": 28},
                "enabled": {"type": "boolean"},
            },
            "required": ["report_type"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            return _result(self.name, self.store.configure_report_schedule(arguments))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


def create_management_tools(workspace: WatcherWorkspace) -> list[Tool]:
    return [
        WatcherMonitorCreateTool(workspace),
        WatcherMonitorUpdateTool(workspace),
        WatcherMonitorListTool(workspace),
        WatcherMonitorPrepareRunTool(workspace),
        WatcherMonitorDeleteTool(workspace),
        WatcherMonitorRecordRunTool(workspace),
        WatcherDailyTaskTool(workspace, "create"),
        WatcherDailyTaskTool(workspace, "update"),
        WatcherDailyTaskTool(workspace, "list"),
        WatcherDailyTaskTool(workspace, "delete"),
        WatcherReportPrepareRunTool(workspace),
        WatcherReportContextTool(workspace),
        WatcherReportListTool(workspace),
        WatcherReportSaveTool(workspace),
        WatcherReportSkipTool(workspace),
        WatcherReportScheduleTool(workspace),
    ]
