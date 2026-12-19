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


class WatcherTaskManageTool(Tool):
    """Share action validation, keeping monitors and checklists separate."""

    def __init__(self, workspace: WatcherWorkspace, *, monitor: bool) -> None:
        self.store = workspace
        self.monitor = monitor

    @property
    def name(self) -> str:
        return "watcher_monitor_manage" if self.monitor else "watcher_daily_task_manage"

    @property
    def description(self) -> str:
        if self.monitor:
            return (
                "Create (title, prompt), update (task_id and changed fields) or delete "
                "(task_id only) a scheduled research monitor and its Cron job. "
                "Auto-ingest classifies each match against existing collections at run time."
            )
        return (
            "Create (title), update (task_id and changed fields) or delete (task_id only) "
            "a research checklist item. Set status to completed to mark it done."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        fields = {
            "action": {"type": "string", "enum": ["create", "update", "delete"]},
            "task_id": {"type": "string", "minLength": 1},
            "title": {"type": "string", "minLength": 1},
        }
        required = ["title"]
        if self.monitor:
            required.append("prompt")
            fields.update({
                "target_urls": {"type": "array", "items": {"type": "string"}},
                "prompt": {"type": "string", "minLength": 1, "description": "Qualification criteria."},
                "lookback_hours": {"type": "integer", "minimum": 1},
                "start_at": {"type": "string", "description": "First coverage boundary, ISO date-time."},
                "schedule_kind": {"type": "string", "enum": ["daily", "weekly"]},
                "schedule_time": {"type": "string", "description": "HH:MM local time."},
                "timezone": {"type": "string"},
                "weekday": {"type": "integer", "minimum": 0, "maximum": 6},
                "auto_ingest": {"type": "boolean"},
                "enabled": {"type": "boolean"},
            })
        else:
            fields.update({
                "date": {"type": "string", "description": "YYYY-MM-DD, defaults to today on create."},
                "notes": {"type": "string"},
                "status": {"type": "string", "enum": ["pending", "completed"]},
            })
        return {
            "type": "object", "properties": fields, "required": ["action"],
            "additionalProperties": False,
            "oneOf": [
                {"properties": {"action": {"const": "create"}}, "required": required,
                 "not": {"required": ["task_id"]}},
                {"properties": {"action": {"const": "update"}}, "required": ["task_id"],
                 "minProperties": 3},
                {"properties": {"action": {"const": "delete"}}, "required": ["task_id"],
                 "maxProperties": 2},
            ],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        data = dict(arguments)
        action = data.pop("action", None)
        task_id = data.pop("task_id", None)
        try:
            if action == "create" and task_id is None:
                create = self.store.create_monitor_task if self.monitor else self.store.create_daily_task
                return _result(self.name, create(data))
            if action == "update" and task_id and data:
                update = self.store.update_monitor_task if self.monitor else self.store.update_daily_task
                return _result(self.name, update(task_id, data))
            if action == "delete" and task_id and not data:
                delete = self.store.delete_monitor_task if self.monitor else self.store.delete_daily_task
                deleted = delete(task_id)
                return _result(self.name, {"task_id": task_id, "deleted": deleted}, error=not deleted)
            return _result(self.name, "Invalid action, task_id or fields for this operation.", error=True)
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class WatcherTaskListTool(Tool):
    """One read-only listing for the two task types in the monitors group."""

    name = "watcher_task_list"
    read_only = True
    description = "List scheduled monitors and latest run state, or a daily checklist (defaults to today)."
    parameters = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "scope": {"type": "string", "enum": ["monitors", "daily"]},
            "date": {"type": "string", "description": "YYYY-MM-DD, for daily only."},
        },
        "required": ["scope"],
        "if": {"required": ["date"]},
        "then": {"properties": {"scope": {"const": "daily"}}},
    }

    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if arguments == {"scope": "monitors"}:
            return _result(self.name, self.store.list_monitor_tasks())
        if arguments.get("scope") == "daily":
            date = str(arguments.get("date", "")).strip() or self.store.today()
            return _result(self.name, self.store.list_daily_tasks(date))
        return _result(self.name, "Use scope=monitors without date or scope=daily.", error=True)


class WatcherMonitorPrepareRunTool(Tool):
    background_only = True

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


class WatcherMonitorRecordRunTool(Tool):
    background_only = True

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


class WatcherReportPrepareRunTool(Tool):
    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "watcher_report_prepare_run"

    @property
    def description(self) -> str:
        return (
            "Get the date window, monitor runs, daily tasks and conversation summaries "
            "for a manual or scheduled report. Use the returned dates and timezone when saving."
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
    name = "watcher_report_save"
    description = (
        "Save one grounded report with the prepared window and timezone. Only a scheduled "
        "job may omit content for an empty window. The server rechecks activity before saving."
    )

    def __init__(self, workspace: WatcherWorkspace) -> None:
        self.store = workspace

    @property
    def parameters(self) -> dict[str, Any]:
        return self.parameters_for(managed=False)

    def parameters_for(self, *, managed: bool) -> dict[str, Any]:
        required = ["report_type", "period_end"]
        required.extend(["period_start", "timezone"] if managed else ["content"])
        return {
            "type": "object", "additionalProperties": False,
            "properties": {
                "report_type": {"type": "string", "enum": ["daily", "weekly", "monthly"]},
                "period_start": {"type": "string", "minLength": 1},
                "period_end": {"type": "string", "minLength": 1},
                "timezone": {"type": "string", "minLength": 1, "default": self.store.default_timezone},
                "content": {"type": "string", "minLength": 1, "description": "Complete Markdown report."},
            },
            "required": required,
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            if not ctx.managed_run and not str(arguments.get("content", "")).strip():
                raise ValueError("Manual reports require content")
            return _result(self.name, self.store.complete_report(arguments))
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
        WatcherTaskManageTool(workspace, monitor=True),
        WatcherTaskListTool(workspace),
        WatcherMonitorPrepareRunTool(workspace),
        WatcherMonitorRecordRunTool(workspace),
        WatcherTaskManageTool(workspace, monitor=False),
        WatcherReportPrepareRunTool(workspace),
        WatcherReportListTool(workspace),
        WatcherReportSaveTool(workspace),
        WatcherReportScheduleTool(workspace),
    ]
