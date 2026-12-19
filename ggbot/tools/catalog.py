"""A small foreground tool surface with optional, turn-local research groups.

Managed jobs get their own explicit registry and never receive this selector.
Native schemas, argument validation and execution gates stay on each real tool.
"""
from __future__ import annotations

from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.tools.base import Tool, ToolContext
from ggbot.tools.registry import ToolRegistry


_GROUPS = {
    "library": "collections, import/replace papers, batch progress, citations",
    "index": "check, repair or clean the paper index",
    "memory": "record, correct or forget research notes and inspect shared evidence",
    "monitors": "monitors and daily checklists",
    "reports": "digests, reports and their schedules",
    "inbox": "fetch, review and import watcher discoveries",
    "research": "inspect and run multi-step DeepResearch tasks",
    "verification": "DeepResearch claims, evidence, verification, reports",
    "mcp": "external MCP integrations",
}


def _group(name: str) -> str | None:
    if name in {"paper_search", "paper_read", "research_memory_list"}:
        return None
    if name.startswith("deepresearch_"):
        return ("verification" if any(part in name for part in
                ("claim", "verif", "evidence", "report", "writeback")) else "research")
    for prefix, group in (
        ("paper_rag_", "index"), ("paper_", "library"),
        ("research_memory_", "memory"), ("research_evidence_", "memory"),
        ("watcher_task_", "monitors"), ("watcher_monitor_", "monitors"), ("watcher_daily_", "monitors"),
        ("watcher_report_", "reports"), ("watcher_create_digest", "reports"),
        ("watcher_", "inbox"), ("mcp_", "mcp"),
    ):
        if name.startswith(prefix):
            return group
    return None


def chat_tools(registry: ToolRegistry) -> ToolRegistry:
    """Snapshot available implementations. Changes never leak to other turns."""
    groups: dict[str, list[Tool]] = {}
    core = set()
    for name in registry.list_tools():
        tool = registry.get_tool(name)
        if tool is None or tool.background_only:
            continue
        group = _group(name)
        if group:
            groups.setdefault(group, []).append(tool)
        else:
            core.add(name)
    view = registry.scoped(core)
    if groups:
        view.register(SelectTools(view, groups))
    return view


class SelectTools(Tool):
    name = "select_tools"
    exclusive = True
    read_only = True

    def __init__(self, view: ToolRegistry, groups: dict[str, list[Tool]]) -> None:
        self.view = view
        self.groups = groups
        self.active: list[Tool] = []

    @property
    def description(self) -> str:
        return (
            "Load one group for the next step of this turn, replacing any previous group. "
            + ". ".join(f"{key}: {_GROUPS[key]}" for key in sorted(self.groups))
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {
            "group": {"type": "string", "enum": sorted(self.groups)}},
            "required": ["group"], "additionalProperties": False}

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        selected = [tool for tool in self.groups[arguments["group"]]
                    if ctx.mutation_scope != "read_only" or tool.read_only]
        for tool in self.active:
            self.view.unregister(tool.name)
        self.view.register_many(selected)
        self.active = selected
        return ToolResult("", self.name, "Available tools: " + ", ".join(t.name for t in selected))
