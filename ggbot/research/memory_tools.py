"""Tools for layered research memory and shared evidence."""

from __future__ import annotations

import json
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.memory import ResearchMemoryStore
from ggbot.tools.base import Tool, ToolContext


def _result(name: str, value: Any, *, error: bool = False) -> ToolResult:
    output = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return ToolResult(tool_call_id="", name=name, output=output, is_error=error)


class ResearchMemoryRecordTool(Tool):
    def __init__(self, store: ResearchMemoryStore) -> None:
        self.store = store

    @property
    def name(self) -> str:
        return "research_memory_record"

    @property
    def description(self) -> str:
        return (
            "Persist long-term research memory such as confirmed research directions, read papers, "
            "experiment plans, decisions, open questions, and stage conclusions. Do not use this "
            "for session-only context, default templates, raw paper chunks, or unverified guesses."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": sorted(ResearchMemoryStore.MEMORY_KINDS),
                },
                "content": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "source_refs": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            },
            "required": ["kind", "content"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            return _result(self.name, self.store.record_memory(arguments))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class ResearchMemoryListTool(Tool):
    def __init__(self, store: ResearchMemoryStore) -> None:
        self.store = store

    @property
    def name(self) -> str:
        return "research_memory_list"

    @property
    def description(self) -> str:
        return "Search or list long-term research memory, optionally filtered by kind or tag."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": sorted(ResearchMemoryStore.MEMORY_KINDS)},
                "tag": {"type": "string"},
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        kind = str(arguments.get("kind", "")).strip() or None
        tag = str(arguments.get("tag", "")).strip() or None
        query = str(arguments.get("query", "")).strip()
        limit = int(arguments.get("limit", 20))
        if query and tag is None:
            return _result(
                self.name,
                self.store.search_memory(
                    query,
                    kinds={kind} if kind else None,
                    limit=limit,
                ),
            )
        return _result(
            self.name,
            self.store.list_memory(kind=kind, tag=tag, limit=limit),
        )


class ResearchEvidenceRecordTool(Tool):
    def __init__(self, store: ResearchMemoryStore) -> None:
        self.store = store

    @property
    def name(self) -> str:
        return "research_evidence_record"

    @property
    def description(self) -> str:
        return (
            "Record shared evidence for multi-agent or long research tasks: citation snippets, "
            "intermediate findings, conflicting claims, or observations that need cross-task reuse."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": sorted(ResearchMemoryStore.EVIDENCE_KINDS),
                },
                "content": {"type": "string"},
                "source_refs": {"type": "array", "items": {"type": "string"}},
                "agent_id": {"type": "string"},
                "task_id": {"type": "string"},
                "status": {"type": "string"},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            },
            "required": ["kind", "content"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            return _result(self.name, self.store.record_evidence(arguments))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class ResearchEvidenceListTool(Tool):
    def __init__(self, store: ResearchMemoryStore) -> None:
        self.store = store

    @property
    def name(self) -> str:
        return "research_evidence_list"

    @property
    def description(self) -> str:
        return "Search or list shared research evidence, optionally filtered by kind or task_id."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": sorted(ResearchMemoryStore.EVIDENCE_KINDS)},
                "task_id": {"type": "string"},
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        kind = str(arguments.get("kind", "")).strip() or None
        task_id = str(arguments.get("task_id", "")).strip() or None
        query = str(arguments.get("query", "")).strip()
        limit = int(arguments.get("limit", 20))
        if query and task_id is None:
            return _result(
                self.name,
                self.store.search_evidence(
                    query,
                    kinds={kind} if kind else None,
                    limit=limit,
                ),
            )
        return _result(
            self.name,
            self.store.list_evidence(kind=kind, task_id=task_id, limit=limit),
        )


def create_research_memory_tools(store: ResearchMemoryStore) -> list[Tool]:
    return [
        ResearchMemoryRecordTool(store),
        ResearchMemoryListTool(store),
        ResearchEvidenceRecordTool(store),
        ResearchEvidenceListTool(store),
    ]
