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


class _ResearchRecordTool(Tool):
    evidence = False

    def __init__(self, store: ResearchMemoryStore) -> None:
        self.store = store

    @property
    def parameters(self) -> dict[str, Any]:
        fields = {
            "content": {"type": "string", "minLength": 1},
            "source_refs": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        }
        schema = {"type": "object", "properties": fields, "additionalProperties": False}
        if self.evidence:
            fields.update({
                "kind": {"type": "string", "enum": sorted(self.store.EVIDENCE_KINDS - {"paper_metadata"})},
                "agent_id": {"type": "string"},
                "task_id": {"type": "string"},
                "status": {"type": "string", "not": {"enum": ["verified", "library"]}},
            })
            schema["required"] = ["kind", "content"]
        else:
            fields.update({
                "kind": {"type": "string", "enum": sorted(
                    self.store.MEMORY_KINDS - {"verified_knowledge", "research_profile"},
                )},
                "retire_id": {"type": "string", "minLength": 1},
                "tags": {"type": "array", "items": {"type": "string"}},
            })
            schema["oneOf"] = [
                {"required": ["kind", "content"], "not": {"required": ["retire_id"]}},
                {"required": ["retire_id"], "maxProperties": 1},
            ]
        return schema

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            if "retire_id" in arguments:
                if self.evidence or len(arguments) != 1:
                    raise ValueError("Only a memory can be retired, separate from a correction")
                self.store.retire_memory(arguments["retire_id"])
                return _result(self.name, {"retired": arguments["retire_id"]})
            properties = self.parameters["properties"]
            fields = {key: arguments[key] for key in properties if key in arguments}
            if fields.get("kind") not in properties["kind"]["enum"]:
                raise ValueError("A valid unverified kind and content are required")
            fields.update(origin="agent_tool", session_key=ctx.session_key)
            if ctx.session_key:
                fields["source_refs"] = list(dict.fromkeys([
                    *fields.get("source_refs", []), f"session:{ctx.session_key}",
                ]))
            record = self.store.record_evidence if self.evidence else self.store.record_memory
            return _result(self.name, record(fields))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class ResearchMemoryRecordTool(_ResearchRecordTool):
    name = "research_memory_record"
    description = (
        "Save durable research decisions, plans, open questions or conclusions. Exclude raw chunks, "
        "session-only context and unverified guesses. To withdraw a note on user request, supply "
        "only retire_id from research_memory_list. It leaves recall and retains its audit history."
    )


class ResearchEvidenceRecordTool(_ResearchRecordTool):
    name = "research_evidence_record"
    evidence = True
    description = (
        "Share a citation, observation, conflict or intermediate finding across tasks. "
        "Only grounded workflow verification can promote a record to verified."
    )


class _ResearchListTool(Tool):
    read_only = True
    evidence = False

    def __init__(self, store: ResearchMemoryStore) -> None:
        self.store = store

    @property
    def parameters(self) -> dict[str, Any]:
        kinds = self.store.EVIDENCE_KINDS if self.evidence else self.store.MEMORY_KINDS
        return {
            "type": "object", "additionalProperties": False,
            "properties": {
                "kind": {"type": "string", "enum": sorted(kinds)},
                "task_id" if self.evidence else "tag": {"type": "string"},
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            },
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        kind = arguments.get("kind")
        items = self.store.lookup(
            evidence=self.evidence, query=str(arguments.get("query", "")).strip() or None,
            kinds={kind} if kind else None, tag=arguments.get("tag"),
            task_id=arguments.get("task_id"), limit=int(arguments.get("limit", 20)),
        )
        return _result(self.name, items)


class ResearchMemoryListTool(_ResearchListTool):
    name = "research_memory_list"
    description = "Search or list long-term research memory, optionally filtered by kind or tag."


class ResearchEvidenceListTool(_ResearchListTool):
    name = "research_evidence_list"
    evidence = True
    description = "Search or list shared evidence, optionally filtered by kind or task_id."


def create_research_memory_tools(store: ResearchMemoryStore) -> list[Tool]:
    return [
        ResearchMemoryRecordTool(store),
        ResearchMemoryListTool(store),
        ResearchEvidenceRecordTool(store),
        ResearchEvidenceListTool(store),
    ]
