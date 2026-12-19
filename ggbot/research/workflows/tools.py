"""Agent tools for Deep Research workflow runs."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.workflows.agent_team import DeepResearchAgentTeam
from ggbot.research.workflows.reporting import writer_claim_pool
from ggbot.research.workflows.service import DeepResearchService
from ggbot.research.workflows.workspace import DeepResearchWorkspace
from ggbot.tools.base import Tool, ToolContext


def _result(name: str, value: Any, *, error: bool = False) -> ToolResult:
    output = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return ToolResult(tool_call_id="", name=name, output=output, is_error=error)


class DeepResearchContextTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_context"

    @property
    def description(self) -> str:
        return (
            "Load the Deep Research run objective, budget, relevant research memory, "
            "shared evidence, and paper-library policy before planning."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        }

    @property
    def read_only(self) -> bool:
        return False

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            value = self.store.context_snapshot(str(arguments["run_id"]))
            rag = self.store.rag_client
            if rag is not None:
                value["paper_library"] = await rag.stats(collection=value["run"].get("collection") or None)
            return _result(self.name, value)
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class _RunWriteTool(Tool):
    """One validated write to a specific workspace operation, fixed at registration."""

    exclusive = True

    def __init__(self, write: Callable[[str, dict[str, Any]], dict[str, Any]]) -> None:
        self._write = write

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        data = dict(arguments)
        run_id = data.pop("run_id", "")
        try:
            return _result(self.name, self._write(run_id, data))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


def _task_fields() -> dict[str, Any]:
    return {
        "task_id": {"type": "string"},
        "question": {"type": "string"},
        "task_type": {"type": "string", "enum": sorted(DeepResearchWorkspace.TASK_TYPES)},
        "dependencies": {"type": "array", "items": {"type": "string"}},
        "required_evidence": {"type": "array", "items": {"type": "string"}},
        "source_priority": {"type": "array", "items": {"type": "string"}},
        "priority": {"type": "integer", "minimum": 1, "maximum": 5},
    }


class DeepResearchPlanSaveTool(_RunWriteTool):
    name = "deepresearch_plan_save"
    description = "Save the research brief and initial DAG before running workers."

    @property
    def parameters(self) -> dict[str, Any]:
        task_schema = {
            "type": "object",
            "properties": _task_fields(),
            "required": ["question"],
        }
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "research_brief": {"type": "object"},
                "tasks": {"type": "array", "items": task_schema},
                "report_sections": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["run_id", "tasks"],
        }


class DeepResearchTaskUpdateTool(_RunWriteTool):
    name = "deepresearch_task_update"
    description = "Update one DAG task, including follow-up searches created during repair."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                **_task_fields(),
                "status": {"type": "string", "enum": ["pending", "running", "completed", "failed", "blocked"]},
                "summary": {"type": "string"},
                "notes": {"type": "string"},
                "unresolved_questions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["run_id", "task_id"],
        }


class DeepResearchSchedulerStatusTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_scheduler_status"

    @property
    def description(self) -> str:
        return (
            "Inspect Deep Research DAG scheduler state: ready tasks, running tasks, completed tasks, "
            "deadlocks, dynamic repair budget, and tool-call budget use."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            return _result(self.name, self.store.scheduler_snapshot(str(arguments["run_id"])))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class _WorkflowTool(Tool):
    exclusive = True

    def __init__(self, service: DeepResearchService) -> None:
        self.service = service


class DeepResearchRunReadyTool(_WorkflowTool):
    name = "deepresearch_run_ready"
    description = (
        "Run one ready DAG wave. local_rag retrieves paper evidence locally. "
        "agent_team, when available, makes bounded worker LLM calls. Neither writes the report."
    )

    @property
    def parameters(self) -> dict[str, Any]:
        modes = ["local_rag"]
        if self.service.agent_team is not None:
            modes.append("agent_team")
        return {
            "type": "object", "additionalProperties": False,
            "properties": {
                "run_id": {"type": "string", "minLength": 1},
                "mode": {"type": "string", "enum": modes},
            },
            "required": ["run_id", "mode"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = arguments["run_id"]
            mode = arguments.get("mode")
            if mode not in {"local_rag", "agent_team"}:
                raise ValueError("Specify mode=local_rag or mode=agent_team")
            results = await self.service.run_research_tasks(
                run_id, max_waves=1, use_agent_team=mode == "agent_team",
            )
            return _result(self.name, {
                "run_id": run_id, "mode": mode,
                "results": [result.to_dict() for result in results],
                "scheduler": self.service.workspace.scheduler_snapshot(run_id),
            })
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchEvidenceRecordTool(_RunWriteTool):
    name = "deepresearch_evidence_record"
    description = "Record an exact source span with its identity, citation and available page or section."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "task_id": {"type": "string"},
                "claim_id": {"type": "string"},
                "evidence_id": {"type": "string", "minLength": 1},
                "source_id": {"type": "string"},
                "chunk_id": {"type": "string"},
                "source_type": {"type": "string"},
                "title": {"type": "string"},
                "url": {"type": "string"},
                "page": {"type": ["integer", "null"]},
                "section": {"type": "string"},
                "table": {"type": "string"},
                "figure": {"type": "string"},
                "citation": {"type": "string"},
                "evidence_span": {"type": "string"},
                "relation": {"type": "string", "enum": ["support", "contradict", "context"]},
                "retrieval_score": {"type": ["number", "null"]},
                "bm25_score": {"type": ["number", "null"]},
                "dense_score": {"type": ["number", "null"]},
                "rrf_score": {"type": ["number", "null"]},
                "metadata": {"type": "object"},
            },
            "required": ["run_id", "evidence_span"],
        }


class DeepResearchClaimRecordTool(_RunWriteTool):
    name = "deepresearch_claim_record"
    description = "Link one atomic claim to evidence. Label untested hypotheses explicitly."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "claim_id": {"type": "string"},
                "task_id": {"type": "string"},
                "statement": {"type": "string"},
                "claim_type": {"type": "string", "enum": sorted(DeepResearchWorkspace.CLAIM_TYPES)},
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "status": {"type": "string", "enum": sorted(DeepResearchWorkspace.CLAIM_STATUS)},
                "issues": {"type": "array", "items": {"type": "string"}},
                "revised_claim": {"type": "string"},
            },
            "required": ["run_id", "statement", "claim_type"],
        }


class DeepResearchVerificationRecordTool(_RunWriteTool):
    name = "deepresearch_verification_record"
    description = "Record a review decision and optional Red-Blue findings for one claim."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "claim_id": {"type": "string"},
                "status": {"type": "string", "enum": sorted(DeepResearchWorkspace.CLAIM_STATUS)},
                "accepted_evidence_ids": {"type": "array", "items": {"type": "string"}},
                "issues": {"type": "array", "items": {"type": "string"}},
                "revised_claim": {"type": "string"},
                "repair_queries": {"type": "array", "items": {"type": "string"}},
                "risk_score": {"type": "integer", "minimum": 0},
                "red_team_issues": {"type": "array", "items": {"type": "object"}},
                "blue_repair_decisions": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["run_id", "claim_id", "status"],
        }


class DeepResearchVerifyClaimsTool(_WorkflowTool):
    @property
    def name(self) -> str:
        return "deepresearch_verify_claims"

    @property
    def description(self) -> str:
        return (
            "Verify claims against source text and citations, with optional Red-Blue review "
            "and repair tasks. Interpretations need independent model review."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "claim_ids": {"type": "array", "items": {"type": "string"}},
                "include_red_blue": {"type": "boolean"},
                "create_repair_tasks": {"type": "boolean"},
            },
            "required": ["run_id"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            return _result(self.name, await self.service.verify_claims(**arguments))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchVerifiedClaimPoolTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_verified_claim_pool"

    @property
    def description(self) -> str:
        return (
            "Get supported or revised claims, tentative hypotheses, disputes and accepted evidence for writing."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run = self.store.get_run(str(arguments["run_id"]))
            if run is None:
                raise ValueError("deep research run not found")
            return _result(self.name, writer_claim_pool(run))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchReportTool(_WorkflowTool):
    name = "deepresearch_report"
    description = (
        "Preview or finish a verified Chinese Markdown report. A supplied final_report "
        "is kept separately as an unverified draft."
    )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object", "additionalProperties": False,
            "properties": {
                "run_id": {"type": "string", "minLength": 1},
                "action": {"type": "string", "enum": ["preview", "finish"]},
                "status": {"type": "string", "enum": ["completed", "failed", "needs_repair"]},
                "final_report": {"type": "string"},
                "unresolved_questions": {"type": "array", "items": {"type": "string"}},
                "next_actions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["run_id", "action"],
            "if": {"properties": {"action": {"const": "finish"}}},
            "then": {"required": ["status"]},
            "else": {"maxProperties": 2},
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            data = dict(arguments)
            action = data.pop("action", None)
            if action == "preview" and set(data) == {"run_id"}:
                return _result(self.name, self.service.draft_report(**data))
            if action == "finish" and "status" in data:
                return _result(self.name, self.service.draft_report(finish=True, **data))
            raise ValueError("Use preview with only run_id or finish with an explicit status")
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchMemoryWritebackTool(_WorkflowTool):
    @property
    def name(self) -> str:
        return "deepresearch_memory_writeback"

    @property
    def description(self) -> str:
        return (
            "Write supported facts, tentative hypotheses and unresolved questions to memory. "
            "Use dry_run to preview."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "include_hypotheses": {"type": "boolean"},
                "include_open_questions": {"type": "boolean"},
                "dry_run": {"type": "boolean"},
            },
            "required": ["run_id"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            return _result(self.name, self.service.write_memory(**arguments))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchRunListTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_run_list"

    @property
    def description(self) -> str:
        return "List recent Deep Research workflow runs and their status."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 30}},
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return _result(self.name, self.store.list_runs(limit=int(arguments.get("limit", 10))))


def create_deepresearch_tools(
    workspace: DeepResearchWorkspace,
    *,
    agent_team: DeepResearchAgentTeam | None = None,
    service: DeepResearchService | None = None,
) -> list[Tool]:
    service = service or DeepResearchService(workspace, agent_team=agent_team)
    return [
        DeepResearchContextTool(workspace),
        DeepResearchPlanSaveTool(workspace.save_plan),
        DeepResearchTaskUpdateTool(workspace.update_task),
        DeepResearchSchedulerStatusTool(workspace),
        DeepResearchRunReadyTool(service),
        DeepResearchEvidenceRecordTool(workspace.record_evidence),
        DeepResearchClaimRecordTool(workspace.record_claim),
        DeepResearchVerificationRecordTool(workspace.record_verification),
        DeepResearchVerifyClaimsTool(service),
        DeepResearchVerifiedClaimPoolTool(workspace),
        DeepResearchReportTool(service),
        DeepResearchMemoryWritebackTool(service),
        DeepResearchRunListTool(workspace),
    ]
