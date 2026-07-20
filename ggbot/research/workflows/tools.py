"""Agent tools for Deep Research workflow runs."""

from __future__ import annotations

import json
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.workflows.agent_team import AgentTeamResearchWorker, DeepResearchAgentTeam
from ggbot.research.workflows.memory_writer import VerifiedMemoryWriter
from ggbot.research.workflows.reporting import ReportWriter, writer_claim_pool
from ggbot.research.workflows.scheduler import DAGScheduler
from ggbot.research.workflows.verifier import ClaimEvidenceVerifier
from ggbot.research.workflows.worker import PaperRAGResearchWorker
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


class DeepResearchPlanSaveTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_plan_save"

    @property
    def description(self) -> str:
        return (
            "Save the structured ResearchBrief and initial dynamic DAG for a Deep Research run. "
            "Use this before running worker tasks."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        task_schema = {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "question": {"type": "string"},
                "task_type": {
                    "type": "string",
                    "enum": sorted(DeepResearchWorkspace.TASK_TYPES),
                },
                "dependencies": {"type": "array", "items": {"type": "string"}},
                "required_evidence": {"type": "array", "items": {"type": "string"}},
                "source_priority": {"type": "array", "items": {"type": "string"}},
                "priority": {"type": "integer", "minimum": 1, "maximum": 5},
            },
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

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            data = dict(arguments)
            data.pop("run_id", None)
            return _result(self.name, self.store.save_plan(run_id, data))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchTaskUpdateTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_task_update"

    @property
    def description(self) -> str:
        return (
            "Update a Deep Research DAG task, including dynamic补检 tasks inserted during repair."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "task_id": {"type": "string"},
                "question": {"type": "string"},
                "task_type": {"type": "string", "enum": sorted(DeepResearchWorkspace.TASK_TYPES)},
                "dependencies": {"type": "array", "items": {"type": "string"}},
                "required_evidence": {"type": "array", "items": {"type": "string"}},
                "source_priority": {"type": "array", "items": {"type": "string"}},
                "priority": {"type": "integer", "minimum": 1, "maximum": 5},
                "status": {"type": "string", "enum": ["pending", "running", "completed", "failed", "blocked"]},
                "summary": {"type": "string"},
                "notes": {"type": "string"},
                "unresolved_questions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["run_id", "task_id"],
        }

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            data = dict(arguments)
            data.pop("run_id", None)
            return _result(self.name, self.store.update_task(run_id, data))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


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


class DeepResearchSchedulerRunReadyTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_scheduler_run_ready"

    @property
    def description(self) -> str:
        return (
            "Run the current Deep Research DAG ready frontier with the local paper-RAG Research Worker. "
            "The worker only returns EvidencePackage data; it does not write the final report."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        }

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            run = self.store.get_run(run_id)
            if run is None:
                raise ValueError("deep research run not found")
            budget = dict(run.get("budget", {}))
            scheduler_state = dict(run.get("scheduler", {}))
            scheduler = DAGScheduler(
                self.store,
                PaperRAGResearchWorker(self.store.rag_client),
                max_concurrency=int(budget.get("max_workers", 4)),
                node_timeout_seconds=float(scheduler_state.get("node_timeout_seconds", 180)),
                max_retries=int(scheduler_state.get("max_retries", 1)),
            )
            results = await scheduler.run_ready_tasks(run_id)
            return _result(self.name, {
                "run_id": run_id,
                "results": [result.to_dict() for result in results],
                "scheduler": self.store.scheduler_snapshot(run_id),
            })
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchAgentTeamRunReadyTool(Tool):
    def __init__(
        self,
        workspace: DeepResearchWorkspace,
        agent_team: DeepResearchAgentTeam,
    ) -> None:
        self.store = workspace
        self.agent_team = agent_team

    @property
    def name(self) -> str:
        return "deepresearch_agent_team_run_ready"

    @property
    def description(self) -> str:
        return (
            "Run the current ready Deep Research DAG frontier by spawning one bounded LLM "
            "Worker Agent per ready task. Each Worker Agent receives only worker-safe tools "
            "and must persist evidence/claims through structured Deep Research tools."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        }

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            run = self.store.get_run(run_id)
            if run is None:
                raise ValueError("deep research run not found")
            budget = dict(run.get("budget", {}))
            scheduler_state = dict(run.get("scheduler", {}))
            scheduler = DAGScheduler(
                self.store,
                AgentTeamResearchWorker(self.agent_team),
                max_concurrency=int(budget.get("max_workers", 4)),
                node_timeout_seconds=float(scheduler_state.get("node_timeout_seconds", 180)),
                max_retries=int(scheduler_state.get("max_retries", 1)),
            )
            results = await scheduler.run_ready_tasks(run_id)
            return _result(self.name, {
                "run_id": run_id,
                "results": [result.to_dict() for result in results],
                "scheduler": self.store.scheduler_snapshot(run_id),
                "agent_team": True,
            })
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchEvidenceRecordTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_evidence_record"

    @property
    def description(self) -> str:
        return (
            "Record a traceable evidence snippet for a Deep Research task or claim. "
            "Evidence must include the exact span used, source identity, and page/section when available."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "task_id": {"type": "string"},
                "claim_id": {"type": "string"},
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

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            data = dict(arguments)
            data.pop("run_id", None)
            return _result(self.name, self.store.record_evidence(run_id, data))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchClaimRecordTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_claim_record"

    @property
    def description(self) -> str:
        return (
            "Record an atomic Deep Research claim linked to evidence. Claims must be one of "
            "reported_fact, comparative_synthesis, research_hypothesis, or experiment_recommendation."
        )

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

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            data = dict(arguments)
            data.pop("run_id", None)
            return _result(self.name, self.store.record_claim(run_id, data))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchVerificationRecordTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_verification_record"

    @property
    def description(self) -> str:
        return (
            "Record deterministic, semantic, and optional Red-Blue verification for a Deep Research claim."
        )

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

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            data = dict(arguments)
            data.pop("run_id", None)
            return _result(self.name, self.store.record_verification(run_id, data))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchVerifyClaimsTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace
        self.verifier = ClaimEvidenceVerifier()

    @property
    def name(self) -> str:
        return "deepresearch_verify_claims"

    @property
    def description(self) -> str:
        return (
            "Run deterministic Claim-Evidence verification for open Deep Research claims. "
            "Checks evidence links, primary paper sources, traceable citations, comparison context, "
            "conflicts, risk score, and optional Red-Blue repair decisions."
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

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            run = self.store.get_run(run_id)
            if run is None:
                raise ValueError("deep research run not found")
            claim_ids = _str_list(arguments.get("claim_ids"))
            results = self.verifier.verify_run(
                run,
                claim_ids=claim_ids or None,
                include_red_blue=bool(arguments.get("include_red_blue", True)),
            )
            claims_by_id = {
                str(claim.get("claim_id", "")): claim
                for claim in run.get("claims", [])
            }
            records = [
                self.store.record_verification(run_id, result.as_record())
                for result in results
            ]
            inserted_repair_tasks = []
            repair_insert_error = ""
            if bool(arguments.get("create_repair_tasks", False)):
                repair_tasks = []
                for result in results:
                    claim = claims_by_id.get(result.claim_id, {})
                    for query in result.repair_queries[:2]:
                        task: dict[str, Any] = {
                            "question": f"补检 claim {result.claim_id}: {query}",
                            "task_type": "counter_evidence",
                            "repair_for_claim_id": result.claim_id,
                            "source_priority": ["paper_library_rag", "academic_search", "web_search"],
                        }
                        task_id = str(claim.get("task_id", "")).strip()
                        if task_id:
                            task["dependencies"] = [task_id]
                        repair_tasks.append(task)
                if repair_tasks:
                    try:
                        inserted_repair_tasks = self.store.insert_repair_tasks(
                            run_id,
                            repair_tasks,
                            default_dependency="",
                        )
                    except ValueError as exc:
                        repair_insert_error = str(exc)
            return _result(self.name, {
                "run_id": run_id,
                "verified": records,
                "inserted_repair_tasks": inserted_repair_tasks,
                "repair_insert_error": repair_insert_error,
            })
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
            "Return the restricted writer-facing claim pool: supported claims, revised partially "
            "supported claims, explicitly tentative hypotheses, unresolved dispute summaries, and "
            "their accepted traceable evidence."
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


class DeepResearchDraftReportTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace
        self.writer = ReportWriter()

    @property
    def name(self) -> str:
        return "deepresearch_draft_report"

    @property
    def description(self) -> str:
        return (
            "Draft the final Chinese Markdown report from the restricted verified claim pool. "
            "The report includes traceable claim/evidence markers and excludes rejected claim text."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "finish": {"type": "boolean"},
                "status": {"type": "string", "enum": ["completed", "failed", "needs_repair"]},
            },
            "required": ["run_id"],
        }

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            run = self.store.get_run(run_id)
            if run is None:
                raise ValueError("deep research run not found")
            draft = self.writer.draft(run)
            if bool(arguments.get("finish", False)):
                draft["finished_run"] = self.store.finish_run(run_id, {
                    "status": str(arguments.get("status", "completed")),
                    "summary": draft["summary"],
                    "final_report": draft["final_report"],
                    "unresolved_questions": draft["unresolved_questions"],
                    "next_actions": draft["next_actions"],
                })
            return _result(self.name, draft)
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchMemoryWritebackTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_memory_writeback"

    @property
    def description(self) -> str:
        return (
            "Write verified Deep Research outputs into research memory. Only supported factual claims "
            "become verified_knowledge; hypotheses are tentative; unresolved disputes become open questions "
            "or conflict evidence."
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

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            if self.store.memory_store is None:
                raise ValueError("research memory store is not configured")
            run = self.store.get_run(str(arguments["run_id"]))
            if run is None:
                raise ValueError("deep research run not found")
            writer = VerifiedMemoryWriter(self.store.memory_store)
            return _result(self.name, writer.write_from_run(
                run,
                include_hypotheses=bool(arguments.get("include_hypotheses", True)),
                include_open_questions=bool(arguments.get("include_open_questions", True)),
                dry_run=bool(arguments.get("dry_run", False)),
            ))
        except (TypeError, ValueError) as exc:
            return _result(self.name, str(exc), error=True)


class DeepResearchFinishRunTool(Tool):
    def __init__(self, workspace: DeepResearchWorkspace) -> None:
        self.store = workspace

    @property
    def name(self) -> str:
        return "deepresearch_finish_run"

    @property
    def description(self) -> str:
        return "Finish a Deep Research run and save its final Chinese Markdown report."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "status": {"type": "string", "enum": ["completed", "failed", "needs_repair"]},
                "summary": {"type": "string"},
                "final_report": {"type": "string"},
                "unresolved_questions": {"type": "array", "items": {"type": "string"}},
                "next_actions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["run_id", "status"],
        }

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            run_id = str(arguments["run_id"])
            data = dict(arguments)
            data.pop("run_id", None)
            return _result(self.name, self.store.finish_run(run_id, data))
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
) -> list[Tool]:
    tools: list[Tool] = [
        DeepResearchContextTool(workspace),
        DeepResearchPlanSaveTool(workspace),
        DeepResearchTaskUpdateTool(workspace),
        DeepResearchSchedulerStatusTool(workspace),
        DeepResearchSchedulerRunReadyTool(workspace),
        DeepResearchEvidenceRecordTool(workspace),
        DeepResearchClaimRecordTool(workspace),
        DeepResearchVerificationRecordTool(workspace),
        DeepResearchVerifyClaimsTool(workspace),
        DeepResearchVerifiedClaimPoolTool(workspace),
        DeepResearchDraftReportTool(workspace),
        DeepResearchMemoryWritebackTool(workspace),
        DeepResearchFinishRunTool(workspace),
        DeepResearchRunListTool(workspace),
    ]
    if agent_team is not None:
        tools.insert(5, DeepResearchAgentTeamRunReadyTool(workspace, agent_team))
    return tools


def _str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return []
