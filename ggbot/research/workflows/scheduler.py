"""Lightweight async DAG scheduler for Deep Research."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Protocol

from .workspace import ToolBudgetExhausted


@dataclass
class TaskResult:
    """Structured result returned by a research worker."""

    task_id: str
    status: str = "completed"
    summary: str = ""
    notes: str = ""
    evidence: list[dict[str, Any]] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)
    repair_tasks: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: int = 0
    search_calls: int = 0
    full_reads: int = 0
    error: str = ""
    error_type: str = ""
    retryable: bool = False

    @classmethod
    def from_value(cls, value: Any, *, task_id: str) -> "TaskResult":
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(
                task_id=str(value.get("task_id", task_id)),
                status=str(value.get("status", "completed")),
                summary=str(value.get("summary", "")),
                notes=str(value.get("notes", "")),
                evidence=list(value.get("evidence", [])),
                claims=list(value.get("claims", [])),
                unresolved_questions=[
                    str(item).strip()
                    for item in value.get("unresolved_questions", [])
                    if str(item).strip()
                ],
                repair_tasks=list(value.get("repair_tasks", [])),
                tool_calls=int(value.get("tool_calls", 0)),
                search_calls=int(value.get("search_calls", 0)),
                full_reads=int(value.get("full_reads", 0)),
                error=str(value.get("error", "")),
                error_type=str(value.get("error_type", "")),
                retryable=bool(
                    value.get(
                        "retryable",
                        str(value.get("status", "completed")) in {"failed", "blocked"},
                    )
                ),
            )
        return cls(task_id=task_id, summary=str(value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "summary": self.summary,
            "notes": self.notes,
            "evidence": self.evidence,
            "claims": self.claims,
            "unresolved_questions": self.unresolved_questions,
            "repair_tasks": self.repair_tasks,
            "tool_calls": self.tool_calls,
            "search_calls": self.search_calls,
            "full_reads": self.full_reads,
            "error": self.error,
            "error_type": self.error_type,
            "retryable": self.retryable,
        }


@dataclass
class SchedulerContext:
    """Context passed to a Deep Research worker."""

    run_id: str
    budget: dict[str, Any]
    budget_used: dict[str, Any]
    workspace: Any
    charged_calls: int = 0

    def charge_tools(self, count: int) -> None:
        self.workspace.charge_tool_calls(self.run_id, count)
        self.charged_calls += count


class ResearchWorker(Protocol):
    async def run_task(
        self,
        task: dict[str, Any],
        run: dict[str, Any],
        context: SchedulerContext,
    ) -> TaskResult | dict[str, Any] | str:
        """Run a single DAG task and return structured findings."""


class DAGScheduler:
    """Run ready DAG tasks with bounded concurrency, timeout, and retry."""

    def __init__(
        self,
        workspace: Any,
        worker: ResearchWorker,
        *,
        max_concurrency: int = 4,
        node_timeout_seconds: float = 180,
        max_retries: int = 1,
    ) -> None:
        self.workspace = workspace
        self.worker = worker
        self.max_concurrency = max(1, min(4, int(max_concurrency)))
        self.node_timeout_seconds = max(1.0, float(node_timeout_seconds))
        self.max_retries = max(0, int(max_retries))

    async def run_ready_tasks(self, run_id: str) -> list[TaskResult]:
        """Run the currently ready task frontier once."""
        ready = self.workspace.claim_ready_tasks(run_id, self.max_concurrency)
        if not ready:
            return []

        results: list[TaskResult] = []
        async with asyncio.TaskGroup() as group:
            futures = [
                group.create_task(self._run_one(run_id, task), name=f"research:{task['task_id']}")
                for task in ready
            ]
        for future in futures:
            results.append(future.result())
        return results

    async def run_until_blocked(self, run_id: str, *, max_waves: int = 20) -> list[TaskResult]:
        """Run ready frontiers until no more tasks can run or the wave limit is hit."""
        all_results: list[TaskResult] = []
        for _ in range(max(1, max_waves)):
            wave = await self.run_ready_tasks(run_id)
            if not wave:
                break
            all_results.extend(wave)
            snapshot = self.workspace.scheduler_snapshot(run_id)
            if not snapshot["unfinished_task_ids"]:
                break
        return all_results

    async def _run_one(self, run_id: str, task: dict[str, Any]) -> TaskResult:
        live_task = task
        run = self.workspace.get_run(run_id)
        context = SchedulerContext(
            run_id=run_id,
            budget=dict(run.get("budget", {})),
            budget_used=dict(run.get("budget_used", {})),
            workspace=self.workspace,
        )
        try:
            value = await asyncio.wait_for(
                self.worker.run_task(live_task, run, context),
                timeout=self.node_timeout_seconds,
            )
            result = TaskResult.from_value(value, task_id=live_task["task_id"])
        except ToolBudgetExhausted as exc:
            result = TaskResult(task_id=task["task_id"], status="blocked", error=str(exc))
        except TimeoutError:
            result = TaskResult(
                task_id=live_task["task_id"],
                status="failed",
                error=f"task timed out after {self.node_timeout_seconds:g}s",
                error_type="TimeoutError",
                retryable=True,
            )
        except Exception as exc:
            detail = str(exc).strip()
            result = TaskResult(
                task_id=live_task["task_id"],
                status="failed",
                error=detail or type(exc).__name__,
                error_type=type(exc).__name__,
                retryable=True,
            )

        cycle_attempts = int(live_task.get("cycle_attempts", 1))
        if (
            result.status == "failed"
            and result.retryable
            and cycle_attempts <= self.max_retries
        ):
            self.workspace.defer_task_retry(run_id, live_task["task_id"], result.error)
            return TaskResult(
                task_id=live_task["task_id"],
                status="pending",
                error=result.error,
            )

        try:
            self.workspace.apply_task_result(run_id, result.to_dict(), charged_calls=context.charged_calls)
        except ToolBudgetExhausted as exc:
            result = TaskResult(task_id=task["task_id"], status="blocked", error=str(exc))
            self.workspace.apply_task_result(run_id, result.to_dict())
        return result
