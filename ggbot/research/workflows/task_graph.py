"""Validate and update the tasks, budgets and evidence in a Deep Research run."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _confidence(value: Any) -> str:
    confidence = str(value).strip().lower()
    return confidence if confidence in {"low", "medium", "high"} else "medium"


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class TaskGraph:
    """Validate and update the tasks, budgets and evidence in a Deep Research run."""

    TASK_TYPES = {
        "background",
        "method_review",
        "comparison",
        "counter_evidence",
        "idea_analysis",
        "experiment_design",
        "verification",
    }

    CLAIM_TYPES = {
        "reported_fact",
        "comparative_synthesis",
        "research_hypothesis",
        "experiment_recommendation",
    }

    CLAIM_STATUS = {
        "open",
        "supported",
        "partially_supported",
        "contradicted",
        "insufficient_evidence",
        "invalid_comparison",
        "dropped",
    }

    @staticmethod
    def default_budget() -> dict[str, Any]:
        return {
            "max_workers": 4,
            "max_tool_calls": 40,
            "max_search_calls_per_task": 5,
            "max_full_reads_per_task": 3,
            "max_verification_rounds": 2,
            "max_dynamic_nodes_ratio": 0.5,
        }

    def _recover_interrupted_tasks(self, run: dict[str, Any]) -> None:
        """Requeue only interrupted/transiently failed nodes on outer resume."""
        self._ensure_runtime_defaults(run)
        now = _now()
        for task in run.get("tasks", []):
            status = str(task.get("status", "pending"))
            recoverable = status == "running" or (
                status in {"failed", "blocked"} and bool(task.get("retryable"))
            )
            if not recoverable:
                continue
            recoveries = int(task.get("recovery_attempts", 0))
            if recoveries >= 2:
                if status == "running":
                    task["status"] = "failed"
                    task["failed_at"] = now
                    task["last_error"] = (
                        task.get("last_error")
                        or "interrupted task exhausted recovery cycles"
                    )
                    task["retryable"] = False
                    self._close_task_attempt(task, "failed", task["last_error"])
                continue
            previous_error = str(task.get("last_error", "")).strip()
            interruption = previous_error or "interrupted before task result checkpoint"
            self._close_task_attempt(task, "interrupted", interruption)
            task["status"] = "pending"
            task["cycle_attempts"] = 0
            task["recovery_attempts"] = recoveries + 1
            task["last_error"] = interruption
            task["retryable"] = True
            task["failed_at"] = ""
            task["updated_at"] = now

    @staticmethod
    def _close_task_attempt(task: dict[str, Any], status: str, error: str) -> None:
        history = task.setdefault("attempt_history", [])
        if not history or history[-1].get("status") != "running":
            return
        history[-1]["status"] = status
        history[-1]["finished_at"] = _now()
        history[-1]["error"] = str(error)

    @staticmethod
    def _empty_budget_used() -> dict[str, int]:
        return {
            "tool_calls": 0,
            "search_calls": 0,
            "full_reads": 0,
        }

    @staticmethod
    def _default_scheduler_state() -> dict[str, Any]:
        return {
            "node_timeout_seconds": 180,
            "max_retries": 1,
            "initial_task_count": 0,
            "dynamic_tasks_created": 0,
            "last_deadlock_reason": "",
        }

    def _ensure_runtime_defaults(self, run: dict[str, Any]) -> None:
        run["budget"] = self._normalise_budget(run.get("budget"))
        run["budget_used"] = {
            **self._empty_budget_used(),
            **dict(run.get("budget_used", {})),
        }
        run["scheduler"] = {
            **self._default_scheduler_state(),
            **dict(run.get("scheduler", {})),
        }
        if not run["scheduler"].get("initial_task_count"):
            run["scheduler"]["initial_task_count"] = len([
                task for task in run.get("tasks", []) if not task.get("dynamic")
            ])
        for task in run.get("tasks", []):
            task.setdefault("cycle_attempts", int(task.get("attempts", 0)))
            task.setdefault("recovery_attempts", 0)
            task.setdefault("retryable", False)
            task.setdefault("last_error_type", "")
            task.setdefault("attempt_history", [])

    def _normalise_budget(self, value: Any) -> dict[str, Any]:
        budget = self.default_budget()
        if isinstance(value, dict):
            for key, default in budget.items():
                if key in value:
                    try:
                        budget[key] = type(default)(value[key])
                    except (TypeError, ValueError):
                        budget[key] = default
        budget["max_workers"] = max(1, min(4, int(budget["max_workers"])))
        budget["max_tool_calls"] = max(5, min(80, int(budget["max_tool_calls"])))
        budget["max_search_calls_per_task"] = max(1, min(10, int(budget["max_search_calls_per_task"])))
        budget["max_full_reads_per_task"] = max(1, min(6, int(budget["max_full_reads_per_task"])))
        budget["max_verification_rounds"] = max(1, min(3, int(budget["max_verification_rounds"])))
        return budget

    def _normalise_task(self, value: Any, index: int) -> dict[str, Any]:
        data = value if isinstance(value, dict) else {}
        task_id = str(data.get("task_id", "")).strip() or f"T{index}"
        question = str(data.get("question", "")).strip()
        if not question:
            raise ValueError("each task requires a question")
        return {
            "task_id": task_id,
            "question": question,
            "task_type": self._task_type(data.get("task_type", "background")),
            "dependencies": _str_list(data.get("dependencies")),
            "required_evidence": _str_list(data.get("required_evidence")),
            "source_priority": _str_list(data.get("source_priority")) or [
                "paper_library_rag",
                "academic_search",
                "web_search",
            ],
            "priority": max(1, min(5, int(data.get("priority", 3)))),
            "status": self._task_status(data.get("status", "pending")),
            "summary": str(data.get("summary", "")).strip(),
            "notes": str(data.get("notes", "")).strip(),
            "unresolved_questions": _str_list(data.get("unresolved_questions")),
            "dynamic": bool(data.get("dynamic", False)),
            "repair_for_claim_id": str(data.get("repair_for_claim_id", "")).strip(),
            "repair_round": max(0, int(data.get("repair_round", 0) or 0)),
            "attempts": max(0, int(data.get("attempts", 0) or 0)),
            "cycle_attempts": max(
                0,
                int(data.get("cycle_attempts", data.get("attempts", 0)) or 0),
            ),
            "recovery_attempts": max(0, int(data.get("recovery_attempts", 0) or 0)),
            "retryable": bool(data.get("retryable", False)),
            "last_error": str(data.get("last_error", "")).strip(),
            "last_error_type": str(data.get("last_error_type", "")).strip(),
            "attempt_history": list(data.get("attempt_history", []))
            if isinstance(data.get("attempt_history", []), list)
            else [],
            "created_at": str(data.get("created_at", "")).strip() or _now(),
            "updated_at": str(data.get("updated_at", "")).strip() or _now(),
            "started_at": str(data.get("started_at", "")).strip(),
            "completed_at": str(data.get("completed_at", "")).strip(),
            "failed_at": str(data.get("failed_at", "")).strip(),
        }

    def _validate_dag(self, tasks: list[dict[str, Any]]) -> None:
        ids = [task.get("task_id") for task in tasks]
        duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
        if duplicates:
            raise ValueError("duplicate task_id: " + ", ".join(duplicates))
        id_set = set(ids)
        missing = sorted({
            dep for task in tasks for dep in task.get("dependencies", []) if dep not in id_set
        })
        if missing:
            raise ValueError("missing task dependencies: " + ", ".join(missing))

        by_id = {task["task_id"]: task for task in tasks}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(task_id: str) -> int:
            if task_id in visiting:
                raise ValueError("cycle detected in research DAG")
            if task_id in visited:
                return 1 + max((visit(dep) for dep in by_id[task_id].get("dependencies", [])), default=0)
            visiting.add(task_id)
            depth = 1 + max((visit(dep) for dep in by_id[task_id].get("dependencies", [])), default=0)
            visiting.remove(task_id)
            visited.add(task_id)
            return depth

        depths = {task_id: visit(task_id) for task_id in by_id}
        max_depth = max(depths.values(), default=0)
        if max_depth > 3:
            raise ValueError("research DAG depth must be <= 3")

    def _task_by_id(self, run: dict[str, Any], task_id: str) -> dict[str, Any] | None:
        return next((task for task in run.get("tasks", []) if task.get("task_id") == task_id), None)

    def _require_task(self, run: dict[str, Any], task_id: str) -> dict[str, Any]:
        task = self._task_by_id(run, task_id)
        if task is None:
            raise ValueError("research task not found")
        return task

    def _dependency_tasks(self, run: dict[str, Any], task: dict[str, Any]) -> list[dict[str, Any]]:
        tasks = []
        for dep in task.get("dependencies", []):
            dep_task = self._task_by_id(run, dep)
            if dep_task is not None:
                tasks.append(dep_task)
        return tasks

    def _dependencies_completed(self, run: dict[str, Any], task: dict[str, Any]) -> bool:
        return all(
            (self._task_by_id(run, dep) or {}).get("status") == "completed"
            for dep in task.get("dependencies", [])
        )

    def _is_task_ready(self, run: dict[str, Any], task: dict[str, Any]) -> bool:
        return (
            task.get("status") == "pending"
            and self._dependencies_completed(run, task)
            and self._budget_allows_task(run)
        )

    def _budget_allows_task(self, run: dict[str, Any]) -> bool:
        budget = run.get("budget", {})
        used = run.get("budget_used", {})
        return int(used.get("tool_calls", 0)) < int(budget.get("max_tool_calls", 40))

    def _consume_budget(self, run: dict[str, Any], result: dict[str, Any]) -> None:
        used = run.setdefault("budget_used", self._empty_budget_used())
        used["tool_calls"] = int(used.get("tool_calls", 0)) + max(0, int(result.get("tool_calls", 0) or 0))
        used["search_calls"] = int(used.get("search_calls", 0)) + max(0, int(result.get("search_calls", 0) or 0))
        used["full_reads"] = int(used.get("full_reads", 0)) + max(0, int(result.get("full_reads", 0) or 0))

    def _append_evidence_to_run(self, run: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
        evidence_span = str(data.get("evidence_span", "")).strip()
        if not evidence_span:
            raise ValueError("evidence_span is required")
        item = {
            "evidence_id": str(data.get("evidence_id", "")).strip() or _id("ev"),
            "task_id": str(data.get("task_id", "")).strip(),
            "claim_id": str(data.get("claim_id", "")).strip(),
            "source_id": str(data.get("source_id", "")).strip(),
            "chunk_id": str(data.get("chunk_id", "")).strip(),
            "source_type": str(data.get("source_type", "paper")).strip() or "paper",
            "title": str(data.get("title", "")).strip(),
            "url": str(data.get("url", "")).strip(),
            "page": data.get("page"),
            "section": str(data.get("section", "")).strip(),
            "table": str(data.get("table", "")).strip(),
            "figure": str(data.get("figure", "")).strip(),
            "citation": str(data.get("citation", "")).strip(),
            "evidence_span": evidence_span,
            "relation": self._relation(data.get("relation", "support")),
            "retrieval_score": _optional_float(data.get("retrieval_score")),
            "bm25_score": _optional_float(data.get("bm25_score")),
            "dense_score": _optional_float(data.get("dense_score")),
            "rrf_score": _optional_float(data.get("rrf_score")),
            "metadata": data.get("metadata") if isinstance(data.get("metadata"), dict) else {},
            "created_at": _now(),
        }
        run.setdefault("evidence", []).append(item)
        return item

    def _append_claim_to_run(self, run: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
        statement = str(data.get("statement", "")).strip()
        if not statement:
            raise ValueError("statement is required")
        claim = {
            "claim_id": str(data.get("claim_id", "")).strip() or _id("claim"),
            "task_id": str(data.get("task_id", "")).strip(),
            "statement": statement,
            "claim_type": self._claim_type(data.get("claim_type", "reported_fact")),
            "evidence_ids": _str_list(data.get("evidence_ids")),
            "confidence": _confidence(data.get("confidence", "medium")),
            "status": self._claim_status(data.get("status", "open")),
            "issues": _str_list(data.get("issues")),
            "revised_claim": str(data.get("revised_claim", "")).strip(),
            "created_at": _now(),
            "updated_at": _now(),
        }
        run.setdefault("claims", []).append(claim)
        return claim

    def _insert_repair_tasks(
        self,
        run: dict[str, Any],
        repair_tasks: list[dict[str, Any]],
        *,
        default_dependency: str,
    ) -> list[dict[str, Any]]:
        self._ensure_runtime_defaults(run)
        initial_count = int(run["scheduler"].get("initial_task_count") or len(run.get("tasks", [])))
        max_dynamic = max(1, int(initial_count * float(run["budget"].get("max_dynamic_nodes_ratio", 0.5))))
        created = int(run["scheduler"].get("dynamic_tasks_created", 0))
        inserted: list[dict[str, Any]] = []
        for item in repair_tasks:
            if created >= max_dynamic:
                raise ValueError("dynamic repair task budget exhausted")
            data = dict(item)
            data["dynamic"] = True
            data["task_id"] = str(data.get("task_id", "")).strip() or f"R{created + 1}"
            if not data.get("dependencies") and default_dependency:
                data["dependencies"] = [default_dependency]
            if not data.get("task_type"):
                data["task_type"] = "counter_evidence"
            task = self._normalise_task(data, len(run.get("tasks", [])) + 1)
            run.setdefault("tasks", []).append(task)
            inserted.append(task)
            created += 1
        if inserted:
            self._validate_dag(run.get("tasks", []))
            run["scheduler"]["dynamic_tasks_created"] = created
        return inserted

    def _task_type(self, value: Any) -> str:
        task_type = str(value).strip()
        return task_type if task_type in self.TASK_TYPES else "background"

    @staticmethod
    def _task_status(value: Any) -> str:
        status = str(value).strip()
        return status if status in {"pending", "running", "completed", "failed", "blocked"} else "pending"

    def _claim_type(self, value: Any) -> str:
        claim_type = str(value).strip()
        return claim_type if claim_type in self.CLAIM_TYPES else "reported_fact"

    def _claim_status(self, value: Any) -> str:
        status = str(value).strip()
        return status if status in self.CLAIM_STATUS else "open"

    @staticmethod
    def _relation(value: Any) -> str:
        relation = str(value).strip()
        return relation if relation in {"support", "contradict", "context"} else "support"
