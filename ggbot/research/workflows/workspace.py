"""Persistent state for Deep Research workflows."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def deepresearch_background_metadata(**extra: Any) -> dict[str, Any]:
    """Metadata for workflow AgentLoop runs that should stay out of chat history."""
    return {
        "is_workflow": True,
        "workflow_type": "deepresearch",
        "background_run": True,
        "ephemeral_session": True,
        "suppress_response": True,
        "suppress_stream": True,
        "suppress_progress": True,
        **extra,
    }


class DeepResearchWorkspace:
    """Own Deep Research run state and prompt contracts.

    The first implementation keeps the harness native to ggbot: state is
    persisted in the workspace, AgentLoop performs the long-running work, and
    workflow tools write structured artifacts back into this store.
    """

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
    RUN_STATUS = {"queued", "running", "completed", "failed", "needs_repair"}

    def __init__(self, workspace: Path, *, memory_store: Any = None, rag_client: Any = None) -> None:
        self.workspace = Path(workspace)
        self.memory_store = memory_store
        self.rag_client = rag_client
        self._dir = self.workspace / "research" / "workflows" / "deepresearch"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._runs_path = self._dir / "runs.json"

    # ------------------------------------------------------------------
    # Dashboard and templates
    # ------------------------------------------------------------------

    def templates(self) -> list[dict[str, Any]]:
        return [
            {
                "template_id": "deepresearch",
                "title": "Deep Research",
                "modes": [
                    {"value": "literature_review", "label": "Literature Review"},
                    {"value": "idea_generation", "label": "Idea Generation"},
                    {"value": "experiment_design", "label": "Experiment Design"},
                ],
                "phases": [
                    "context",
                    "planning",
                    "retrieval",
                    "reading",
                    "synthesis",
                    "verification",
                    "writing",
                ],
                "budgets": self.default_budget(),
            }
        ]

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

    def dashboard(self) -> dict[str, Any]:
        return {
            "templates": self.templates(),
            "runs": self.list_runs(limit=30),
        }

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def create_run(self, data: dict[str, Any]) -> dict[str, Any]:
        objective = str(data.get("objective", "")).strip()
        if not objective:
            raise ValueError("objective is required")
        mode = str(data.get("mode", "literature_review")).strip() or "literature_review"
        if mode not in {"literature_review", "idea_generation", "experiment_design"}:
            raise ValueError("mode must be literature_review, idea_generation, or experiment_design")
        run = {
            "run_id": _id("dr"),
            "workflow_type": "deepresearch",
            "template_id": "deepresearch",
            "mode": mode,
            "objective": objective,
            "status": "queued",
            "collection": str(data.get("collection", "")).strip(),
            "collection_id": str(data.get("collection_id", "")).strip(),
            "constraints": _str_list(data.get("constraints")),
            "tags": _str_list(data.get("tags")),
            "budget": self._normalise_budget(data.get("budget")),
            "budget_used": self._empty_budget_used(),
            "scheduler": {
                "node_timeout_seconds": 180,
                "max_retries": 1,
                "dynamic_tasks_created": 0,
                "last_deadlock_reason": "",
            },
            "execution": {},
            "phases": [
                {"name": name, "status": "pending", "updated_at": ""}
                for name in self.templates()[0]["phases"]
            ],
            "research_brief": {},
            "report_sections": [],
            "tasks": [],
            "claims": [],
            "evidence": [],
            "verifications": [],
            "artifacts": [],
            "summary": "",
            "final_report": "",
            "unresolved_questions": [],
            "next_actions": [],
            "created_at": _now(),
            "updated_at": _now(),
            "started_at": "",
            "completed_at": "",
        }
        runs = self._load_runs()
        runs.append(run)
        self._save_runs(runs)
        return dict(run)

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        runs = sorted(self._load_runs(), key=lambda item: item.get("created_at", ""), reverse=True)
        return [self._public_run(run) for run in runs[: max(1, limit)]]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        run = self._find_run(run_id)
        return self._public_run(run) if run else None

    def delete_run(self, run_id: str) -> bool:
        runs = self._load_runs()
        kept = [run for run in runs if run.get("run_id") != run_id]
        if len(kept) == len(runs):
            return False
        self._save_runs(kept)
        return True

    def mark_started(self, run_id: str, *, recover_tasks: bool = False) -> dict[str, Any]:
        run = self._require_run(run_id)
        if run.get("status") == "completed":
            raise ValueError("completed runs cannot be restarted")
        if recover_tasks:
            self._recover_interrupted_tasks(run)
        now = _now()
        run["status"] = "running"
        run["started_at"] = run.get("started_at") or now
        run["completed_at"] = ""
        run["updated_at"] = now
        self._set_phase(run, "context", "running")
        self._update_run(run)
        return self._public_run(run)

    def start_prompt(self, run_id: str, *, recovery_error: str = "") -> str:
        current = self._require_run(run_id)
        execution_status = str(current.get("execution", {}).get("status", ""))
        recover_tasks = bool(recovery_error) or current.get("status") in {
            "failed",
            "needs_repair",
        } or execution_status == "retry_wait"
        run = self.mark_started(run_id, recover_tasks=recover_tasks)
        constraints = "\n".join(f"- {item}" for item in run.get("constraints", [])) or "- none"
        collection = run.get("collection") or "all collections"
        budget = json.dumps(run.get("budget", {}), ensure_ascii=False, indent=2)
        has_plan = bool(run.get("tasks"))
        if has_plan:
            snapshot = self.scheduler_snapshot(run_id)
            checkpoint = json.dumps(
                {
                    "ready_task_ids": snapshot["ready_task_ids"],
                    "completed_task_ids": snapshot["completed_task_ids"],
                    "failed_task_ids": snapshot["failed_task_ids"],
                    "unfinished_task_ids": snapshot["unfinished_task_ids"],
                    "evidence_count": len(run.get("evidence", [])),
                    "claim_count": len(run.get("claims", [])),
                    "verification_count": len(run.get("verifications", [])),
                    "has_report_draft": bool(run.get("final_report")),
                },
                ensure_ascii=False,
                indent=2,
            )
            resume_contract = (
                "Persisted recovery checkpoint:\n"
                f"{checkpoint}\n"
                f"Previous failure: {recovery_error or 'interrupted before durable completion'}\n"
                "This run already has a validated plan. Do not call deepresearch_plan_save again and "
                "do not repeat completed tasks. Start with deepresearch_scheduler_status, run only ready "
                "or automatically recovered retryable tasks, then continue verification/writing from the "
                "persisted evidence, claims, and artifacts.\n\n"
            )
            planning_contract = (
                "1. The context and plan are already persisted; do not replace them. Call "
                "deepresearch_scheduler_status and resume at the first unfinished node.\n"
                "2. Preserve completed task outputs, evidence ids, claims, and verification records. "
                "Only redo a node explicitly returned as ready.\n"
            )
        else:
            resume_contract = ""
            planning_contract = (
                "1. First call deepresearch_context with this run_id. Use the returned research memory "
                "and paper-library coverage to build a grounded ResearchBrief.\n"
                "2. Act as Planner and create a dynamic DAG with 6-10 focused tasks, max depth 3. "
                "Each task must answer one concrete sub-question and declare dependencies explicitly. "
                "Call deepresearch_plan_save before doing the worker phase; the harness rejects missing "
                "dependencies, cycles, and DAG depth > 3.\n"
            )
        return (
            "[Deep Research workflow]\n"
            f"Run ID: {run['run_id']}\n"
            f"Mode: {run['mode']}\n"
            f"Objective: {run['objective']}\n"
            f"Paper collection scope: {collection}\n"
            f"Constraints:\n{constraints}\n"
            f"Budget:\n{budget}\n\n"
            f"{resume_contract}"
            "You are running ggbot's Deep Research harness for a personal research workflow. "
            "This is an asynchronous background run; do not answer the user directly. Persist every "
            "important artifact with the deepresearch_* tools.\n\n"
            "Execution contract:\n"
            f"{planning_contract}"
            "3. Call deepresearch_scheduler_status after saving the plan and between worker waves. "
            "Only work on tasks listed in ready_task_ids; do not mark a task running or completed before "
            "its dependencies are completed.\n"
            "4. For each ready worker wave, call deepresearch_scheduler_run_ready for deterministic "
            "local-RAG evidence collection, or deepresearch_agent_team_run_ready when the run needs "
            "bounded LLM Worker Agents for reading/synthesis. Both paths must persist structured "
            "EvidencePackage-style items only; workers must not write the report or promote unsupported facts to claims. "
            "If a task is blocked because local evidence is insufficient, perform targeted fallback search "
            "or paper_read manually, then record traceable snippets with deepresearch_evidence_record. "
            "Record atomic claims with deepresearch_claim_record only after evidence exists, unless the "
            "claim is explicitly a tentative research_hypothesis.\n"
            "5. Act as Verifier. Apply deterministic checks: every factual claim needs evidence; "
            "reported_fact needs primary paper evidence; comparative_synthesis must mention comparable "
            "task/data/metric/budget/version where applicable; citations must be traceable. For high-risk "
            "claims, run a Red-Blue pass: Red finds concrete counterexamples or overreach, Blue must choose "
            "ADD_EVIDENCE, NARROW_CLAIM, LOWER_CONFIDENCE, or DROP_CLAIM. Save outcomes with "
            "deepresearch_verify_claims or deepresearch_verification_record. If repair is needed, perform "
            "at most two targeted补检 rounds.\n"
            "6. Before writing, call deepresearch_verified_claim_pool and only use the returned claim pool. "
            "Then call deepresearch_draft_report to generate the Chinese Markdown report. Only use supported claims, "
            "revised partially supported claims, explicitly tentative hypotheses, and unresolved disputes. "
            "Every factual sentence should point to claim/evidence ids. Include sections: 研究问题与范围, "
            "核心结论, 技术路线与代表工作, 方法对比, 证据冲突与争议, 尚未解决的问题, 研究假设与实验建议, 参考来源.\n"
            "7. Finish by calling deepresearch_finish_run with status='completed' and the full final_report. "
            "If the run cannot be completed, call deepresearch_finish_run with status='failed' or "
            "status='needs_repair' and explain the blocker.\n"
            "8. After a completed report, call deepresearch_memory_writeback. Only SUPPORTED factual claims "
            "may become verified_knowledge; research_hypothesis entries must stay tentative; unresolved "
            "disputes become open_question or conflict evidence.\n"
        )

    # ------------------------------------------------------------------
    # Tool-facing mutations
    # ------------------------------------------------------------------

    def context_snapshot(self, run_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        self._set_phase(run, "context", "completed")
        self._set_phase(run, "planning", "running")
        run["updated_at"] = _now()
        self._update_run(run)
        memory = []
        evidence = []
        if self.memory_store is not None:
            query = " ".join([
                str(run.get("objective", "")),
                str(run.get("collection", "")),
            ]).strip()
            memory = self.memory_store.search_memory(query, limit=15)
            evidence = self.memory_store.search_evidence(query, limit=15)
        return {
            "run": self._public_run(run),
            "memory": memory,
            "shared_evidence": evidence,
            "paper_scope": {
                "collection": run.get("collection", ""),
                "instruction": "Use paper_search first; keep page/section/citation metadata when available.",
            },
            "claim_policy": {
                "reported_fact": "requires traceable paper/source evidence",
                "comparative_synthesis": "requires comparable experimental context or explicit caveat",
                "research_hypothesis": "must stay tentative",
                "experiment_recommendation": "must link evidence, constraints, and assumptions",
            },
        }

    def save_plan(self, run_id: str, data: dict[str, Any]) -> dict[str, Any]:
        run = self._require_run(run_id)
        brief = data.get("research_brief", {})
        tasks = data.get("tasks", [])
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("tasks must be a non-empty list")
        normalised_tasks = [self._normalise_task(item, index + 1) for index, item in enumerate(tasks)]
        self._validate_dag(normalised_tasks)
        run["research_brief"] = brief if isinstance(brief, dict) else {"objective": str(brief)}
        run["tasks"] = normalised_tasks
        run["scheduler"] = {
            **self._default_scheduler_state(),
            **dict(run.get("scheduler", {})),
            "initial_task_count": len(normalised_tasks),
            "dynamic_tasks_created": 0,
            "last_deadlock_reason": "",
        }
        run["report_sections"] = _str_list(data.get("report_sections"))
        run["updated_at"] = _now()
        self._set_phase(run, "planning", "completed")
        self._set_phase(run, "retrieval", "running")
        self._save_artifact(
            run,
            kind="plan",
            title="Research DAG",
            content=json.dumps(
                {
                    "research_brief": run["research_brief"],
                    "tasks": normalised_tasks,
                    "report_sections": run["report_sections"],
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
        self._update_run(run)
        return self._public_run(run)

    def update_task(self, run_id: str, data: dict[str, Any]) -> dict[str, Any]:
        run = self._require_run(run_id)
        task_id = str(data.get("task_id", "")).strip() or _id("task")
        task = next((item for item in run["tasks"] if item.get("task_id") == task_id), None)
        if task is None:
            task = self._normalise_task({**data, "task_id": task_id}, len(run["tasks"]) + 1)
            run["tasks"].append(task)
        for key in ("question", "summary", "notes"):
            if key in data:
                task[key] = str(data[key]).strip()
        if "task_type" in data:
            task["task_type"] = self._task_type(data["task_type"])
        if "dependencies" in data:
            task["dependencies"] = _str_list(data["dependencies"])
        if "required_evidence" in data:
            task["required_evidence"] = _str_list(data["required_evidence"])
        if "source_priority" in data:
            task["source_priority"] = _str_list(data["source_priority"])
        if "priority" in data:
            task["priority"] = max(1, min(5, int(data["priority"])))
        if "status" in data:
            next_status = self._task_status(data["status"])
            if next_status in {"running", "completed"} and not self._dependencies_completed(run, task):
                raise ValueError(f"task {task_id} dependencies are not completed")
            task["status"] = next_status
            if task["status"] == "completed":
                task["completed_at"] = _now()
        task["updated_at"] = _now()
        run["updated_at"] = task["updated_at"]
        self._advance_worker_phases(run)
        self._update_run(run)
        return dict(task)

    def record_evidence(self, run_id: str, data: dict[str, Any]) -> dict[str, Any]:
        run = self._require_run(run_id)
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
        run["evidence"].append(item)
        run["updated_at"] = item["created_at"]
        self._advance_worker_phases(run)
        self._update_run(run)
        return dict(item)

    def record_claim(self, run_id: str, data: dict[str, Any]) -> dict[str, Any]:
        run = self._require_run(run_id)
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
        run["claims"].append(claim)
        run["updated_at"] = claim["created_at"]
        self._set_phase(run, "synthesis", "running")
        self._update_run(run)
        return dict(claim)

    def record_verification(self, run_id: str, data: dict[str, Any]) -> dict[str, Any]:
        run = self._require_run(run_id)
        claim_id = str(data.get("claim_id", "")).strip()
        if not claim_id:
            raise ValueError("claim_id is required")
        status = self._claim_status(data.get("status", "insufficient_evidence"))
        verification = {
            "verification_id": str(data.get("verification_id", "")).strip() or _id("verify"),
            "claim_id": claim_id,
            "status": status,
            "accepted_evidence_ids": _str_list(data.get("accepted_evidence_ids")),
            "issues": _str_list(data.get("issues")),
            "revised_claim": str(data.get("revised_claim", "")).strip(),
            "repair_queries": _str_list(data.get("repair_queries")),
            "risk_score": max(0, int(data.get("risk_score", 0) or 0)),
            "red_team_issues": data.get("red_team_issues", []),
            "blue_repair_decisions": data.get("blue_repair_decisions", []),
            "created_at": _now(),
        }
        run["verifications"].append(verification)
        for claim in run["claims"]:
            if claim.get("claim_id") == claim_id:
                claim["status"] = status
                if verification["accepted_evidence_ids"]:
                    claim["evidence_ids"] = verification["accepted_evidence_ids"]
                if verification["issues"]:
                    claim["issues"] = verification["issues"]
                if verification["revised_claim"]:
                    claim["revised_claim"] = verification["revised_claim"]
                claim["updated_at"] = verification["created_at"]
                break
        self._set_phase(run, "verification", "running")
        run["updated_at"] = verification["created_at"]
        self._update_run(run)
        return dict(verification)

    def finish_run(self, run_id: str, data: dict[str, Any]) -> dict[str, Any]:
        run = self._require_run(run_id)
        status = str(data.get("status", "completed")).strip()
        if status not in {"completed", "failed", "needs_repair"}:
            raise ValueError("status must be completed, failed, or needs_repair")
        if status == "completed":
            unfinished = [
                str(task.get("task_id", ""))
                for task in run.get("tasks", [])
                if task.get("status") != "completed"
                and not (
                    task.get("dynamic")
                    and task.get("repair_for_claim_id")
                )
            ]
            if unfinished:
                raise ValueError(
                    "cannot complete run with unfinished tasks: " + ", ".join(unfinished)
                )
        final_report = str(data.get("final_report", "")).strip()
        summary = str(data.get("summary", "")).strip() or _excerpt(final_report, 500)
        now = _now()
        run["status"] = status
        run["summary"] = summary
        run["final_report"] = final_report
        run["unresolved_questions"] = _str_list(data.get("unresolved_questions"))
        run["next_actions"] = _str_list(data.get("next_actions"))
        run["completed_at"] = now
        run["updated_at"] = now
        phase_status = "completed" if status == "completed" else status
        for phase in run["phases"]:
            if phase.get("status") != "completed":
                phase["status"] = phase_status
                phase["updated_at"] = now
        if final_report:
            self._save_artifact(run, kind="report", title="Final report", content=final_report)
        self._update_run(run)
        return self._public_run(run)

    def update_background_execution(self, record: dict[str, Any]) -> None:
        """Persist outer delivery/retry state beside the workflow DAG."""
        run_id = str(record.get("target_id", ""))
        run = self._find_run(run_id)
        if run is None:
            return
        run["execution"] = {
            "execution_id": str(record.get("execution_id", "")),
            "status": str(record.get("status", "")),
            "attempts": int(record.get("attempts", 0)),
            "max_attempts": int(record.get("max_attempts", 0)),
            "last_error": str(record.get("last_error", "")),
            "next_retry_at": str(record.get("next_retry_at", "")),
            "updated_at": str(record.get("updated_at", "")),
        }
        run["updated_at"] = _now()
        self._update_run(run)

    # ------------------------------------------------------------------
    # Scheduler-facing state
    # ------------------------------------------------------------------

    def scheduler_snapshot(self, run_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        self._ensure_runtime_defaults(run)
        tasks = run.get("tasks", [])
        ready = [task for task in tasks if self._is_task_ready(run, task)]
        blocked = [
            task
            for task in tasks
            if task.get("status") == "pending"
            and any(
                dep.get("status") in {"failed", "blocked"}
                for dep in self._dependency_tasks(run, task)
            )
        ]
        unfinished = [
            task
            for task in tasks
            if task.get("status") not in {"completed", "failed", "blocked"}
        ]
        deadlocked = bool(unfinished and not ready and not any(
            task.get("status") == "running" for task in tasks
        ))
        reason = ""
        if deadlocked:
            missing = sorted({
                dep
                for task in unfinished
                for dep in task.get("dependencies", [])
                if self._task_by_id(run, dep) is None
            })
            reason = (
                "missing dependencies: " + ", ".join(missing)
                if missing
                else "no pending task has all dependencies completed"
            )
            run["scheduler"]["last_deadlock_reason"] = reason
            self._update_run(run)
        return {
            "run_id": run_id,
            "ready_task_ids": [task["task_id"] for task in ready],
            "running_task_ids": [
                task["task_id"] for task in tasks if task.get("status") == "running"
            ],
            "completed_task_ids": [
                task["task_id"] for task in tasks if task.get("status") == "completed"
            ],
            "failed_task_ids": [
                task["task_id"] for task in tasks if task.get("status") == "failed"
            ],
            "blocked_task_ids": [task["task_id"] for task in blocked],
            "unfinished_task_ids": [task["task_id"] for task in unfinished],
            "deadlocked": deadlocked,
            "deadlock_reason": reason,
            "budget": run.get("budget", {}),
            "budget_used": run.get("budget_used", self._empty_budget_used()),
            "scheduler": run.get("scheduler", self._default_scheduler_state()),
        }

    def ready_tasks(self, run_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        run = self._require_run(run_id)
        self._ensure_runtime_defaults(run)
        ready = [
            task for task in run.get("tasks", [])
            if self._is_task_ready(run, task)
        ]
        ready.sort(key=lambda task: (-int(task.get("priority", 3)), task.get("created_at", "")))
        if limit is not None:
            ready = ready[: max(1, int(limit))]
        return [self._public_run(task) for task in ready]

    def mark_task_running(self, run_id: str, task_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        self._ensure_runtime_defaults(run)
        task = self._require_task(run, task_id)
        if not self._is_task_ready(run, task):
            raise ValueError(f"task {task_id} is not ready")
        now = _now()
        task["status"] = "running"
        task["attempts"] = int(task.get("attempts", 0)) + 1
        task["cycle_attempts"] = int(task.get("cycle_attempts", 0)) + 1
        task["last_error"] = ""
        task.setdefault("attempt_history", []).append({
            "attempt": task["attempts"],
            "recovery_cycle": int(task.get("recovery_attempts", 0)),
            "status": "running",
            "started_at": now,
            "finished_at": "",
            "error": "",
        })
        task["started_at"] = task.get("started_at") or now
        task["updated_at"] = now
        run["status"] = "running"
        run["updated_at"] = now
        self._set_phase(run, "retrieval", "running")
        self._update_run(run)
        return dict(task)

    def defer_task_retry(self, run_id: str, task_id: str, error: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        task = self._require_task(run, task_id)
        now = _now()
        task["status"] = "pending"
        task["last_error"] = str(error)
        task["retryable"] = True
        self._close_task_attempt(task, "retry_wait", str(error))
        task["updated_at"] = now
        run["updated_at"] = now
        self._update_run(run)
        return dict(task)

    def apply_task_result(self, run_id: str, result: dict[str, Any]) -> dict[str, Any]:
        run = self._require_run(run_id)
        self._ensure_runtime_defaults(run)
        task_id = str(result.get("task_id", "")).strip()
        task = self._require_task(run, task_id)
        status = self._task_status(result.get("status", "completed"))
        now = _now()
        if status == "pending":
            task["status"] = "pending"
        elif status in {"completed", "failed", "blocked"}:
            task["status"] = status
        else:
            task["status"] = "completed"
        task["summary"] = str(result.get("summary", task.get("summary", ""))).strip()
        task["notes"] = str(result.get("notes", task.get("notes", ""))).strip()
        unresolved = _str_list(result.get("unresolved_questions"))
        if unresolved:
            task["unresolved_questions"] = unresolved
            run_unresolved = run.setdefault("unresolved_questions", [])
            for question in unresolved:
                tagged = f"{task_id}: {question}"
                if tagged not in run_unresolved:
                    run_unresolved.append(tagged)
        task["last_error"] = str(result.get("error", "")).strip()
        task["last_error_type"] = str(result.get("error_type", "")).strip()
        task["retryable"] = bool(
            result.get("retryable", task["status"] in {"failed", "blocked"})
        )
        task["updated_at"] = now
        if task["status"] == "completed":
            task["completed_at"] = now
        elif task["status"] == "failed":
            task["failed_at"] = now
        self._close_task_attempt(task, task["status"], task["last_error"])

        for evidence in result.get("evidence", []) or []:
            if isinstance(evidence, dict):
                self._append_evidence_to_run(run, {"task_id": task_id, **evidence})
        for claim in result.get("claims", []) or []:
            if isinstance(claim, dict):
                self._append_claim_to_run(run, {"task_id": task_id, **claim})
        repair_tasks = result.get("repair_tasks", []) or []
        if repair_tasks:
            self._insert_repair_tasks(run, repair_tasks, default_dependency=task_id)

        self._consume_budget(run, result)
        run["updated_at"] = now
        self._advance_worker_phases(run)
        self._update_run(run)
        return self._public_run(task)

    def insert_repair_tasks(
        self,
        run_id: str,
        repair_tasks: list[dict[str, Any]],
        *,
        default_dependency: str = "",
    ) -> list[dict[str, Any]]:
        run = self._require_run(run_id)
        self._ensure_runtime_defaults(run)
        inserted = self._insert_repair_tasks(
            run,
            repair_tasks,
            default_dependency=default_dependency,
        )
        run["updated_at"] = _now()
        self._update_run(run)
        return [dict(task) for task in inserted]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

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

    def _find_run(self, run_id: str) -> dict[str, Any] | None:
        return next((run for run in self._load_runs() if run.get("run_id") == run_id), None)

    def _require_run(self, run_id: str) -> dict[str, Any]:
        run = self._find_run(run_id)
        if run is None:
            raise ValueError("deep research run not found")
        return run

    def _update_run(self, updated: dict[str, Any]) -> None:
        runs = self._load_runs()
        for index, run in enumerate(runs):
            if run.get("run_id") == updated.get("run_id"):
                runs[index] = updated
                self._save_runs(runs)
                return
        runs.append(updated)
        self._save_runs(runs)

    def _set_phase(self, run: dict[str, Any], name: str, status: str) -> None:
        now = _now()
        for phase in run.get("phases", []):
            if phase.get("name") == name:
                if phase.get("status") != "completed":
                    phase["status"] = status
                    phase["updated_at"] = now
                return

    def _advance_worker_phases(self, run: dict[str, Any]) -> None:
        if run.get("evidence"):
            self._set_phase(run, "retrieval", "completed")
            self._set_phase(run, "reading", "running")
        if any(task.get("status") == "completed" for task in run.get("tasks", [])):
            self._set_phase(run, "reading", "completed")
            self._set_phase(run, "synthesis", "running")

    def _save_artifact(self, run: dict[str, Any], *, kind: str, title: str, content: str) -> None:
        if not str(content).strip():
            return
        run.setdefault("artifacts", []).append({
            "artifact_id": _id("artifact"),
            "kind": kind,
            "title": title,
            "content": content,
            "created_at": _now(),
        })

    def _public_run(self, run: dict[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(run, ensure_ascii=False))

    def _load_runs(self) -> list[dict[str, Any]]:
        if not self._runs_path.exists():
            return []
        try:
            data = json.loads(self._runs_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        return data if isinstance(data, list) else []

    def _save_runs(self, runs: list[dict[str, Any]]) -> None:
        self._runs_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._runs_path.with_suffix(self._runs_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(runs, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self._runs_path)


def _str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _confidence(value: Any) -> str:
    confidence = str(value).strip().lower()
    return confidence if confidence in {"low", "medium", "high"} else "medium"


def _excerpt(text: Any, max_chars: int) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(0, max_chars - 1)].rstrip() + "..."


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
