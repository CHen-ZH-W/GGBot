"""Top-level Deep Research service orchestration."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from ggbot.bus.events import InboundMessage
from ggbot.research.workflows.agent_team import AgentTeamResearchWorker, DeepResearchAgentTeam
from ggbot.research.workflows.memory_writer import VerifiedMemoryWriter
from ggbot.research.workflows.reporting import ReportWriter
from ggbot.research.workflows.scheduler import DAGScheduler, TaskResult
from ggbot.research.workflows.verifier import ClaimEvidenceVerifier, VerificationResult
from ggbot.research.workflows.worker import PaperRAGResearchWorker
from ggbot.research.workflows.workspace import (
    DeepResearchWorkspace,
    deepresearch_background_metadata,
)


Publisher = Callable[[InboundMessage], Awaitable[None]]


class DeepResearchService:
    """Single orchestration entrypoint for ggbot's Deep Research harness.

    The service stays inside ggbot's existing Agent Runtime. It can either queue
    the LLM-driven workflow prompt through the gateway, or run the deterministic
    pieces that already have structured state: scheduler, verifier, report
    writer, and memory writer.
    """

    def __init__(
        self,
        workspace: DeepResearchWorkspace,
        *,
        publisher: Publisher | None = None,
        agent_team: DeepResearchAgentTeam | None = None,
    ) -> None:
        self.workspace = workspace
        self.publisher = publisher
        self.agent_team = agent_team
        self.verifier = ClaimEvidenceVerifier()
        self.report_writer = ReportWriter()

    async def create_run(
        self,
        data: dict[str, Any],
        *,
        autostart: bool = False,
    ) -> dict[str, Any]:
        run = self.workspace.create_run(data)
        queued = False
        if autostart:
            await self.queue_agent_run(run["run_id"])
            queued = True
        return {
            "run": self.workspace.get_run(run["run_id"]),
            "queued": queued,
        }

    async def queue_agent_run(
        self,
        run_id: str,
        *,
        publisher: Publisher | None = None,
        manual_run: bool = True,
    ) -> InboundMessage:
        run = self.workspace.get_run(run_id)
        if run is None:
            raise ValueError("deep research run not found")
        message = InboundMessage(
            text=self.workspace.start_prompt(run_id),
            channel="webui",
            chat_id=f"deepresearch-{run_id}",
            metadata=deepresearch_background_metadata(
                deepresearch_run_id=run_id,
                manual_run=manual_run,
            ),
        )
        sink = publisher or self.publisher
        if sink is None:
            raise ValueError("workflow publisher is not configured")
        await sink(message)
        return message

    async def run_research_tasks(
        self,
        run_id: str,
        *,
        max_waves: int = 20,
        use_agent_team: bool = False,
    ) -> list[TaskResult]:
        run = self._require_run(run_id)
        scheduler_state = dict(run.get("scheduler", {}))
        budget = dict(run.get("budget", {}))
        worker = (
            AgentTeamResearchWorker(self.agent_team)
            if use_agent_team and self.agent_team is not None
            else PaperRAGResearchWorker(self.workspace.rag_client)
        )
        scheduler = DAGScheduler(
            self.workspace,
            worker,
            max_concurrency=int(budget.get("max_workers", 4)),
            node_timeout_seconds=float(scheduler_state.get("node_timeout_seconds", 180)),
            max_retries=int(scheduler_state.get("max_retries", 1)),
        )
        return await scheduler.run_until_blocked(run_id, max_waves=max_waves)

    def verify_claims(
        self,
        run_id: str,
        *,
        claim_ids: list[str] | None = None,
        include_red_blue: bool = True,
        create_repair_tasks: bool = False,
    ) -> dict[str, Any]:
        run = self._require_run(run_id)
        results = self.verifier.verify_run(
            run,
            claim_ids=claim_ids,
            include_red_blue=include_red_blue,
        )
        records = [
            self.workspace.record_verification(run_id, result.as_record())
            for result in results
        ]
        inserted_repair_tasks = []
        repair_insert_error = ""
        if create_repair_tasks:
            repair_tasks = self._repair_tasks(run, results)
            if repair_tasks:
                try:
                    inserted_repair_tasks = self.workspace.insert_repair_tasks(
                        run_id,
                        repair_tasks,
                        default_dependency="",
                    )
                except ValueError as exc:
                    repair_insert_error = str(exc)
        return {
            "run_id": run_id,
            "verified": records,
            "inserted_repair_tasks": inserted_repair_tasks,
            "repair_insert_error": repair_insert_error,
        }

    async def verify_and_repair(
        self,
        run_id: str,
        *,
        max_rounds: int | None = None,
        use_agent_team: bool = False,
    ) -> dict[str, Any]:
        run = self._require_run(run_id)
        rounds = max_rounds
        if rounds is None:
            rounds = int(run.get("budget", {}).get("max_verification_rounds", 2))
        all_rounds = []
        for _ in range(max(1, min(3, int(rounds)))):
            verified = self.verify_claims(
                run_id,
                include_red_blue=True,
                create_repair_tasks=True,
            )
            all_rounds.append(verified)
            if use_agent_team and self.agent_team is not None:
                agent_reviews = await self.run_red_blue_agents(
                    run_id,
                    claim_ids=[
                        item["claim_id"]
                        for item in verified["verified"]
                        if int(item.get("risk_score", 0) or 0) >= ClaimEvidenceVerifier.HIGH_RISK_THRESHOLD
                    ],
                )
                verified["agent_team"] = agent_reviews
            if not verified["inserted_repair_tasks"]:
                break
            await self.run_research_tasks(run_id, max_waves=4, use_agent_team=use_agent_team)
        return {
            "run_id": run_id,
            "rounds": all_rounds,
            "scheduler": self.workspace.scheduler_snapshot(run_id),
        }

    async def run_red_blue_agents(
        self,
        run_id: str,
        *,
        claim_ids: list[str],
    ) -> dict[str, Any]:
        if self.agent_team is None:
            raise ValueError("deep research agent team is not configured")
        run = self._require_run(run_id)
        reviews = []
        for claim_id in claim_ids:
            red = await self.agent_team.run_red_critic(run, claim_id)
            run = self._require_run(run_id)
            blue = await self.agent_team.run_blue_repair(run, claim_id)
            run = self._require_run(run_id)
            reviews.append({
                "claim_id": claim_id,
                "red": red.to_dict(),
                "blue": blue.to_dict(),
            })
        return {
            "run_id": run_id,
            "reviews": reviews,
        }

    def draft_report(
        self,
        run_id: str,
        *,
        finish: bool = False,
        status: str = "completed",
    ) -> dict[str, Any]:
        run = self._require_run(run_id)
        draft = self.report_writer.draft(run)
        if finish:
            draft["finished_run"] = self.workspace.finish_run(run_id, {
                "status": status,
                "summary": draft["summary"],
                "final_report": draft["final_report"],
                "unresolved_questions": draft["unresolved_questions"],
                "next_actions": draft["next_actions"],
            })
        return draft

    def write_memory(
        self,
        run_id: str,
        *,
        include_hypotheses: bool = True,
        include_open_questions: bool = True,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if self.workspace.memory_store is None:
            raise ValueError("research memory store is not configured")
        run = self._require_run(run_id)
        return VerifiedMemoryWriter(self.workspace.memory_store).write_from_run(
            run,
            include_hypotheses=include_hypotheses,
            include_open_questions=include_open_questions,
            dry_run=dry_run,
        )

    async def run_deterministic(
        self,
        run_id: str,
        *,
        max_task_waves: int = 20,
        max_verification_rounds: int | None = None,
        finish_report: bool = True,
        write_memory: bool = True,
        use_agent_team: bool = False,
    ) -> dict[str, Any]:
        task_results = await self.run_research_tasks(
            run_id,
            max_waves=max_task_waves,
            use_agent_team=use_agent_team,
        )
        verification = await self.verify_and_repair(
            run_id,
            max_rounds=max_verification_rounds,
            use_agent_team=use_agent_team,
        )
        draft = self.draft_report(run_id, finish=finish_report)
        memory_result = None
        if write_memory and self.workspace.memory_store is not None:
            memory_result = self.write_memory(run_id)
        return {
            "run_id": run_id,
            "task_results": [result.to_dict() for result in task_results],
            "verification": verification,
            "report": draft,
            "memory": memory_result,
            "run": self.workspace.get_run(run_id),
        }

    def _repair_tasks(
        self,
        run: dict[str, Any],
        results: list[VerificationResult],
    ) -> list[dict[str, Any]]:
        claims_by_id = {
            str(claim.get("claim_id", "")): claim
            for claim in run.get("claims", [])
        }
        tasks: list[dict[str, Any]] = []
        for result in results:
            claim = claims_by_id.get(result.claim_id, {})
            for query in result.repair_queries[:2]:
                item: dict[str, Any] = {
                    "question": f"补检 claim {result.claim_id}: {query}",
                    "task_type": "counter_evidence",
                    "repair_for_claim_id": result.claim_id,
                    "source_priority": ["paper_library_rag", "academic_search", "web_search"],
                }
                task_id = str(claim.get("task_id", "")).strip()
                if task_id:
                    item["dependencies"] = [task_id]
                tasks.append(item)
        return tasks

    def _require_run(self, run_id: str) -> dict[str, Any]:
        run = self.workspace.get_run(run_id)
        if run is None:
            raise ValueError("deep research run not found")
        return run
