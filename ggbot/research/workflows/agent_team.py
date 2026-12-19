"""Bounded multi-agent adapter for Deep Research workflows."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from ggbot.agent.runner import AgentHooks, AgentRunner, RunSpec, StopReason
from ggbot.bus.events import AgentMessage, MessageRole, ToolCall
from ggbot.research.workflows.scheduler import SchedulerContext, TaskResult
from ggbot.research.workflows.workspace import ToolBudgetExhausted
from ggbot.tools.base import ToolContext
from ggbot.tools.registry import ToolRegistry


PLANNER_TOOLS = (
    "deepresearch_context",
    "deepresearch_plan_save",
    "deepresearch_scheduler_status",
)
WORKER_TOOLS = (
    "deepresearch_scheduler_status",
    "paper_search",
    "paper_read",
    "web_search",
    "web_fetch",
    "deepresearch_evidence_record",
    "deepresearch_claim_record",
)
RED_CRITIC_TOOLS = (
    "deepresearch_verified_claim_pool",
    "paper_search",
    "paper_read",
    "web_search",
    "web_fetch",
    "deepresearch_verification_record",
)
BLUE_REPAIR_TOOLS = (
    "deepresearch_verified_claim_pool",
    "paper_search",
    "paper_read",
    "web_search",
    "web_fetch",
    "deepresearch_verification_record",
)
WRITER_TOOLS = (
    "deepresearch_verified_claim_pool",
    "deepresearch_report",
)

ROLE_TOOLS = {
    "planner": PLANNER_TOOLS,
    "worker": WORKER_TOOLS,
    "red_critic": RED_CRITIC_TOOLS,
    "blue_repair": BLUE_REPAIR_TOOLS,
    "writer": WRITER_TOOLS,
}


def tool_names_for_role(role: str) -> tuple[str, ...]:
    """Return the intended least-privilege tool names for one research role."""
    return ROLE_TOOLS.get(role, ())


@dataclass
class DeepResearchAgentResult:
    """Result from one bounded Deep Research sub-agent run."""

    role: str
    status: str
    final_content: str = ""
    tools_used: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    stop_reason: str = ""
    error: str = ""
    task_id: str = ""
    claim_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "status": self.status,
            "final_content": self.final_content,
            "tools_used": self.tools_used,
            "usage": self.usage,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "task_id": self.task_id,
            "claim_id": self.claim_id,
        }


class DeepResearchAgentTeam:
    """Run role-bounded LLM agents under the Deep Research harness.

    The harness remains the supervisor: child agents receive a minimal tool
    registry for their role and can only persist work through structured
    workflow tools.
    """

    def __init__(
        self,
        *,
        workspace: Any,
        provider: Any,
        base_registry: ToolRegistry,
        workspace_path: Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.provider = provider
        self.base_registry = base_registry
        self.workspace_path = Path(workspace_path or getattr(workspace, "workspace", Path("/tmp")))

    def make_registry(self, role: str, *, bindings: dict[str, str] | None = None) -> ToolRegistry:
        """Bound child calls use their own gate while the parent holds the outer write gate."""
        registry = ToolRegistry(config=self.base_registry.config, bindings=bindings)
        for name in tool_names_for_role(role):
            tool = self.base_registry.get_tool(name)
            if tool is not None:
                registry.register(tool)
        return registry

    async def run_worker_task(
        self,
        task: dict[str, Any],
        run: dict[str, Any],
        context: SchedulerContext,
    ) -> DeepResearchAgentResult:
        task_id = str(task.get("task_id", "")).strip()
        prompt = (
            "Run a single Deep Research worker task.\n\n"
            f"Run ID: {context.run_id}\n"
            f"Objective: {run.get('objective', '')}\n"
            f"Collection: {run.get('collection', '') or 'all'}\n"
            f"Task JSON:\n{_json(task)}\n\n"
            f"Relevant cross-run memory and shared evidence (read-only):\n"
            f"{self._shared_memory_context(str(task.get('question', '')) + ' ' + str(run.get('objective', '')))}\n\n"
            "Contract:\n"
            "- Use local paper tools first when available.\n"
            "- Record exact source spans with deepresearch_evidence_record.\n"
            "- Record only atomic claims with deepresearch_claim_record after evidence exists, "
            "unless the claim is explicitly a tentative research_hypothesis.\n"
            "- Do not write the final report, finish the run, or write memory.\n"
            "- Final response should be a concise status summary."
        )
        result = await self.run_role(
            "worker",
            prompt,
            session_key=f"deepresearch:{context.run_id}:worker:{task_id}",
            bindings={"run_id": context.run_id, "task_id": task_id},
            charge_tools=getattr(context, "charge_tools", partial(self.workspace.charge_tool_calls, context.run_id)),
            max_iterations=8,
            temperature=0.2,
        )
        result.task_id = task_id
        return result

    async def run_red_critic(
        self,
        run: dict[str, Any],
        claim_id: str,
    ) -> DeepResearchAgentResult:
        prompt = (
            "Act as Red Critic for one high-risk Deep Research claim.\n\n"
            f"Run ID: {run.get('run_id', '')}\n"
            f"Claim ID: {claim_id}\n"
            f"Claim context:\n{_json(_claim_context(run, claim_id))}\n\n"
            f"Relevant cross-run shared evidence (read-only):\n"
            f"{self._shared_memory_context(str(_claim_context(run, claim_id)))}\n\n"
            "Contract:\n"
            "- Look for concrete counter-evidence, overreach, missing opposite work, "
            "and experimental口径 problems.\n"
            "- If you record anything, use deepresearch_verification_record with "
            "red_team_issues containing claim_id, attack_type, description, severity, "
            "target_evidence_ids, and suggested_queries.\n"
            "- Do not edit claims, write reports, or write memory."
        )
        result = await self.run_role(
            "red_critic",
            prompt,
            session_key=f"deepresearch:{run.get('run_id', '')}:red:{claim_id}",
            bindings={"run_id": run["run_id"], "claim_id": claim_id},
            charge_tools=partial(self.workspace.charge_tool_calls, run["run_id"]),
            max_iterations=6,
            temperature=0.2,
        )
        result.claim_id = claim_id
        return result

    async def run_blue_repair(
        self,
        run: dict[str, Any],
        claim_id: str,
    ) -> DeepResearchAgentResult:
        prompt = (
            "Act as Blue Repair for one Deep Research claim after critique.\n\n"
            f"Run ID: {run.get('run_id', '')}\n"
            f"Claim ID: {claim_id}\n"
            f"Claim context:\n{_json(_claim_context(run, claim_id))}\n\n"
            f"Relevant cross-run shared evidence (read-only):\n"
            f"{self._shared_memory_context(str(_claim_context(run, claim_id)))}\n\n"
            "Contract:\n"
            "- You may only choose ADD_EVIDENCE, NARROW_CLAIM, LOWER_CONFIDENCE, or DROP_CLAIM.\n"
            "- If you record a decision, use deepresearch_verification_record with "
            "blue_repair_decisions and any revised_claim or repair_queries.\n"
            "- Do not write reports or memory."
        )
        result = await self.run_role(
            "blue_repair",
            prompt,
            session_key=f"deepresearch:{run.get('run_id', '')}:blue:{claim_id}",
            bindings={"run_id": run["run_id"], "claim_id": claim_id},
            charge_tools=partial(self.workspace.charge_tool_calls, run["run_id"]),
            max_iterations=6,
            temperature=0.2,
        )
        result.claim_id = claim_id
        return result

    async def run_role(
        self,
        role: str,
        prompt: str,
        *,
        session_key: str,
        bindings: dict[str, str],
        max_iterations: int,
        temperature: float,
        charge_tools: Callable[[int], None] | None = None,
    ) -> DeepResearchAgentResult:
        calls: list[str] = []

        async def _track(tool_calls: list[ToolCall]) -> None:
            if charge_tools is not None:
                charge_tools(len(tool_calls))
            calls.extend(call.name for call in tool_calls)

        registry = self.make_registry(role, bindings=bindings)
        spec = RunSpec(
            messages=[
                AgentMessage(role=MessageRole.SYSTEM, content=_system_prompt(role)),
                AgentMessage(role=MessageRole.USER, content=prompt),
            ],
            provider=self.provider,
            tool_registry=registry,
            tool_context=ToolContext(
                workspace=self.workspace_path,
                channel="deepresearch-agent-team",
                mutation_scope="write",
                session_key=session_key,
            ),
            max_iterations=max_iterations,
            temperature=temperature,
            hooks=AgentHooks(before_execute_tools=_track),
        )
        try:
            result = await AgentRunner().run(spec)
        except ToolBudgetExhausted as exc:
            return DeepResearchAgentResult(role=role, status="blocked", tools_used=calls,
                                           stop_reason="tool_budget_exhausted", error=str(exc))
        ok = result.stop_reason == StopReason.COMPLETED
        return DeepResearchAgentResult(
            role=role,
            status="completed" if ok else "failed",
            final_content=result.final_content or "",
            tools_used=calls,
            usage=dict(result.usage),
            stop_reason=result.stop_reason.value,
            error=result.error or "",
        )

    def _shared_memory_context(self, query: str, *, limit: int = 6) -> str:
        store = getattr(self.workspace, "memory_store", None)
        if store is None:
            return "(none)"
        memory = store.search_memory(query, limit=limit)
        evidence = store.search_evidence(query, limit=limit)
        if not memory and not evidence:
            return "(none)"
        return _json({
            "long_term_memory": memory,
            "shared_evidence": evidence,
            "policy": (
                "Use as leads only. Revalidate open/tentative items; do not treat "
                "conversation-derived evidence as paper-grounded fact."
            ),
        })


class AgentTeamResearchWorker:
    """Scheduler worker that spawns one bounded LLM Worker agent per DAG task."""

    def __init__(self, agent_team: DeepResearchAgentTeam) -> None:
        self.agent_team = agent_team

    async def run_task(
        self,
        task: dict[str, Any],
        run: dict[str, Any],
        context: SchedulerContext,
    ) -> TaskResult:
        result = await self.agent_team.run_worker_task(task, run, context)
        return TaskResult(
            task_id=str(task.get("task_id", "")),
            status=result.status,
            summary=_excerpt(result.final_content or "Worker agent completed.", 500),
            notes=_json(result.to_dict()),
            tool_calls=len(result.tools_used),
            search_calls=sum(1 for name in result.tools_used if name in {"paper_search", "web_search"}),
            full_reads=sum(1 for name in result.tools_used if name in {"paper_read", "web_fetch"}),
            error=result.error,
        )


def _system_prompt(role: str) -> str:
    base = (
        "You are a bounded Deep Research sub-agent inside ggbot. "
        "Use only the tools exposed to you. Persist useful work through structured "
        "Deep Research tools; do not invent hidden state."
    )
    role_guidance = {
        "planner": "You only build the ResearchBrief and DAG. Do not record evidence, claims, reports, or memory.",
        "worker": "You only search/read and record EvidencePackage-like evidence and atomic claims for one task.",
        "red_critic": "You only attack high-risk claims with concrete evidence gaps, counterexamples, or overreach.",
        "blue_repair": "You only repair or downgrade claims using the allowed repair actions.",
        "writer": "You only write from the verified claim pool. Never use rejected claim text.",
    }
    return f"{base}\n\n{role_guidance.get(role, '')}"


def _claim_context(run: dict[str, Any], claim_id: str) -> dict[str, Any]:
    claim = next(
        (item for item in run.get("claims", []) if str(item.get("claim_id", "")) == claim_id),
        {},
    )
    evidence_ids = {str(item) for item in claim.get("evidence_ids", []) or []}
    evidence = [
        item for item in run.get("evidence", [])
        if str(item.get("evidence_id", "")) in evidence_ids
    ]
    verifications = [
        item for item in run.get("verifications", [])
        if str(item.get("claim_id", "")) == claim_id
    ]
    return {
        "claim": claim,
        "evidence": evidence,
        "verifications": verifications[-3:],
    }


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _excerpt(value: str, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "..."
