"""Subagent — lightweight background task runner.

A subagent is an isolated async task that runs a small agent loop
with a restricted tool set.  When it finishes, the result is posted
back to the parent session as a system message so the main agent can
continue integrating it.

This is intentionally simple (single-turn) to avoid the complexity of
full recursive agent loops.  For heavier workloads, consider spawning
a separate process instead.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Any

from ggbot.agent.runner import AgentRunner, RunSpec, StopReason
from ggbot.bus.events import (
    AgentMessage,
    MessageRole,
)
from ggbot.tools.base import ToolContext
from ggbot.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class SubagentManager:
    """Manages background subagent tasks."""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[None]] = {}

    # ------------------------------------------------------------------
    # Spawn
    # ------------------------------------------------------------------

    def spawn(
        self,
        *,
        task_description: str,
        parent_session_key: str,
        agent_loop: Any,
        tool_registry: ToolRegistry | None = None,
        max_iterations: int = 5,
    ) -> str:
        """Start a background subagent task.

        Returns a task ID that can be used to track or cancel the task.
        """
        task_id = f"sub-{uuid.uuid4().hex[:8]}"
        bg_task = asyncio.create_task(
            self._run_subagent(
                task_id=task_id,
                task_description=task_description,
                parent_session_key=parent_session_key,
                agent_loop=agent_loop,
                tool_registry=tool_registry,
                max_iterations=max_iterations,
            ),
            name=f"subagent:{task_id}",
        )
        self._tasks[task_id] = bg_task
        logger.info("Subagent %s spawned for %s", task_id, parent_session_key)
        return task_id

    async def cancel(self, task_id: str) -> bool:
        """Cancel a running subagent."""
        task = self._tasks.pop(task_id, None)
        if task is None or task.done():
            return False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        logger.info("Subagent %s cancelled", task_id)
        return True

    def list_tasks(self) -> list[dict[str, Any]]:
        """Return a snapshot of active subagent tasks."""
        return [
            {
                "task_id": tid,
                "done": t.done(),
                "cancelled": t.cancelled(),
            }
            for tid, t in self._tasks.items()
        ]

    # ------------------------------------------------------------------
    # Internal runner
    # ------------------------------------------------------------------

    async def _run_subagent(
        self,
        *,
        task_id: str,
        task_description: str,
        parent_session_key: str,
        agent_loop: Any,
        tool_registry: ToolRegistry | None,
        max_iterations: int,
    ) -> None:
        """Run the subagent and post the result back to the parent session."""
        try:
            # Build a minimal run spec
            provider = getattr(agent_loop, "provider", None)
            if provider is None:
                raise RuntimeError("AgentLoop has no provider")

            config = getattr(agent_loop, "config", None)
            workspace = config.workspace_path if config else Path("/tmp")

            registry = tool_registry or getattr(agent_loop, "tool_registry", None)
            if registry is None:
                raise RuntimeError("AgentLoop has no tool_registry")

            messages = [
                AgentMessage(
                    role=MessageRole.SYSTEM,
                    content="You are a focused sub-agent. Complete the given task concisely.",
                ),
                AgentMessage(role=MessageRole.USER, content=task_description),
            ]

            gateway_config = getattr(
                getattr(agent_loop, "config", None),
                "gateway",
                None,
            )
            context_budget = getattr(
                gateway_config,
                "effective_context_budget",
                65536,
            )
            buffer_ratio = getattr(gateway_config, "buffer_ratio", 0.85)
            spec = RunSpec(
                messages=messages,
                provider=provider,
                tool_registry=registry,
                tool_context=ToolContext(
                    workspace=workspace,
                    channel="subagent",
                    session_key=f"subagent:{task_id}",
                ),
                max_iterations=max_iterations,
                temperature=0.5,
                token_budget=max(1, int(context_budget * buffer_ratio)),
            )

            runner = AgentRunner()
            result = await runner.run(spec)

            output = result.final_content or "(no output)"
            if result.stop_reason == StopReason.ERROR:
                output = f"[error] {result.error}"

            # Post result back to parent session
            await self._post_result(
                agent_loop, parent_session_key, task_id, task_description, output
            )

        except asyncio.CancelledError:
            logger.info("Subagent %s cancelled", task_id)
            raise
        except Exception as exc:
            logger.exception("Subagent %s failed", task_id)
            await self._post_result(
                agent_loop,
                parent_session_key,
                task_id,
                task_description,
                f"[error] {exc}",
            )
        finally:
            self._tasks.pop(task_id, None)

    async def _post_result(
        self,
        agent_loop: Any,
        parent_session_key: str,
        task_id: str,
        task_description: str,
        output: str,
    ) -> None:
        """Append a system message to the parent session."""
        session_manager = getattr(agent_loop, "session_manager", None)
        if session_manager is None:
            logger.warning("No session_manager to post subagent result")
            return

        session = session_manager.get(parent_session_key)
        if session is None:
            logger.warning("Parent session %s not found", parent_session_key)
            return

        content = (
            f"<subagent_result task_id={task_id}>\n"
            f"Task: {task_description}\n"
            f"Result:\n{output}\n"
            f"</subagent_result>"
        )
        msg = AgentMessage(
            role=MessageRole.SYSTEM,
            content=content,
            metadata={"subagent_task_id": task_id},
        )
        session_manager.append_message(session, msg)
        logger.info("Subagent %s result posted to %s", task_id, parent_session_key)
