"""AgentRunner — the core LLM + tools execution loop.

This module knows **nothing** about CLI, WebUI, or chat platforms.
It only speaks the language of ``AgentMessage``, ``ToolCall``, and
``LLMProvider``.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum

from ggbot.bus.events import (
    AgentMessage,
    ChatResponse,
    MessageRole,
    ToolCall,
)
from ggbot.providers.base import LLMProvider
from ggbot.tools.base import ToolContext
from ggbot.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


class StopReason(Enum):
    """Why the agent loop terminated."""

    COMPLETED = "completed"          # LLM returned final text, no tools
    MAX_ITERATIONS = "max_iterations"
    ERROR = "error"
    EMPTY_RESPONSE = "empty_response"
    LENGTH_TRUNCATED = "length_truncated"
    STOPPED = "stopped"              # User requested stop


@dataclass
class AgentRunResult:
    """Outcome of a single ``AgentRunner.run()`` call."""

    final_content: str | None
    messages: list[AgentMessage]
    tools_used: list[str]
    usage: dict[str, int]
    stop_reason: StopReason
    error: str | None = None
    # Messages produced by this run only.  Keep this separate from ``messages``
    # because context governance may trim older input messages, making
    # position-based slicing unsafe for persistence.
    new_messages: list[AgentMessage] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------


@dataclass
class AgentHooks:
    """Optional lifecycle hooks for observability / debugging."""

    before_iteration: Callable[[int, list[AgentMessage]], Awaitable[None]] | None = None
    before_execute_tools: Callable[[list[ToolCall]], Awaitable[None]] | None = None
    after_iteration: Callable[[int, ChatResponse], Awaitable[None]] | None = None
    on_stream: Callable[[str], Awaitable[None]] | None = None
    on_reasoning: Callable[[str], Awaitable[None]] | None = None
    on_checkpoint: Callable[[list[AgentMessage]], Awaitable[None]] | None = None


# ---------------------------------------------------------------------------
# RunSpec
# ---------------------------------------------------------------------------


@dataclass
class RunSpec:
    """Specification for a single agent run."""

    messages: list[AgentMessage]
    provider: LLMProvider
    tool_registry: ToolRegistry
    tool_context: ToolContext
    max_iterations: int = 10
    temperature: float = 0.7
    max_tokens: int | None = None
    token_budget: int = 200000  # rough character budget for truncation
    hooks: AgentHooks | None = None


# ---------------------------------------------------------------------------
# AgentRunner
# ---------------------------------------------------------------------------


class AgentRunner:
    """Execute the LLM ↔ tools loop."""

    async def run(self, spec: RunSpec) -> AgentRunResult:
        """Run the agent loop until completion or exhaustion."""
        messages = list(spec.messages)  # shallow copy
        new_messages: list[AgentMessage] = []
        tools_used: list[str] = []
        total_usage: dict[str, int] = {}
        hooks = spec.hooks or AgentHooks()

        async def checkpoint() -> None:
            if hooks.on_checkpoint:
                await hooks.on_checkpoint(list(new_messages))

        for iteration in range(spec.max_iterations):
            # --- 1. context governance ---
            messages = self._sanitize_context(messages)
            messages = self._trim_to_budget(messages, spec.token_budget)

            if hooks.before_iteration:
                await hooks.before_iteration(iteration, messages)

            # --- 2. call provider ---
            try:
                schemas = spec.tool_registry.get_schemas()
                response = await spec.provider.chat(
                    messages,
                    tools=schemas if schemas else None,
                    temperature=spec.temperature,
                    max_tokens=spec.max_tokens,
                    on_delta=spec.hooks.on_stream if spec.hooks else None,
                )
            except Exception as exc:
                logger.exception("LLM call failed")
                return AgentRunResult(
                    final_content=None,
                    messages=messages,
                    tools_used=tools_used,
                    usage=total_usage,
                    stop_reason=StopReason.ERROR,
                    error=str(exc),
                    new_messages=list(new_messages),
                )

            if hooks.after_iteration:
                await hooks.after_iteration(iteration, response)

            # --- 3. reasoning hook ---
            if response.reasoning and hooks.on_reasoning:
                await hooks.on_reasoning(response.reasoning)

            # --- 4. record usage ---
            for k, v in response.usage.items():
                if isinstance(v, int):
                    total_usage[k] = total_usage.get(k, 0) + v

            # --- 5. append assistant message ---
            assistant_msg = self._to_assistant_message(response)
            messages.append(assistant_msg)
            new_messages.append(assistant_msg)
            await checkpoint()

            # --- 6. handle empty response ---
            if not response.content and not response.tool_calls:
                # Model returned nothing useful — inject a nudge
                logger.warning("Empty response at iteration %d", iteration)
                nudge = AgentMessage(
                    role=MessageRole.USER,
                    content="(System note: your previous response was empty. "
                            "Please continue or ask for clarification.)",
                )
                messages.append(nudge)
                new_messages.append(nudge)
                await checkpoint()
                continue

            # --- 7. handle length truncation ---
            if response.finish_reason == "length":
                return AgentRunResult(
                    final_content=response.content,
                    messages=messages,
                    tools_used=tools_used,
                    usage=total_usage,
                    stop_reason=StopReason.LENGTH_TRUNCATED,
                    error="Response was truncated by the model.",
                    new_messages=list(new_messages),
                )

            # --- 8. execute tools if requested ---
            if response.tool_calls:
                if hooks.before_execute_tools:
                    await hooks.before_execute_tools(response.tool_calls)

                for tc in response.tool_calls:
                    tools_used.append(tc.name)

                results = await spec.tool_registry.execute_many(
                    response.tool_calls, spec.tool_context
                )

                # Append tool results as messages
                for result in results:
                    tool_message = AgentMessage(
                        role=MessageRole.TOOL,
                        content=result.output,
                        tool_call_id=result.tool_call_id,
                        name=result.name,
                    )
                    messages.append(tool_message)
                    new_messages.append(tool_message)
                await checkpoint()
                continue  # next iteration

            # --- 9. no tools → we're done ---
            return AgentRunResult(
                final_content=response.content,
                messages=messages,
                tools_used=list(dict.fromkeys(tools_used)),  # dedupe preserving order
                usage=total_usage,
                stop_reason=StopReason.COMPLETED,
                new_messages=list(new_messages),
            )

        # Max iterations exhausted
        return AgentRunResult(
            final_content=None,
            messages=messages,
            tools_used=list(dict.fromkeys(tools_used)),
            usage=total_usage,
            stop_reason=StopReason.MAX_ITERATIONS,
            error="Maximum iterations reached without completion.",
            new_messages=list(new_messages),
        )

    # ------------------------------------------------------------------
    # Context governance
    # ------------------------------------------------------------------

    def _sanitize_context(self, messages: list[AgentMessage]) -> list[AgentMessage]:
        """Clean up the message list before each provider call.

        - Removes orphaned tool results (tool messages without a preceding
          assistant tool_call).
        - Backfills missing tool results for assistant tool_calls that have
          no matching tool message.
        """
        result: list[AgentMessage] = []
        pending_tool_call_ids: set[str] = set()

        for msg in messages:
            if msg.role == MessageRole.ASSISTANT and msg.tool_calls:
                # Remember which tool calls this assistant issued
                pending_tool_call_ids.update(tc.id for tc in msg.tool_calls)
                result.append(msg)
            elif msg.role == MessageRole.TOOL and msg.tool_call_id:
                # If this tool result matches a pending call, keep it
                if msg.tool_call_id in pending_tool_call_ids:
                    pending_tool_call_ids.discard(msg.tool_call_id)
                    result.append(msg)
                else:
                    # Orphan — drop it
                    pass
            else:
                # system / user / assistant without tool_calls
                result.append(msg)

        # Any still-pending ids are missing tool results — backfill with error
        for msg in result:
            if msg.role == MessageRole.ASSISTANT and msg.tool_calls:
                for tc in msg.tool_calls:
                    if tc.id in pending_tool_call_ids:
                        result.append(
                            AgentMessage(
                                role=MessageRole.TOOL,
                                content=f"Error: tool result for {tc.name} was lost.",
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )
                        pending_tool_call_ids.discard(tc.id)

        return result

    def _trim_to_budget(
        self,
        messages: list[AgentMessage],
        budget: int,
    ) -> list[AgentMessage]:
        """Rough character-budget trim: drop oldest non-system messages."""
        # Simple heuristic: keep system, then trim from the front
        total = sum(len(m.content) for m in messages)
        if total <= budget:
            return messages

        trimmed: list[AgentMessage] = []
        dropped = 0
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                trimmed.append(msg)
                continue
            if total - dropped > budget:
                dropped += len(msg.content)
                continue
            trimmed.append(msg)

        if not any(m.role == MessageRole.USER for m in trimmed):
            # Emergency: we dropped everything — keep the last user msg
            for msg in reversed(messages):
                if msg.role == MessageRole.USER:
                    trimmed.append(msg)
                    break

        return trimmed

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _to_assistant_message(self, response: ChatResponse) -> AgentMessage:
        return AgentMessage(
            role=MessageRole.ASSISTANT,
            content=response.content or "",
            tool_calls=list(response.tool_calls),
        )
