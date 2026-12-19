"""AgentRunner — the core LLM + tools execution loop.

This module knows **nothing** about CLI, WebUI, or chat platforms.
It only speaks the language of ``AgentMessage``, ``ToolCall``, and
``LLMProvider``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from enum import Enum

from ggbot.bus.events import (
    AgentMessage,
    ChatResponse,
    MessageRole,
    ToolCall,
)
from ggbot.memory.context_budget import (
    context_groups,
    estimate_message_tokens,
    estimate_text_tokens,
    sanitize_tool_protocol,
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
    token_budget: int = 65536  # estimated input-token budget for truncation
    hooks: AgentHooks | None = None
    model: str | None = None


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

        def should_stop() -> bool:
            callback = spec.tool_context.should_stop
            return callback is not None and callback()

        def stopped() -> AgentRunResult:
            return AgentRunResult(
                final_content=None,
                messages=messages,
                tools_used=list(dict.fromkeys(tools_used)),
                usage=total_usage,
                stop_reason=StopReason.STOPPED,
                new_messages=list(new_messages),
            )

        async def checkpoint() -> None:
            if hooks.on_checkpoint:
                await hooks.on_checkpoint(list(new_messages))

        for iteration in range(spec.max_iterations):
            if should_stop():
                return stopped()
            # --- 1. context governance ---
            schemas = spec.tool_registry.get_schemas()
            schema_tokens = estimate_text_tokens(
                json.dumps(schemas, ensure_ascii=False) if schemas else ""
            )
            message_budget = spec.token_budget - schema_tokens
            visible = self._trim_to_budget(self._sanitize_context(messages), message_budget)
            if sum(map(self._message_cost, visible)) > message_budget:
                return AgentRunResult(
                    final_content=None, messages=messages, tools_used=tools_used, usage=total_usage,
                    stop_reason=StopReason.ERROR, new_messages=list(new_messages),
                    error="当前请求和必要工具信息超过上下文预算，请缩小输入范围或分批处理。",
                )
            if hooks.before_iteration:
                await hooks.before_iteration(iteration, visible)

            if should_stop():
                return stopped()

            # --- 2. call provider ---
            try:
                pending_response = spec.provider.chat(
                    visible,
                    tools=schemas if schemas else None,
                    **({"model": spec.model} if spec.model else {}),
                    temperature=spec.temperature,
                    max_tokens=spec.max_tokens,
                    on_delta=spec.hooks.on_stream if spec.hooks else None,
                )
                stop_event = spec.tool_context.stop_event
                if stop_event is None:
                    response = await pending_response
                else:
                    provider_task = asyncio.create_task(pending_response)
                    stop_task = asyncio.create_task(stop_event.wait())
                    try:
                        done, _ = await asyncio.wait(
                            (provider_task, stop_task),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if provider_task not in done:
                            return stopped()
                        response = await provider_task
                    finally:
                        # Only cancel the model request here. Tool execution
                        # happens outside this race and retains its cleanup.
                        for task in (provider_task, stop_task):
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(provider_task, stop_task, return_exceptions=True)
            except Exception as exc:
                logger.exception("LLM call failed")
                detail = str(exc).strip()
                return AgentRunResult(
                    final_content=None,
                    messages=messages,
                    tools_used=tools_used,
                    usage=total_usage,
                    stop_reason=StopReason.ERROR,
                    error=detail or type(exc).__name__,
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

            ids = [call.id for call in response.tool_calls]
            if len(ids) != len(set(ids)) or any(not ident.strip() for ident in ids):
                return AgentRunResult(
                    final_content=None, messages=messages, tools_used=tools_used, usage=total_usage,
                    stop_reason=StopReason.ERROR, new_messages=list(new_messages),
                    error="模型返回了重复或空的工具调用标识，已停止本批调用。",
                )
            # --- 5. append assistant message ---
            assistant_msg = self._to_assistant_message(response)
            if response.content and not response.tool_calls:
                assistant_msg.metadata.update(spec.tool_context.citation_metadata(response.content))
            messages.append(assistant_msg)
            if response.content or response.tool_calls:
                new_messages.append(assistant_msg)
                await checkpoint()

            if should_stop():
                # Persist a result for every emitted call without starting any
                # tool, so reconnects and the next turn see a complete protocol.
                for tc in response.tool_calls:
                    cancelled = AgentMessage(
                        role=MessageRole.TOOL,
                        content="Tool execution cancelled by user request; no action was started.",
                        tool_call_id=tc.id,
                        name=tc.name,
                        metadata={"is_error": True, "cancelled": True},
                    )
                    messages.append(cancelled)
                    new_messages.append(cancelled)
                await checkpoint()
                return stopped()

            # --- 6. handle empty response ---
            if not response.content and not response.tool_calls:
                # Model returned nothing useful — inject a nudge
                logger.warning("Empty response at iteration %d", iteration)
                nudge = AgentMessage(
                    role=MessageRole.USER,
                    metadata={"transient": True},
                    content="(System note: your previous response was empty. "
                            "Please continue or ask for clarification.)",
                )
                messages.append(nudge)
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
                        metadata={"is_error": result.is_error},
                    )
                    messages.append(tool_message)
                    new_messages.append(tool_message)
                await checkpoint()
                if should_stop():
                    return stopped()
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
        - Keeps every tool result directly adjacent to its assistant request.
        """
        return [
            replace(message, content="Tool failed. " + message.content)
            if message.role == MessageRole.TOOL and message.metadata.get("is_error")
            else message
            for message in sanitize_tool_protocol(messages)
        ]

    def _trim_to_budget(
        self,
        messages: list[AgentMessage],
        budget: int,
    ) -> list[AgentMessage]:
        """Project a bounded request. Never reorder the current turn or split calls."""
        groups = self._context_groups(messages)
        current = next((i for i in range(len(groups) - 1, -1, -1)
                        if groups[i][0].role == MessageRole.USER
                        and not groups[i][0].metadata.get("transient")
                        and not groups[i][0].metadata.get("context_reference")), len(groups))
        total = sum(map(self._message_cost, messages))
        for index, group in enumerate(groups):
            if total <= budget or index >= current:
                break
            if group[0].role == MessageRole.SYSTEM:
                continue
            total -= sum(map(self._message_cost, group))
            groups[index] = []

        visible = [message for group in groups for message in group]
        # Keep raw tool output in new_messages and the durable transcript. A
        # model-only excerpt can shrink, even on the first tool-heavy turn.
        candidates = sorted(
            (i for i, m in enumerate(visible) if m.role == MessageRole.TOOL),
            key=lambda index: -self._message_cost(visible[index]),
        )
        for index in candidates:
            if total <= budget:
                break
            message = visible[index]
            raw = message.content.encode("utf-8")
            marker = f"\n… [tool output shortened, original {len(raw)} bytes] …\n"
            available = max(0, len(raw) - (total - budget) * 4 - len(marker.encode("utf-8")))
            half = available // 2
            excerpt = (raw[:half].decode("utf-8", "ignore") + marker
                       + (raw[-half:].decode("utf-8", "ignore") if half else ""))
            if len(excerpt.encode("utf-8")) < len(raw):
                visible[index] = replace(message, content=excerpt)
                total -= self._message_cost(message) - self._message_cost(visible[index])
        return visible

    @staticmethod
    def _context_groups(messages: list[AgentMessage]) -> list[list[AgentMessage]]:
        """Group one assistant tool call with all immediately following results."""
        return context_groups(messages)

    @staticmethod
    def _message_cost(message: AgentMessage) -> int:
        """Estimate serialized tokens, including hidden tool-call payloads."""
        return estimate_message_tokens(message)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _to_assistant_message(self, response: ChatResponse) -> AgentMessage:
        replay = response.tool_calls or getattr(response, "replay_reasoning", False)
        return AgentMessage(
            role=MessageRole.ASSISTANT,
            content=response.content or "",
            reasoning=response.reasoning if replay else None,
            tool_calls=list(response.tool_calls),
        )
