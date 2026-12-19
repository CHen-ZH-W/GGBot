"""AgentLoop — the product-level orchestrator.

Consumes ``InboundMessage`` from a channel, runs the full
restore→compact→command→build→run→save→respond pipeline, and
produces ``OutboundMessage`` back to the channel.

Each session is processed serially (one ``asyncio.Lock`` per session
key).  Different sessions run concurrently.  Priority commands such
as ``/stop`` can bypass the current session lock via a cooperative
cancellation mechanism.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from ggbot.agent import paper_context
from ggbot.agent.context import ContextBuilder, reference_message
from ggbot.agent.runner import AgentHooks, AgentRunner, RunSpec, StopReason
from ggbot.bus.events import (
    AgentMessage,
    InboundMessage,
    MessageRole,
    OutboundMessage,
    OutboundMessageType,
)
from ggbot.command.router import CommandContext, build_default_router
from ggbot.config import GGBotConfig
from ggbot.memory.consolidator import Consolidator
from ggbot.memory.context_budget import estimate_text_tokens
from ggbot.memory.reflection import ReflectionQueue
from ggbot.providers.base import LLMProvider
from ggbot.session.goal import GoalManager
from ggbot.session.manager import SessionManager
from ggbot.session.session import Session
from ggbot.tools.base import ToolContext
from ggbot.tools.catalog import chat_tools
from ggbot.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

ChannelCallback = Callable[[OutboundMessage], Awaitable[None]]


class StopRequested(Exception):
    """Raised when the user requests a stop during a run."""


class AgentLoop:
    """Orchestrates one full turn of the agent for a single session."""

    def __init__(
        self,
        config: GGBotConfig,
        session_manager: SessionManager,
        context_builder: ContextBuilder,
        provider: LLMProvider,
        tool_registry: ToolRegistry,
        consolidator: Consolidator | None = None,
        gateway: Any | None = None,
    ) -> None:
        self.config = config
        self.session_manager = session_manager
        self.context_builder = context_builder
        self.provider = provider
        self.tool_registry = tool_registry
        self.consolidator = consolidator
        self.conversation_memory_sedimenter: Any = None
        self.reflections = ReflectionQueue(session_manager)
        self.gateway = gateway
        self.command_router = build_default_router()

        self._locks: dict[str, asyncio.Lock] = {}
        self._stop_flags: set[str] = set()
        self._stop_events: dict[str, asyncio.Event] = {}
        self._status: dict[str, dict[str, Any]] = {}
        self._callbacks: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_callbacks(
        self,
        *,
        on_stream: Callable[[str], Awaitable[None]] | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
        on_retry_wait: Callable[[float], Awaitable[None]] | None = None,
        on_run_started: Callable[..., Awaitable[None]] | None = None,
        on_run_finished: Callable[..., Awaitable[None]] | None = None,
        execution_policy: Callable[[InboundMessage], dict[str, Any] | None] | None = None,
    ) -> None:
        """Register optional observability callbacks (merges with existing)."""
        if on_stream is not None:
            self._callbacks["on_stream"] = on_stream
        if on_progress is not None:
            self._callbacks["on_progress"] = on_progress
        if on_retry_wait is not None:
            self._callbacks["on_retry_wait"] = on_retry_wait
        if on_run_started is not None:
            self._callbacks["on_run_started"] = on_run_started
        if on_run_finished is not None:
            self._callbacks["on_run_finished"] = on_run_finished
        if execution_policy is not None:
            self._callbacks["execution_policy"] = execution_policy

    def request_stop(self, session_key: str) -> None:
        """Request cooperative cancellation of the current run."""
        self._stop_flags.add(session_key)
        event = self._stop_events.get(session_key)
        if event is not None:
            event.set()
        if self.get_session_status(session_key).get("status") == "RUNNING":
            self._set_status(session_key, "STOPPING")
        logger.info("Stop requested for session %s", session_key)

    def get_session_status(self, session_key: str) -> dict[str, Any]:
        """Return runtime status for a session."""
        return self._status.get(session_key, {"status": "IDLE"})

    async def append_background_message(
        self,
        session_key: str,
        text: str,
        *,
        metadata: dict[str, Any] | None = None,
        event_id: str = "",
    ) -> bool:
        """Persist one background completion message after the active turn.

        The per-session lock keeps a fast background job from inserting its
        completion notice before the foreground tool result and final reply.
        ``event_id`` makes retries safe when live delivery fails after the
        durable message was already saved.
        """
        if not session_key or not text:
            return False
        lock = self._get_lock(session_key)
        async with lock:
            session = self.session_manager.get(session_key)
            if session is None:
                return False
            if event_id and any(
                message.metadata.get("background_event_id") == event_id
                for message in session.messages
            ):
                return True
            message_metadata = dict(metadata or {})
            if event_id:
                message_metadata["background_event_id"] = event_id
            self.session_manager.append_message(
                session,
                AgentMessage(
                    role=MessageRole.ASSISTANT,
                    content=text,
                    metadata=message_metadata,
                ),
            )
        return True

    async def run_once(
        self,
        inbound: InboundMessage,
        reply: ChannelCallback,
    ) -> None:
        """Process a single inbound message end-to-end."""
        session_key = inbound.derive_session_key()

        # ---- PRIORITY COMMANDS (before lock) ----
        # /stop, /restart, /pairing — can bypass the session lock
        if self.command_router.is_priority(inbound.text):
            match = self.command_router.match(inbound.text)
            if match is not None:
                ctx = self._build_command_context(inbound, session=None)
                ctx.session_key = session_key
                response = await self.command_router.execute(match, ctx)
                await reply(response)
                # Record the command interaction in the session if it exists,
                # but mark it so it is never fed to the LLM.
                session = self.session_manager.get(session_key)
                if session is not None:
                    self._record_command_message(session, inbound, response)
                return

        lock = self._get_lock(session_key)
        async with lock:
            # Cooperative stop check
            if session_key in self._stop_flags:
                self._stop_flags.discard(session_key)
                if not self._suppress_output(inbound):
                    await reply(
                        OutboundMessage.from_inbound(
                            inbound,
                            "Session was stopped. Send a new message to continue.",
                            message_type=OutboundMessageType.SYSTEM,
                        )
                    )
                return

            self._set_status(session_key, "RUNNING")
            self._stop_events[session_key] = asyncio.Event()
            result: Any = None
            lifecycle_error = ""
            try:
                await self._emit_run_lifecycle("on_run_started", inbound)
                result = await self._execute_phases(inbound, reply)
            except StopRequested:
                self._stop_flags.discard(session_key)
                lifecycle_error = "stopped by user request"
                if not self._suppress_output(inbound):
                    await reply(
                        OutboundMessage.from_inbound(
                            inbound,
                            "Stopped by user request.",
                            message_type=OutboundMessageType.SYSTEM,
                        )
                    )
            except asyncio.CancelledError:
                lifecycle_error = "agent run cancelled"
                raise
            except Exception as exc:
                detail = str(exc).strip()
                lifecycle_error = (
                    f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
                )
                logger.exception("AgentLoop failed for %s", session_key)
                if not self._suppress_output(inbound):
                    await reply(
                        OutboundMessage.from_inbound(
                            inbound,
                            f"Internal error: {exc}",
                            message_type=OutboundMessageType.ERROR,
                        )
                    )
            finally:
                self._stop_flags.discard(session_key)
                self._stop_events.pop(session_key, None)
                await self._emit_run_lifecycle(
                    "on_run_finished",
                    inbound,
                    result,
                    lifecycle_error,
                )
                self._set_status(session_key, "IDLE")

    # ------------------------------------------------------------------
    # State machine
    # ------------------------------------------------------------------

    async def _execute_phases(
        self,
        inbound: InboundMessage,
        reply: ChannelCallback,
    ) -> Any:
        session_key = inbound.derive_session_key()
        ephemeral = self._is_ephemeral(inbound)
        if session_key in self._stop_flags:
            raise StopRequested()

        # ---- RESTORE ----
        self._set_phase(session_key, "RESTORE")
        if ephemeral:
            session = self._create_ephemeral_session(session_key, inbound.channel)
        else:
            session = self.session_manager.create_or_load(
                session_key, channel=inbound.channel
            )

        if inbound.channel == "webui" and not ephemeral:
            # Apply the selection under the same session lock as the turn it controls.
            chosen = inbound.metadata.get("model") or session.metadata.get("model_override")
            if chosen == "default":
                session.metadata.pop("model_override", None)
            elif chosen:
                session.metadata["model_override"] = self.config.default_provider.model_id(chosen)

        # ---- COMPACT ----
        self._set_phase(session_key, "COMPACT")
        client_history = inbound.channel == "api" and inbound.metadata.get("client_history")
        if self.consolidator is not None and not ephemeral and not client_history:
            command_match = self.command_router.match(inbound.text)
            if command_match is None or command_match[0] not in {"dream", "new"}:
                projected_messages = None
                projected_extra_tokens = 0
                if command_match is None:
                    projected_messages, _ = self._phase_build(
                        inbound,
                        session,
                        include_history=True,
                        persist_checkpoint=False,
                    )
                    projected_registry = self._tool_registry_for_run(
                        inbound,
                        projected_messages,
                    )
                    projected_schemas = projected_registry.get_schemas()
                    if projected_schemas:
                        projected_extra_tokens = estimate_text_tokens(
                            json.dumps(projected_schemas, ensure_ascii=False)
                        )
                await self._await_compaction(
                    self.consolidator.consolidate_if_needed(
                        session,
                        projected_messages=projected_messages,
                        projected_extra_tokens=projected_extra_tokens,
                    ),
                    session_key,
                )

        if session_key in self._stop_flags:
            raise StopRequested()

        # ---- COMMAND ----
        self._set_phase(session_key, "COMMAND")
        if not ephemeral and await self._phase_command(inbound, reply, session):
            return

        # ---- BUILD ----
        self._set_phase(session_key, "BUILD")
        messages, checkpoint_user_msg = self._phase_build(
            inbound,
            session,
            include_history=not ephemeral,
            persist_checkpoint=not ephemeral,
        )
        # Checkpoint: user message is already persisted in _phase_build

        # ---- RUN ----
        self._set_phase(session_key, "RUN")
        result, checkpointed_count = await self._phase_run(
            inbound,
            session,
            messages,
            reply,
        )

        # ---- SAVE ----
        self._set_phase(session_key, "SAVE")
        if not ephemeral:
            reflection_ref = None
            if session_key not in self._stop_flags and self._should_sediment_conversation(inbound, result):
                message_id = inbound.message_id or int(inbound.timestamp * 1000)
                reflection_ref = f"session:{session_key}:turn:{message_id}"
            self._phase_save(
                session,
                messages,
                result,
                checkpointed_count=checkpointed_count,
                reflection_ref=reflection_ref,
            )

        # ---- RESPOND ----
        self._set_phase(session_key, "RESPOND")
        if not self._suppress_output(inbound):
            await self._phase_respond(inbound, reply, result)

        # Start after delivery. Jobs are ordered per session, independent of its
        # foreground lock, and resume from saved turn offsets after a restart.
        if not ephemeral and not self._suppress_output(inbound):
            self.reflections.start(session, self.conversation_memory_sedimenter)
        return result

    async def _await_compaction(self, operation: Awaitable[Any], session_key: str) -> Any:
        """Cancel a pending summary model call; its raw archive stays intact."""
        stop_event = self._stop_events.get(session_key)
        if stop_event is None:
            return await operation
        task = asyncio.ensure_future(operation)
        stop_task = asyncio.create_task(stop_event.wait())
        try:
            done, _ = await asyncio.wait((task, stop_task), return_when=asyncio.FIRST_COMPLETED)
            if task not in done:
                raise StopRequested()
            return await task
        finally:
            for pending in (task, stop_task):
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(task, stop_task, return_exceptions=True)

    async def _emit_run_lifecycle(self, name: str, *args: Any) -> None:
        """Run a best-effort lifecycle hook without masking agent outcomes."""
        callback = self._callbacks.get(name)
        if callback is None:
            return
        try:
            await callback(*args)
        except Exception:
            logger.exception("Agent lifecycle callback %s failed", name)

    # ------------------------------------------------------------------
    # Phase implementations
    # ------------------------------------------------------------------

    async def _phase_command(
        self,
        inbound: InboundMessage,
        reply: ChannelCallback,
        session: Any,
    ) -> bool:
        """Handle non-priority slash commands inside the locked loop.

        Returns ``True`` if a command was handled.
        """
        match = self.command_router.match(inbound.text)
        if match is None:
            return False
        _name, _args, _raw, kind = match
        if kind == "priority":
            # Already handled before lock — should not reach here
            return False

        ctx = self._build_command_context(inbound, session)
        ctx.session_key = inbound.derive_session_key()
        response = await self.command_router.execute(match, ctx)
        await reply(response)

        # Record the command interaction
        self._record_command_message(session, inbound, response)
        return True

    def _record_command_message(
        self,
        session: Any,
        inbound: InboundMessage,
        response: OutboundMessage,
    ) -> None:
        """Append a command exchange to the session.

        The messages are tagged with ``_is_command: True`` in metadata
        so that ``get_history`` can strip them before sending to the LLM.
        """
        cmd_msg = AgentMessage(
            role=MessageRole.USER,
            content=inbound.text,
            metadata={"_is_command": True},  # type: ignore[arg-type]
        )
        resp_msg = AgentMessage(
            role=MessageRole.ASSISTANT,
            content=response.text,
            metadata={"_is_command": True},  # type: ignore[arg-type]
        )
        self.session_manager.append_message(session, cmd_msg, auto_save=False)
        self.session_manager.append_message(session, resp_msg, auto_save=False)
        self.session_manager.save(session)

    def _phase_build(
        self,
        inbound: InboundMessage,
        session: Any,
        *,
        include_history: bool = True,
        persist_checkpoint: bool = True,
    ) -> tuple[list[AgentMessage], AgentMessage]:
        """Build the message list for the LLM call.

        Returns ``(messages_for_llm, user_message)``.  The user message is
        appended to the session immediately as a checkpoint.
        """
        client_history = inbound.metadata.get("client_history") if inbound.channel == "api" else None
        if client_history:
            # Explicit client history is authoritative for this request. Appending
            # the server transcript would replay previous user inputs twice.
            history = [
                AgentMessage(role=MessageRole(item["role"]), content=item["content"])
                if item["role"] in ("user", "assistant")
                else reference_message("Client context", item["content"])
                for item in client_history
            ]
        else:
            history = self.session_manager.get_history(session) if include_history else []
        active_goal = GoalManager.format_goal_block(session) if include_history else None
        user_msg = self.context_builder.user_message(inbound)
        messages = self.context_builder.build(
            inbound,
            history,
            session_summary=session.metadata.get("session_summary") if include_history and not client_history else None,
            long_term_memory=session.metadata.get("long_term_memory") if include_history else None,
            current_user=user_msg,
            include_research=include_history,
            active_goal=active_goal,
        )

        # Persist the source turn, never a message selected from the projection.
        if persist_checkpoint:
            self.session_manager.append_message(session, user_msg)

        return messages, user_msg

    async def _phase_run(
        self,
        inbound: InboundMessage,
        session: Any,
        messages: list[AgentMessage],
        reply: ChannelCallback,
    ) -> tuple[Any, int]:
        """Execute the agent runner."""
        session_key = inbound.derive_session_key()
        background = self._suppress_background_callbacks(inbound)
        ephemeral = self._is_ephemeral(inbound)
        checkpointed_count = 0

        # Build hooks with cooperative stop + progress callbacks
        async def _before_iteration(i: int, msgs: list[AgentMessage]) -> None:
            if session_key in self._stop_flags:
                raise StopRequested()

        async def _after_iteration(i: int, response: Any) -> None:
            if self._callbacks.get("on_progress") and not background:
                await _emit_progress(f"Iteration {i + 1} complete")

        async def _before_tools(tool_calls: list[Any]) -> None:
            if self._callbacks.get("on_progress") and not background:
                names = ", ".join(tc.name for tc in tool_calls)
                await _emit_progress(f"Executing tools: {names}")

        async def _emit_progress(text: str) -> None:
            if session_key in self._stop_flags:
                return
            callback = self._callbacks.get("on_progress")
            if callback is None:
                return
            try:
                await callback(text, session_key)
            except Exception:
                logger.exception(
                    "Progress callback failed for %s; continuing agent run",
                    session_key,
                )

        stream_cb = self._callbacks.get("on_stream")
        stream_cb_accepts_session = False
        if stream_cb is not None:
            import inspect

            stream_cb_accepts_session = len(inspect.signature(stream_cb).parameters) >= 2

        async def _emit_stream(text: str) -> None:
            if session_key in self._stop_flags:
                return
            if stream_cb is None:
                return
            if background:
                return
            try:
                if stream_cb_accepts_session:
                    await stream_cb(text, session_key)
                else:
                    await stream_cb(text)
            except Exception:
                logger.exception(
                    "Stream callback failed for %s; continuing agent run",
                    session_key,
                )

        async def _checkpoint_run_messages(new_messages: list[AgentMessage]) -> None:
            nonlocal checkpointed_count
            if ephemeral or len(new_messages) <= checkpointed_count:
                return
            pending = new_messages[checkpointed_count:]
            # Mark in-memory messages as accounted for before the disk write.
            # A later checkpoint/final save will retry the complete session if
            # persistence itself fails, without appending duplicates.
            self._append_persistable_messages(session, pending)
            checkpointed_count = len(new_messages)
            try:
                self.session_manager.save(session)
            except Exception:
                logger.exception(
                    "Run checkpoint save failed for %s; continuing agent run",
                    session_key,
                )

        hooks = AgentHooks(
            before_iteration=_before_iteration,
            after_iteration=_after_iteration,
            before_execute_tools=_before_tools,
            # Background runs suppress output, so non-streaming provider calls
            # are both cheaper and safely retryable before any tool execution.
            on_stream=None if background else _emit_stream,
            # Provider reasoning remains available to internal/specialized
            # callers, but it must never share the user-visible answer stream.
            on_reasoning=None,
            on_checkpoint=_checkpoint_run_messages,
        )

        execution_policy = self._execution_policy_for_run(inbound)
        tool_registry = self._tool_registry_for_run(
            inbound,
            messages,
            execution_policy=execution_policy,
        )
        tool_context = ToolContext(
            workspace=self.config.workspace_path,
            channel=inbound.channel,
            session_key=session_key,
            user_id=inbound.user_id,
            request_text=inbound.text,
            managed_run=execution_policy is not None,
            should_stop=lambda: session_key in self._stop_flags,
            stop_event=self._stop_events.get(session_key),
            mutation_scope=self._mutation_scope_for_inbound(
                inbound,
                execution_policy=execution_policy,
            ),
        )
        run_messages = list(messages)
        auto_searched_papers = False
        if paper_context.should_search(tool_registry, inbound, messages):
            await _emit_progress("Searching local paper library")
            auto_searched_papers = await paper_context.append_evidence(
                inbound,
                messages=run_messages,
                tool_registry=tool_registry,
                tool_context=tool_context,
            )

        options = inbound.metadata if inbound.channel == "api" else {}
        limit = self.config.gateway.effective_context_budget
        available = min(int(limit * self.config.gateway.buffer_ratio),
                        limit - (options.get("max_tokens") or 0))
        spec = RunSpec(
            messages=run_messages,
            provider=self.provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=self.config.agents.max_iterations,
            model=options.get("model") or session.metadata.get("model_override"),
            temperature=options.get("temperature", self.config.agents.temperature),
            max_tokens=options.get("max_tokens"),
            token_budget=max(1, available),
            hooks=hooks,
        )

        runner = AgentRunner()
        result = await runner.run(spec)
        if auto_searched_papers:
            result.tools_used = list(dict.fromkeys(["paper_search", *result.tools_used]))
        return result, checkpointed_count

    def _tool_registry_for_run(
        self,
        inbound: InboundMessage,
        messages: list[AgentMessage] | None = None,
        *,
        execution_policy: dict[str, Any] | None = None,
    ) -> ToolRegistry:
        """Return a fresh chat catalog or an explicit internal task view.

        Managed jobs require a verified execution policy to receive tools.
        Heartbeat goal reminders run with an empty registry.
        """
        if execution_policy is not None:
            names = {
                str(name)
                for name in execution_policy.get("tool_names", [])
                if str(name).strip()
            }
            if execution_policy.get("mutation_scope") == "read_only":
                names = {name for name in names
                         if (tool := self.tool_registry.get_tool(name)) and tool.read_only}
            return self.tool_registry.scoped(
                names, managed=True, bindings=execution_policy.get("tool_bindings"),
            )
        metadata = inbound.metadata
        if (
            self._is_ephemeral(inbound)
            or metadata.get("background_execution_id")
            or metadata.get("watcher_task_id")
            or metadata.get("watcher_report_type")
            or metadata.get("deepresearch_run_id")
            or (metadata.get("is_heartbeat") and metadata.get("goal_nudge"))
        ):
            return self.tool_registry.scoped(set())
        return chat_tools(self.tool_registry)

    def _execution_policy_for_run(
        self,
        inbound: InboundMessage,
    ) -> dict[str, Any] | None:
        provider = self._callbacks.get("execution_policy")
        if not callable(provider):
            return None
        try:
            policy = provider(inbound)
        except Exception:
            logger.exception("Background execution policy lookup failed")
            return None
        if not isinstance(policy, dict):
            return None
        mutation_scope = str(policy.get("mutation_scope", ""))
        tool_names = policy.get("tool_names")
        bindings = policy.get("tool_bindings", {})
        if not isinstance(bindings, dict) or any(
            not isinstance(key, str) or not isinstance(value, str) or not value.strip()
            for key, value in bindings.items()
        ):
            logger.error("Rejected invalid background tool bindings")
            return None
        if mutation_scope not in {"read_only", "write"}:
            logger.error("Rejected invalid background mutation scope %r", mutation_scope)
            return None
        if not isinstance(tool_names, (list, tuple, set, frozenset)):
            logger.error("Rejected background execution policy without tool names")
            return None
        return {
            **policy,
            "mutation_scope": mutation_scope,
            "tool_names": [str(name) for name in tool_names if str(name).strip()],
        }

    def _phase_save(
        self,
        session: Any,
        input_messages: list[AgentMessage],
        result: Any,
        *,
        checkpointed_count: int = 0,
        reflection_ref: str | None = None,
    ) -> None:
        """Persist new messages produced during the run.

        Only saves messages that were *added* by the runner (everything
        after the original input list).  Request-only references and instructions
        are excluded from the transcript.
        """
        produced = getattr(result, "new_messages", None)
        if produced is None:
            # Compatibility fallback for custom/older runner results.
            original_count = len(input_messages)
            produced = list(result.messages[original_count:])
        pending = list(produced[checkpointed_count:])
        if pending:
            self._append_persistable_messages(session, pending)
        if reflection_ref:
            self.reflections.enqueue(session, reflection_ref)
        # Always retry the complete atomic save here.  Intermediate checkpoint
        # writes are intentionally best-effort so a transient write issue does
        # not abort model/tool execution.
        self.session_manager.save(session)

    def _append_persistable_messages(
        self,
        session: Any,
        messages: list[AgentMessage],
    ) -> None:
        for msg in messages:
            if (msg.role == MessageRole.SYSTEM or msg.metadata.get("context_reference")
                    or msg.metadata.get("transient")):
                continue
            self.session_manager.append_message(session, msg, auto_save=False)

    async def _phase_respond(
        self,
        inbound: InboundMessage,
        reply: ChannelCallback,
        result: Any,
    ) -> None:
        """Send the final response to the user."""
        if result.stop_reason == StopReason.ERROR:
            text = f"Error: {result.error}"
            msg_type = OutboundMessageType.ERROR
        elif result.stop_reason == StopReason.MAX_ITERATIONS:
            text = result.final_content or "已达到本轮工具调用上限，任务尚未完成。可以继续当前任务。"
            msg_type = OutboundMessageType.ERROR
        elif result.stop_reason == StopReason.LENGTH_TRUNCATED:
            text = (result.final_content or "") + "\n\n模型输出达到长度上限，回答可能不完整。"
            msg_type = OutboundMessageType.TEXT
        elif result.stop_reason == StopReason.STOPPED:
            text = "Stopped."
            msg_type = OutboundMessageType.SYSTEM
        else:
            text = result.final_content or "(no response)"
            msg_type = OutboundMessageType.TEXT

        produced = getattr(result, "new_messages", None) or []
        citations = (produced[-1].metadata.get("citations") if msg_type == OutboundMessageType.TEXT
                     and produced and produced[-1].role == MessageRole.ASSISTANT else None)
        await reply(
            OutboundMessage.from_inbound(
                inbound,
                text,
                message_type=msg_type,
                metadata={"citations": citations} if citations else {},
            )
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _mutation_scope_for_inbound(
        inbound: InboundMessage,
        *,
        execution_policy: dict[str, Any] | None = None,
    ) -> str:
        """Use the explicit execution policy for managed tasks and goal reminders."""
        if execution_policy is not None:
            return str(execution_policy["mutation_scope"])
        if (AgentLoop._is_ephemeral(inbound)
                or (inbound.metadata.get("is_heartbeat") and inbound.metadata.get("goal_nudge"))):
            return "read_only"
        return "unrestricted"

    def _get_lock(self, session_key: str) -> asyncio.Lock:
        if session_key not in self._locks:
            self._locks[session_key] = asyncio.Lock()
        return self._locks[session_key]

    def _create_ephemeral_session(self, session_key: str, channel: str) -> Session:
        session = Session(session_key=session_key, channel=channel)
        for key, value in self.session_manager.default_metadata.items():
            session.metadata.setdefault(key, value)
        session.metadata["_ephemeral"] = True
        return session

    @staticmethod
    def _is_ephemeral(inbound: InboundMessage) -> bool:
        return bool(
            inbound.metadata.get("ephemeral_session")
            or inbound.metadata.get("background_run")
        )

    @staticmethod
    def _suppress_output(inbound: InboundMessage) -> bool:
        return bool(
            inbound.metadata.get("suppress_response")
            or inbound.metadata.get("background_run")
        )

    @staticmethod
    def _suppress_background_callbacks(inbound: InboundMessage) -> bool:
        return bool(
            inbound.metadata.get("suppress_stream")
            or inbound.metadata.get("suppress_progress")
            or inbound.metadata.get("background_run")
        )

    def _should_sediment_conversation(
        self,
        inbound: InboundMessage,
        result: Any,
    ) -> bool:
        if self.conversation_memory_sedimenter is None:
            return False
        if result.stop_reason != StopReason.COMPLETED:
            return False
        metadata = inbound.metadata or {}
        if (
            metadata.get("background_run")
            or metadata.get("suppress_response")
            or metadata.get("watcher_task_id")
            or metadata.get("watcher_report_type")
            or metadata.get("deepresearch_run_id")
        ):
            return False
        return not inbound.channel.startswith("deepresearch")

    def _set_status(self, session_key: str, status: str) -> None:
        self._status.setdefault(session_key, {})
        self._status[session_key]["status"] = status

    def _set_phase(self, session_key: str, phase: str) -> None:
        self._status.setdefault(session_key, {})
        self._status[session_key]["current_phase"] = phase
        logger.debug("Session %s phase → %s", session_key, phase)

    def _build_command_context(
        self, inbound: InboundMessage, session: Any | None
    ) -> CommandContext:
        return CommandContext(
            inbound=inbound,
            session=session,
            session_key=inbound.derive_session_key(),
            channel=inbound.channel,
            agent_loop=self,
            gateway=self.gateway,
        )
