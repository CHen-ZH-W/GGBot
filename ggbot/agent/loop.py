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
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from ggbot.agent.context import ContextBuilder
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
from ggbot.providers.base import LLMProvider
from ggbot.session.goal import GoalManager
from ggbot.session.manager import SessionManager
from ggbot.session.session import Session
from ggbot.tools.base import ToolContext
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
        self.gateway = gateway
        self.command_router = build_default_router()

        self._locks: dict[str, asyncio.Lock] = {}
        self._stop_flags: set[str] = set()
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
    ) -> None:
        """Register optional observability callbacks (merges with existing)."""
        if on_stream is not None:
            self._callbacks["on_stream"] = on_stream
        if on_progress is not None:
            self._callbacks["on_progress"] = on_progress
        if on_retry_wait is not None:
            self._callbacks["on_retry_wait"] = on_retry_wait

    def request_stop(self, session_key: str) -> None:
        """Request cooperative cancellation of the current run."""
        self._stop_flags.add(session_key)
        logger.info("Stop requested for session %s", session_key)

    def get_session_status(self, session_key: str) -> dict[str, Any]:
        """Return runtime status for a session."""
        return self._status.get(session_key, {"status": "IDLE"})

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
            try:
                await self._execute_phases(inbound, reply)
            except StopRequested:
                self._stop_flags.discard(session_key)
                if not self._suppress_output(inbound):
                    await reply(
                        OutboundMessage.from_inbound(
                            inbound,
                            "Stopped by user request.",
                            message_type=OutboundMessageType.SYSTEM,
                        )
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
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
                self._set_status(session_key, "IDLE")

    # ------------------------------------------------------------------
    # State machine
    # ------------------------------------------------------------------

    async def _execute_phases(
        self,
        inbound: InboundMessage,
        reply: ChannelCallback,
    ) -> None:
        session_key = inbound.derive_session_key()
        ephemeral = self._is_ephemeral(inbound)

        # ---- RESTORE ----
        self._set_phase(session_key, "RESTORE")
        if ephemeral:
            session = self._create_ephemeral_session(session_key, inbound.channel)
        else:
            session = self.session_manager.create_or_load(
                session_key, channel=inbound.channel
            )

        # ---- COMPACT ----
        self._set_phase(session_key, "COMPACT")
        if self.consolidator is not None and not ephemeral:
            await self.consolidator.consolidate_if_needed(session)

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
        result = await self._phase_run(inbound, session, messages, reply)

        # ---- SAVE ----
        self._set_phase(session_key, "SAVE")
        if not ephemeral:
            self._phase_save(session, messages, result)

        # ---- RESPOND ----
        self._set_phase(session_key, "RESPOND")
        if not self._suppress_output(inbound):
            await self._phase_respond(inbound, reply, result)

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
        history = self.session_manager.get_history(session) if include_history else []
        active_goal = GoalManager.format_goal_block(session) if include_history else None
        messages = self.context_builder.build(
            inbound,
            history,
            session_summary=session.metadata.get("session_summary") if include_history else None,
            long_term_memory=session.metadata.get("long_term_memory") if include_history else None,
            skills_summary=session.metadata.get("skills_summary"),
            active_goal=active_goal,
        )

        # The last message is the current user input added by ContextBuilder
        user_msg = messages[-1]
        # Checkpoint: persist the user message immediately so it is never lost
        if persist_checkpoint:
            self.session_manager.append_message(session, user_msg)

        return messages, user_msg

    async def _phase_run(
        self,
        inbound: InboundMessage,
        session: Any,
        messages: list[AgentMessage],
        reply: ChannelCallback,
    ) -> Any:
        """Execute the agent runner."""
        session_key = inbound.derive_session_key()
        background = self._suppress_background_callbacks(inbound)

        # Build hooks with cooperative stop + progress callbacks
        async def _before_iteration(i: int, msgs: list[AgentMessage]) -> None:
            if session_key in self._stop_flags:
                raise StopRequested()

        async def _after_iteration(i: int, response: Any) -> None:
            if self._callbacks.get("on_progress") and not background:
                await self._callbacks["on_progress"](
                    f"Iteration {i + 1} complete", session_key
                )

        async def _before_tools(tool_calls: list[Any]) -> None:
            if self._callbacks.get("on_progress") and not background:
                names = ", ".join(tc.name for tc in tool_calls)
                await self._callbacks["on_progress"](f"Executing tools: {names}", session_key)

        stream_cb = self._callbacks.get("on_stream")
        stream_cb_accepts_session = False
        if stream_cb is not None:
            import inspect

            stream_cb_accepts_session = len(inspect.signature(stream_cb).parameters) >= 2

        async def _emit_stream(text: str) -> None:
            if stream_cb is None:
                return
            if background:
                return
            if stream_cb_accepts_session:
                await stream_cb(text, session_key)
            else:
                await stream_cb(text)

        hooks = AgentHooks(
            before_iteration=_before_iteration,
            after_iteration=_after_iteration,
            before_execute_tools=_before_tools,
            on_stream=_emit_stream,
            on_reasoning=_emit_stream,
        )

        spec = RunSpec(
            messages=list(messages),  # copy
            provider=self.provider,
            tool_registry=self.tool_registry,
            tool_context=ToolContext(
                workspace=self.config.workspace_path,
                channel=inbound.channel,
                session_key=session_key,
                user_id=inbound.user_id,
            ),
            max_iterations=self.config.agents.max_iterations,
            temperature=self.config.agents.temperature,
            hooks=hooks,
        )

        runner = AgentRunner()
        result = await runner.run(spec)
        return result

    def _phase_save(
        self,
        session: Any,
        input_messages: list[AgentMessage],
        result: Any,
    ) -> None:
        """Persist new messages produced during the run.

        Only saves messages that were *added* by the runner (everything
        after the original input list).  Strips Runtime Context from
        any system messages before persisting.
        """
        original_count = len(input_messages)
        new_messages: list[AgentMessage] = []
        for msg in result.messages[original_count:]:
            # Strip runtime context from system messages before saving
            if msg.role == MessageRole.SYSTEM and "<runtime_context" in msg.content:
                cleaned = self._strip_runtime_context(msg.content)
                msg = AgentMessage(
                    role=msg.role,
                    content=cleaned,
                    tool_calls=list(msg.tool_calls),
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    attachments=list(msg.attachments),
                    timestamp=msg.timestamp,
                )
            new_messages.append(msg)

        for msg in new_messages:
            self.session_manager.append_message(session, msg, auto_save=False)
        self.session_manager.save(session)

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
            text = result.final_content or ""
            msg_type = OutboundMessageType.TEXT
        elif result.stop_reason == StopReason.LENGTH_TRUNCATED:
            text = result.final_content or ""
            msg_type = OutboundMessageType.TEXT
        elif result.stop_reason == StopReason.STOPPED:
            text = "Stopped."
            msg_type = OutboundMessageType.SYSTEM
        else:
            text = result.final_content or "(no response)"
            msg_type = OutboundMessageType.TEXT

        await reply(
            OutboundMessage.from_inbound(
                inbound,
                text,
                message_type=msg_type,
            )
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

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

    @staticmethod
    def _strip_runtime_context(content: str) -> str:
        """Remove the runtime_context block from a system prompt before saving."""
        import re

        # Remove everything from <runtime_context ...> to </runtime_context>
        cleaned = re.sub(
            r"<runtime_context[^>]*>[\s\S]*?</runtime_context>",
            "",
            content,
        )
        # Clean up extra blank lines
        lines = [line for line in cleaned.splitlines() if line.strip()]
        return "\n".join(lines)
