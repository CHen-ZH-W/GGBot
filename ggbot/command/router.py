"""Command router — parses and executes slash commands.

Commands are messages starting with ``/`` that bypass the normal agent
loop and trigger immediate actions.

Three priority classes:
- **priority**: executed *before* the session lock is acquired
  (e.g. ``/stop``, ``/restart``).
- **exact**: executed inside the normal loop after lock acquisition
  (e.g. ``/status``, ``/model``).
- **prefix**: matched by prefix inside the normal loop
  (e.g. ``/history 5`` matches ``history``).
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ggbot.bus.events import (
    InboundMessage,
    OutboundMessage,
    OutboundMessageType,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

CommandHandler = Callable[["CommandContext"], Awaitable[OutboundMessage]]


# ---------------------------------------------------------------------------
# CommandContext
# ---------------------------------------------------------------------------


@dataclass
class CommandContext:
    """Everything a command handler needs to interact with the system."""

    inbound: InboundMessage
    session: Any | None = None
    session_key: str = ""
    channel: str = ""
    args: list[str] = field(default_factory=list)
    raw: str = ""
    agent_loop: Any | None = None
    gateway: Any | None = None


# ---------------------------------------------------------------------------
# CommandRouter
# ---------------------------------------------------------------------------


class CommandRouter:
    """Parses ``/command`` strings and dispatches to handlers.

    Handlers are organised into three buckets:
    *priority*, *exact*, and *prefix*.
    """

    def __init__(self) -> None:
        self._priority: dict[str, CommandHandler] = {}
        self._exact: dict[str, CommandHandler] = {}
        self._prefix: dict[str, CommandHandler] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_priority(self, name: str, handler: CommandHandler) -> None:
        self._priority[name] = handler

    def register_exact(self, name: str, handler: CommandHandler) -> None:
        self._exact[name] = handler

    def register_prefix(self, prefix: str, handler: CommandHandler) -> None:
        self._prefix[prefix] = handler

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    @staticmethod
    def parse(text: str) -> tuple[str, list[str], str] | None:
        """Parse a ``/name arg1 arg2`` string.

        Returns ``(name, args, raw)`` or *None* if not a command.
        """
        stripped = text.strip()
        if not stripped.startswith("/"):
            return None
        parts = stripped[1:].split()
        if not parts:
            return None
        return parts[0].lower(), parts[1:], stripped

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------

    def is_priority(self, text: str) -> bool:
        parsed = self.parse(text)
        return parsed is not None and parsed[0] in self._priority

    def match(self, text: str) -> tuple[str, list[str], str, str] | None:
        """Find the best handler for *text*.

        Returns ``(handler_name, args, raw, kind)`` where *kind* is one of
        ``priority``, ``exact``, ``prefix``, or *None* if no match.
        """
        parsed = self.parse(text)
        if parsed is None:
            return None
        name, args, raw = parsed

        if name in self._priority:
            return name, args, raw, "priority"
        if name in self._exact:
            return name, args, raw, "exact"
        # Prefix match — longest prefix wins
        for prefix in sorted(self._prefix, key=len, reverse=True):
            if name == prefix or name.startswith(prefix + "_"):
                return prefix, args, raw, "prefix"
        return None

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def execute(
        self,
        match: tuple[str, list[str], str, str],
        ctx: CommandContext,
    ) -> OutboundMessage:
        """Execute a matched command."""
        name, args, raw, kind = match
        handler = (
            self._priority.get(name)
            or self._exact.get(name)
            or self._prefix.get(name)
        )
        if handler is None:
            available = ", ".join(
                f"/{n}" for n in sorted(
                    set(self._priority) | set(self._exact) | set(self._prefix)
                )
            )
            return OutboundMessage.from_inbound(
                ctx.inbound,
                f"Unknown command '/{name}'. Available: {available}",
                message_type=OutboundMessageType.ERROR,
            )

        ctx.args = args
        ctx.raw = raw
        try:
            return await handler(ctx)
        except Exception as exc:
            logger.exception("Command /%s failed", name)
            return OutboundMessage.from_inbound(
                ctx.inbound,
                f"Command error: {exc}",
                message_type=OutboundMessageType.ERROR,
            )


# ---------------------------------------------------------------------------
# Default handlers — return OutboundMessage directly
# ---------------------------------------------------------------------------


async def _cmd_stop(ctx: CommandContext) -> OutboundMessage:
    session_key = ctx.session_key or ctx.inbound.derive_session_key()
    loop = ctx.agent_loop
    if loop is not None:
        loop.request_stop(session_key)
        return OutboundMessage.from_inbound(
            ctx.inbound,
            f"Session {session_key} stop requested.",
            message_type=OutboundMessageType.SYSTEM,
        )
    return OutboundMessage.from_inbound(
        ctx.inbound,
        "Stop requested (no active loop).",
        message_type=OutboundMessageType.SYSTEM,
    )


async def _cmd_restart(ctx: CommandContext) -> OutboundMessage:
    return OutboundMessage.from_inbound(
        ctx.inbound,
        "Process restarts are managed outside chat. Use /new to reset this session.",
        message_type=OutboundMessageType.ERROR,
    )


async def _cmd_pairing(ctx: CommandContext) -> OutboundMessage:
    gateway = ctx.gateway
    if gateway is None:
        return OutboundMessage.from_inbound(
            ctx.inbound,
            "Gateway not available.",
            message_type=OutboundMessageType.ERROR,
        )

    args = ctx.args
    if not args or args[0] == "list":
        pending = gateway.list_pending_pairing()
        if not pending:
            return OutboundMessage.from_inbound(
                ctx.inbound,
                "No pending pairing requests.",
                message_type=OutboundMessageType.SYSTEM,
            )
        lines = ["Pending pairing requests:"]
        for req in pending:
            lines.append(
                f"  • {req['channel']}: {req['sender_id']} "
                f"(requested at {req['requested_at']:.0f})"
            )
        return OutboundMessage.from_inbound(
            ctx.inbound,
            "\n".join(lines),
            message_type=OutboundMessageType.SYSTEM,
        )

    if args[0] == "approve" and len(args) >= 3:
        ch, sender = args[1], args[2]
        gateway.authorize(ch, sender)
        return OutboundMessage.from_inbound(
            ctx.inbound,
            f"Approved {sender} on {ch}.",
            message_type=OutboundMessageType.SYSTEM,
        )

    if args[0] == "revoke" and len(args) >= 3:
        ch, sender = args[1], args[2]
        gateway.revoke(ch, sender)
        return OutboundMessage.from_inbound(
            ctx.inbound,
            f"Revoked {sender} on {ch}.",
            message_type=OutboundMessageType.SYSTEM,
        )

    if args[0] == "authorized":
        auth = gateway.list_authorized()
        if not auth:
            return OutboundMessage.from_inbound(
                ctx.inbound,
                "No authorized senders.",
                message_type=OutboundMessageType.SYSTEM,
            )
        lines = ["Authorized senders:"]
        for ch, senders in auth.items():
            for s in senders:
                lines.append(f"  • {ch}: {s}")
        return OutboundMessage.from_inbound(
            ctx.inbound,
            "\n".join(lines),
            message_type=OutboundMessageType.SYSTEM,
        )

    return OutboundMessage.from_inbound(
        ctx.inbound,
        "Usage: /pairing [list|authorized|approve <channel> <sender>|revoke <channel> <sender>]",
        message_type=OutboundMessageType.SYSTEM,
    )


async def _cmd_new(ctx: CommandContext) -> OutboundMessage:
    key = ctx.session_key or ctx.inbound.derive_session_key()
    session = ctx.session
    loop = ctx.agent_loop
    if session is not None and loop is not None:
        if session.messages:
            loop.session_manager.store.archive_raw(session, suffix="before_new")
        loop.reflections.cancel(key)
        session.messages.clear()
        for key_name in ("history_checkpoint", "session_summary", "research_memory_last_turn_ref",
                      "pending_reflections", "active_goal", "completed_goals", "goal_checklist",
                      "long_term_memory", "skills_summary", "model_override"):
            session.metadata.pop(key_name, None)
        loop.session_manager.save(session)

    return OutboundMessage.from_inbound(
        ctx.inbound,
        f"New session started in {key}. Use /status to check the current session.",
        message_type=OutboundMessageType.SYSTEM,
        metadata={"model_override": "default"},
    )


async def _cmd_status(ctx: CommandContext) -> OutboundMessage:
    session_key = ctx.session_key or ctx.inbound.derive_session_key()
    session = ctx.session
    loop = ctx.agent_loop

    lines: list[str] = [f"Session: {session_key}"]
    if session:
        lines.append(f"  Messages: {len(session.messages)}")
        lines.append(f"  Goal: {session.metadata.get('active_goal', '(none)')}")
    if loop is not None:
        status = loop.get_session_status(session_key)
        lines.append(f"  Status: {status.get('status', 'unknown')}")
        if status.get("current_phase"):
            lines.append(f"  Phase: {status.get('current_phase')}")

    # Version / model info
    lines.append("  Version: ggbot 0.1.0")
    if loop is not None and loop.provider:
        lines.append(f"  Model: {_session_model(ctx)}")

    return OutboundMessage.from_inbound(
        ctx.inbound,
        "\n".join(lines),
        message_type=OutboundMessageType.SYSTEM,
    )


def _session_model(ctx: CommandContext) -> str:
    if ctx.session and (override := ctx.session.metadata.get("model_override")):
        return override
    config = getattr(ctx.agent_loop, "config", None)
    if config is not None and config.providers:
        return config.default_provider.model
    return getattr(getattr(ctx.agent_loop, "provider", None), "name", "unknown")


async def _cmd_model(ctx: CommandContext) -> OutboundMessage:
    config = getattr(ctx.agent_loop, "config", None)
    provider = config.default_provider if config else None
    if ctx.args:
        if len(ctx.args) != 1 or ctx.session is None:
            return OutboundMessage.from_inbound(
                ctx.inbound, "Use /model followed by a model ID or default.",
                message_type=OutboundMessageType.ERROR,
            )
        if ctx.args[0] == "default":
            ctx.session.metadata.pop("model_override", None)
        else:
            ctx.session.metadata["model_override"] = (
                provider.model_id(ctx.args[0]) if provider else ctx.args[0]
            )
    choices = f"\nAvailable: {', '.join(provider.model_ids)}" if provider else ""
    return OutboundMessage.from_inbound(
        ctx.inbound,
        f"Current model: {_session_model(ctx)}{choices}\nUse /model default to restore the configured model.",
        message_type=OutboundMessageType.SYSTEM,
        metadata={"model_override": ctx.session.metadata.get("model_override", "default")
                  if ctx.session else "default"},
    )


async def _cmd_history(ctx: CommandContext) -> OutboundMessage:
    session = ctx.session
    if session is None:
        return OutboundMessage.from_inbound(
            ctx.inbound,
            "No active session.",
            message_type=OutboundMessageType.ERROR,
        )
    limit = 10
    if ctx.args:
        try:
            limit = max(1, min(int(ctx.args[0]), 50))
        except ValueError:
            pass

    msgs = session.messages[-limit:]
    lines: list[str] = [f"Last {len(msgs)} messages:"]
    for i, m in enumerate(msgs, 1):
        preview = m.content[:60].replace("\n", " ")
        if len(m.content) > 60:
            preview += "..."
        lines.append(f"  {i}. [{m.role.value}] {preview}")
    return OutboundMessage.from_inbound(
        ctx.inbound,
        "\n".join(lines),
        message_type=OutboundMessageType.SYSTEM,
    )


async def _cmd_goal(ctx: CommandContext) -> OutboundMessage:
    from ggbot.session.goal import GoalManager

    session = ctx.session
    if session is None:
        return OutboundMessage.from_inbound(
            ctx.inbound,
            "No active session.",
            message_type=OutboundMessageType.ERROR,
        )

    if not ctx.args:
        goal = GoalManager.get_goal(session)
        if goal is None:
            return OutboundMessage.from_inbound(
                ctx.inbound,
                "No active goal. Use `/goal <text>` to set one.",
                message_type=OutboundMessageType.SYSTEM,
            )
        checklist = GoalManager.get_checklist(session)
        lines = [f"Active goal: {goal}"]
        if checklist:
            lines.append("Checklist:")
            for item in checklist:
                lines.append(f"  - {item}")
        else:
            lines.append("Tip: Break the goal into sub-tasks using the checklist.")
        return OutboundMessage.from_inbound(
            ctx.inbound,
            "\n".join(lines),
            message_type=OutboundMessageType.SYSTEM,
        )

    # Check for "complete" subcommand
    if ctx.args[0] == "complete":
        if GoalManager.complete_goal(session):
            return OutboundMessage.from_inbound(
                ctx.inbound,
                "Goal marked as complete! 🎉",
                message_type=OutboundMessageType.SYSTEM,
            )
        return OutboundMessage.from_inbound(
            ctx.inbound,
            "No active goal to complete.",
            message_type=OutboundMessageType.ERROR,
        )

    goal_text = " ".join(ctx.args)
    GoalManager.set_goal(session, goal_text)
    return OutboundMessage.from_inbound(
        ctx.inbound,
        f"Goal set: {goal_text}\n"
        f"I will keep this in mind across turns. Use `/goal complete` when done.",
        message_type=OutboundMessageType.SYSTEM,
    )


async def _cmd_dream(ctx: CommandContext) -> OutboundMessage:
    session = ctx.session
    consolidator = ctx.agent_loop.consolidator if ctx.agent_loop else None
    if session is None or consolidator is None:
        return OutboundMessage.from_inbound(
            ctx.inbound,
            "Dream unavailable (no session or consolidator).",
            message_type=OutboundMessageType.ERROR,
        )
    consolidated = await consolidator.consolidate_if_needed(session, force=True)
    if not consolidated:
        return OutboundMessage.from_inbound(
            ctx.inbound,
            "Dream did not change the session. There may be no history to summarize, "
            "or summary generation failed; any attempted raw archive was preserved.",
            message_type=OutboundMessageType.ERROR,
        )
    return OutboundMessage.from_inbound(
        ctx.inbound,
        "🌙 Dream completed — existing history was archived before old messages "
        "were summarized.",
        message_type=OutboundMessageType.SYSTEM,
    )


async def _cmd_help(ctx: CommandContext) -> OutboundMessage:
    lines = [
        "Available commands:",
        "  /new           — start a new session (archive old)",
        "  /stop          — cancel the current run",
        "  /status        — show session & system status",
        "  /model [id]    — show or set this session’s model, use default to reset",
        "  /history [n]   — show last n messages",
        "  /goal <text>   — set long-term goal",
        "  /goal complete — mark goal as done",
        "  /dream         — run memory consolidation",
        "  /pairing       — channel pairing management",
        "  /help          — show this message",
    ]
    return OutboundMessage.from_inbound(
        ctx.inbound,
        "\n".join(lines),
        message_type=OutboundMessageType.SYSTEM,
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_default_router() -> CommandRouter:
    """Return a CommandRouter with the default command set."""
    router = CommandRouter()

    # Priority — run before session lock
    router.register_priority("stop", _cmd_stop)
    router.register_priority("restart", _cmd_restart)
    router.register_priority("pairing", _cmd_pairing)

    # Exact — run inside the loop after lock
    router.register_exact("new", _cmd_new)
    router.register_exact("status", _cmd_status)
    router.register_exact("model", _cmd_model)
    router.register_exact("goal", _cmd_goal)
    router.register_exact("dream", _cmd_dream)
    router.register_exact("help", _cmd_help)

    # Prefix — matched by prefix
    router.register_prefix("history", _cmd_history)

    return router
