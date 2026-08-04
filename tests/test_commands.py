"""Tests for ggbot.core.commands"""

from __future__ import annotations

import asyncio

import pytest

from ggbot.bus.events import InboundMessage, OutboundMessageType
from ggbot.command.router import CommandContext, CommandRouter, build_default_router


@pytest.fixture
def router() -> CommandRouter:
    return build_default_router()


@pytest.fixture
def base_ctx() -> CommandContext:
    from ggbot.session.session import Session
    return CommandContext(
        inbound=InboundMessage(text="/test", channel="cli", chat_id="t1"),
        session=Session(session_key="cli:t1", channel="cli"),
    )


class TestParsing:
    def test_parse_command(self):
        assert CommandRouter.parse("/stop") == ("stop", [], "/stop")
        assert CommandRouter.parse("/goal learn python") == (
            "goal",
            ["learn", "python"],
            "/goal learn python",
        )

    def test_parse_not_command(self):
        assert CommandRouter.parse("hello") is None
        assert CommandRouter.parse("") is None

    def test_parse_strips_leading_space(self):
        assert CommandRouter.parse("  /status  ") == ("status", [], "/status")


class TestMatching:
    def test_priority_match(self, router: CommandRouter):
        assert router.is_priority("/stop")
        assert router.is_priority("/restart")
        assert router.is_priority("/pairing")
        assert not router.is_priority("/status")
        assert not router.is_priority("/new")

    def test_exact_match(self, router: CommandRouter):
        m = router.match("/status")
        assert m is not None
        assert m[3] == "exact"

    def test_prefix_match(self, router: CommandRouter):
        m = router.match("/history 5")
        assert m is not None
        assert m[0] == "history"
        assert m[1] == ["5"]
        assert m[3] == "prefix"

    def test_no_match(self, router: CommandRouter):
        assert router.match("/foobar") is None
        assert router.match("hello") is None


class TestCommandExecution:
    @pytest.mark.asyncio
    async def test_help_command(self, router: CommandRouter, base_ctx: CommandContext):
        match = router.match("/help")
        result = await router.execute(match, base_ctx)
        assert result.message_type == OutboundMessageType.SYSTEM
        assert "/new" in result.text
        assert "/stop" in result.text

    @pytest.mark.asyncio
    async def test_status_command(self, router: CommandRouter, base_ctx: CommandContext):
        match = router.match("/status")
        result = await router.execute(match, base_ctx)
        assert "Session:" in result.text
        assert "Version:" in result.text

    @pytest.mark.asyncio
    async def test_model_command_no_args(self, router: CommandRouter, base_ctx: CommandContext):
        match = router.match("/model")
        result = await router.execute(match, base_ctx)
        assert "Current model:" in result.text

    @pytest.mark.asyncio
    async def test_model_command_with_preset(self, router: CommandRouter, base_ctx: CommandContext):
        match = router.match("/model gpt-4")
        result = await router.execute(match, base_ctx)
        assert "gpt-4" in result.text

    @pytest.mark.asyncio
    async def test_history_command(self, router: CommandRouter, base_ctx: CommandContext):
        # With session (base_ctx now has one) → returns message list
        match = router.match("/history")
        result = await router.execute(match, base_ctx)
        assert "Last" in result.text

    @pytest.mark.asyncio
    async def test_stop_command(self, router: CommandRouter, base_ctx: CommandContext):
        match = router.match("/stop")
        result = await router.execute(match, base_ctx)
        assert "stop requested" in result.text.lower()

    @pytest.mark.asyncio
    async def test_new_command(self, router: CommandRouter, base_ctx: CommandContext):
        match = router.match("/new")
        result = await router.execute(match, base_ctx)
        assert "New session" in result.text

    @pytest.mark.asyncio
    async def test_goal_command_set(self, router: CommandRouter, base_ctx: CommandContext):
        match = router.match("/goal learn rust")
        result = await router.execute(match, base_ctx)
        assert "Goal set: learn rust" in result.text
        assert base_ctx.session.metadata.get("active_goal") == "learn rust"

    @pytest.mark.asyncio
    async def test_goal_command_get(self, router: CommandRouter, base_ctx: CommandContext):
        from ggbot.session.goal import GoalManager
        GoalManager.set_goal(base_ctx.session, "Existing goal")
        match = router.match("/goal")
        result = await router.execute(match, base_ctx)
        assert "Active goal: Existing goal" in result.text

    @pytest.mark.asyncio
    async def test_goal_command_complete(self, router: CommandRouter, base_ctx: CommandContext):
        from ggbot.session.goal import GoalManager
        GoalManager.set_goal(base_ctx.session, "Test goal")
        match = router.match("/goal complete")
        result = await router.execute(match, base_ctx)
        assert "complete" in result.text.lower()

    @pytest.mark.asyncio
    async def test_dream_command_no_session(self, router: CommandRouter, base_ctx: CommandContext):
        match = router.match("/dream")
        result = await router.execute(match, base_ctx)
        assert "Dream unavailable" in result.text

    def test_dream_command_forces_consolidation(
        self,
        router: CommandRouter,
        base_ctx: CommandContext,
    ):
        class RecordingConsolidator:
            def __init__(self) -> None:
                self.calls = []

            async def consolidate_if_needed(self, session, **kwargs):
                self.calls.append((session, kwargs))
                return True

        class FakeLoop:
            def __init__(self) -> None:
                self.consolidator = RecordingConsolidator()

        async def run():
            loop = FakeLoop()
            base_ctx.agent_loop = loop
            match = router.match("/dream")
            result = await router.execute(match, base_ctx)
            return loop, result

        loop, result = asyncio.run(run())

        assert loop.consolidator.calls == [(base_ctx.session, {"force": True})]
        assert "Dream completed" in result.text

    @pytest.mark.asyncio
    async def test_unknown_command(self, router: CommandRouter, base_ctx: CommandContext):
        # Unknown commands don't match at all — no execute needed
        assert router.match("/xyz") is None


class TestCommandContext:
    def test_context_fields(self):
        inbound = InboundMessage(text="/test", channel="cli", chat_id="c1")
        ctx = CommandContext(
            inbound=inbound,
            session_key="cli:c1",
            channel="cli",
            args=["a", "b"],
            raw="/test a b",
        )
        assert ctx.session_key == "cli:c1"
        assert ctx.args == ["a", "b"]
        assert ctx.raw == "/test a b"
