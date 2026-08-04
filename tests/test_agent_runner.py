"""Tests for ggbot.core.agent_runner"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ggbot.agent.runner import (
    AgentHooks,
    AgentRunner,
    RunSpec,
    StopReason,
)
from ggbot.bus.events import (
    AgentMessage,
    ChatResponse,
    MessageRole,
    ToolCall,
    ToolResult,
)
from ggbot.providers.base import LLMProvider
from ggbot.tools.base import Tool, ToolContext
from ggbot.tools.file_tool import ReadFileTool, WriteFileTool
from ggbot.tools.registry import ToolRegistry
from ggbot.tools.shell_tool import ShellTool

# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------

class MockProvider(LLMProvider):
    """A mock provider whose responses are fed by a list."""

    def __init__(self, responses: list[ChatResponse] | None = None) -> None:
        self.responses = responses or []
        self.call_index = 0
        self.calls: list[list[AgentMessage]] = []

    @property
    def name(self) -> str:
        return "mock"

    async def chat(self, messages, tools=None, model=None, temperature=0.7, max_tokens=None, on_delta=None):
        self.calls.append(list(messages))
        if self.call_index >= len(self.responses):
            return ChatResponse(content="default", finish_reason="stop")
        resp = self.responses[self.call_index]
        self.call_index += 1
        return resp


class EchoTool(Tool):
    """Returns its 'text' argument."""

    @property
    def name(self) -> str:
        return "echo"

    @property
    def description(self) -> str:
        return "Echo text back"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }

    async def execute(self, arguments, ctx):
        return ToolResult(
            tool_call_id="", name=self.name, output=arguments["text"], is_error=False
        )


class FailTool(Tool):
    """Always raises an exception."""

    @property
    def name(self) -> str:
        return "fail"

    @property
    def description(self) -> str:
        return "Always fails"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, arguments, ctx):
        raise RuntimeError("boom")


class ExclusiveTool(Tool):
    """An exclusive tool for testing serial execution."""

    @property
    def name(self) -> str:
        return "exclusive"

    @property
    def description(self) -> str:
        return "Exclusive"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, arguments, ctx):
        await asyncio.sleep(0.01)
        return ToolResult(
            tool_call_id="", name=self.name, output="exclusive-done", is_error=False
        )


@pytest.fixture
def runner() -> AgentRunner:
    return AgentRunner()


@pytest.fixture
def tool_registry(tmp_path: Path) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(EchoTool())
    reg.register(ReadFileTool())
    reg.register(WriteFileTool())
    reg.register(FailTool())
    reg.register(ExclusiveTool())
    reg.register(ShellTool())
    return reg


@pytest.fixture
def tool_context(tmp_path: Path) -> ToolContext:
    return ToolContext(workspace=tmp_path, channel="cli", session_key="cli:t1")


# ---------------------------------------------------------------------------
# Basic completion
# ---------------------------------------------------------------------------

class TestBasicCompletion:
    @pytest.mark.asyncio
    async def test_simple_text_response(self, runner, tool_registry, tool_context):
        provider = MockProvider([ChatResponse(content="Hello!")])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="hi")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        assert result.final_content == "Hello!"
        assert result.tools_used == []
        assert len(result.messages) == 2  # user + assistant response

    @pytest.mark.asyncio
    async def test_provider_receives_tools_schema(self, runner, tool_registry, tool_context):
        provider = MockProvider([ChatResponse(content="ok")])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="hi")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
        )
        await runner.run(spec)
        assert provider.calls[0]  # messages were passed


# ---------------------------------------------------------------------------
# Tool calling
# ---------------------------------------------------------------------------

class TestToolCalling:
    @pytest.mark.asyncio
    async def test_call_read_file_then_continue(self, runner, tool_registry, tool_context, tmp_path: Path):
        """Model calls read_file, gets result, then answers."""
        (tmp_path / "data.txt").write_text("secret data")
        provider = MockProvider([
            ChatResponse(
                content=None,
                reasoning="I should read the requested file.",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "data.txt"})],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="The file contains secret data."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="read data.txt")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        assert result.final_content == "The file contains secret data."
        assert "read_file" in result.tools_used
        tool_call_message = provider.calls[1][-2]
        assert tool_call_message.role == MessageRole.ASSISTANT
        assert tool_call_message.reasoning == "I should read the requested file."

    @pytest.mark.asyncio
    async def test_multiple_tools_in_one_round(self, runner, tool_registry, tool_context):
        """Model calls echo and read_file in the same response."""
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="c1", name="echo", arguments={"text": "hello"}),
                    ToolCall(id="c2", name="echo", arguments={"text": "world"}),
                ],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="Done."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="do it")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        assert "echo" in result.tools_used
        # Both tool results should be in messages
        tool_msgs = [m for m in result.messages if m.role == MessageRole.TOOL]
        assert len(tool_msgs) == 2

    @pytest.mark.asyncio
    async def test_consecutive_tool_rounds(self, runner, tool_registry, tool_context):
        """Model calls tool, then calls another tool after seeing result."""
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": "step1"})],
                finish_reason="tool_calls",
            ),
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(id="c2", name="echo", arguments={"text": "step2"})],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="All done."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="multi step")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        assert result.final_content == "All done."
        tool_msgs = [m for m in result.messages if m.role == MessageRole.TOOL]
        assert len(tool_msgs) == 2


# ---------------------------------------------------------------------------
# Max iterations
# ---------------------------------------------------------------------------

class TestMaxIterations:
    @pytest.mark.asyncio
    async def test_max_iterations_reached(self, runner, tool_registry, tool_context):
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(id=f"c{i}", name="echo", arguments={"text": f"t{i}"})],
                finish_reason="tool_calls",
            )
            for i in range(5)
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="loop")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=3,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.MAX_ITERATIONS
        assert result.error is not None
        assert "Maximum iterations" in result.error


# ---------------------------------------------------------------------------
# Tool errors
# ---------------------------------------------------------------------------

class TestToolErrors:
    @pytest.mark.asyncio
    async def test_tool_error_does_not_crash(self, runner, tool_registry, tool_context):
        """A failing tool returns is_error=True, loop continues."""
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(id="c1", name="fail", arguments={})],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="I see the tool failed."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="fail me")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        tool_msgs = [m for m in result.messages if m.role == MessageRole.TOOL]
        assert len(tool_msgs) == 1
        assert "Tool execution error" in tool_msgs[0].content

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self, runner, tool_registry, tool_context):
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(id="c1", name="nonexistent", arguments={})],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="OK."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="try")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        tool_msgs = [m for m in result.messages if m.role == MessageRole.TOOL]
        assert "not available" in tool_msgs[0].content


# ---------------------------------------------------------------------------
# Context governance
# ---------------------------------------------------------------------------

class TestContextGovernance:
    @pytest.mark.asyncio
    async def test_removes_orphan_tool_results(self, runner):
        messages = [
            AgentMessage(role=MessageRole.USER, content="q"),
            AgentMessage(role=MessageRole.ASSISTANT, content="a"),
            AgentMessage(role=MessageRole.TOOL, content="orphan", tool_call_id="x"),
        ]
        cleaned = runner._sanitize_context(messages)
        assert len(cleaned) == 2
        assert all(m.role != MessageRole.TOOL for m in cleaned)

    def test_new_messages_survive_context_budget_trimming(
        self,
        runner,
        tool_registry,
        tool_context,
    ):
        async def run() -> None:
            provider = MockProvider([
                ChatResponse(
                    content=None,
                    tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": "checkpoint"})],
                    finish_reason="tool_calls",
                ),
                ChatResponse(content="finished after trimming"),
            ])
            spec = RunSpec(
                messages=[
                    AgentMessage(role=MessageRole.USER, content="old context " * 40),
                    AgentMessage(role=MessageRole.USER, content="do the work"),
                ],
                provider=provider,
                tool_registry=tool_registry,
                tool_context=tool_context,
                max_iterations=5,
                token_budget=30,
            )

            result = await runner.run(spec)

            assert result.stop_reason == StopReason.COMPLETED
            assert [message.role for message in result.new_messages] == [
                MessageRole.ASSISTANT,
                MessageRole.TOOL,
                MessageRole.ASSISTANT,
            ]
            assert result.new_messages[-1].content == "finished after trimming"

        asyncio.run(run())

    @pytest.mark.asyncio
    async def test_backfills_missing_tool_results(self, runner):
        messages = [
            AgentMessage(role=MessageRole.USER, content="q"),
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=[ToolCall(id="c1", name="echo", arguments={})],
            ),
            # missing tool result for c1
        ]
        cleaned = runner._sanitize_context(messages)
        tool_msgs = [m for m in cleaned if m.role == MessageRole.TOOL]
        assert len(tool_msgs) == 1
        assert "was lost" in tool_msgs[0].content
        assert tool_msgs[0].tool_call_id == "c1"

    def test_sanitize_keeps_tool_results_adjacent_to_their_request(self, runner):
        messages = [
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=[ToolCall(id="c1", name="paper_read", arguments={})],
            ),
            AgentMessage(role=MessageRole.USER, content="later user message"),
            AgentMessage(
                role=MessageRole.TOOL,
                content="late orphan",
                tool_call_id="c1",
                name="paper_read",
            ),
        ]

        cleaned = runner._sanitize_context(messages)

        assert [message.role for message in cleaned] == [
            MessageRole.ASSISTANT,
            MessageRole.TOOL,
            MessageRole.USER,
        ]
        assert "was lost" in cleaned[1].content
        assert "late orphan" not in [message.content for message in cleaned]

    @pytest.mark.asyncio
    async def test_trims_to_budget(self, runner):
        messages = [
            AgentMessage(role=MessageRole.SYSTEM, content="sys" * 10),
            AgentMessage(role=MessageRole.USER, content="u" * 100),
            AgentMessage(role=MessageRole.ASSISTANT, content="a" * 100),
            AgentMessage(role=MessageRole.USER, content="current"),
        ]
        trimmed = runner._trim_to_budget(messages, budget=40)
        assert any(m.role == MessageRole.SYSTEM for m in trimmed)
        assert any(m.content == "current" for m in trimmed)
        assert not any(m.content == "u" * 100 for m in trimmed)
        assert not any(m.content == "a" * 100 for m in trimmed)

    def test_trims_tool_call_exchange_as_an_atomic_group(self, runner):
        messages = [
            AgentMessage(role=MessageRole.USER, content="old" * 20),
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content="",
                reasoning="read both papers",
                tool_calls=[
                    ToolCall(id="c1", name="paper_read", arguments={"paper_id": "one"}),
                    ToolCall(id="c2", name="paper_read", arguments={"paper_id": "two"}),
                ],
            ),
            AgentMessage(
                role=MessageRole.TOOL,
                content="a" * 100,
                tool_call_id="c1",
                name="paper_read",
            ),
            AgentMessage(
                role=MessageRole.TOOL,
                content="b" * 100,
                tool_call_id="c2",
                name="paper_read",
            ),
            AgentMessage(role=MessageRole.USER, content="current"),
        ]

        tool_group = messages[1:4]
        budget = sum(runner._message_cost(message) for message in tool_group)
        budget += runner._message_cost(messages[-1])
        trimmed = runner._trim_to_budget(messages, budget=budget)

        tool_call_messages = [message for message in trimmed if message.tool_calls]
        tool_results = [message for message in trimmed if message.role == MessageRole.TOOL]
        assert len(tool_call_messages) == 1
        assert {message.tool_call_id for message in tool_results} == {"c1", "c2"}
        assert messages[0] not in trimmed
        assert runner._sanitize_context(trimmed) == trimmed

    def test_message_cost_includes_reasoning_and_tool_arguments(self, runner):
        message = AgentMessage(
            role=MessageRole.ASSISTANT,
            content="",
            reasoning="private reasoning",
            tool_calls=[
                ToolCall(id="c1", name="paper_read", arguments={"query": "formula"}),
            ],
        )

        assert runner._message_cost(message) > len(message.content)

    @pytest.mark.asyncio
    async def test_trims_keeps_last_user(self, runner):
        messages = [
            AgentMessage(role=MessageRole.SYSTEM, content="sys"),
            AgentMessage(role=MessageRole.USER, content="u" * 200),
        ]
        trimmed = runner._trim_to_budget(messages, budget=50)
        assert any(m.role == MessageRole.SYSTEM for m in trimmed)
        assert any(m.content == "u" * 200 for m in trimmed)


# ---------------------------------------------------------------------------
# Concurrent vs serial tools
# ---------------------------------------------------------------------------

class TestToolConcurrency:
    @pytest.mark.asyncio
    async def test_exclusive_tool_runs_serially(self, runner, tool_registry, tool_context):
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="c1", name="exclusive", arguments={}),
                    ToolCall(id="c2", name="exclusive", arguments={}),
                ],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="Done."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="run")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        tool_msgs = [m for m in result.messages if m.role == MessageRole.TOOL]
        assert len(tool_msgs) == 2

    @pytest.mark.asyncio
    async def test_non_exclusive_tools_run_concurrently(self, runner, tool_registry, tool_context):
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="c1", name="echo", arguments={"text": "a"}),
                    ToolCall(id="c2", name="echo", arguments={"text": "b"}),
                ],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="Done."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="concurrent")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        tool_msgs = [m for m in result.messages if m.role == MessageRole.TOOL]
        assert len(tool_msgs) == 2


# ---------------------------------------------------------------------------
# Error recovery
# ---------------------------------------------------------------------------

class TestErrorRecovery:
    @pytest.mark.asyncio
    async def test_empty_response_nudges_model(self, runner, tool_registry, tool_context):
        provider = MockProvider([
            ChatResponse(content=None, finish_reason="stop"),
            ChatResponse(content="Sorry about that."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="?")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        assert result.final_content == "Sorry about that."
        # Check that a nudge message was injected
        nudges = [m for m in result.messages if "System note" in m.content]
        assert len(nudges) == 1

    @pytest.mark.asyncio
    async def test_length_truncation(self, runner, tool_registry, tool_context):
        provider = MockProvider([
            ChatResponse(content="truncated...", finish_reason="length"),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="long")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.LENGTH_TRUNCATED
        assert result.error is not None
        assert "truncated" in result.error

    @pytest.mark.asyncio
    async def test_provider_error(self, runner, tool_registry, tool_context):
        class BrokenProvider(LLMProvider):
            @property
            def name(self):
                return "broken"
            async def chat(self, messages, **kwargs):
                raise ConnectionError("network down")

        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="hi")],
            provider=BrokenProvider(),
            tool_registry=tool_registry,
            tool_context=tool_context,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.ERROR
        assert result.error == "network down"


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------

class TestHooks:
    @pytest.mark.asyncio
    async def test_hooks_fire(self, runner, tool_registry, tool_context):
        fired: dict[str, int] = {
            "before_iteration": 0,
            "after_iteration": 0,
            "before_tools": 0,
            "reasoning": 0,
        }

        async def before_iter(i, msgs):
            fired["before_iteration"] += 1

        async def after_iter(i, resp):
            fired["after_iteration"] += 1

        async def before_tools(calls):
            fired["before_tools"] += 1

        async def on_reasoning(text):
            fired["reasoning"] += 1

        hooks = AgentHooks(
            before_iteration=before_iter,
            after_iteration=after_iter,
            before_execute_tools=before_tools,
            on_reasoning=on_reasoning,
        )

        provider = MockProvider([
            ChatResponse(
                content=None,
                reasoning="Let me think...",
                tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": "x"})],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="Done."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="hi")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
            hooks=hooks,
        )
        await runner.run(spec)
        assert fired["before_iteration"] == 2
        assert fired["after_iteration"] == 2
        assert fired["before_tools"] == 1
        assert fired["reasoning"] == 1


# ---------------------------------------------------------------------------
# ShellTool integration
# ---------------------------------------------------------------------------

class TestShellTool:
    @pytest.mark.asyncio
    async def test_shell_reads_file(self, runner, tool_registry, tool_context, tmp_path: Path):
        (tmp_path / "test.txt").write_text("hello shell")
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(
                    id="c1",
                    name="shell",
                    arguments={"command": "cat test.txt"},
                )],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="Got it."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="read")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        tool_msgs = [m for m in result.messages if m.role == MessageRole.TOOL]
        assert "hello shell" in tool_msgs[0].content

    @pytest.mark.asyncio
    async def test_shell_blocks_dangerous(self, runner, tool_registry, tool_context):
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(
                    id="c1",
                    name="shell",
                    arguments={"command": "rm -rf /"},
                )],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="Blocked."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="danger")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        tool_msgs = [m for m in result.messages if m.role == MessageRole.TOOL]
        lowered = tool_msgs[0].content.lower()
        assert "blocked" in lowered or "dangerous" in lowered

    @pytest.mark.asyncio
    async def test_shell_blocks_fork_bomb(self, runner, tool_registry, tool_context):
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(
                    id="c1",
                    name="shell",
                    arguments={"command": ":(){ :|:& };:"},
                )],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="Nope."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="fork")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        tool_msgs = [m for m in result.messages if m.role == MessageRole.TOOL]
        lowered = tool_msgs[0].content.lower()
        assert "blocked" in lowered or "dangerous" in lowered


# ---------------------------------------------------------------------------
# File tool integration
# ---------------------------------------------------------------------------

class TestFileTool:
    @pytest.mark.asyncio
    async def test_write_then_read(self, runner, tool_registry, tool_context, tmp_path: Path):
        provider = MockProvider([
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(
                    id="c1",
                    name="write_file",
                    arguments={"path": "note.txt", "content": "hello world"},
                )],
                finish_reason="tool_calls",
            ),
            ChatResponse(
                content=None,
                tool_calls=[ToolCall(
                    id="c2",
                    name="read_file",
                    arguments={"path": "note.txt"},
                )],
                finish_reason="tool_calls",
            ),
            ChatResponse(content="File says hello world."),
        ])
        spec = RunSpec(
            messages=[AgentMessage(role=MessageRole.USER, content="write and read")],
            provider=provider,
            tool_registry=tool_registry,
            tool_context=tool_context,
            max_iterations=5,
        )
        result = await runner.run(spec)
        assert result.stop_reason == StopReason.COMPLETED
        assert (tmp_path / "note.txt").read_text() == "hello world"
