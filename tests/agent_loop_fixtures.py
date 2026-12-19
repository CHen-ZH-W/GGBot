"""Agent loop fixtures and deterministic tools for turn tests."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ggbot.agent.context import ContextBuilder
from ggbot.agent.loop import AgentLoop
from ggbot.bus.events import ChatResponse, OutboundMessage
from ggbot.config import GGBotConfig
from ggbot.memory.consolidator import Consolidator
from ggbot.providers.base import LLMProvider
from ggbot.session.manager import SessionManager
from ggbot.session.store import MemoryStore
from ggbot.tools.base import Tool
from ggbot.tools.registry import ToolRegistry


class MockProvider(LLMProvider):
    """Returns fixed responses."""

    def __init__(self, responses: list[ChatResponse] | None = None) -> None:
        self.responses = responses or []
        self.call_index = 0
        self.calls: list[list[Any]] = []
        self.tool_schemas: list[list[str]] = []

    @property
    def name(self) -> str:
        return "mock"

    async def chat(self, messages, tools=None, model=None, temperature=0.7, max_tokens=None, on_delta=None):
        self.calls.append(list(messages))
        self.tool_schemas.append([tool["name"] for tool in (tools or [])])
        if self.call_index >= len(self.responses):
            return ChatResponse(content="default", finish_reason="stop")
        resp = self.responses[self.call_index]
        self.call_index += 1
        return resp


class EchoTool(Tool):
    @property
    def name(self) -> str:
        return "echo"

    @property
    def description(self) -> str:
        return "Echo"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }

    async def execute(self, arguments, ctx):
        from ggbot.bus.events import ToolResult
        return ToolResult(tool_call_id="", name="echo", output=arguments["text"], is_error=False)


@pytest.fixture
def config(tmp_path: Path) -> GGBotConfig:
    cfg = GGBotConfig()
    cfg.tools.workspace = str(tmp_path / "ws")
    return cfg


@pytest.fixture
def agent_loop(config: GGBotConfig) -> AgentLoop:
    store = MemoryStore(config.workspace_path)
    session_manager = SessionManager(store)
    context_builder = ContextBuilder(config)
    provider = MockProvider()
    tool_registry = ToolRegistry(config.tools)
    tool_registry.register(EchoTool())
    consolidator = Consolidator(provider=provider, store=store, context_budget=200000, keep_recent_tokens=20000)

    loop = AgentLoop(
        config=config,
        session_manager=session_manager,
        context_builder=context_builder,
        provider=provider,
        tool_registry=tool_registry,
        consolidator=consolidator,
    )
    return loop


@pytest.fixture
def collected() -> list[OutboundMessage]:
    return []


@pytest.fixture
def reply(collected: list) -> Any:
    async def _reply(msg: OutboundMessage) -> None:
        collected.append(msg)
    return _reply


class DelayProvider(LLMProvider):
    """Provider with a small delay to test concurrency."""

    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay

    @property
    def name(self) -> str:
        return "delay"

    async def chat(self, messages, **kwargs):
        await asyncio.sleep(self.delay)
        return ChatResponse(content="delayed", finish_reason="stop")
