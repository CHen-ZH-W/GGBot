"""Tests for ggbot.core.subagent"""

from __future__ import annotations

from pathlib import Path

import pytest

from ggbot.agent.subagent import SubagentManager
from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.session.session import Session


class MockProvider:
    @property
    def name(self) -> str:
        return "mock"

    async def chat(self, messages, tools=None, model=None, temperature=0.7, max_tokens=None, on_delta=None):
        return type("ChatResponse", (), {
            "content": "Done",
            "finish_reason": "stop",
            "tool_calls": [],
            "reasoning": None,
            "usage": {},
        })()


class MockSessionManager:
    def __init__(self) -> None:
        self._cache: dict[str, Session] = {}

    def get(self, key: str) -> Session | None:
        return self._cache.get(key)

    def add(self, session: Session) -> None:
        self._cache[session.session_key] = session

    def append_message(self, session: Session, message: AgentMessage, *, auto_save: bool = True) -> None:
        session.messages.append(message)


class MockToolRegistry:
    def get_tool_schemas(self):
        return []

    def validate_and_call(self, name, arguments, context):
        raise RuntimeError("No tools")


class MockAgentLoop:
    def __init__(self) -> None:
        self.provider = MockProvider()
        self.session_manager = MockSessionManager()
        self.tool_registry = MockToolRegistry()
        self.config = type("Config", (), {"workspace_path": Path("/tmp")})()


@pytest.fixture
def mgr() -> SubagentManager:
    return SubagentManager()


@pytest.fixture
def agent_loop() -> MockAgentLoop:
    return MockAgentLoop()


class TestSpawn:
    @pytest.mark.asyncio
    async def test_spawn_and_complete(self, mgr: SubagentManager, agent_loop: MockAgentLoop):
        session = Session(session_key="parent:1")
        agent_loop.session_manager.add(session)

        task_id = mgr.spawn(
            task_description="Summarize file.txt",
            parent_session_key="parent:1",
            agent_loop=agent_loop,
        )
        assert task_id.startswith("sub-")

        # Wait for task to complete
        task = mgr._tasks.get(task_id)
        assert task is not None
        await task

        # Result should be posted as a system message
        assert len(session.messages) == 1
        assert session.messages[0].role == MessageRole.SYSTEM
        assert "Summarize file.txt" in session.messages[0].content
        assert "subagent_result" in session.messages[0].content

    @pytest.mark.asyncio
    async def test_cancel(self, mgr: SubagentManager, agent_loop: MockAgentLoop):
        task_id = mgr.spawn(
            task_description="Long task",
            parent_session_key="parent:1",
            agent_loop=agent_loop,
        )
        cancelled = await mgr.cancel(task_id)
        assert cancelled is True
        assert task_id not in mgr._tasks

    @pytest.mark.asyncio
    async def test_list_tasks(self, mgr: SubagentManager, agent_loop: MockAgentLoop):
        task_id = mgr.spawn(
            task_description="Task A",
            parent_session_key="parent:1",
            agent_loop=agent_loop,
        )
        tasks = mgr.list_tasks()
        assert len(tasks) == 1
        assert tasks[0]["task_id"] == task_id
        assert tasks[0]["done"] is False
