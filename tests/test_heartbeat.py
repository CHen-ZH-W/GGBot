"""Tests for ggbot.core.heartbeat"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ggbot.bus.events import InboundMessage
from ggbot.cron import CronManager
from ggbot.heartbeat import Heartbeat
from ggbot.session.session import Session


class MockSessionManager:
    def __init__(self) -> None:
        self._cache: dict[str, Session] = {}

    def add(self, session: Session) -> None:
        self._cache[session.session_key] = session


class MockGateway:
    def __init__(self) -> None:
        self.published: list[InboundMessage] = []

    async def publish(self, inbound: InboundMessage) -> None:
        self.published.append(inbound)


class MockConsolidator:
    def __init__(self) -> None:
        self.calls: list[Session] = []

    async def consolidate_if_needed(self, session: Session) -> bool:
        self.calls.append(session)
        return False


class MockAgentLoop:
    def __init__(self) -> None:
        self.consolidator = MockConsolidator()


@pytest.fixture
def gateway() -> MockGateway:
    return MockGateway()


@pytest.fixture
def heartbeat() -> Heartbeat:
    return Heartbeat(interval_sec=0.1, goal_nudge_interval_sec=0.1, dream_interval_sec=0.1)


class TestLifecycle:
    @pytest.mark.asyncio
    async def test_start_stop(self, heartbeat: Heartbeat, gateway: MockGateway):
        heartbeat.start(gateway)
        assert heartbeat._task is not None
        await asyncio.sleep(0.05)
        await heartbeat.stop()
        assert heartbeat._task is None

    @pytest.mark.asyncio
    async def test_stop_idempotent(self, heartbeat: Heartbeat, gateway: MockGateway):
        heartbeat.start(gateway)
        await heartbeat.stop()
        await heartbeat.stop()  # Should not raise


class TestCronExecution:
    @pytest.mark.asyncio
    async def test_executes_cron_job(self, tmp_path: Path, gateway: MockGateway):
        cron_mgr = CronManager(workspace=tmp_path)
        job = cron_mgr.add_job("c1", "webui", "Tick", 3600)
        job.next_run = 0  # Already due

        hb = Heartbeat(interval_sec=0.05)
        hb.start(gateway, cron_manager=cron_mgr)
        await asyncio.sleep(0.1)
        await hb.stop()

        assert len(gateway.published) >= 1
        assert any("Tick" in m.text for m in gateway.published)


class TestGoalNudge:
    @pytest.mark.asyncio
    async def test_goal_nudge(self, heartbeat: Heartbeat, gateway: MockGateway):
        from ggbot.session.goal import GoalManager

        session = Session(session_key="webui:test", channel="webui")
        GoalManager.set_goal(session, "Finish project")
        sm = MockSessionManager()
        sm.add(session)

        hb = Heartbeat(interval_sec=0.05, goal_nudge_interval_sec=0.05)
        hb.start(gateway, session_manager=sm)
        await asyncio.sleep(0.1)
        await hb.stop()

        assert any("Finish project" in m.text for m in gateway.published)
        assert any(m.metadata.get("goal_nudge") for m in gateway.published)


class TestDream:
    @pytest.mark.asyncio
    async def test_dream_triggered(self, heartbeat: Heartbeat, gateway: MockGateway):
        session = Session(session_key="webui:test2", channel="webui")
        sm = MockSessionManager()
        sm.add(session)
        gateway.agent_loop = MockAgentLoop()

        hb = Heartbeat(interval_sec=0.05, dream_interval_sec=0.05)
        hb.start(gateway, session_manager=sm)
        await asyncio.sleep(0.1)
        await hb.stop()

        assert len(gateway.agent_loop.consolidator.calls) >= 1
