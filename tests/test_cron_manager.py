"""Tests for ggbot.core.cron_manager"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ggbot.bus.events import InboundMessage
from ggbot.cron import CronJob, CronManager


class MockGateway:
    def __init__(self) -> None:
        self.published: list[InboundMessage] = []

    async def publish(self, inbound: InboundMessage) -> None:
        self.published.append(inbound)


@pytest.fixture
def cron_mgr(tmp_path: Path) -> CronManager:
    return CronManager(workspace=tmp_path)


class TestCronJob:
    def test_is_due(self):
        job = CronJob(interval_seconds=60)
        assert not job.is_due(time.time())
        assert job.is_due(time.time() + 61)

    def test_is_due_disabled(self):
        job = CronJob(interval_seconds=1, enabled=False)
        assert not job.is_due(time.time() + 100)

    def test_mark_run(self):
        job = CronJob(interval_seconds=60)
        now = time.time()
        job.mark_run(now)
        assert job.last_run == now
        assert job.next_run == now + 60

    def test_to_from_dict(self):
        job = CronJob(
            job_id="x",
            chat_id="c1",
            text="hello",
            interval_seconds=120,
            metadata={"background_run": True},
        )
        d = job.to_dict()
        restored = CronJob.from_dict(d)
        assert restored.job_id == "x"
        assert restored.text == "hello"
        assert restored.interval_seconds == 120
        assert restored.metadata["background_run"] is True

    def test_local_timezone_schedule(self):
        job = CronJob(schedule_kind="daily", schedule_time="00:10", timezone="local")
        assert job.timezone == "local"
        assert job.next_run > time.time()

    def test_previous_fixed_schedule_occurrence(self):
        # 2026-07-21 02:00 UTC; previous daily 00:10 UTC should be same day.
        now = 1784599200.0
        job = CronJob(schedule_kind="daily", schedule_time="00:10", timezone="UTC")
        assert job.previous_scheduled_run(now) == 1784592600.0


class TestCronManager:
    def test_add_job(self, cron_mgr: CronManager):
        job = cron_mgr.add_job("chat1", "webui", "Check email", 3600)
        assert job.chat_id == "chat1"
        assert job.text == "Check email"
        assert job.job_id in cron_mgr.jobs

    def test_remove_job(self, cron_mgr: CronManager):
        job = cron_mgr.add_job("chat1", "webui", "Check email", 3600)
        assert cron_mgr.remove_job(job.job_id) is True
        assert cron_mgr.remove_job("nonexistent") is False

    def test_list_jobs(self, cron_mgr: CronManager):
        cron_mgr.add_job("c1", "webui", "A", 60)
        cron_mgr.add_job("c2", "cli", "B", 120)
        assert len(cron_mgr.list_jobs()) == 2

    def test_enable_disable(self, cron_mgr: CronManager):
        job = cron_mgr.add_job("c1", "webui", "A", 60)
        cron_mgr.enable_job(job.job_id, False)
        assert job.enabled is False
        cron_mgr.enable_job(job.job_id, True)
        assert job.enabled is True

    def test_persistence(self, tmp_path: Path):
        mgr1 = CronManager(workspace=tmp_path)
        job = mgr1.add_job("c1", "webui", "Task", 300, metadata={"kind": "watcher"})
        mgr1.enable_job(job.job_id, False)

        # Simulate restart
        mgr2 = CronManager(workspace=tmp_path)
        assert len(mgr2.list_jobs()) == 1
        restored = mgr2.get_job(job.job_id)
        assert restored is not None
        assert restored.text == "Task"
        assert restored.enabled is False
        assert restored.metadata["kind"] == "watcher"

    @pytest.mark.asyncio
    async def test_check_and_execute(self, cron_mgr: CronManager):
        gw = MockGateway()
        # Add a job that is already due
        job = cron_mgr.add_job(
            "c1",
            "webui",
            "Remind me",
            3600,
            metadata={"background_run": True},
        )
        job.next_run = time.time() - 1
        executed = await cron_mgr.check_and_execute(gw)
        assert executed == 1
        assert len(gw.published) == 1
        assert gw.published[0].text == "Remind me"
        assert gw.published[0].metadata.get("is_cron") is True
        assert gw.published[0].metadata.get("background_run") is True
        assert "cron_scheduled_run_at" in gw.published[0].metadata

    @pytest.mark.asyncio
    async def test_check_and_execute_replaces_scheduled_run_token(self, cron_mgr: CronManager):
        gw = MockGateway()
        job = cron_mgr.add_job(
            "c1",
            "webui",
            "Run scheduled at {{cron_scheduled_run_at}}",
            3600,
        )
        scheduled_run = time.time() - 60
        job.next_run = scheduled_run

        executed = await cron_mgr.check_and_execute(gw)

        assert executed == 1
        expected = datetime.fromtimestamp(scheduled_run, UTC).isoformat()
        assert gw.published[0].text == f"Run scheduled at {expected}"
        assert gw.published[0].metadata["cron_scheduled_run_at"] == expected

    @pytest.mark.asyncio
    async def test_check_and_execute_not_due(self, cron_mgr: CronManager):
        gw = MockGateway()
        cron_mgr.add_job("c1", "webui", "Remind me", 3600)
        executed = await cron_mgr.check_and_execute(gw)
        assert executed == 0
        assert len(gw.published) == 0
