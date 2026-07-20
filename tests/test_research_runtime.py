"""Tests for research runtime assembly behavior."""

from __future__ import annotations

from pathlib import Path

from ggbot.cron import CronManager
from ggbot.research.runtime import _remove_default_watcher_cron


class DummyGateway:
    def __init__(self, workspace: Path) -> None:
        self.cron_manager = CronManager(workspace)


def test_default_watcher_cron_is_removed(tmp_path: Path):
    gateway = DummyGateway(tmp_path)
    default_job = gateway.cron_manager.add_job(
        chat_id="research",
        channel="webui",
        text="Run watcher_fetch to check for new research papers",
        interval_seconds=3600,
    )
    manual_job = gateway.cron_manager.add_job(
        chat_id="paper-review",
        channel="webui",
        text="Run watcher_fetch to check for constrained papers",
        interval_seconds=3600,
    )

    _remove_default_watcher_cron(gateway)

    assert gateway.cron_manager.get_job(default_job.job_id) is None
    assert gateway.cron_manager.get_job(manual_job.job_id) is not None
