"""Tests for Watcher task/checklist/report state and runtime bindings."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.cron import CronManager
from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.papers.ingest import ingest_paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.watcher.management_tools import (
    WatcherMonitorCreateTool,
    WatcherMonitorUpdateTool,
    WatcherReportSaveTool,
)
from ggbot.research.watcher.sources import WatchItem
from ggbot.research.watcher.store import WatcherStore
from ggbot.research.watcher.workspace import EMPTY_REPORT_MESSAGE, WatcherWorkspace
from ggbot.session.manager import SessionManager
from ggbot.session.store import MemoryStore
from ggbot.tools.base import ToolContext


def _workspace(tmp_path: Path) -> tuple[WatcherWorkspace, CronManager, PaperStore, SessionManager]:
    cron = CronManager(tmp_path)
    papers = PaperStore(tmp_path)
    sessions = SessionManager(MemoryStore(tmp_path))
    watcher = WatcherWorkspace(
        tmp_path,
        cron_manager=cron,
        paper_store=papers,
        session_store=sessions.store,
    )
    return watcher, cron, papers, sessions


def test_monitor_task_binds_updates_and_removes_calendar_job(tmp_path: Path):
    watcher, cron, _, _ = _workspace(tmp_path)

    task = watcher.create_monitor_task({
        "title": "Agent papers",
        "target_urls": ["https://example.org/papers"],
        "prompt": "Only new papers with agent evaluation evidence.",
        "lookback_hours": 24,
        "schedule_kind": "weekly",
        "schedule_time": "08:30",
        "timezone": "Asia/Shanghai",
        "weekday": 2,
        "auto_ingest": True,
    })

    job = cron.get_job(task["cron_job_id"])
    assert job is not None
    assert job.schedule_kind == "weekly"
    assert job.schedule_time == "08:30"
    assert job.timezone == "Asia/Shanghai"
    assert job.metadata["background_run"] is True
    assert job.metadata["watcher_task_id"] == task["task_id"]
    assert "collection" not in task
    assert "collection_id" not in task
    assert "watcher_monitor_prepare_run" in job.text
    listed = watcher.list_monitor_tasks()[0]
    assert listed["next_run"] == job.next_run
    assert datetime.fromisoformat(listed["next_run_at"]).tzinfo is not None

    updated = watcher.update_monitor_task(task["task_id"], {"enabled": False, "schedule_time": "10:15"})
    assert updated["enabled"] is False
    assert job.enabled is False
    assert job.schedule_time == "10:15"

    assert watcher.delete_monitor_task(task["task_id"]) is True
    assert cron.get_job(task["cron_job_id"]) is None


def test_auto_ingest_classifies_each_paper_against_existing_collections_at_run_time(tmp_path: Path):
    watcher, _, papers, _ = _workspace(tmp_path)
    collection = papers.create_collection("Agents")

    task = watcher.create_monitor_task({
        "title": "Per-paper classification",
        "target_urls": ["https://example.org"],
        "prompt": "Anything new",
        "auto_ingest": True,
        # Legacy task-level selectors must no longer bind the monitor.
        "collection_id": collection["collection_id"],
    })

    assert "collection" not in task
    assert "collection_id" not in task
    assert task["timezone"] == "local"
    assert task["timezone_source"] == "default"
    prompt = watcher.monitor_prompt(task)
    assert "call paper_collection_list once" in prompt
    assert "For each qualifying article independently" in prompt
    assert "otherwise omit collection_id" in prompt
    assert "Never create, guess" in prompt

    updated = watcher.update_monitor_task(
        task["task_id"],
        {"collection_id": "all_papers"},
    )
    assert "collection" not in updated
    assert "collection_id" not in updated
    assert [item["collection_id"] for item in papers.list_collections()] == [
        collection["collection_id"]
    ]


def test_monitor_tools_and_saved_tasks_do_not_bind_collections(tmp_path: Path):
    watcher, cron, papers, sessions = _workspace(tmp_path)
    properties = WatcherMonitorCreateTool(watcher).parameters["properties"]
    update_properties = WatcherMonitorUpdateTool(watcher).parameters["properties"]
    assert "collection" not in properties
    assert "collection_id" not in properties
    assert "collection" not in update_properties
    assert "collection_id" not in update_properties

    task = watcher.create_monitor_task({
        "title": "Legacy binding migration",
        "prompt": "Find relevant papers.",
        "auto_ingest": True,
    })
    tasks_path = tmp_path / "research" / "watcher" / "monitor_tasks.json"
    saved = json.loads(tasks_path.read_text(encoding="utf-8"))
    saved[0]["collection"] = "Legacy"
    saved[0]["collection_id"] = "col_legacy"
    tasks_path.write_text(json.dumps(saved), encoding="utf-8")

    restored = WatcherWorkspace(
        tmp_path,
        cron_manager=cron,
        paper_store=papers,
        session_store=sessions.store,
    )

    migrated = restored.get_monitor_task(task["task_id"])
    assert migrated is not None
    assert "collection" not in migrated
    assert "collection_id" not in migrated
    persisted = json.loads(tasks_path.read_text(encoding="utf-8"))
    assert "collection" not in persisted[0]
    assert "collection_id" not in persisted[0]


def test_daily_tasks_runs_and_report_context_share_one_workspace(tmp_path: Path):
    watcher, _, _, sessions = _workspace(tmp_path)
    monitor = watcher.create_monitor_task({
        "title": "Daily source check",
        "target_urls": ["https://example.org"],
        "prompt": "New research only",
        "enabled": False,
    })
    watcher.record_monitor_run(
        monitor["task_id"],
        status="success",
        summary="One relevant update.",
        matched_items=[{"title": "Paper A", "url": "https://example.org/a"}],
    )
    today = watcher.today()
    yesterday = (date.fromisoformat(today) - timedelta(days=1)).isoformat()
    old_daily = watcher.create_daily_task({"title": "Yesterday task", "date": yesterday})
    daily = watcher.create_daily_task({"title": "Read Paper A", "due_time": "23:30"})
    watcher.update_daily_task(daily["task_id"], {"status": "completed"})

    session = sessions.create_or_load("webui:research", channel="webui")
    session.messages.append(AgentMessage(role=MessageRole.USER, content="Compare agent evaluation methods."))
    sessions.save(session)

    assert daily["due_time"] == ""
    assert [task["task_id"] for task in watcher.list_daily_tasks(today)] == [daily["task_id"]]
    assert watcher.list_daily_tasks(yesterday)[0]["task_id"] == old_daily["task_id"]

    context = watcher.report_context("daily", period_end=today)
    assert context["monitor_runs"][0]["match_count"] == 1
    assert context["daily_tasks"][0]["status"] == "completed"
    assert "agent evaluation" in context["conversations"][0]["summary"]

    report = watcher.save_report({
        "report_type": "daily",
        "title": "科研日报 — 2026-07-18",
        "period_end": today,
        "content": "## Evidence\n\nOne monitored update and one completed reading task.",
    })
    assert report["title"] == "Daily research report"
    assert watcher.list_reports()[0]["report_id"] == report["report_id"]
    assert watcher.delete_report(report["report_id"]) is True
    assert watcher.list_reports() == []
    assert watcher.delete_report(report["report_id"]) is False


def test_saved_report_sediments_stage_conclusion(tmp_path: Path):
    memory = ResearchMemoryStore(tmp_path)
    watcher = WatcherWorkspace(tmp_path, memory_store=memory)

    report = watcher.save_report({
        "report_type": "weekly",
        "title": "Weekly research review",
        "period_end": "2026-07-26",
        "content": "本周确认 reranker 评估作为下周重点，并整理了两个候选 baseline。",
    })

    entries = memory.list_memory(kind="stage_conclusion")
    assert len(entries) == 1
    assert "Weekly research report" in entries[0]["content"]
    assert entries[0]["source_refs"] == [f"report:{report['report_id']}"]


def test_monitor_cursor_only_advances_after_complete_success(tmp_path: Path):
    watcher, _, _, _ = _workspace(tmp_path)
    task = watcher.create_monitor_task({
        "title": "Catch up after downtime",
        "prompt": "Find qualifying papers.",
        "start_at": "2026-07-01T09:00:00+00:00",
        "enabled": False,
    })

    watcher.record_monitor_run(
        task["task_id"],
        status="partial",
        summary="One source was unavailable.",
        window_end="2026-07-03T09:00:00+00:00",
    )
    assert watcher.get_monitor_task(task["task_id"])["cursor_at"] == "2026-07-01T09:00:00+00:00"

    run = watcher.record_monitor_run(
        task["task_id"],
        status="success",
        summary="The complete window was checked.",
        window_end="2026-07-03T09:00:00+00:00",
    )
    assert run["window_start"] == "2026-07-01T09:00:00+00:00"
    assert watcher.get_monitor_task(task["task_id"])["cursor_at"] == "2026-07-03T09:00:00+00:00"
    current = watcher.get_monitor_task(task["task_id"])
    assert "after 2026-07-03T09:00:00+00:00" in watcher.monitor_prompt(current)


def test_restart_preserves_overdue_monitor_for_immediate_catch_up(tmp_path: Path):
    watcher, cron, papers, sessions = _workspace(tmp_path)
    task = watcher.create_monitor_task({
        "title": "Overdue monitor",
        "prompt": "Check all missed papers.",
    })
    job = cron.get_job(task["cron_job_id"])
    job.next_run = time.time() - 60
    cron._save()

    restored_cron = CronManager(tmp_path)
    WatcherWorkspace(
        tmp_path,
        cron_manager=restored_cron,
        paper_store=papers,
        session_store=sessions.store,
    )

    restored = restored_cron.get_job(task["cron_job_id"])
    assert restored is not None
    assert restored.is_due()
    assert restored.next_run == job.next_run


def test_paper_ingest_skips_duplicate_doi_and_arxiv_variants(tmp_path: Path):
    store = PaperStore(tmp_path)
    store.create_collection("Agents")

    async def _run():
        first = await ingest_paper(
            store=store,
            rag_client=None,
            title="A Research Paper",
            doi="10.1000/Example",
            arxiv_id="2501.12345v2",
            collection="Agents",
            workspace=tmp_path,
        )
        duplicate = await ingest_paper(
            store=store,
            rag_client=None,
            title="A Research Paper revised",
            doi="https://doi.org/10.1000/example",
            arxiv_id="https://arxiv.org/abs/2501.12345",
            collection="Agents",
            workspace=tmp_path,
        )
        return first, duplicate

    first, duplicate = asyncio.run(_run())

    assert first.duplicate is False
    assert duplicate.duplicate is True
    assert duplicate.paper.paper_id == first.paper.paper_id
    assert duplicate.rag["duplicate"] is True
    assert store.count() == 1


def test_legacy_watcher_ingest_also_refuses_library_duplicates(tmp_path: Path):
    papers = PaperStore(tmp_path)
    papers.create_collection("Agents")
    watcher = WatcherStore(tmp_path, paper_store=papers)
    watcher.add_items([
        WatchItem(item_id="source:a", title="Paper A", doi="10.1000/same"),
        WatchItem(item_id="source:b", title="Paper A mirror", doi="https://doi.org/10.1000/SAME"),
    ])

    assert watcher.ingest("source:a", "Agents") is True
    assert watcher.ingest("source:b", "Agents") is True
    assert papers.count() == 1
    assert watcher.get_status("source:b") == "duplicate"


def test_report_schedules_use_fixed_daily_weekly_and_monthly_jobs(tmp_path: Path):
    watcher, cron, _, _ = _workspace(tmp_path)

    daily = watcher.configure_report_schedule({
        "report_type": "daily",
        "schedule_time": "20:00",
        "timezone": "UTC",
    })
    weekly = watcher.configure_report_schedule({
        "report_type": "weekly",
        "schedule_time": "18:00",
        "weekday": 6,
    })
    monthly = watcher.configure_report_schedule({
        "report_type": "monthly",
        "schedule_time": "19:00",
        "day_of_month": 1,
    })

    assert cron.get_job(daily["cron_job_id"]).schedule_kind == "daily"
    assert "报告必须使用中文" in cron.get_job(daily["cron_job_id"]).text
    assert "不要输出英文报告" in cron.get_job(daily["cron_job_id"]).text
    assert "完整的中文 Markdown 报告" in cron.get_job(daily["cron_job_id"]).text
    assert "不要调用 watcher_list_sources" in cron.get_job(daily["cron_job_id"]).text
    assert "工作复盘，不是系统审计日志" in cron.get_job(daily["cron_job_id"]).text
    assert "不要编造项目名" in cron.get_job(daily["cron_job_id"]).text
    assert "事实 vs 推断" in cron.get_job(daily["cron_job_id"]).text
    assert cron.get_job(weekly["cron_job_id"]).weekday == 6
    assert cron.get_job(monthly["cron_job_id"]).day_of_month == 1
    assert cron.get_job(daily["cron_job_id"]).metadata["background_run"] is True
    assert cron.get_job(daily["cron_job_id"]).metadata["watcher_report_type"] == "daily"
    assert cron.get_job(daily["cron_job_id"]).timezone == "UTC"
    assert cron.get_job(weekly["cron_job_id"]).timezone == "local"
    assert daily["period_end_policy"] == "previous_day"
    assert daily["timezone_source"] == "user"
    assert weekly["timezone_source"] == "default"
    listed = {item["report_type"]: item for item in watcher.list_report_schedules()}
    assert listed["daily"]["next_run"] == cron.get_job(daily["cron_job_id"]).next_run
    assert datetime.fromisoformat(listed["daily"]["next_run_at"]).tzinfo is not None
    assert datetime.fromtimestamp(
        cron.get_job(monthly["cron_job_id"]).next_run,
        UTC,
    ) > datetime.now(UTC)


def test_default_report_schedules_are_automatic_period_end_jobs(tmp_path: Path):
    watcher, cron, _, _ = _workspace(tmp_path)

    schedules = {item["report_type"]: item for item in watcher.list_report_schedules()}

    assert set(schedules) == {"daily", "weekly", "monthly"}
    assert schedules["daily"]["schedule_time"] == "00:10"
    assert schedules["daily"]["timezone"] == "local"
    assert schedules["daily"]["period_end_policy"] == "previous_day"
    assert schedules["weekly"]["schedule_time"] == "00:10"
    assert schedules["weekly"]["timezone"] == "local"
    assert schedules["weekly"]["weekday"] == 0
    assert schedules["weekly"]["period_end_policy"] == "previous_day"
    assert schedules["monthly"]["day_of_month"] == 1
    assert schedules["monthly"]["schedule_time"] == "00:10"
    assert schedules["monthly"]["timezone"] == "local"
    assert schedules["monthly"]["period_end_policy"] == "previous_day"
    assert cron.get_job(schedules["daily"]["cron_job_id"]).schedule_kind == "daily"
    assert cron.get_job(schedules["weekly"]["cron_job_id"]).schedule_kind == "weekly"
    assert cron.get_job(schedules["monthly"]["cron_job_id"]).schedule_kind == "monthly"
    assert "period_end" in cron.get_job(schedules["daily"]["cron_job_id"]).text
    assert "前一天" in cron.get_job(schedules["daily"]["cron_job_id"]).text
    assert "period_end" in cron.get_job(schedules["monthly"]["cron_job_id"]).text
    assert "前一天" in cron.get_job(schedules["monthly"]["cron_job_id"]).text


def test_report_schedule_due_on_only_selects_reports_needed_that_day(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path)
    sunday = date(2026, 8, 23)

    assert watcher._report_schedule_due_on({
        "report_type": "daily",
        "enabled": True,
    }, sunday) is True
    assert watcher._report_schedule_due_on({
        "report_type": "weekly",
        "weekday": 6,
        "enabled": True,
    }, sunday) is True
    assert watcher._report_schedule_due_on({
        "report_type": "weekly",
        "weekday": 0,
        "enabled": True,
    }, sunday) is False
    assert watcher._report_schedule_due_on({
        "report_type": "monthly",
        "day_of_month": 23,
        "enabled": True,
    }, sunday) is True
    assert watcher._report_schedule_due_on({
        "report_type": "monthly",
        "day_of_month": 1,
        "enabled": True,
    }, sunday) is False
    assert watcher._report_schedule_due_on({
        "report_type": "daily",
        "enabled": False,
    }, sunday) is False


def test_report_schedule_marks_an_execution_updated_today(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path, default_timezone="UTC")
    weekly = watcher.get_report_schedule("weekly")
    assert weekly is not None
    weekly["execution"] = {
        "execution_id": "bg_manual_weekly",
        "status": "completed",
        "updated_at": datetime.now(UTC).isoformat(),
    }

    listed = {
        item["report_type"]: item
        for item in watcher.list_report_schedules()
    }

    assert listed["weekly"]["execution_today"] is True


def test_legacy_utc_watcher_defaults_migrate_to_local_timezone(tmp_path: Path):
    cron = CronManager(tmp_path)
    monitor_job = cron.add_job(
        "watcher-watch_old",
        "webui",
        "Monitor",
        86400,
        schedule_kind="daily",
        schedule_time="00:10",
        timezone="UTC",
    )
    report_job = cron.add_job(
        "watcher-report-daily",
        "webui",
        "Report",
        86400,
        schedule_kind="daily",
        schedule_time="00:10",
        timezone="UTC",
    )
    monitor_job.next_run = time.time() + 8 * 3600
    report_job.next_run = time.time() + 8 * 3600
    cron._save()

    watcher_dir = tmp_path / "research" / "watcher"
    watcher_dir.mkdir(parents=True)
    (watcher_dir / "monitor_tasks.json").write_text(
        json.dumps([
            {
                "task_id": "watch_old",
                "title": "Legacy monitor",
                "target_urls": [],
                "prompt": "Check updates.",
                "lookback_hours": 24,
                "start_at": "2026-07-01T00:00:00+00:00",
                "cursor_at": "2026-07-01T00:00:00+00:00",
                "schedule_kind": "daily",
                "schedule_time": "00:10",
                "timezone": "UTC",
                "weekday": 0,
                "enabled": True,
                "auto_ingest": False,
                "cron_job_id": monitor_job.job_id,
                "created_at": "2026-07-01T00:00:00+00:00",
                "updated_at": "2026-07-01T00:00:00+00:00",
            }
        ]),
        encoding="utf-8",
    )
    (watcher_dir / "report_schedules.json").write_text(
        json.dumps([
            {
                "schedule_id": "report_schedule_old",
                "report_type": "daily",
                "cron_job_id": report_job.job_id,
                "enabled": True,
                "schedule_time": "00:10",
                "timezone": "UTC",
                "weekday": 6,
                "day_of_month": 1,
                "period_end_policy": "previous_day",
                "created_at": "2026-07-01T00:00:00+00:00",
                "updated_at": "2026-07-01T00:00:00+00:00",
            }
        ]),
        encoding="utf-8",
    )

    watcher = WatcherWorkspace(tmp_path, cron_manager=cron)
    migrated_monitor = watcher.list_monitor_tasks()[0]
    migrated_daily = {
        item["report_type"]: item for item in watcher.list_report_schedules()
    }["daily"]

    assert migrated_monitor["timezone"] == "local"
    assert migrated_monitor["timezone_source"] == "default"
    assert cron.get_job(monitor_job.job_id).timezone == "local"
    assert cron.get_job(monitor_job.job_id).next_run <= time.time()
    assert migrated_daily["timezone"] == "local"
    assert migrated_daily["timezone_source"] == "default"
    assert cron.get_job(report_job.job_id).timezone == "local"
    assert cron.get_job(report_job.job_id).next_run <= time.time()


def test_startup_restores_missed_local_report_that_was_pushed_future(tmp_path: Path):
    cron = CronManager(tmp_path)
    report_job = cron.add_job(
        "watcher-report-daily",
        "webui",
        "Report",
        86400,
        schedule_kind="daily",
        schedule_time="00:10",
        timezone="local",
    )
    report_job.next_run = time.time() + 24 * 3600
    cron._save()

    watcher_dir = tmp_path / "research" / "watcher"
    watcher_dir.mkdir(parents=True)
    (watcher_dir / "report_schedules.json").write_text(
        json.dumps([
            {
                "schedule_id": "report_schedule_damaged",
                "report_type": "daily",
                "cron_job_id": report_job.job_id,
                "enabled": True,
                "schedule_time": "00:10",
                "timezone": "local",
                "timezone_source": "default",
                "weekday": 6,
                "day_of_month": 1,
                "period_end_policy": "previous_day",
                "created_at": "2026-07-01T00:00:00+00:00",
                "updated_at": "2026-07-01T00:00:00+00:00",
            }
        ]),
        encoding="utf-8",
    )

    WatcherWorkspace(tmp_path, cron_manager=cron)

    assert cron.get_job(report_job.job_id).next_run <= time.time()


def test_startup_retries_report_when_cron_fired_but_report_missing(tmp_path: Path):
    cron = CronManager(tmp_path)
    report_job = cron.add_job(
        "watcher-report-daily",
        "webui",
        "Report",
        86400,
        schedule_kind="daily",
        schedule_time="00:10",
        timezone="UTC",
    )
    missed_at = report_job.previous_scheduled_run()
    report_job.last_run = missed_at + 60
    report_job.next_run = time.time() + 24 * 3600
    cron._save()

    watcher_dir = tmp_path / "research" / "watcher"
    watcher_dir.mkdir(parents=True)
    (watcher_dir / "report_schedules.json").write_text(
        json.dumps([
            {
                "schedule_id": "report_schedule_failed",
                "report_type": "daily",
                "cron_job_id": report_job.job_id,
                "enabled": True,
                "schedule_time": "00:10",
                "timezone": "UTC",
                "timezone_source": "user",
                "weekday": 6,
                "day_of_month": 1,
                "period_end_policy": "previous_day",
                "created_at": "2026-07-01T00:00:00+00:00",
                "updated_at": "2026-07-01T00:00:00+00:00",
            }
        ]),
        encoding="utf-8",
    )

    WatcherWorkspace(tmp_path, cron_manager=cron)

    assert cron.get_job(report_job.job_id).next_run == missed_at
    assert cron.get_job(report_job.job_id).is_due()


def test_startup_does_not_retry_report_when_period_was_saved(tmp_path: Path):
    cron = CronManager(tmp_path)
    report_job = cron.add_job(
        "watcher-report-daily",
        "webui",
        "Report",
        86400,
        schedule_kind="daily",
        schedule_time="00:10",
        timezone="UTC",
    )
    missed_at = report_job.previous_scheduled_run()
    period_end = (
        datetime.fromtimestamp(missed_at, UTC).date() - timedelta(days=1)
    ).isoformat()
    report_job.last_run = missed_at + 60
    report_job.next_run = time.time() + 24 * 3600
    cron._save()

    watcher_dir = tmp_path / "research" / "watcher"
    watcher_dir.mkdir(parents=True)
    (watcher_dir / "report_schedules.json").write_text(
        json.dumps([
            {
                "schedule_id": "report_schedule_saved",
                "report_type": "daily",
                "cron_job_id": report_job.job_id,
                "enabled": True,
                "schedule_time": "00:10",
                "timezone": "UTC",
                "timezone_source": "user",
                "weekday": 6,
                "day_of_month": 1,
                "period_end_policy": "previous_day",
                "created_at": "2026-07-01T00:00:00+00:00",
                "updated_at": "2026-07-01T00:00:00+00:00",
            }
        ]),
        encoding="utf-8",
    )
    (watcher_dir / "reports.jsonl").write_text(
        json.dumps({
            "report_id": "report_saved",
            "report_type": "daily",
            "title": "Daily research report",
            "period_start": period_end,
            "period_end": period_end,
            "content": "# 科研日报\n\n已保存。",
            "created_at": datetime.now(UTC).isoformat(),
        }) + "\n",
        encoding="utf-8",
    )

    WatcherWorkspace(tmp_path, cron_manager=cron)

    assert cron.get_job(report_job.job_id).next_run > time.time()


def test_report_context_defaults_to_last_complete_period(tmp_path: Path):
    watcher, _, _, _ = _workspace(tmp_path)

    yesterday = date.fromisoformat(watcher.today()).toordinal() - 1
    context = watcher.report_context("daily")

    assert datetime.fromisoformat(context["period_end"]).date().toordinal() == yesterday
    assert context["period_start"] == context["period_end"]


def test_report_prepare_run_uses_scheduled_timezone_and_save_requires_period(tmp_path: Path):
    watcher, _, _, _ = _workspace(tmp_path)
    watcher.configure_report_schedule({
        "report_type": "daily",
        "schedule_time": "00:10",
        "timezone": "Asia/Shanghai",
    })

    context = watcher.prepare_report_run(
        "daily",
        scheduled_run_at="2026-07-26T16:10:00+00:00",
    )

    assert context["timezone"] == "Asia/Shanghai"
    assert context["period_start"] == "2026-07-26"
    assert context["period_end"] == "2026-07-26"
    report = watcher.save_report({
        "report_type": "daily",
        "period_end": context["period_end"],
        "content": "# 科研日报 — 2026-07-26\n\n本周期暂无可总结记录。",
    })
    assert report["period_end"] == "2026-07-26"
    try:
        watcher.save_report({
            "report_type": "daily",
            "content": "# 科研日报\n\n缺少日期。",
        })
    except ValueError as exc:
        assert "period_end is required" in str(exc)
    else:
        raise AssertionError("save_report should require period_end")


def test_empty_report_period_persists_hidden_success_and_rejects_false_skip(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path, default_timezone="UTC")
    skipped = watcher.skip_report({
        "report_type": "daily",
        "period_start": "2026-08-22",
        "period_end": "2026-08-22",
        "timezone": "UTC",
    })

    assert skipped["status"] == "skipped"
    assert skipped["skip_reason"] == "no_activity"
    assert skipped["message"] == EMPTY_REPORT_MESSAGE
    assert watcher.list_reports("daily") == []
    stored = [
        json.loads(line)
        for line in (tmp_path / "research" / "watcher" / "reports.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert stored == [skipped]

    watcher.create_daily_task({
        "title": "真实进展",
        "date": "2026-08-23",
    })
    try:
        watcher.skip_report({
            "report_type": "daily",
            "period_start": "2026-08-23",
            "period_end": "2026-08-23",
            "timezone": "UTC",
        })
    except ValueError as exc:
        assert "period contains activity" in str(exc)
    else:
        raise AssertionError("skip_report should reject a period that contains activity")


def test_report_save_tool_falls_back_to_hidden_skip_for_empty_period(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path, default_timezone="UTC")
    tool = WatcherReportSaveTool(watcher)

    result = asyncio.run(tool.execute({
        "report_type": "daily",
        "period_start": "2026-08-22",
        "period_end": "2026-08-22",
        "timezone": "UTC",
        "content": "# 科研日报 — 2026-08-22\n\n本周期暂无可总结记录。",
    }, ToolContext(workspace=tmp_path)))

    assert result.is_error is False
    assert json.loads(result.output)["status"] == "skipped"
    assert watcher.list_reports("daily") == []


def test_report_prompt_uses_distinct_research_review_templates(tmp_path: Path):
    watcher, _, _, _ = _workspace(tmp_path)

    daily = watcher.report_prompt({"report_type": "daily"})
    weekly = watcher.report_prompt({"report_type": "weekly"})
    monthly = watcher.report_prompt({
        "report_type": "monthly",
        "period_end_policy": "previous_day",
    })

    assert "日报要短，偏执行" in daily
    assert "明日建议最多 3 条" in daily
    assert "watcher_report_prepare_run" in daily
    assert "scheduled_run_at='{{cron_scheduled_run_at}}'" in daily
    assert "watcher_report_prepare_run 返回的 timezone、period_start 和 period_end" in daily
    assert "周报要中等篇幅，偏复盘" in weekly
    assert "重要发现与阅读队列" in weekly
    assert "月报可以更完整，偏战略" in monthly
    assert "重要发现与决策记录" in monthly
    assert "watcher_report_skip" in daily
    assert EMPTY_REPORT_MESSAGE in daily
    assert "不显示报告卡片" in daily
    assert "不要建议“配置自动日报/周报/月报”" in daily
    assert "有序列表必须使用递增编号" in daily
    assert "不要把默认 watcher_fetch 数据源描述为用户配置的监控器" in weekly
    assert "watcher_report_prepare_run" in monthly
