"""Tests for Watcher task/checklist/report state and runtime bindings."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.cron import CronManager
from ggbot.research.papers.store import PaperStore
from ggbot.research.papers.ingest import ingest_paper
from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.watcher.workspace import WatcherWorkspace
from ggbot.research.watcher.sources import WatchItem
from ggbot.research.watcher.store import WatcherStore
from ggbot.session.manager import SessionManager
from ggbot.session.store import MemoryStore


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
    watcher, cron, papers, _ = _workspace(tmp_path)
    collection = papers.create_collection("Agents")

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
        "collection_id": collection["collection_id"],
    })

    job = cron.get_job(task["cron_job_id"])
    assert job is not None
    assert job.schedule_kind == "weekly"
    assert job.schedule_time == "08:30"
    assert job.timezone == "Asia/Shanghai"
    assert job.metadata["background_run"] is True
    assert job.metadata["watcher_task_id"] == task["task_id"]
    assert task["collection"] == "Agents"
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


def test_auto_ingest_without_collection_stays_unclassified(tmp_path: Path):
    watcher, _, papers, _ = _workspace(tmp_path)

    task = watcher.create_monitor_task({
        "title": "Unclassified ingest",
        "target_urls": ["https://example.org"],
        "prompt": "Anything new",
        "auto_ingest": True,
    })

    assert task["collection"] == ""
    assert task["collection_id"] == ""
    assert task["timezone"] == "local"
    assert task["timezone_source"] == "default"
    assert papers.list_collections() == []
    prompt = watcher.monitor_prompt(task)
    assert "no collection" in prompt
    assert "remains unclassified" in prompt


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


def test_report_context_defaults_to_last_complete_period(tmp_path: Path):
    watcher, _, _, _ = _workspace(tmp_path)

    yesterday = date.fromisoformat(watcher.today()).toordinal() - 1
    context = watcher.report_context("daily")

    assert datetime.fromisoformat(context["period_end"]).date().toordinal() == yesterday
    assert context["period_start"] == context["period_end"]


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
    assert "调用 watcher_report_context 时必须传入 period_end" in daily
    assert "watcher_report_context 返回的 period_start 和 period_end" in daily
    assert "周报要中等篇幅，偏复盘" in weekly
    assert "重要发现与阅读队列" in weekly
    assert "月报可以更完整，偏战略" in monthly
    assert "重要发现与决策记录" in monthly
    assert "本周期暂无可总结记录" in daily
    assert "不要凑空章节" in daily
    assert "不要建议“配置自动日报/周报/月报”" in daily
    assert "有序列表必须使用递增编号" in daily
    assert "不要把默认 watcher_fetch 数据源描述为用户配置的监控器" in weekly
    assert "调用 watcher_report_context 时必须传入 period_end" in monthly
