"""Exercise the actual Watcher schemas, foreground selection and durable side effects."""

import json

import pytest

from ggbot import cli
from ggbot.bus.events import InboundMessage, ToolCall
from ggbot.config import GGBotConfig
from ggbot.research.watcher.sources import WatchItem
from ggbot.research.watcher.store import WatcherStore
from ggbot.tools.base import ToolContext
from ggbot.tools.catalog import chat_tools


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    config = GGBotConfig()
    config.tools.workspace = str(tmp_path)
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    return cli._build_gateway()[0]


async def call(registry, ctx, name, **args):
    return await registry.execute(ToolCall("call-1", name, args), ctx)


async def test_chat_groups_exclude_run_bookkeeping(gateway, tmp_path):
    full = gateway.agent_loop.tool_registry
    ctx = ToolContext(tmp_path)
    internal = {"watcher_monitor_prepare_run", "watcher_monitor_record_run"}
    expected = {
        "monitors": {"watcher_monitor_manage", "watcher_task_list",
                     "watcher_daily_task_manage"},
        "inbox": {"watcher_fetch", "watcher_list_sources", "watcher_review", "watcher_ingest"},
        "reports": {"watcher_report_prepare_run", "watcher_report_save", "watcher_report_list",
                    "watcher_report_schedule", "watcher_create_digest"},
    }
    assert {n for n in full.list_tools() if n.startswith("watcher_")} == internal.union(*expected.values())
    for channel in ("webui", "api"):
        view = gateway.agent_loop._tool_registry_for_run(InboundMessage(text="check", channel=channel, chat_id="1"))
        for group, names in expected.items():
            result = await call(view, ctx, "select_tools", group=group)
            assert not result.is_error
            assert {n for n in view.list_tools() if n.startswith("watcher_")} == names
    monitor = gateway._watcher_workspace.create_monitor_task({"title": "papers", "prompt": "agents"})
    args = {"task_id": monitor["task_id"]}
    denied = await call(full, ctx, "watcher_monitor_prepare_run", **args)
    assert denied.is_error and "not available" in denied.output
    managed = ToolContext(tmp_path, managed_run=True, mutation_scope="write")
    assert not (await call(full.scoped(internal, managed=True), managed, "watcher_monitor_prepare_run", **args)).is_error


@pytest.mark.parametrize("monitor", [True, False])
async def test_manage_separates_read_permissions_and_validates_each_action(gateway, tmp_path, monitor):
    view = chat_tools(gateway.agent_loop.tool_registry)
    ctx = ToolContext(tmp_path)
    readonly = ToolContext(tmp_path, mutation_scope="read_only")
    prefix = "watcher_monitor" if monitor else "watcher_daily_task"
    manage, listing = prefix + "_manage", "watcher_task_list"
    scope = "monitors" if monitor else "daily"
    assert not (await call(view, readonly, "select_tools", group="monitors")).is_error
    assert view.get_tool(listing) and not view.get_tool(manage)
    await call(view, ctx, "select_tools", group="monitors")
    create = {"title": "check sources", **({"prompt": "agents"} if monitor else {})}
    assert (await call(view, readonly, manage, action="create", **create)).is_error
    assert (await call(view, ctx, manage, action="create", task_id="other", **create)).is_error
    assert (await call(view, ctx, manage, action="create", **({"title": "only"} if monitor else {}))).is_error
    task = json.loads((await call(view, ctx, manage, action="create", **create)).output)
    task_id = task["task_id"]
    for invalid in (
        {"action": "update", "task_id": task_id},
        {"action": "update", "task_id": task_id, "unknown": "field"},
        {"action": "delete", "title": "wrong"},
        {"action": "delete", "task_id": task_id, "enabled": True},
        {"action": "archive", "task_id": task_id},
    ):
        assert (await call(view, ctx, manage, **invalid)).is_error
    change = {"enabled": False} if monitor else {"status": "completed"}
    assert not (await call(view, ctx, manage, task_id=task_id, action="update", **change)).is_error
    rows = json.loads((await call(view, readonly, listing, scope=scope)).output)
    assert len(rows) == 1 and change.items() <= rows[0].items()
    if monitor:
        assert not gateway.cron_manager.get_job(task["cron_job_id"]).enabled
    assert (await call(view, readonly, manage, action="delete", task_id=task_id)).is_error
    assert not (await call(view, ctx, manage, action="delete", task_id=task_id)).is_error
    assert json.loads((await call(view, readonly, listing, scope=scope)).output) == []
    if monitor:
        assert gateway.cron_manager.get_job(task["cron_job_id"]) is None


async def test_review_persists_only_the_current_decision(gateway, tmp_path):
    view = chat_tools(gateway.agent_loop.tool_registry)
    ctx = ToolContext(tmp_path)
    gateway._watcher_store.add_items([WatchItem("one", "A paper")])
    await call(view, ctx, "select_tools", group="inbox")
    assert (await call(view, ctx, "watcher_review", item_id="one", action="accept", reason="oops")).is_error
    assert (await call(view, ctx, "watcher_review", item_id="none", action="accept")).is_error
    assert not (await call(view, ctx, "watcher_review", item_id="one", action="dismiss", reason="old")).is_error
    assert WatcherStore(tmp_path).get_status("one") == "dismissed"
    assert not (await call(view, ctx, "watcher_review", item_id="one", action="accept")).is_error
    assert WatcherStore(tmp_path).get_status("one") == "accepted"
    row = json.loads((tmp_path / "research/watcher/items.jsonl").read_text())
    assert "dismiss_reason" not in row
    assert gateway._paper_store.count() == 0


async def test_one_report_query_for_explicit_and_scheduled_windows(gateway, tmp_path):
    full = gateway.agent_loop.tool_registry
    watcher = gateway._watcher_workspace
    watcher.create_daily_task({"title": "Experiment", "date": "2026-08-22"})
    args = {"report_type": "daily", "timezone": "Asia/Shanghai"}
    ctx = ToolContext(tmp_path, mutation_scope="read_only")
    manual = await call(full, ctx, "watcher_report_prepare_run", **args, period_end="2026-08-22")
    scheduled = await call(full, ctx, "watcher_report_prepare_run", **args,
                           scheduled_run_at="2026-08-22T16:10:00+00:00")
    expected = watcher.report_context("daily", "2026-08-22", timezone="Asia/Shanghai")
    for result in (manual, scheduled):
        data = json.loads(result.output)
        assert all(data[k] == v for k, v in expected.items())
        assert data["daily_tasks"][0]["title"] == "Experiment"

async def test_report_completion_checks_real_activity_and_job_scope(gateway, tmp_path):
    full = gateway.agent_loop.tool_registry
    watcher = gateway._watcher_workspace
    name = "watcher_report_save"
    window = {"report_type": "daily", "timezone": "UTC",
              "period_start": "2026-08-22", "period_end": "2026-08-22"}
    assert (await call(full, ToolContext(tmp_path), name, **window)).is_error
    view = full.scoped({name}, managed=True)
    ctx = ToolContext(tmp_path, mutation_scope="write", managed_run=True)
    watcher.create_daily_task({"title": "Late progress", "date": "2026-08-22"})
    assert (await call(view, ctx, name, **window)).is_error
    assert not watcher.list_reports()
    assert not (await call(view, ctx, name, **window, content="Progress")).is_error
    assert len(watcher.list_reports()) == 1


async def test_task_listing_rejects_cross_scope_date(gateway, tmp_path):
    result = await call(gateway.agent_loop.tool_registry, ToolContext(tmp_path),
                        "watcher_task_list", scope="monitors", date="2026-08-22")
    assert result.is_error
