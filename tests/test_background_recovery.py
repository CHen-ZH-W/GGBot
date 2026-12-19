"""Failure-injection coverage for durable research background recovery."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx

from ggbot.agent.context import ContextBuilder
from ggbot.agent.loop import AgentLoop
from ggbot.bus.events import (
    AgentMessage,
    InboundMessage,
    MessageRole,
    ToolCall,
)
from ggbot.config import GGBotConfig
from ggbot.providers import openai_provider as openai_provider_module
from ggbot.providers.base import LLMProvider, LLMResponse
from ggbot.providers.openai_provider import OpenAIProvider
from ggbot.research.background_runs import DurableBackgroundRunManager
from ggbot.research.watcher.management_tools import create_management_tools
from ggbot.research.watcher.workspace import WatcherWorkspace, watcher_background_metadata
from ggbot.research.workflows import (
    DAGScheduler,
    DeepResearchWorkspace,
    create_deepresearch_tools,
    deepresearch_background_metadata,
)
from ggbot.session.manager import SessionManager
from ggbot.session.store import MemoryStore
from ggbot.tools.base import ToolContext
from ggbot.tools.registry import ToolRegistry


class ScriptedProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.tool_schemas: list[list[str]] = []

    @property
    def name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, **kwargs):
        self.tool_schemas.append([tool["name"] for tool in (tools or [])])
        if not self.responses:
            return LLMResponse(content="done")
        return self.responses.pop(0)


def _background_loop(
    tmp_path: Path,
    provider: LLMProvider,
    tools: list,
) -> AgentLoop:
    config = GGBotConfig()
    config.tools.workspace = str(tmp_path)
    registry = ToolRegistry(config.tools)
    registry.register_many(tools)
    return AgentLoop(
        config=config,
        session_manager=SessionManager(MemoryStore(config.workspace_path)),
        context_builder=ContextBuilder(config),
        provider=provider,
        tool_registry=registry,
    )


async def _no_background_reply(_message) -> None:
    raise AssertionError("suppressed background run must not reply")


def _failed_result(error: str = "ConnectError") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=SimpleNamespace(value="error"),
        error=error,
    )


def test_watcher_failure_is_persisted_and_republished_after_restart(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path)
    task = watcher.create_monitor_task({
        "title": "Recover monitor",
        "prompt": "Find relevant updates.",
    })
    manager = DurableBackgroundRunManager(
        tmp_path,
        watcher_workspace=watcher,
        retry_base_seconds=0,
    )
    inbound = InboundMessage(
        text=watcher.monitor_prompt(task),
        channel="webui",
        chat_id=f"watcher-{task['task_id']}",
        metadata=watcher_background_metadata(
            watcher_task_id=task["task_id"],
            manual_run=True,
        ),
    )

    assert manager.prepare_message(inbound) is inbound
    execution_id = inbound.metadata["background_execution_id"]
    asyncio.run(manager.on_run_started(inbound))

    # Simulate a process restart before AgentLoop can write a terminal state.
    restored = DurableBackgroundRunManager(
        tmp_path,
        watcher_workspace=watcher,
        retry_base_seconds=0,
    )
    interrupted = restored.get_run(execution_id)
    assert interrupted is not None
    assert interrupted["status"] == "retry_wait"
    assert interrupted["attempt_history"][0]["status"] == "interrupted"

    class RecordingGateway:
        def __init__(self) -> None:
            self.published: list[InboundMessage] = []

        async def publish(self, message: InboundMessage) -> None:
            self.published.append(message)

    gateway = RecordingGateway()
    assert asyncio.run(restored.retry_due(gateway)) == 1
    assert len(gateway.published) == 1
    retry = gateway.published[0]
    assert retry.metadata["background_execution_id"] == execution_id
    assert retry.metadata["recovery_run"] is True
    assert "repeat only incomplete work" in retry.text
    retry_policy = restored.execution_policy(retry)
    assert retry_policy is not None
    assert retry_policy["mutation_scope"] == "write"
    assert "watcher_monitor_record_run" in retry_policy["tool_names"]


def test_saved_watcher_report_wins_over_late_agent_error(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path)
    manager = DurableBackgroundRunManager(
        tmp_path,
        watcher_workspace=watcher,
        retry_base_seconds=0,
    )
    inbound = InboundMessage(
        text="Generate the daily report",
        channel="webui",
        chat_id="watcher-report-daily",
        metadata=watcher_background_metadata(
            watcher_report_type="daily",
            manual_run=True,
        ),
    )
    manager.prepare_message(inbound)
    asyncio.run(manager.on_run_started(inbound))
    watcher.save_report({
        "report_type": "daily",
        "period_end": watcher.today(),
        "content": "# 日报\n\n持久化完成。",
    })

    # A provider failure after watcher_report_save must not duplicate the report.
    asyncio.run(manager.on_run_finished(inbound, _failed_result("late disconnect"), ""))

    record = manager.get_run(inbound.metadata["background_execution_id"])
    assert record is not None
    assert record["status"] == "completed"
    assert record["attempts"] == 1
    assert len(watcher.list_reports("daily")) == 1


def test_agent_completion_without_watcher_artifact_enters_retry_wait(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path)
    manager = DurableBackgroundRunManager(
        tmp_path,
        watcher_workspace=watcher,
        retry_base_seconds=0,
    )
    inbound = InboundMessage(
        text="Generate the daily report",
        channel="webui",
        chat_id="watcher-report-daily",
        metadata=watcher_background_metadata(
            watcher_report_type="daily",
            manual_run=True,
        ),
    )
    manager.prepare_message(inbound)
    asyncio.run(manager.on_run_started(inbound))
    completed_agent = SimpleNamespace(
        stop_reason=SimpleNamespace(value="completed"),
        error="",
    )

    asyncio.run(manager.on_run_finished(inbound, completed_agent, ""))

    record = manager.get_run(inbound.metadata["background_execution_id"])
    assert record is not None
    assert record["status"] == "retry_wait"
    assert record["last_error"] == (
        "report ended without watcher_report_save"
    )


def test_managed_execution_policies_are_verified_and_least_privilege(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path)
    workflow = DeepResearchWorkspace(tmp_path)
    manager = DurableBackgroundRunManager(
        tmp_path,
        watcher_workspace=watcher,
        workflow_workspace=workflow,
    )

    for report_type in ("daily", "weekly", "monthly"):
        report = InboundMessage(
            text=watcher.report_prompt({
                "report_type": report_type,
                "timezone": "UTC",
                "period_end_policy": "previous_day",
            }),
            channel="webui",
            chat_id=f"watcher-report-{report_type}",
            metadata=watcher_background_metadata(
                watcher_report_type=report_type,
                manual_run=True,
            ),
        )
        manager.prepare_message(report)
        policy = manager.execution_policy(report)
        assert policy is not None
        assert policy["mutation_scope"] == "write"
        assert set(policy["tool_names"]) == {
            "watcher_report_prepare_run",
            "watcher_report_save",
        }

    monitor_task = watcher.create_monitor_task({
        "title": "Scoped monitor",
        "prompt": "Find relevant updates.",
        "auto_ingest": True,
    })
    monitor = InboundMessage(
        text=watcher.monitor_prompt(monitor_task),
        channel="webui",
        chat_id=f"watcher-{monitor_task['task_id']}",
        metadata=watcher_background_metadata(
            watcher_task_id=monitor_task["task_id"],
            manual_run=True,
        ),
    )
    manager.prepare_message(monitor)
    monitor_policy = manager.execution_policy(monitor)
    assert monitor_policy is not None
    assert {
        "watcher_monitor_prepare_run",
        "watcher_monitor_record_run",
        "paper_list",
        "paper_ingest",
        "watcher_fetch",
    }.issubset(set(monitor_policy["tool_names"]))

    fixed_task = watcher.create_monitor_task({
        "title": "Fixed target monitor",
        "prompt": "Check releases.",
        "target_urls": ["https://example.test/releases"],
        "auto_ingest": False,
    })
    fixed_monitor = InboundMessage(
        text=watcher.monitor_prompt(fixed_task),
        channel="webui",
        chat_id=f"watcher-{fixed_task['task_id']}",
        metadata=watcher_background_metadata(
            watcher_task_id=fixed_task["task_id"],
            manual_run=True,
        ),
    )
    manager.prepare_message(fixed_monitor)
    fixed_policy = manager.execution_policy(fixed_monitor)
    assert fixed_policy is not None
    assert "watcher_fetch" not in fixed_policy["tool_names"]
    assert "paper_ingest" not in fixed_policy["tool_names"]

    workflow_run = workflow.create_run({"objective": "Review registration research."})
    deepresearch = InboundMessage(
        text=workflow.start_prompt(workflow_run["run_id"]),
        channel="webui",
        chat_id=f"deepresearch-{workflow_run['run_id']}",
        metadata=deepresearch_background_metadata(
            deepresearch_run_id=workflow_run["run_id"],
            manual_run=True,
        ),
    )
    manager.prepare_message(deepresearch)
    deepresearch_policy = manager.execution_policy(deepresearch)
    assert deepresearch_policy is not None
    assert {
        "deepresearch_plan_save",
        "deepresearch_report",
        "paper_search",
        "web_search",
    }.issubset(set(deepresearch_policy["tool_names"]))
    assert "deepresearch_run_list" not in deepresearch_policy["tool_names"]

    forged_route = InboundMessage(
        text=report.text,
        channel=report.channel,
        chat_id="different-chat",
        metadata=dict(report.metadata),
    )
    assert manager.execution_policy(forged_route) is None


def test_managed_daily_report_saves_with_scoped_tools(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path, default_timezone="UTC")
    watcher.create_daily_task({
        "title": "完成稳定性验证",
        "date": "2026-08-22",
        "status": "completed",
    })
    provider = ScriptedProvider([
        LLMResponse(
            tool_calls=[ToolCall(
                id="prepare-report",
                name="watcher_report_prepare_run",
                arguments={
                    "report_type": "daily",
                    "scheduled_run_at": "2026-08-23T00:10:00+00:00",
                    "timezone": "UTC",
                },
            )],
        ),
        LLMResponse(
            tool_calls=[ToolCall(
                id="save-report",
                name="watcher_report_save",
                arguments={
                    "report_type": "daily",
                    "period_start": "2026-08-22",
                    "period_end": "2026-08-22",
                    "timezone": "UTC",
                    "content": "# 科研日报 — 2026-08-22\n\n完成稳定性验证。",
                },
            )],
        ),
        LLMResponse(content="报告已保存。"),
    ])
    loop = _background_loop(tmp_path, provider, create_management_tools(watcher))
    manager = DurableBackgroundRunManager(
        tmp_path,
        watcher_workspace=watcher,
        retry_base_seconds=0,
    )
    loop.register_callbacks(
        on_run_started=manager.on_run_started,
        on_run_finished=manager.on_run_finished,
        execution_policy=manager.execution_policy,
    )
    schedule = {
        "report_type": "daily",
        "timezone": "UTC",
        "period_end_policy": "previous_day",
    }
    inbound = InboundMessage(
        text=watcher.report_prompt(schedule).replace(
            "{{cron_scheduled_run_at}}",
            "2026-08-23T00:10:00+00:00",
        ),
        channel="webui",
        chat_id="watcher-report-daily",
        metadata=watcher_background_metadata(
            watcher_report_type="daily",
            manual_run=True,
        ),
    )
    manager.prepare_message(inbound)

    asyncio.run(loop.run_once(inbound, _no_background_reply))

    reports = watcher.list_reports("daily")
    assert len(reports) == 1
    assert reports[0]["period_end"] == "2026-08-22"
    record = manager.get_run(inbound.metadata["background_execution_id"])
    assert record is not None
    assert record["status"] == "completed"
    closed_policy = manager.execution_policy(inbound)
    assert closed_policy is None
    assert loop._tool_registry_for_run(inbound, execution_policy=closed_policy).list_tools() == []
    assert all(set(names) == {
        "watcher_report_prepare_run",
        "watcher_report_save",
    } for names in provider.tool_schemas)


def test_managed_empty_report_is_completed_without_visible_report(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path, default_timezone="UTC")
    provider = ScriptedProvider([
        LLMResponse(
            tool_calls=[ToolCall(
                id="prepare-report",
                name="watcher_report_prepare_run",
                arguments={
                    "report_type": "daily",
                    "scheduled_run_at": "2026-08-23T00:10:00+00:00",
                    "timezone": "UTC",
                },
            )],
        ),
        LLMResponse(
            tool_calls=[ToolCall(
                id="skip-report",
                name="watcher_report_save",
                arguments={
                    "report_type": "daily",
                    "period_start": "2026-08-22",
                    "period_end": "2026-08-22",
                    "timezone": "UTC",
                },
            )],
        ),
        LLMResponse(content="本周期无工作，已跳过报告。"),
    ])
    loop = _background_loop(tmp_path, provider, create_management_tools(watcher))
    manager = DurableBackgroundRunManager(
        tmp_path,
        watcher_workspace=watcher,
        retry_base_seconds=0,
    )
    loop.register_callbacks(
        on_run_started=manager.on_run_started,
        on_run_finished=manager.on_run_finished,
        execution_policy=manager.execution_policy,
    )
    inbound = InboundMessage(
        text=watcher.report_prompt({
            "report_type": "daily",
            "timezone": "UTC",
            "period_end_policy": "previous_day",
        }).replace(
            "{{cron_scheduled_run_at}}",
            "2026-08-23T00:10:00+00:00",
        ),
        channel="webui",
        chat_id="watcher-report-daily",
        metadata=watcher_background_metadata(
            watcher_report_type="daily",
            manual_run=True,
        ),
    )
    manager.prepare_message(inbound)

    asyncio.run(loop.run_once(inbound, _no_background_reply))

    assert watcher.list_reports("daily") == []
    raw_reports = [
        json.loads(line)
        for line in (tmp_path / "research" / "watcher" / "reports.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert raw_reports[0]["status"] == "skipped"
    assert raw_reports[0]["skip_reason"] == "no_activity"
    record = manager.get_run(inbound.metadata["background_execution_id"])
    assert record is not None
    assert record["status"] == "completed"
    assert record["last_error"] == ""
    assert record["completion_detail"] == (
        "No activity in this period. Report was not generated."
    )
    schedule = watcher.get_report_schedule("daily")
    assert schedule is not None
    assert schedule["execution"]["completion_detail"] == record["completion_detail"]


def test_managed_manual_monitor_records_success_with_scoped_tools(tmp_path: Path):
    watcher = WatcherWorkspace(tmp_path)
    task = watcher.create_monitor_task({
        "title": "Manual monitor",
        "prompt": "Find relevant updates.",
        "start_at": "2026-08-22T00:00:00+00:00",
    })
    provider = ScriptedProvider([
        LLMResponse(
            tool_calls=[ToolCall(
                id="prepare-monitor",
                name="watcher_monitor_prepare_run",
                arguments={"task_id": task["task_id"]},
            )],
        ),
        LLMResponse(
            tool_calls=[ToolCall(
                id="record-monitor",
                name="watcher_monitor_record_run",
                arguments={
                    "task_id": task["task_id"],
                    "status": "success",
                    "summary": "The complete window was checked; no updates found.",
                    "window_end": "2026-08-23T00:00:00+00:00",
                    "matched_items": [],
                },
            )],
        ),
        LLMResponse(content="监控结果已记录。"),
    ])
    loop = _background_loop(tmp_path, provider, create_management_tools(watcher))
    manager = DurableBackgroundRunManager(
        tmp_path,
        watcher_workspace=watcher,
        retry_base_seconds=0,
    )
    loop.register_callbacks(
        on_run_started=manager.on_run_started,
        on_run_finished=manager.on_run_finished,
        execution_policy=manager.execution_policy,
    )
    inbound = InboundMessage(
        text=watcher.monitor_prompt(task),
        channel="webui",
        chat_id=f"watcher-{task['task_id']}",
        metadata=watcher_background_metadata(
            watcher_task_id=task["task_id"],
            manual_run=True,
        ),
    )
    manager.prepare_message(inbound)

    asyncio.run(loop.run_once(inbound, _no_background_reply))

    record = manager.get_run(inbound.metadata["background_execution_id"])
    assert record is not None
    assert record["status"] == "completed"
    assert watcher.get_monitor_task(task["task_id"])["cursor_at"] == (
        "2026-08-23T00:00:00+00:00"
    )
    assert all(set(names) == {
        "watcher_monitor_prepare_run",
        "watcher_monitor_record_run",
    } for names in provider.tool_schemas)


def test_managed_deepresearch_can_save_plan_with_scoped_write_policy(tmp_path: Path):
    workflow = DeepResearchWorkspace(tmp_path)
    run = workflow.create_run({"objective": "Review point cloud registration."})
    run_id = run["run_id"]
    prompt = workflow.start_prompt(run_id)
    provider = ScriptedProvider([
        LLMResponse(
            tool_calls=[ToolCall(
                id="save-plan",
                name="deepresearch_plan_save",
                arguments={
                    "run_id": run_id,
                    "research_brief": {"objective": "Review registration."},
                    "tasks": [{
                        "task_id": "T1",
                        "question": "Which registration methods are best supported?",
                        "dependencies": [],
                    }],
                },
            )],
        ),
        LLMResponse(content="计划已保存，等待下一轮执行。"),
    ])
    loop = _background_loop(tmp_path, provider, create_deepresearch_tools(workflow))
    manager = DurableBackgroundRunManager(
        tmp_path,
        workflow_workspace=workflow,
        retry_base_seconds=0,
    )
    loop.register_callbacks(
        on_run_started=manager.on_run_started,
        on_run_finished=manager.on_run_finished,
        execution_policy=manager.execution_policy,
    )
    inbound = InboundMessage(
        text=prompt,
        channel="webui",
        chat_id=f"deepresearch-{run_id}",
        metadata=deepresearch_background_metadata(
            deepresearch_run_id=run_id,
            manual_run=True,
        ),
    )
    manager.prepare_message(inbound)

    asyncio.run(loop.run_once(inbound, _no_background_reply))

    saved = workflow.get_run(run_id)
    assert saved is not None
    assert [task["task_id"] for task in saved["tasks"]] == ["T1"]
    assert "deepresearch_plan_save" in provider.tool_schemas[0]
    assert "deepresearch_run_list" not in provider.tool_schemas[0]
    record = manager.get_run(inbound.metadata["background_execution_id"])
    assert record is not None
    assert record["status"] == "retry_wait"


def test_deepresearch_resume_keeps_completed_nodes_and_requeues_interruption(tmp_path: Path):
    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({"objective": "Recover a partial DAG."})
    run_id = run["run_id"]
    workspace.save_plan(run_id, {
        "tasks": [
            {"task_id": "T1", "question": "Already completed evidence."},
            {"task_id": "T2", "question": "Interrupted evidence."},
        ],
    })
    workspace.update_task(run_id, {"task_id": "T1", "status": "completed"})
    workspace.mark_task_running(run_id, "T2")

    prompt = workspace.start_prompt(run_id, recovery_error="network disconnected")
    recovered = workspace.get_run(run_id)
    assert recovered is not None
    tasks = {task["task_id"]: task for task in recovered["tasks"]}
    assert tasks["T1"]["status"] == "completed"
    assert tasks["T2"]["status"] == "pending"
    assert tasks["T2"]["attempts"] == 1
    assert tasks["T2"]["cycle_attempts"] == 0
    assert tasks["T2"]["attempt_history"][0]["status"] == "interrupted"
    assert "Do not call deepresearch_plan_save again" in prompt
    assert "do not repeat completed tasks" in prompt


def test_deepresearch_outer_recovery_requeues_retry_exhausted_failed_node(tmp_path: Path):
    class AlwaysFailWorker:
        async def run_task(self, task, run, context):
            raise ConnectionError("paper endpoint offline")

    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({"objective": "Recover a failed DAG node."})
    run_id = run["run_id"]
    workspace.save_plan(run_id, {
        "tasks": [{"task_id": "T1", "question": "Fetch paper evidence."}],
    })
    scheduler = DAGScheduler(workspace, AlwaysFailWorker(), max_retries=1)
    asyncio.run(scheduler.run_ready_tasks(run_id))
    asyncio.run(scheduler.run_ready_tasks(run_id))
    failed = workspace.get_run(run_id)["tasks"][0]
    assert failed["status"] == "failed"
    assert failed["attempts"] == 2
    assert failed["retryable"] is True

    workspace.start_prompt(run_id, recovery_error="outer agent retry")
    recovered = workspace.get_run(run_id)["tasks"][0]

    assert recovered["status"] == "pending"
    assert recovered["attempts"] == 2
    assert recovered["cycle_attempts"] == 0
    assert recovered["recovery_attempts"] == 1


def test_duplicate_deepresearch_start_does_not_reset_active_node(tmp_path: Path):
    workspace = DeepResearchWorkspace(tmp_path)
    run = workspace.create_run({"objective": "Keep the active attempt stable."})
    run_id = run["run_id"]
    workspace.save_plan(run_id, {
        "tasks": [{"task_id": "T1", "question": "Active evidence search."}],
    })
    workspace.mark_task_running(run_id, "T1")
    workspace.update_background_execution({
        "target_id": run_id,
        "execution_id": "bg_active",
        "status": "running",
        "attempts": 1,
        "max_attempts": 3,
        "updated_at": "now",
    })

    workspace.start_prompt(run_id)
    task = workspace.get_run(run_id)["tasks"][0]

    assert task["status"] == "running"
    assert task["recovery_attempts"] == 0


def test_openai_network_errors_are_retryable_but_bad_requests_are_not():
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    connect = httpx.ConnectError("", request=request)
    timeout = httpx.ReadTimeout("temporary", request=request)
    bad_response = httpx.Response(400, request=request)
    bad_request = httpx.HTTPStatusError(
        "bad request",
        request=request,
        response=bad_response,
    )
    unavailable_response = httpx.Response(503, request=request)
    unavailable = httpx.HTTPStatusError(
        "unavailable",
        request=request,
        response=unavailable_response,
    )

    assert OpenAIProvider._is_retryable_exception(connect) is True
    assert OpenAIProvider._is_retryable_exception(timeout) is True
    assert OpenAIProvider._is_retryable_exception(unavailable) is True
    assert OpenAIProvider._is_retryable_exception(bad_request) is False


def test_openai_non_stream_connect_error_retries(monkeypatch):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    class FlakyHTTP:
        is_closed = False

        def __init__(self) -> None:
            self.calls = 0

        async def post(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise httpx.ConnectError("", request=request)
            return httpx.Response(
                200,
                request=request,
                json={
                    "choices": [{
                        "message": {"role": "assistant", "content": "recovered"},
                        "finish_reason": "stop",
                    }],
                    "usage": {},
                },
            )

    monkeypatch.setattr(openai_provider_module, "_RETRY_BASE_DELAY", 0.0)
    provider = OpenAIProvider(api_key="test")
    provider._client = FlakyHTTP()  # type: ignore[assignment]

    result = asyncio.run(provider.chat([
        AgentMessage(role=MessageRole.USER, content="retry"),
    ]))

    assert result.content == "recovered"
    assert provider._client.calls == 2  # type: ignore[union-attr]


def test_openai_stream_setup_retries_before_first_delta(monkeypatch):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    class FlakyStreamingProvider(OpenAIProvider):
        def __init__(self) -> None:
            super().__init__(api_key="test")
            self.calls = 0

        async def _stream_response(self, payload, headers, on_delta):
            self.calls += 1
            if self.calls == 1:
                raise httpx.ConnectError("", request=request)
            await on_delta("recovered")
            return LLMResponse(content="recovered")

    monkeypatch.setattr(openai_provider_module, "_RETRY_BASE_DELAY", 0.0)
    provider = FlakyStreamingProvider()
    deltas: list[str] = []

    async def run() -> LLMResponse:
        async def on_delta(text: str) -> None:
            deltas.append(text)

        return await provider.chat(
            [AgentMessage(role=MessageRole.USER, content="retry stream")],
            on_delta=on_delta,
        )

    result = asyncio.run(run())

    assert result.content == "recovered"
    assert provider.calls == 2
    assert deltas == ["recovered"]


def test_agent_loop_lifecycle_persists_background_provider_failure(tmp_path: Path):
    class FailingProvider(LLMProvider):
        def __init__(self) -> None:
            self.on_delta_values: list[object] = []

        @property
        def name(self) -> str:
            return "failing"

        async def chat(self, messages, **kwargs):
            self.on_delta_values.append(kwargs.get("on_delta"))
            raise ConnectionError("offline")

    config = GGBotConfig()
    config.tools.workspace = str(tmp_path)
    provider = FailingProvider()
    store = MemoryStore(config.workspace_path)
    loop = AgentLoop(
        config=config,
        session_manager=SessionManager(store),
        context_builder=ContextBuilder(config),
        provider=provider,
        tool_registry=ToolRegistry(config.tools),
    )
    watcher = WatcherWorkspace(tmp_path)
    task = watcher.create_monitor_task({
        "title": "Lifecycle monitor",
        "prompt": "Find updates.",
    })
    manager = DurableBackgroundRunManager(
        tmp_path,
        watcher_workspace=watcher,
        retry_base_seconds=0,
    )
    loop.register_callbacks(
        on_run_started=manager.on_run_started,
        on_run_finished=manager.on_run_finished,
    )
    inbound = InboundMessage(
        text=watcher.monitor_prompt(task),
        channel="webui",
        chat_id=f"watcher-{task['task_id']}",
        metadata=watcher_background_metadata(watcher_task_id=task["task_id"]),
    )
    manager.prepare_message(inbound)

    async def run() -> None:
        async def reply(_message) -> None:
            raise AssertionError("suppressed background run must not reply")

        await loop.run_once(inbound, reply)

    asyncio.run(run())

    record = manager.get_run(inbound.metadata["background_execution_id"])
    assert record is not None
    assert record["status"] == "retry_wait"
    assert record["last_error"] == "offline"
    assert provider.on_delta_values == [None]


def test_bus_refusal_preserves_retry_without_spending_attempt(tmp_path):
    from ggbot.bus.queue import MessageBus
    from ggbot.gateway import Gateway

    watcher = WatcherWorkspace(tmp_path)
    task = watcher.create_monitor_task({"title": "Delivery", "prompt": "Find updates"})
    manager = DurableBackgroundRunManager(tmp_path, watcher_workspace=watcher, retry_base_seconds=0)
    inbound = InboundMessage(
        text=watcher.monitor_prompt(task), channel="webui", chat_id="watcher-busy",
        metadata=watcher_background_metadata(watcher_task_id=task["task_id"], manual_run=True),
    )
    gateway = SimpleNamespace(
        _background_run_manager=manager, message_bus=MessageBus(max_concurrent_sessions=0),
        agent_loop=SimpleNamespace(),
    )
    gateway.publish = Gateway.publish.__get__(gateway)
    assert not asyncio.run(gateway.publish(inbound))
    assert asyncio.run(manager.retry_due(gateway)) == 0
    record = manager.get_run(inbound.metadata["background_execution_id"])
    assert record["status"] == "retry_wait"
    assert record["attempts"] == 0

async def test_verified_policy_binds_targets_in_both_schema_and_execution(tmp_path):
    watcher = WatcherWorkspace(tmp_path)
    workflow = DeepResearchWorkspace(tmp_path)
    manager = DurableBackgroundRunManager(tmp_path, watcher_workspace=watcher, workflow_workspace=workflow)
    loop = _background_loop(tmp_path, ScriptedProvider([]),
                            create_management_tools(watcher) + create_deepresearch_tools(workflow))
    monitor = watcher.create_monitor_task({"title": "one", "prompt": "topic"})["task_id"]
    other_monitor = watcher.create_monitor_task({"title": "two", "prompt": "other"})["task_id"]
    run = workflow.create_run({"objective": "one"})["run_id"]
    other_run = workflow.create_run({"objective": "two"})["run_id"]
    ctx = ToolContext(tmp_path, managed_run=True, mutation_scope="write")
    for metadata, name, key, target, other, fields in [
        (watcher_background_metadata(watcher_task_id=monitor, manual_run=True),
         "watcher_monitor_prepare_run", "task_id", monitor, other_monitor, {}),
        (watcher_background_metadata(watcher_report_type="daily", manual_run=True),
         "watcher_report_prepare_run", "report_type", "daily", "weekly", {}),
        (deepresearch_background_metadata(deepresearch_run_id=run, manual_run=True),
         "deepresearch_plan_save", "run_id", run, other_run, {"tasks": [{"question": "Plan"}]}),
    ]:
        inbound = InboundMessage(text="run", channel="webui", chat_id=f"job-{target}", metadata=metadata)
        manager.prepare_message(inbound)
        view = loop._tool_registry_for_run(inbound, execution_policy=manager.execution_policy(inbound))
        schema = next(s for s in view.get_schemas() if s["name"] == name)
        assert schema["parameters"]["properties"][key]["const"] == target
        wrong = ToolCall("cross", name, {key: other, **fields})
        assert not view.validate(wrong)[0]
        assert (await view.execute(wrong, ctx)).is_error
        assert (await view.scoped({name}).execute(wrong, ctx)).is_error
        assert view.validate(ToolCall("own", name, {key: target, **fields}))[0]
    assert not workflow.get_run(other_run)["tasks"]


def test_retry_refreshes_watcher_tools_and_keeps_the_original_cron_slot(tmp_path):
    watcher = WatcherWorkspace(tmp_path)
    task = watcher.create_monitor_task({"title": "Watch releases", "prompt": "Topic"})
    manager = DurableBackgroundRunManager(tmp_path, watcher_workspace=watcher)
    slot = "2026-08-23T00:10:00+00:00"
    for kind, target, expected in [
        ("watcher_monitor", task["task_id"], "watcher_monitor_prepare_run"),
        ("watcher_report", "daily", "watcher_report_save"),
    ]:
        retry = manager._retry_message({
            "execution_id": "retry", "target_id": target, "kind": kind,
            "text": "outdated instructions", "metadata": {"cron_scheduled_run_at": slot},
        })
        assert expected in retry.text and "outdated instructions" not in retry.text
        if kind == "watcher_report":
            assert slot in retry.text and "省略 content" in retry.text
