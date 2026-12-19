"""WebUI session lifecycle, history and title generation."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from ggbot.bus.events import (
    AgentMessage,
    ChatResponse,
    InboundMessage,
    MessageRole,
    OutboundMessage,
    ToolCall,
)
from ggbot.channels.http_channel import HTTPChannel
from tests.http_channel_fixtures import BlockingAgentLoop, MockGateway, asgi_request_json


class TitleProvider:
    def __init__(self, title: str) -> None:
        self.title = title
        self.calls: list[tuple[list[AgentMessage], dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return "title-provider"

    async def chat(self, messages: list[AgentMessage], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        return ChatResponse(content=self.title)


class ToolCallingTitleProvider(TitleProvider):
    async def chat(self, messages: list[AgentMessage], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        return ChatResponse(
            content="RAG health check",
            tool_calls=[
                ToolCall(id="title-tool-call", name="paper_rag_status", arguments={})
            ],
        )


class SlowThenFastTitleProvider:
    def __init__(self, title: str) -> None:
        self.title = title
        self.calls: list[tuple[list[AgentMessage], dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return "slow-then-fast-title-provider"

    async def chat(self, messages: list[AgentMessage], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        if len(self.calls) == 1:
            await asyncio.sleep(1.0)
        return ChatResponse(content=self.title)


class EmptyThenTitleProvider:
    def __init__(self, title: str) -> None:
        self.title = title
        self.calls: list[tuple[list[AgentMessage], dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return "empty-then-title-provider"

    async def chat(self, messages: list[AgentMessage], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        if len(self.calls) == 1:
            return ChatResponse(content="Title:")
        return ChatResponse(content=self.title)


class AlwaysEmptyTitleProvider:
    def __init__(self) -> None:
        self.calls: list[tuple[list[AgentMessage], dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return "always-empty-title-provider"

    async def chat(self, messages: list[AgentMessage], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        return ChatResponse(content="Title:")


class StreamOnlyTitleProvider:
    def __init__(self, title: str) -> None:
        self.title = title
        self.calls: list[tuple[list[AgentMessage], dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return "stream-only-title-provider"

    async def chat(self, messages: list[AgentMessage], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        on_delta = kwargs.get("on_delta")
        if on_delta is None:
            return ChatResponse(content=None)
        await on_delta(self.title)
        return ChatResponse(content=None)


class StreamThenHangTitleProvider:
    def __init__(self, title: str) -> None:
        self.title = title
        self.calls: list[tuple[list[AgentMessage], dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return "stream-then-hang-title-provider"

    async def chat(self, messages: list[AgentMessage], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        await kwargs["on_delta"](self.title)
        await asyncio.sleep(60)
        return ChatResponse(content=None)


class TestSessions:
    def test_session_messages_preserve_background_presentation_metadata(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        mgr = gateway.agent_loop.session_manager
        session = mgr.create_or_load("webui:batch-process", channel="webui")
        mgr.append_message(
            session,
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content="Original batch details",
                metadata={
                    "background_event": "paper_batch_completed",
                    "presentation": "collapsed_process_detail",
                    "batch_id": "batch_123",
                },
            ),
            auto_save=False,
        )
        mgr.save(session, fsync=False)

        status, data = asgi_request_json(
            channel,
            "GET",
            "/api/sessions/webui%3Abatch-process/messages",
        )

        assert status == 200
        assert data["messages"][0]["metadata"] == {
            "background_event": "paper_batch_completed",
            "presentation": "collapsed_process_detail",
            "batch_id": "batch_123",
        }

    def test_list_sessions_uses_placeholder_without_model_title(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        mgr = gateway.agent_loop.session_manager
        session = mgr.create_or_load("webui:c1", channel="webui")
        mgr.append_message(
            session,
            AgentMessage(
                role=MessageRole.USER,
                content="Build a RAG evaluation plan for agent memory, with metrics.",
            ),
            auto_save=False,
        )
        mgr.save(session, fsync=False)

        status, data = asgi_request_json(channel, "GET", "/api/sessions")
        assert status == 200
        sessions = data["sessions"]
        assert sessions == [
            {
                "session_key": "webui:c1",
                "chat_id": "c1",
                "message_count": 1,
                "title": "Chat c1",
                "title_source": "placeholder",
                "active": False,
            }
        ]

    def test_patch_session_title_persists_manual_title(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        mgr = gateway.agent_loop.session_manager
        session = mgr.create_or_load("webui:c2", channel="webui")
        mgr.append_message(
            session,
            AgentMessage(role=MessageRole.USER, content="Original automatic title candidate"),
            auto_save=False,
        )
        mgr.save(session, fsync=False)

        status, data = asgi_request_json(
            channel,
            "PATCH",
            "/api/sessions/webui%3Ac2",
            json={"title": "Paper triage"},
        )
        assert status == 200
        assert data["title"] == "Paper triage"

        loaded = mgr.store.load("webui:c2")
        assert loaded is not None
        assert loaded.metadata["title"] == "Paper triage"
        assert loaded.metadata["title_source"] == "manual"

    def test_webui_chat_generates_model_title_and_keeps_manual_title(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        channel.config["title_model"] = "fast-title"
        provider = TitleProvider("RAG Memory Metrics")
        gateway.agent_loop.provider = provider

        async def generate_title() -> None:
            title = await channel._ensure_webui_session_title(
                "c3",
                "Summarize recent RAG failures for my research notes",
            )
            assert title is None
            task = channel._title_tasks["webui:c3"]
            await task

        asyncio.run(generate_title())
        session = gateway.agent_loop.session_manager.store.load("webui:c3")
        assert session is not None
        assert session.metadata["title"] == "RAG Memory Metrics"
        assert session.metadata["title_source"] == "model"
        assert provider.calls
        assert provider.calls[0][1]["model"] == "fast-title"
        assert provider.calls[0][1]["temperature"] == 0.2
        assert provider.calls[0][1]["max_tokens"] is None
        assert provider.calls[0][1]["tools"] == []

        session = channel._update_webui_session_title("webui:c3", "Manual research title")
        assert session.metadata["title_source"] == "manual"

        title = asyncio.run(channel._ensure_webui_session_title(
            "c3",
            "This later message should not replace the title",
        ))
        assert title == "Manual research title"
        assert len(provider.calls) == 1

    def test_webui_title_uses_prompt_without_default_output_limits(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        generated = (
            "A deliberately complete semantic title returned by the configured model"
        )
        provider = TitleProvider(generated)
        gateway.agent_loop.provider = provider

        async def generate_title() -> None:
            await channel._ensure_webui_session_title(
                "unlimited-title",
                "请为这个复杂但明确的问题生成一个简短扼要的语义标题",
            )
            await channel._title_tasks["webui:unlimited-title"]

        asyncio.run(generate_title())
        session = gateway.agent_loop.session_manager.store.load(
            "webui:unlimited-title"
        )
        assert session is not None
        assert session.metadata["title"] == generated
        assert provider.calls[0][1]["max_tokens"] is None
        system_prompt = provider.calls[0][0][0].content
        assert "concise" in system_prompt
        assert "brief" in system_prompt
        assert "only task" in system_prompt
        assert "call or suggest tools" in system_prompt
        assert "research/RAG operations" in system_prompt

    def test_webui_title_blocks_provider_tool_calls(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
        caplog: pytest.LogCaptureFixture,
    ):
        channel._gateway = gateway
        provider = ToolCallingTitleProvider("unused")
        gateway.agent_loop.provider = provider

        async def generate_title() -> None:
            await channel._ensure_webui_session_title(
                "title-tool-block",
                "请调用 paper_rag_status 检查真实 Chroma 健康状态",
            )
            await channel._title_tasks["webui:title-tool-block"]

        with caplog.at_level("WARNING"):
            asyncio.run(generate_title())

        session = gateway.agent_loop.session_manager.store.load(
            "webui:title-tool-block"
        )
        assert session is not None
        assert session.metadata["title_source"] == "placeholder"
        assert "title" not in session.metadata
        assert provider.calls[0][1]["tools"] == []
        assert "webui_title_tool_call_blocked" in caplog.text
        assert "paper_rag_status" in caplog.text

    def test_webui_title_retry_after_initial_timeout(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        channel.config["title_timeout_seconds"] = 0.01
        channel.config["title_retry_timeout_seconds"] = 1.0
        provider = SlowThenFastTitleProvider("Agent Trends")
        gateway.agent_loop.provider = provider

        async def generate_title() -> None:
            title = await channel._ensure_webui_session_title(
                "c5",
                "分析一下agent目前的发展趋势",
            )
            assert title is None
            await channel._title_tasks["webui:c5"]
            session = gateway.agent_loop.session_manager.store.load("webui:c5")
            assert session is not None
            assert session.metadata["title_source"] == "placeholder"

            await channel._finalize_webui_session_title(
                "c5",
                "分析一下agent目前的发展趋势",
            )
            await channel._title_tasks["webui:c5"]

        asyncio.run(generate_title())
        session = gateway.agent_loop.session_manager.store.load("webui:c5")
        assert session is not None
        assert session.metadata["title"] == "Agent Trends"
        assert session.metadata["title_source"] == "model"
        assert len(provider.calls) == 2

    def test_webui_title_uses_visible_stream_deltas(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        provider = StreamOnlyTitleProvider("修复标题流")
        gateway.agent_loop.provider = provider

        async def generate_title() -> None:
            title = await channel._ensure_webui_session_title(
                "stream-title",
                "为什么同样的 API，标题生成结果不同",
            )
            assert title is None
            await channel._title_tasks["webui:stream-title"]

        asyncio.run(generate_title())
        session = gateway.agent_loop.session_manager.store.load("webui:stream-title")
        assert session is not None
        assert session.metadata["title"] == "修复标题流"
        assert session.metadata["title_source"] == "model"
        assert provider.calls[0][1]["on_delta"] is not None

    def test_webui_title_starts_immediately_while_chat_is_active(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        provider = TitleProvider("批量论文导入失败")
        gateway.agent_loop.provider = provider

        async def generate_title() -> None:
            title = await channel._ensure_webui_session_title(
                "active-title",
                "批量导入论文时为什么有几篇直接失败",
            )
            assert title is None
            session_key = "webui:active-title"
            marker = asyncio.current_task()
            assert marker is not None
            channel._active_runs[session_key] = {marker}
            await channel._title_tasks[session_key]
            assert len(provider.calls) == 1

        asyncio.run(generate_title())
        session = gateway.agent_loop.session_manager.store.load("webui:active-title")
        assert session is not None
        assert session.metadata["title"] == "批量论文导入失败"
        assert session.metadata["title_source"] == "model"
        assert provider.calls[0][1]["max_tokens"] is None

    def test_webui_title_persists_streamed_title_before_hung_stream_times_out(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        channel.config["title_timeout_seconds"] = 1.0
        channel.config["title_stream_settle_seconds"] = 0.01
        provider = StreamThenHangTitleProvider("快速会话命名")
        gateway.agent_loop.provider = provider

        async def generate_title() -> None:
            title = await channel._ensure_webui_session_title(
                "stream-hang",
                "为什么标题已经收到内容还要等待连接结束",
            )
            assert title is None
            await asyncio.sleep(0.05)
            session = gateway.agent_loop.session_manager.store.load("webui:stream-hang")
            assert session is not None
            assert session.metadata["title"] == "快速会话命名"
            task = channel._title_tasks["webui:stream-hang"]
            assert not task.done()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        asyncio.run(generate_title())

    def test_webui_title_finalize_schedules_retry_without_blocking_chat(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        provider = SlowThenFastTitleProvider("后台标题重试")
        gateway.agent_loop.provider = provider
        mgr = gateway.agent_loop.session_manager
        session = mgr.create_or_load("webui:nonblocking-title", channel="webui")
        session.metadata["title_source"] = "placeholder"
        mgr.save(session, fsync=False)

        async def finalize_title() -> None:
            await channel._finalize_webui_session_title(
                "nonblocking-title",
                "标题失败后的重试不应该阻塞后续消息",
            )
            task = channel._title_tasks["webui:nonblocking-title"]
            assert not task.done()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        asyncio.run(finalize_title())

    def test_webui_title_retry_after_empty_model_title(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        provider = EmptyThenTitleProvider("修复会话标题")
        gateway.agent_loop.provider = provider

        async def generate_title() -> None:
            title = await channel._ensure_webui_session_title(
                "c6",
                "目前会话标题生成还是出问题，参考 pibot 的处理方式",
            )
            assert title is None
            await channel._title_tasks["webui:c6"]
            session = gateway.agent_loop.session_manager.store.load("webui:c6")
            assert session is not None
            assert session.metadata["title_source"] == "placeholder"

            await channel._finalize_webui_session_title(
                "c6",
                "目前会话标题生成还是出问题，参考 pibot 的处理方式",
            )
            await channel._title_tasks["webui:c6"]

        asyncio.run(generate_title())
        session = gateway.agent_loop.session_manager.store.load("webui:c6")
        assert session is not None
        assert session.metadata["title"] == "修复会话标题"
        assert session.metadata["title_source"] == "model"
        assert len(provider.calls) == 2
        assert provider.calls[0][1]["max_tokens"] is None
        assert provider.calls[1][1]["max_tokens"] is None

    def test_webui_empty_title_gets_retry_cooldown(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        async def run() -> None:
            channel._gateway = gateway
            channel.config["title_empty_retry_seconds"] = 600.0
            provider = AlwaysEmptyTitleProvider()
            gateway.agent_loop.provider = provider
            mgr = gateway.agent_loop.session_manager
            session = mgr.create_or_load("webui:c7", channel="webui")
            mgr.append_message(
                session,
                AgentMessage(role=MessageRole.USER, content="会话标题还是一直生成失败"),
                auto_save=False,
            )
            mgr.save(session, fsync=False)

            transport = httpx.ASGITransport(app=channel._app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                first = await client.get("/api/sessions")
                assert first.status_code == 200
                await channel._title_tasks["webui:c7"]
                second = await client.get("/api/sessions")
                assert second.status_code == 200

            loaded = mgr.store.load("webui:c7")
            assert loaded is not None
            assert loaded.metadata["title_source"] == "placeholder"
            assert loaded.metadata["title_failure_count"] == 1
            assert loaded.metadata["title_retry_after"] > time.time()
            assert len(provider.calls) == 1

        asyncio.run(run())

    def test_webui_title_reports_final_empty_without_fake_title(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
        caplog: pytest.LogCaptureFixture,
    ):
        channel._gateway = gateway
        provider = AlwaysEmptyTitleProvider()
        gateway.agent_loop.provider = provider

        async def generate_title() -> None:
            title = await channel._ensure_webui_session_title(
                "c8",
                "目前会话标题生成还是出问题，没能解决好",
            )
            assert title is None
            await channel._title_tasks["webui:c8"]
            await channel._finalize_webui_session_title(
                "c8",
                "目前会话标题生成还是出问题，没能解决好",
            )
            await channel._title_tasks["webui:c8"]

        asyncio.run(generate_title())
        session = gateway.agent_loop.session_manager.store.load("webui:c8")
        assert session is not None
        assert "title" not in session.metadata
        assert session.metadata["title_source"] == "placeholder"
        assert session.metadata["title_retry_after"] > time.time()
        assert len(provider.calls) == 2
        assert sum(
            message.startswith("webui_title_generation_empty")
            for message in caplog.messages
        ) == 1

    def test_delete_session_cancels_active_webui_run(
        self,
        channel: HTTPChannel,
        tmp_path: Path,
    ):
        async def run() -> None:
            gateway = MockGateway(tmp_path)
            blocking_loop = BlockingAgentLoop(tmp_path)
            gateway.agent_loop = blocking_loop
            channel._gateway = gateway

            inbound = InboundMessage(text="slow response", channel="webui", chat_id="c4")
            replies: list[OutboundMessage] = []

            task = asyncio.create_task(channel._run_through_gateway(inbound, replies.append))
            await asyncio.wait_for(blocking_loop.started.wait(), timeout=1.0)

            active_run_tasks = channel._active_runs["webui:c4"]
            assert len(active_run_tasks) == 1
            assert task not in active_run_tasks
            assert blocking_loop.session_manager.store.load("webui:c4") is not None

            transport = httpx.ASGITransport(app=channel._app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                resp = await client.delete("/api/sessions/webui%3Ac4")

            assert resp.status_code == 200
            assert resp.json() == {"session_key": "webui:c4", "deleted": True}
            assert task.done()
            assert task.cancelled() is False
            assert blocking_loop.cancelled is True
            assert blocking_loop.stop_requests == ["webui:c4"]
            assert blocking_loop.session_manager.store.load("webui:c4") is None
            assert replies == []

        asyncio.run(run())
