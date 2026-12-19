"""Per-turn tool visibility and research routing."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from ggbot.agent.loop import AgentLoop
from ggbot.bus.events import ChatResponse, InboundMessage, MessageRole, ToolCall
from ggbot.tools.base import Tool
from tests.agent_loop_fixtures import MockProvider


class NamedReadOnlyTool(Tool):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"{self._name} test tool"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments, ctx):
        from ggbot.bus.events import ToolResult
        return ToolResult(tool_call_id="", name=self.name, output="ok", is_error=False)


class AutoPaperSearchTool(Tool):
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "paper_search"

    @property
    def description(self) -> str:
        return "Search matching local paper evidence automatically."

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        }

    @property
    def read_only(self) -> bool:
        return True

    def should_auto_search(self, query: str) -> bool:
        return "Agent Memory" in query or "论文库" in query

    async def execute(self, arguments, ctx):
        from ggbot.bus.events import ToolResult
        self.calls.append(dict(arguments))
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output="Local paper evidence: memory tiers and retrieval policies.",
            is_error=False,
        )


class TestToolExposure:
    @pytest.mark.parametrize("question", [
        "分析一下agent目前的发展趋势",
        "联网搜索一下 agent 最新发展趋势",
    ], ids=["general", "explicit-search"])
    async def test_research_questions_expose_default_tools(
        self, agent_loop: AgentLoop, reply, question: str,
    ):
        provider = MockProvider([ChatResponse(content="直接回答")])
        agent_loop.provider = provider
        agent_loop.tool_registry.register_many([
            NamedReadOnlyTool("web_search"),
            NamedReadOnlyTool("web_fetch"),
            NamedReadOnlyTool("paper_search"),
            NamedReadOnlyTool("research_memory_list"),
        ])

        await agent_loop.run_once(
            InboundMessage(text=question, channel="webui", chat_id="trend"),
            reply,
        )

        names = set(provider.tool_schemas[0])
        assert "echo" in names
        assert "web_search" in names
        assert "web_fetch" in names
        assert "paper_search" in names
        assert "research_memory_list" in names

    def test_matching_paper_direction_is_retrieved_before_model_reply(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        async def run() -> None:
            provider = MockProvider([ChatResponse(content="基于本地证据回答")])
            paper_search = AutoPaperSearchTool()
            agent_loop.provider = provider
            agent_loop.tool_registry.register_many([
                paper_search,
                NamedReadOnlyTool("research_memory_list"),
            ])

            await agent_loop.run_once(
                InboundMessage(
                    text="Agent Memory 方向最近有哪些进展？",
                    channel="webui",
                    chat_id="auto-paper-direction",
                ),
                reply,
            )

            assert paper_search.calls == [{
                "query": "Agent Memory 方向最近有哪些进展？",
                "top_k": 8,
            }]
            assert provider.calls[0][-1].role == MessageRole.USER
            assert provider.calls[0][-2].metadata.get("automatic_local_rag")
            assert "Local paper evidence" in provider.calls[0][-2].content
            assert provider.calls[0][-1].content == "Agent Memory 方向最近有哪些进展？"
            assert not any(message.tool_calls for message in provider.calls[0])
            session = agent_loop.session_manager.get("webui:auto-paper-direction")
            assert session is not None
            assert all(
                not message.metadata.get("automatic_local_rag")
                for message in session.messages
            )

        asyncio.run(run())

    def test_paper_followup_reuses_previous_question_for_automatic_search(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        async def run() -> None:
            provider = MockProvider([
                ChatResponse(content="第一轮回答"),
                ChatResponse(content="第二轮回答"),
            ])
            paper_search = AutoPaperSearchTool()
            agent_loop.provider = provider
            agent_loop.tool_registry.register(paper_search)
            chat_id = "auto-paper-followup"

            await agent_loop.run_once(
                InboundMessage(
                    text="论文库中的 Agent Memory 方向有哪些工作？",
                    channel="webui",
                    chat_id=chat_id,
                ),
                reply,
            )
            await agent_loop.run_once(
                InboundMessage(text="第二篇呢？", channel="webui", chat_id=chat_id),
                reply,
            )

            assert len(paper_search.calls) == 2
            assert "论文库中的 Agent Memory" in paper_search.calls[1]["query"]
            assert "Follow-up question: 第二篇呢？" in paper_search.calls[1]["query"]

        asyncio.run(run())

    async def test_failed_article_reimport_keeps_library_tools_behind_selector(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        provider = MockProvider([ChatResponse(content="开始重新导入")])
        agent_loop.provider = provider
        agent_loop.tool_registry.register_many([
            NamedReadOnlyTool("web_fetch"),
            NamedReadOnlyTool("paper_ingest"),
            NamedReadOnlyTool("paper_batch_status"),
        ])

        await agent_loop.run_once(
            InboundMessage(
                text="导入失败的文章还有因为错误没成功导入的文章都需要重新导入",
                channel="webui",
                chat_id="failed-article-reimport",
            ),
            reply,
        )

        names = set(provider.tool_schemas[0])
        assert "web_fetch" in names
        assert "select_tools" in names
        assert "paper_ingest" not in names and "paper_batch_status" not in names

    def test_ordinary_chat_exposes_compact_catalog(
        self,
        agent_loop: AgentLoop,
    ):
        agent_loop.tool_registry.register_many([
            NamedReadOnlyTool("paper_search"),
            NamedReadOnlyTool("paper_read"),
            NamedReadOnlyTool("paper_rag_status"),
            NamedReadOnlyTool("paper_rag_maintain"),
            NamedReadOnlyTool("research_memory_list"),
            NamedReadOnlyTool("watcher_list"),
        ])

        registry = agent_loop._tool_registry_for_run(
            InboundMessage(text="你好", channel="webui", chat_id="ordinary")
        )
        names = set(registry.list_tools())

        assert registry is not agent_loop.tool_registry
        assert {"paper_search", "paper_read", "research_memory_list", "select_tools"} <= names
        assert not names.intersection({"watcher_list", "paper_rag_status", "paper_rag_maintain"})

    def test_paper_read_executes_in_ordinary_conversation_followup(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        async def run() -> None:
            provider = MockProvider([
                ChatResponse(content="第一轮论文回答"),
                ChatResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="read-followup",
                            name="paper_read",
                            arguments={},
                        )
                    ],
                ),
                ChatResponse(content="对比回答"),
            ])
            agent_loop.provider = provider
            agent_loop.tool_registry.register(NamedReadOnlyTool("paper_read"))
            chat_id = "ordinary-paper-followup"

            await agent_loop.run_once(
                InboundMessage(
                    text="M2P-AD 和 CASL 是怎么做点云异常检测的？",
                    channel="webui",
                    chat_id=chat_id,
                ),
                reply,
            )
            await agent_loop.run_once(
                InboundMessage(
                    text="与现有的点云异常检测方法相比，他们的侧重点有什么不同？",
                    channel="webui",
                    chat_id=chat_id,
                ),
                reply,
            )

            assert "paper_read" in provider.tool_schemas[1]
            session = agent_loop.session_manager.get(f"webui:{chat_id}")
            assert session is not None
            tool_results = [
                message
                for message in session.messages
                if message.role == MessageRole.TOOL
                and message.name == "paper_read"
            ]
            assert len(tool_results) == 1
            assert tool_results[0].content == "ok"

        asyncio.run(run())

    def test_wording_does_not_bypass_tool_selection(
        self,
        agent_loop: AgentLoop,
    ):
        agent_loop.tool_registry.register_many([
            NamedReadOnlyTool("paper_search"),
            NamedReadOnlyTool("paper_rag_maintain"),
            NamedReadOnlyTool("research_memory_list"),
        ])

        registry = agent_loop._tool_registry_for_run(
            InboundMessage(
                text="现在开始执行全库重建",
                channel="webui",
                chat_id="full-rebuild",
            )
        )

        assert registry.get_tool("select_tools")
        assert not registry.get_tool("paper_rag_maintain")

    async def _optional_tools_are_discoverable_across_turns(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        provider = MockProvider([
            ChatResponse(content="三篇论文仍需重新导入。"),
            ChatResponse(content="继续处理。"),
            ChatResponse(content="普通回答。"),
        ])
        agent_loop.provider = provider
        agent_loop.tool_registry.register_many([
            NamedReadOnlyTool("web_fetch"),
            NamedReadOnlyTool("paper_batch_status"),
        ])
        chat_id = "research-followup"

        await agent_loop.run_once(
            InboundMessage(
                text="检查这三篇论文为什么没有导入",
                channel="webui",
                chat_id=chat_id,
            ),
            reply,
        )
        await agent_loop.run_once(
            InboundMessage(
                text="好的，再试一次",
                channel="webui",
                chat_id=chat_id,
            ),
            reply,
        )
        await agent_loop.run_once(
            InboundMessage(
                text="讲个普通的 Python 列表示例",
                channel="webui",
                chat_id=chat_id,
            ),
            reply,
        )

        assert all(
            "select_tools" in tool_schemas and "paper_batch_status" not in tool_schemas
            for tool_schemas in provider.tool_schemas
        )

    def test_optional_tools_are_discoverable_across_turns(
        self,
        agent_loop: AgentLoop,
        reply,
    ):
        asyncio.run(
            self._optional_tools_are_discoverable_across_turns(
                agent_loop,
                reply,
            )
        )
