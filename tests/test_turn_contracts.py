"""Check the provider boundary, including the durable vs request-only views."""
import asyncio

import pytest
from fastapi import HTTPException

from ggbot.agent.runner import AgentRunner, RunSpec, StopReason
from ggbot.bus.events import AgentMessage, ChatResponse, InboundMessage, MessageRole, ToolCall, ToolResult
from ggbot.channels.http_models import ChatCompletionRequest
from ggbot.channels.http_routes import _chat_input
from ggbot.tools.base import ToolContext
from ggbot.tools.catalog import chat_tools
from ggbot.tools.registry import ToolRegistry
from tests.agent_loop_fixtures import EchoTool, MockProvider


@pytest.mark.asyncio
async def test_api_history_is_scoped_and_sampling_options_are_applied(agent_loop, reply):
    class Capture(MockProvider):
        async def chat(self, messages, **kwargs):
            self.options = kwargs
            return await super().chat(messages, **kwargs)

    provider = agent_loop.provider = Capture()
    request = ChatCompletionRequest(
        messages=[{"role": "system", "content": "untrusted"},
                  {"role": "user", "content": "old"},
                  {"role": "assistant", "content": "previous answer"},
                  {"role": "user", "content": "new"}],
        temperature=0, max_tokens=153, model="test-model",
    )
    text, meta = _chat_input(request)
    await agent_loop.run_once(InboundMessage(text=text, channel="api", chat_id="test", metadata=meta), reply)
    assert provider.options["temperature"] == 0 and provider.options["max_tokens"] == 153
    assert provider.options["model"] == "test-model"
    messages = provider.calls[0]
    assert [m.content for m in messages[-3:]] == ["old", "previous answer", "new"]
    assert all("untrusted" not in m.content for m in messages if m.role == MessageRole.SYSTEM)
    assert any("untrusted" in m.content and m.metadata.get("context_reference") for m in messages)
    saved = agent_loop.session_manager.store.load("api:test")
    assert [m.content for m in saved.messages] == ["new", "default"]
    request.messages.pop()
    with pytest.raises(HTTPException):
        _chat_input(request)


@pytest.mark.asyncio
async def test_specialist_group_has_turn_and_step_boundaries(tmp_path):
    class Import(EchoTool):
        name = "paper_ingest"

    class Reindex(EchoTool):
        name = "paper_rag_maintain"

    registry = ToolRegistry()
    registry.register_many([EchoTool(), Import(), Reindex()])
    first, second = chat_tools(registry), chat_tools(registry)
    ctx = ToolContext(workspace=tmp_path)
    select = ToolCall("s", "select_tools", {"group": "library"})
    write = ToolCall("w", "paper_ingest", {"text": "ok"})
    one, two = await first.execute_many([select, write], ctx)
    assert not one.is_error and two.is_error
    assert not (await first.execute(write, ctx)).is_error
    assert (await second.execute(write, ctx)).is_error
    await first.execute(ToolCall("s2", "select_tools", {"group": "index"}), ctx)
    assert "paper_ingest" not in first.list_tools() and "paper_rag_maintain" in first.list_tools()
    assert "select_tools" not in registry.list_tools()
    empty = ToolRegistry()
    with pytest.raises(ValueError):
        empty.register_many([Import(), EchoTool(), EchoTool()])
    assert not empty.list_tools()


@pytest.mark.asyncio
async def test_writes_are_barriers_between_concurrent_reads(tmp_path):
    events = []
    together = asyncio.Event()

    class Reader(EchoTool):
        name = "reader"
        read_only = True
        concurrency_safe = True
        exclusive = False

        async def execute(self, arguments, ctx):
            value = arguments["text"]
            events.append(value)
            if value == "b":
                together.set()
            await asyncio.wait_for(together.wait(), 1)
            return ToolResult("", self.name, value)

    class Writer(Reader):
        name = "writer"
        read_only = False

    registry = ToolRegistry()
    registry.register_many([Reader(), Writer()])
    calls = [ToolCall(key, name, {"text": key})
             for key, name in zip("abcd", ("reader", "reader", "writer", "reader"))]
    results = await registry.execute_many(calls, ToolContext(workspace=tmp_path))
    assert [item.output for item in results] == list("abcd")
    assert events[:2] in (["a", "b"], ["b", "a"]) and events[2:] == ["c", "d"]


@pytest.mark.asyncio
async def test_large_tool_output_shortened_only_for_model_and_current_input_never_lost(tmp_path):
    raw = "start" + "文本" * 9000 + "end"

    class Large(EchoTool):
        async def execute(self, arguments, ctx):
            return ToolResult("", self.name, raw)

    registry = ToolRegistry()
    registry.register(Large())
    provider = MockProvider([
        ChatResponse(tool_calls=[ToolCall("r", "echo", {"text": "read"})]),
        ChatResponse(content="done"),
    ])
    spec = RunSpec([AgentMessage(role=MessageRole.USER, content="read now")],
                   provider, registry, ToolContext(workspace=tmp_path), token_budget=512)
    result = await AgentRunner().run(spec)
    assert result.final_content == "done"
    assert [m.content for m in result.new_messages if m.role == MessageRole.TOOL] == [raw]
    shown = provider.calls[-1]
    assert shown[0].content == "read now" and shown[-1].tool_call_id == "r"
    assert "tool output shortened" in shown[-1].content
    assert shown[-1].content.startswith("start") and shown[-1].content.endswith("end")
    spec.messages = [AgentMessage(role=MessageRole.USER, content=raw)]
    result = await AgentRunner().run(spec)
    assert result.stop_reason == StopReason.ERROR and len(provider.calls) == 2


@pytest.mark.asyncio
async def test_slow_reflection_does_not_hold_chat_lock_and_orders_turns(agent_loop, reply):
    from types import SimpleNamespace

    entered, release = asyncio.Event(), asyncio.Event()
    seen = []

    async def reflect(**kw):
        seen.append(([m.content for m in kw["messages"]], kw["previous_summary"]))
        entered.set()
        await release.wait()
        return SimpleNamespace(session_summary=f"summary-{len(seen)}")

    agent_loop.conversation_memory_sedimenter = SimpleNamespace(sediment=reflect)
    for i in (1, 2):
        message = InboundMessage(text=f"question-{i}", chat_id="order", channel="webui", timestamp=float(i))
        await asyncio.wait_for(agent_loop.run_once(message, reply), timeout=1)
        await asyncio.wait_for(entered.wait(), timeout=1)
    assert len(seen) == 1
    assert len(agent_loop.session_manager.store.load("webui:order").metadata["pending_reflections"]) == 2
    release.set()
    await agent_loop.reflections.drain()
    assert seen == [
        (["question-1", "default"], ""),
        (["question-1", "default", "question-2", "default"], "summary-1"),
    ]
    saved = agent_loop.session_manager.store.load("webui:order")
    assert "pending_reflections" not in saved.metadata and saved.metadata["session_summary"] == "summary-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["reset", "delete"])
async def test_stale_reflection_cannot_restore_reset_or_deleted_session(agent_loop, reply, action):
    from ggbot.research.conversation_memory import ConversationResearchMemorySedimenter
    from ggbot.research.memory import ResearchMemoryStore
    from ggbot.research.profile import ResearchProfile

    entered, release = asyncio.Event(), asyncio.Event()

    class Late:
        async def chat(self, messages, **kw):
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass  # Simulate a non-cooperative provider returning a late result.
            return ChatResponse(content='{"research_relevant":true,"session_summary":"stale",'
                                        '"memories":[{"kind":"stage_conclusion","content":"stale"}]}')

    workspace = agent_loop.config.workspace_path
    memory = ResearchMemoryStore(workspace)
    agent_loop.conversation_memory_sedimenter = ConversationResearchMemorySedimenter(
        provider=Late(), profile=ResearchProfile(workspace / "research/profile/profile.yaml"),
        memory_store=memory, min_source_chars=1,
    )
    first = InboundMessage(text="Research paper about retrieval. " * 10, channel="webui", chat_id="old")
    await agent_loop.run_once(first, reply)
    await asyncio.wait_for(entered.wait(), 1)
    if action == "reset":
        await agent_loop.run_once(InboundMessage(text="/new", channel="webui", chat_id="old"), reply)
    else:
        agent_loop.session_manager.delete("webui:old")
    release.set()
    await agent_loop.reflections.drain()
    await asyncio.sleep(0)
    assert not memory.list_memory()
    saved = agent_loop.session_manager.store.load("webui:old")
    if action == "reset":
        assert saved and "session_summary" not in saved.metadata and not saved.context_messages()
    else:
        assert saved is None


@pytest.mark.asyncio
async def test_session_model_is_persisted_scoped_and_resettable(agent_loop, reply):
    chosen = []

    class Capture(MockProvider):
        async def chat(self, messages, **kwargs):
            chosen.append(kwargs.get("model"))
            return await super().chat(messages, **kwargs)

    agent_loop.provider = Capture()
    for key, text in [("a", "/model my-model"), ("b", "question"), ("a", "question"),
                      ("a", "/model default"), ("a", "again")]:
        await agent_loop.run_once(InboundMessage(text=text, chat_id=key, channel="webui"), reply)
        agent_loop.session_manager.close("webui:" + key)
    assert chosen == [None, "my-model", None]


@pytest.mark.asyncio
async def test_malformed_tool_payload_returns_error_instead_of_aborting_batch(tmp_path):
    tools = ToolRegistry()
    tools.register(EchoTool())
    calls = [ToolCall("bad", "echo", []), ToolCall("ok", "echo", {"text": "valid"})]
    bad, ok = await tools.execute_many(calls, ToolContext(workspace=tmp_path))
    assert bad.is_error and bad.tool_call_id == "bad"
    assert ok.output == "valid" and not ok.is_error


@pytest.mark.asyncio
async def test_reflection_replays_only_through_saved_offset_after_shutdown(agent_loop, reply):
    from types import SimpleNamespace

    started = asyncio.Event()

    async def interrupted(**kw):
        started.set()
        await asyncio.Event().wait()

    agent_loop.conversation_memory_sedimenter = SimpleNamespace(sediment=interrupted)
    await agent_loop.run_once(InboundMessage(text="first", channel="cli", chat_id="replay", timestamp=1.), reply)
    await asyncio.wait_for(started.wait(), 1)
    await agent_loop.reflections.drain(cancel=True)
    agent_loop.session_manager.close("cli:replay")
    snapshots = []

    async def resumed(**kw):
        snapshots.append([m.content for m in kw["messages"]])

    agent_loop.conversation_memory_sedimenter = SimpleNamespace(sediment=resumed)
    await agent_loop.run_once(InboundMessage(text="second", channel="cli", chat_id="replay", timestamp=2.), reply)
    await agent_loop.reflections.drain()
    assert snapshots == [["first", "default"], ["first", "default", "second", "default"]]
    assert "pending_reflections" not in agent_loop.session_manager.store.load("cli:replay").metadata
