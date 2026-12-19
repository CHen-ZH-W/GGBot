"""DeepSeek discovery and Chat Completions contracts, with no hosted inference."""

import json

import httpx
import pytest
import respx

from ggbot.agent.runner import AgentRunner
from ggbot.bus.events import AgentMessage, Attachment, InboundMessage, MessageRole
from ggbot.cli import main
from ggbot.config import GGBotConfig, ProviderConfig, default_chat_provider
from ggbot.providers.factory import create_provider
from ggbot.session.store import _dict_to_message, _message_to_dict
from tests.agent_loop_fixtures import MockProvider


@pytest.mark.parametrize("old,mode", [
    ("deepseek-v4-flash", "enabled"), ("deepseek-v4-flash-vision-exp", "enabled"),
    ("deepseek-reasoner", "enabled"), ("deepseek-chat", "disabled"),
])
def test_legacy_deepseek_ids_only_change_on_official_endpoint(old, mode, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-service")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    config = ProviderConfig(name="deepseek", model=old, base_url="https://api.deepseek.com/v1/")
    provider = create_provider(config)
    assert provider.default_model == "deepseek-flash"
    assert provider.api_key == "test-only"
    assert provider.thinking == mode
    other = ProviderConfig(name="openai", model=old, base_url="https://gateway.test/v1")
    normal = create_provider(other)._build_payload([], None, None, 0.2, None)
    assert normal["model"] == old and normal["temperature"] == 0.2
    assert "thinking" not in normal and "reasoning_effort" not in normal
    assert other.model_ids == [old]


def test_deepseek_settings_and_limits():
    pro = ProviderConfig(name="deepseek", model="deepseek-v4-pro", reasoning_effort="max")
    assert pro.model_ids == ["deepseek-v4-pro", "deepseek-flash"]
    provider = create_provider(pro)
    payload = provider._build_payload([], None, None, 0.1, 8192)
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["reasoning_effort"] == "max"
    assert "temperature" not in payload and payload["max_tokens"] == 8192
    with pytest.raises(ValueError, match="393216"):
        provider._build_payload([], None, None, 0.1, 393217)
    image = AgentMessage(role=MessageRole.USER, content="look",
                         attachments=[Attachment(type="image_url", url="data:image/png;base64,AQ==")])
    with pytest.raises(ValueError, match="deepseek-flash"):
        provider._build_payload([image], None, None, 0.1, None)
    flash = provider._build_payload([image], None, "deepseek-v4-flash", 0.1, None)
    assert flash["model"] == "deepseek-flash"
    assert flash["messages"][0]["content"][1]["type"] == "image_url"
    off = create_provider(ProviderConfig(name="deepseek", thinking={"type": "disabled"}))
    simple = off._build_payload([], None, None, 0.1, None)
    assert simple["thinking"] == {"type": "disabled"}
    assert simple["temperature"] == 0.1 and "reasoning_effort" not in simple
    assert GGBotConfig(providers=[ProviderConfig()]).gateway.provider_context_tokens == 65536
    assert GGBotConfig(gateway={"providerContextTokens": 8192}).gateway.effective_context_budget == 8192


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_tool_enabled_final_answer_replayed_privately_across_turns(stream):
    provider = create_provider(default_chat_provider())
    tools = [{"name": "paper_read", "parameters": {"type": "object"}}]
    message = {"content": "Visible", "reasoning_content": "private-test-field"}
    deltas = []

    async def on_delta(text):
        deltas.append(text)

    if stream:
        chunk = {"choices": [{"delta": message, "finish_reason": "stop"}]}
        response = httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
    else:
        response = httpx.Response(200, json={"choices": [{"message": message}]})
    with respx.mock:
        route = respx.post("https://api.deepseek.com/chat/completions").mock(side_effect=[
            response, httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]}),
        ])
        result = await provider.chat([AgentMessage(role=MessageRole.USER, content="Hi")],
                                     tools=tools, on_delta=on_delta if stream else None)
        body = json.loads(route.calls[0].request.content)
        assert body["model"] == "deepseek-flash" and body["reasoning_effort"] == "high"
        assert deltas == (["Visible"] if stream else [])
        saved = AgentRunner()._to_assistant_message(result)
        restored = _dict_to_message(_message_to_dict(saved))
        assert restored.content == "Visible" and not restored.tool_calls
        await provider.chat([restored], tools=tools)
        sent = json.loads(route.calls[1].request.content)["messages"][0]
        assert sent["reasoning_content"] == "private-test-field"
        assert "reasoning_content" not in provider._build_payload(
            [restored], None, None, 0, None,
        )["messages"][0]
    await provider.close()


def test_cli_catalog_is_offline_and_matches_active_provider(tmp_path, capsys):
    path = tmp_path / "config.json"
    assert main(["--config", str(path), "--list-models"]) == 0
    output = capsys.readouterr().out
    assert output.splitlines() == ["deepseek-flash (default)  text / image", "deepseek-v4-pro  text"]
    assert not path.exists()
    path.write_text('{"providers":[{"name":"openai","model":"my-model","api_key":"test-only"}]}')
    assert main(["--config", str(path), "--list-models"]) == 0
    assert capsys.readouterr().out == "my-model (default)\n"


@pytest.mark.asyncio
async def test_parallel_stream_order_and_sparse_deltas():
    provider = create_provider(default_chat_provider())
    parts = [
        {"tool_calls": None, "reasoning_content": "test-field"},
        {"tool_calls": [{"index": 1, "id": "b", "function": {"name": "second", "arguments": "{"}}]},
        {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "first", "arguments": "{}"}}]},
        {"tool_calls": [{"index": 1, "id": None, "function": {"name": None, "arguments": "}"}}]},
    ]
    body = "".join("data: " + json.dumps({"choices": [{"delta": d}]}) + "\n\n" for d in parts)

    async def ignore(_):
        pytest.fail("private fields must not be streamed")

    with respx.mock:
        respx.post("https://api.deepseek.com/chat/completions").mock(
            return_value=httpx.Response(200, text=body + "data: [DONE]\n\n"),
        )
        result = await provider.chat([], tools=[{"name": "first"}, {"name": "second"}], on_delta=ignore)
        assert [(c.id, c.name, c.arguments) for c in result.tool_calls] == [
            ("a", "first", {}), ("b", "second", {}),
        ]
    await provider.close()


def test_http_catalog_and_websocket_selection(client, gateway):
    info = client.get("/v1/models").json()
    assert info["default_model"] == "deepseek-flash"
    flash, pro = info["data"]
    assert [flash["id"], pro["id"]] == ["deepseek-flash", "deepseek-v4-pro"]
    assert flash["input_modalities"] == ["text", "image"] and pro["input_modalities"] == ["text"]
    assert flash["context_window"] == 1048576 and pro["max_output_tokens"] == 393216
    assert flash["effort"] == {"supported_levels": ["low", "high", "max"], "default_level": "high"}
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "chat", "chat_id": "test", "text": "hi", "model": "unknown"})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "chat", "chat_id": "test", "text": "hi", "model": "deepseek-v4-pro"})
        assert ws.receive_json()["type"] == "message"
    assert gateway.agent_loop.runs[0][0].metadata["model"] == "deepseek-v4-pro"
    gateway.agent_loop.config = GGBotConfig(providers=[ProviderConfig(model="custom")])
    assert [item["id"] for item in client.get("/v1/models").json()["data"]] == ["custom"]


@pytest.mark.asyncio
async def test_picker_and_slash_command_share_persisted_session_model(agent_loop, reply):
    seen = []

    class Capture(MockProvider):
        async def chat(self, messages, **kwargs):
            seen.append(kwargs.get("model"))
            return await super().chat(messages, **kwargs)

    agent_loop.provider = Capture()
    for key, text, selection in [
        ("a", "first", "deepseek-v4-pro"), ("b", "other", None), ("a", "again", None),
        ("a", "/model deepseek-v4-flash", None), ("a", "later", None), ("a", "reset", "default"),
    ]:
        await agent_loop.run_once(InboundMessage(
            text=text, channel="webui", chat_id=key, metadata={"model": selection} if selection else {},
        ), reply)
        agent_loop.session_manager.close("webui:" + key)
    assert seen == ["deepseek-v4-pro", None, "deepseek-v4-pro", "deepseek-flash", None]
