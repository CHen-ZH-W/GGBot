"""Tests for ggbot.providers"""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from httpx import Response

from ggbot.bus.events import AgentMessage, MessageRole, ToolCall
from ggbot.config import ProviderConfig
from ggbot.providers.anthropic_provider import AnthropicProvider
from ggbot.providers.base import LLMProvider, LLMResponse
from ggbot.providers.factory import (
    FallbackProvider,
    create_provider,
    create_providers_from_configs,
)
from ggbot.providers.openai_provider import OpenAIProvider

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_openai_response(
    content: str,
    tool_calls: list | None = None,
    reasoning_content: str | None = None,
) -> dict:
    message = {"role": "assistant", "content": content}
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "choices": [
            {
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


# ---------------------------------------------------------------------------
# OpenAIProvider
# ---------------------------------------------------------------------------

class TestOpenAIProvider:
    @respx.mock
    @pytest.mark.asyncio
    async def test_successful_chat(self):
        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=Response(200, json=_make_openai_response("Hello!"))
        )
        provider = OpenAIProvider(api_key="sk-test")
        result = await provider.chat(
            [AgentMessage(role=MessageRole.USER, content="hi")]
        )
        assert result.content == "Hello!"
        assert result.finish_reason == "stop"
        assert result.usage["total_tokens"] == 15
        assert result.tool_calls == []
        assert route.called
        await provider.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_streaming_chat_collects_visible_content_and_usage(self):
        body = "\n\n".join(
            [
                'data: {"choices":[{"delta":{"content":"修复"},"finish_reason":null}]}',
                'data: {"choices":[{"delta":{"content":"标题流"},"finish_reason":"stop"}]}',
                'data: {"choices":[],"usage":{"completion_tokens":4,"total_tokens":20}}',
                "data: [DONE]",
                "",
            ]
        )
        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=Response(
                200,
                text=body,
                headers={"content-type": "text/event-stream"},
            )
        )
        provider = OpenAIProvider(api_key="sk-test")
        deltas: list[str] = []

        async def on_delta(text: str) -> None:
            deltas.append(text)

        result = await provider.chat(
            [AgentMessage(role=MessageRole.USER, content="生成标题")],
            max_tokens=80,
            on_delta=on_delta,
        )

        assert result.content == "修复标题流"
        assert result.finish_reason == "stop"
        assert result.usage == {"completion_tokens": 4, "total_tokens": 20}
        assert deltas == ["修复", "标题流"]
        payload = json.loads(route.calls[0].request.content)
        assert payload["stream"] is True
        assert payload["max_tokens"] == 80
        await provider.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_with_tool_calls(self):
        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=Response(
                200,
                json=_make_openai_response(
                    None,
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "search",
                                "arguments": '{"query": "python"}',
                            },
                        }
                    ],
                    reasoning_content="I should search for the answer.",
                ),
            )
        )
        provider = OpenAIProvider(api_key="sk-test")
        result = await provider.chat(
            [AgentMessage(role=MessageRole.USER, content="search python")]
        )
        assert result.content is None
        assert result.finish_reason == "tool_calls"
        assert len(result.tool_calls) == 1
        tc = result.tool_calls[0]
        assert tc.name == "search"
        assert tc.arguments == {"query": "python"}
        assert tc.id == "call_1"
        assert result.reasoning == "I should search for the answer."
        assert route.called
        await provider.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_retry_on_429(self):
        route = respx.post("https://api.openai.com/v1/chat/completions")
        route.side_effect = [
            Response(429, text="rate limited"),
            Response(200, json=_make_openai_response("After retry")),
        ]
        provider = OpenAIProvider(api_key="sk-test")
        result = await provider.chat(
            [AgentMessage(role=MessageRole.USER, content="hi")]
        )
        assert result.content == "After retry"
        assert route.call_count == 2
        await provider.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_retry_on_5xx(self):
        route = respx.post("https://api.openai.com/v1/chat/completions")
        route.side_effect = [
            Response(503, text="unavailable"),
            Response(200, json=_make_openai_response("Recovered")),
        ]
        provider = OpenAIProvider(api_key="sk-test")
        result = await provider.chat(
            [AgentMessage(role=MessageRole.USER, content="hi")]
        )
        assert result.content == "Recovered"
        assert route.call_count == 2
        await provider.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_no_retry_on_4xx(self):
        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=Response(
                400,
                json={"error": {"message": "reasoning_content must be passed back"}},
            )
        )
        provider = OpenAIProvider(api_key="sk-test")
        with pytest.raises(
            httpx.HTTPStatusError,
            match="reasoning_content must be passed back",
        ):
            await provider.chat(
                [AgentMessage(role=MessageRole.USER, content="hi")]
            )
        assert route.call_count == 1  # no retry
        await provider.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_streaming_4xx_includes_provider_error_detail(self):
        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=Response(
                400,
                json={"error": {"message": "invalid thinking tool history"}},
            )
        )
        provider = OpenAIProvider(api_key="sk-test")

        async def on_delta(_text: str) -> None:
            pass

        with pytest.raises(
            httpx.HTTPStatusError,
            match="invalid thinking tool history",
        ):
            await provider.chat(
                [AgentMessage(role=MessageRole.USER, content="hi")],
                on_delta=on_delta,
            )
        await provider.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_converts_messages(self):
        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=Response(200, json=_make_openai_response("OK"))
        )
        provider = OpenAIProvider(api_key="sk-test")
        messages = [
            AgentMessage(role=MessageRole.SYSTEM, content="You are helpful"),
            AgentMessage(role=MessageRole.USER, content="hi"),
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content="",
                reasoning="I need to search first.",
                tool_calls=[
                    ToolCall(id="call_1", name="search", arguments={"q": "x"})
                ],
            ),
            AgentMessage(role=MessageRole.TOOL, content="result", tool_call_id="call_1"),
        ]
        await provider.chat(messages)
        request_body = route.calls[0].request.content
        import json
        payload = json.loads(request_body)
        msgs = payload["messages"]
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert msgs[2]["role"] == "assistant"
        assert msgs[2]["reasoning_content"] == "I need to search first."
        assert msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"q": "x"}'
        assert msgs[3]["role"] == "tool"
        assert msgs[3]["tool_call_id"] == "call_1"
        await provider.close()

    def test_omits_reasoning_from_non_tool_assistant_messages(self):
        provider = OpenAIProvider(api_key="sk-test")
        messages = provider._convert_messages([
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content="Final answer",
                reasoning="Private final reasoning",
            )
        ])

        assert "reasoning_content" not in messages[0]

    @respx.mock
    @pytest.mark.asyncio
    async def test_uses_custom_base_url(self):
        route = respx.post("http://localhost:8080/v1/chat/completions").mock(
            return_value=Response(200, json=_make_openai_response("local"))
        )
        provider = OpenAIProvider(
            api_key="x",
            base_url="http://localhost:8080/v1",
        )
        result = await provider.chat(
            [AgentMessage(role=MessageRole.USER, content="hi")]
        )
        assert result.content == "local"
        assert route.called
        await provider.close()


# ---------------------------------------------------------------------------
# FallbackProvider
# ---------------------------------------------------------------------------

class TestFallbackProvider:
    @pytest.mark.asyncio
    async def test_fallback_on_failure(self):
        class Primary(LLMProvider):
            @property
            def name(self):
                return "primary"
            async def chat(self, messages, **kwargs):
                raise RuntimeError("primary down")

        class Backup(LLMProvider):
            @property
            def name(self):
                return "backup"
            async def chat(self, messages, **kwargs):
                return LLMResponse(content="backup ok")

        fb = FallbackProvider([Primary(), Backup()])
        result = await fb.chat([AgentMessage(role=MessageRole.USER, content="hi")])
        assert result.content == "backup ok"

    @pytest.mark.asyncio
    async def test_all_fail_raises_last(self):
        class Bad1(LLMProvider):
            @property
            def name(self):
                return "bad1"
            async def chat(self, messages, **kwargs):
                raise ConnectionError("err1")

        class Bad2(LLMProvider):
            @property
            def name(self):
                return "bad2"
            async def chat(self, messages, **kwargs):
                raise RuntimeError("err2")

        fb = FallbackProvider([Bad1(), Bad2()])
        with pytest.raises(RuntimeError, match="err2"):
            await fb.chat([AgentMessage(role=MessageRole.USER, content="hi")])

    @pytest.mark.asyncio
    async def test_single_provider_no_fallback_needed(self):
        class OK(LLMProvider):
            @property
            def name(self):
                return "ok"
            async def chat(self, messages, **kwargs):
                return LLMResponse(content="yes")

        fb = FallbackProvider([OK()])
        result = await fb.chat([AgentMessage(role=MessageRole.USER, content="hi")])
        assert result.content == "yes"

    @pytest.mark.asyncio
    async def test_forwards_stream_callback(self):
        seen: list[str] = []

        class Streaming(LLMProvider):
            @property
            def name(self):
                return "streaming"

            async def chat(self, messages, **kwargs):
                await kwargs["on_delta"]("title")
                return LLMResponse(content="title")

        async def on_delta(text: str) -> None:
            seen.append(text)

        fb = FallbackProvider([Streaming()])
        result = await fb.chat(
            [AgentMessage(role=MessageRole.USER, content="hi")],
            on_delta=on_delta,
        )

        assert result.content == "title"
        assert seen == ["title"]

    def test_empty_providers_rejected(self):
        with pytest.raises(ValueError):
            FallbackProvider([])


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class TestFactory:
    def test_create_openai_provider(self):
        cfg = ProviderConfig(
            name="openai",
            api_key="sk-test",
            base_url=None,
            model="gpt-4",
            timeout=30,
        )
        provider = create_provider(cfg)
        assert isinstance(provider, OpenAIProvider)
        assert provider.default_model == "gpt-4"

    def test_create_anthropic_provider(self):
        cfg = ProviderConfig(name="anthropic")
        provider = create_provider(cfg)
        assert isinstance(provider, AnthropicProvider)

    def test_unknown_provider_raises(self):
        cfg = ProviderConfig(name="unknown")
        with pytest.raises(ValueError, match="Unknown provider"):
            create_provider(cfg)

    def test_create_single_from_configs(self):
        configs = [ProviderConfig(name="openai", api_key="k")]
        provider = create_providers_from_configs(configs)
        assert isinstance(provider, OpenAIProvider)

    def test_create_fallback_from_configs(self):
        configs = [
            ProviderConfig(name="openai", api_key="k1"),
            ProviderConfig(name="openai", api_key="k2", model="gpt-3.5"),
        ]
        provider = create_providers_from_configs(configs)
        assert isinstance(provider, FallbackProvider)
        assert provider.name == "fallback(openai,openai)"

    def test_empty_configs_raises(self):
        with pytest.raises(ValueError, match="No provider configs"):
            create_providers_from_configs([])


# ---------------------------------------------------------------------------
# Anthropic stub
# ---------------------------------------------------------------------------

class TestAnthropicStub:
    @pytest.mark.asyncio
    async def test_not_implemented(self):
        provider = AnthropicProvider()
        with pytest.raises(NotImplementedError):
            await provider.chat([AgentMessage(role=MessageRole.USER, content="hi")])
