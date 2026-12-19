"""OpenAI provider with full SSE streaming support."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from ggbot import deepseek
from ggbot.bus.events import AgentMessage, MessageRole, ToolCall
from ggbot.providers.base import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Retryable statuses
# ---------------------------------------------------------------------------

_RETRYABLE = {429, 500, 502, 503, 504}
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 1.0  # seconds


class OpenAIProvider(LLMProvider):
    """LLM provider backed by OpenAI-compatible API with SSE streaming."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: int = 120,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.default_model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.thinking = thinking or "enabled"
        self.reasoning_effort = reasoning_effort or deepseek.DEFAULT_EFFORT
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return "openai"

    @property
    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout))
        return self._client

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[AgentMessage],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        on_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> LLMResponse:
        """Send a chat request, optionally streaming deltas via *on_delta*."""
        payload = self._build_payload(
            messages, tools, model, temperature, max_tokens,
            stream=on_delta is not None,
        )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        logger.debug(
            "OpenAI request to %s/chat/completions — model=%s stream=%s",
            self.base_url, payload["model"], payload.get("stream", False),
        )

        if on_delta is not None:
            emitted = False

            async def tracked_delta(text: str) -> None:
                nonlocal emitted
                emitted = True
                await on_delta(text)

            last_exc: Exception | None = None
            for attempt in range(_MAX_RETRIES + 1):
                try:
                    return await self._stream_response(payload, headers, tracked_delta)
                except (httpx.HTTPStatusError, httpx.ConnectError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    if (
                        emitted
                        or not self._is_retryable_exception(exc)
                        or attempt >= _MAX_RETRIES
                    ):
                        raise
                    delay = _RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "OpenAI stream setup retry after %s on attempt %d/%d, waiting %.1fs",
                        self._exception_text(exc), attempt + 1, _MAX_RETRIES, delay,
                    )
                    await asyncio.sleep(delay)
            raise last_exc  # type: ignore[misc]

        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES + 1):
            try:
                response = await self._http.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if response.status_code in _RETRYABLE and attempt < _MAX_RETRIES:
                    delay = _RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "OpenAI retryable %d on attempt %d/%d, waiting %.1fs",
                        response.status_code, attempt + 1, _MAX_RETRIES, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                self._raise_for_status_with_detail(response)
                return self._parse_response(response.json(), replay=self._requires_replay(payload))
            except (httpx.HTTPStatusError, httpx.ConnectError, httpx.TimeoutException) as exc:
                last_exc = exc
                if self._is_retryable_exception(exc) and attempt < _MAX_RETRIES:
                    delay = _RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "OpenAI retryable error %s on attempt %d/%d, waiting %.1fs",
                        self._exception_text(exc), attempt + 1, _MAX_RETRIES, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

        raise last_exc  # type: ignore[misc]

    # ------------------------------------------------------------------
    # SSE streaming
    # ------------------------------------------------------------------

    async def _stream_response(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
        on_delta: Callable[[str], Awaitable[None]],
    ) -> LLMResponse:
        """Send request with stream=True and parse SSE chunks."""
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_call_buf: dict[int, dict[str, Any]] = {}
        finish_reason = "stop"
        usage: dict[str, int] = {}

        async with self._http.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
        ) as response:
            if response.is_error:
                # Streaming responses are not buffered automatically.  Read
                # the small error body so the provider's diagnostic survives.
                await response.aread()
            self._raise_for_status_with_detail(response)
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                chunk_usage = chunk.get("usage")
                if isinstance(chunk_usage, dict):
                    usage = {
                        str(key): value
                        for key, value in chunk_usage.items()
                        if isinstance(value, int)
                    }
                choices = chunk.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0]
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta", {})
                finish = choice.get("finish_reason")
                if finish:
                    finish_reason = finish

                # Content delta
                content_delta = delta.get("content", "")
                if content_delta:
                    content_parts.append(content_delta)
                    await on_delta(content_delta)

                reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning_delta:
                    reasoning_parts.append(reasoning_delta)

                # Tool call deltas (accumulate)
                for tc_delta in delta.get("tool_calls") or []:
                    idx = tc_delta.get("index", 0)
                    if idx not in tool_call_buf:
                        tool_call_buf[idx] = {"id": "", "name": "", "arguments": ""}
                    buf = tool_call_buf[idx]
                    if tc_delta.get("id"):
                        buf["id"] = tc_delta["id"]
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        buf["name"] = fn["name"]
                    if fn.get("arguments"):
                        buf["arguments"] += fn["arguments"]

        # Parse accumulated tool calls
        tool_calls: list[ToolCall] = []
        for index in sorted(tool_call_buf):
            buf = tool_call_buf[index]
            if buf["name"]:
                args: dict[str, Any] = {}
                try:
                    args = json.loads(buf["arguments"]) if buf["arguments"] else {}
                except json.JSONDecodeError:
                    logger.warning("Failed to parse tool call arguments: %s", buf["arguments"])
                tool_calls.append(
                    ToolCall(id=buf["id"], name=buf["name"], arguments=args)
                )

        content = "".join(content_parts) or None
        return LLMResponse(
            content=content,
            reasoning="".join(reasoning_parts) or None,
            replay_reasoning=self._requires_replay(payload),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_payload(
        self,
        messages: list[AgentMessage],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        temperature: float,
        max_tokens: int | None,
        *,
        stream: bool = False,
    ) -> dict[str, Any]:
        selected = model or self.default_model
        payload: dict[str, Any] = {"model": selected, "stream": stream}
        if deepseek.official(self.base_url):
            payload["model"] = deepseek.canonical(selected)
            mode = "disabled" if selected == "deepseek-chat" else self.thinking
            payload["thinking"] = {"type": mode}
            if mode == "enabled":
                payload["reasoning_effort"] = self.reasoning_effort
            else:
                payload["temperature"] = temperature
            if payload["model"] == deepseek.PRO and any(m.attachments for m in messages):
                raise ValueError("deepseek-v4-pro 仅支持文本输入，请切换到 deepseek-flash 处理图片。")
            if max_tokens is not None and max_tokens > deepseek.MAX_OUTPUT_TOKENS:
                raise ValueError(f"DeepSeek max_tokens cannot exceed {deepseek.MAX_OUTPUT_TOKENS}.")
        else:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
        payload["messages"] = self._convert_messages(messages, replay=self._requires_replay(payload))
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    @staticmethod
    def _requires_replay(payload: dict[str, Any]) -> bool:
        return bool(payload.get("tools") and payload.get("thinking", {}).get("type") == "enabled")

    def _convert_messages(
        self, messages: list[AgentMessage], *, replay: bool = False,
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for m in messages:
            msg: dict[str, Any] = {"role": m.role.value}
            if m.attachments:
                content_blocks: list[dict[str, Any]] = [
                    {"type": "text", "text": m.content}
                ]
                for att in m.attachments:
                    content_blocks.append(
                        {"type": "image_url", "image_url": {"url": att.url}}
                    )
                msg["content"] = content_blocks
            else:
                msg["content"] = m.content

            if m.role == MessageRole.ASSISTANT and m.reasoning:
                # With tools enabled, DeepSeek needs every prior assistant turn,
                # including final answers which did not call a tool.
                if replay or (m.tool_calls and not deepseek.official(self.base_url)):
                    msg["reasoning_content"] = m.reasoning
            if m.role == MessageRole.ASSISTANT and m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in m.tool_calls
                ]
            if m.role == MessageRole.TOOL and m.tool_call_id:
                msg["tool_call_id"] = m.tool_call_id
            result.append(msg)
        return result

    @staticmethod
    def _raise_for_status_with_detail(response: httpx.Response) -> None:
        """Raise HTTPStatusError while retaining the provider's error hint."""
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = ""
            try:
                data = response.json()
                if isinstance(data, dict):
                    error = data.get("error")
                    if isinstance(error, dict):
                        detail = str(error.get("message") or error.get("type") or "")
                    if not detail:
                        detail = str(data.get("message") or "")
            except (ValueError, TypeError):
                detail = ""
            if not detail:
                detail = response.text.strip()
            if detail:
                detail = " ".join(detail.split())[:2000]
                message = f"{exc}. Provider response: {detail}"
            else:
                message = str(exc)
            raise httpx.HTTPStatusError(
                message,
                request=exc.request,
                response=exc.response,
            ) from exc

    @staticmethod
    def _is_retryable_exception(exc: Exception) -> bool:
        if isinstance(exc, (httpx.ConnectError, httpx.TimeoutException)):
            return True
        status = getattr(getattr(exc, "response", None), "status_code", 0)
        return status in _RETRYABLE

    @staticmethod
    def _exception_text(exc: Exception) -> str:
        detail = str(exc).strip()
        return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__

    def _parse_response(self, data: dict[str, Any], *, replay: bool = False) -> LLMResponse:
        choice = data["choices"][0]
        message = choice["message"]

        content = message.get("content")
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        tool_calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            if tc.get("type") == "function":
                func = tc["function"]
                arguments: dict[str, Any] = {}
                try:
                    arguments = json.loads(func.get("arguments", "{}"))
                except json.JSONDecodeError:
                    logger.warning(
                        "Failed to parse tool call arguments: %s", func.get("arguments")
                    )
                tool_calls.append(
                    ToolCall(id=tc["id"], name=func["name"], arguments=arguments)
                )

        usage = data.get("usage", {})
        return LLMResponse(
            content=content,
            reasoning=reasoning,
            replay_reasoning=replay,
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason", "stop"),
            usage=usage,
        )
