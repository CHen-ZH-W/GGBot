"""Anthropic provider — stub for future implementation.

When implemented this class will translate agent-native messages into
Anthropic's Message API format and normalise responses back into
``LLMResponse``.
"""

from __future__ import annotations

from typing import Any

from ggbot.bus.events import AgentMessage
from ggbot.providers.base import LLMProvider, LLMResponse


class AnthropicProvider(LLMProvider):
    """Placeholder for Claude / Anthropic integration."""

    @property
    def name(self) -> str:
        return "anthropic"

    async def chat(
        self,
        messages: list[AgentMessage],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        on_delta=None,
    ) -> LLMResponse:
        raise NotImplementedError(
            "Anthropic provider is not yet implemented. "
            "Please use OpenAIProvider or contribute the Anthropic adapter."
        )
