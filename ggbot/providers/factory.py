"""Factory for creating LLM providers from configuration.

Supports single-provider and fallback-provider setups.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from ggbot import deepseek
from ggbot.bus.events import AgentMessage
from ggbot.config import ProviderConfig
from ggbot.providers.base import LLMProvider, LLMResponse
from ggbot.providers.openai_provider import OpenAIProvider

logger = logging.getLogger(__name__)


class FallbackProvider(LLMProvider):
    """Wraps a list of providers and tries them in order.

    The first successful response is returned; if every provider fails
    the last exception is re-raised.
    """

    def __init__(self, providers: list[LLMProvider]) -> None:
        if not providers:
            raise ValueError("FallbackProvider requires at least one provider")
        self.providers = providers

    @property
    def name(self) -> str:
        return f"fallback({','.join(p.name for p in self.providers)})"

    async def chat(
        self,
        messages: list[AgentMessage],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        on_delta=None,
    ) -> LLMResponse:
        last_error: BaseException | None = None
        for provider in self.providers:
            try:
                return await provider.chat(
                    messages,
                    tools=tools,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_delta=on_delta,
                )
            except Exception as exc:
                logger.warning(
                    "Provider %s failed (%s), trying next…",
                    provider.name,
                    type(exc).__name__,
                )
                last_error = exc
        # All providers exhausted
        assert last_error is not None
        raise last_error

    async def close(self) -> None:
        for provider in self.providers:
            try:
                await provider.close()
            except Exception:
                logger.exception("Error closing provider %s", provider.name)


def create_provider(config: ProviderConfig) -> LLMProvider:
    """Create a single concrete provider from a configuration object."""
    name = config.name.lower()
    if name == "openai" or config.base_url is not None:
        api_key = config.api_key
        if deepseek.official(config.base_url) and not api_key:
            api_key = os.environ.get("DEEPSEEK_API_KEY")
        return OpenAIProvider(
            api_key=api_key,
            base_url=config.base_url or "https://api.openai.com/v1",
            model=config.model,
            timeout=float(config.timeout),
            thinking=config.thinking,
            reasoning_effort=config.reasoning_effort,
        )
    if name == "anthropic":
        raise ValueError(
            "The native Anthropic adapter is not implemented. Configure an "
            "OpenAI-compatible provider with baseUrl, or select a supported provider."
        )
    raise ValueError(f"Unknown provider: {config.name}")


def create_providers_from_configs(
    configs: list[ProviderConfig],
) -> LLMProvider:
    """Create a provider (or fallback chain) from a list of configs.

    A single config returns the provider directly; multiple configs are
    wrapped in a ``FallbackProvider``.
    """
    if not configs:
        raise ValueError("No provider configs given")
    providers = [create_provider(c) for c in configs]
    if len(providers) == 1:
        return providers[0]
    return FallbackProvider(providers)
