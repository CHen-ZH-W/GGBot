"""Abstract base class for LLM providers.

AgentRunner imports **only** from this module — it never touches a
concrete SDK.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ggbot.bus.events import AgentMessage
from ggbot.bus.events import ChatResponse as LLMResponse


class LLMProvider(ABC):
    """Abstract LLM provider.

    All concrete implementations (OpenAI, Anthropic, Ollama, etc.) must
    honour this contract so that the agent core stays vendor-agnostic.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""

    @abstractmethod
    async def chat(
        self,
        messages: list[AgentMessage],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        on_delta=None,
    ) -> LLMResponse:
        """Send a chat request and return a normalised response.

        Args:
            messages: Conversation history in agent-native format.
            tools: JSON-Schema descriptions of available tools.
            model: Override the default model id.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            An ``LLMResponse`` (alias of ``ChatResponse``) with
            ``content``, ``tool_calls``, ``finish_reason`` and ``usage``.
        """

    async def close(self) -> None:
        """Release any network resources.  Safe to call multiple times."""
        pass  # default no-op
