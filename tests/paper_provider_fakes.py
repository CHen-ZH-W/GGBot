"""Deterministic provider responses for paper metadata tests."""

from __future__ import annotations

import asyncio
from typing import Any

from ggbot.bus.events import ChatResponse


class StaticChatProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        return ChatResponse(content=self.content)


class SlowTrackingChatProvider:
    def __init__(self, delay: float = 0.02) -> None:
        self.delay = delay
        self.calls = 0
        self.active = 0
        self.max_active = 0

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)
            return ChatResponse(content="{}")
        finally:
            self.active -= 1


class SequenceChatProvider:
    def __init__(self, contents: list[str]) -> None:
        self.contents = contents
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
        self.calls.append((messages, kwargs))
        index = min(len(self.calls) - 1, len(self.contents) - 1)
        return ChatResponse(content=self.contents[index])
