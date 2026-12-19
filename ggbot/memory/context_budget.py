"""Shared context-size estimation and message grouping utilities.

The estimates are intentionally conservative and provider-independent.  They
are not a tokenizer replacement; their purpose is to ensure session
consolidation and per-request trimming make the same decision with the same
unit.
"""

from __future__ import annotations

import json

from ggbot.bus.events import AgentMessage, MessageRole


# UTF-8 bytes are a safer cross-language signal than Python character count:
# Chinese characters occupy multiple bytes while ordinary English text is
# typically several bytes per token.  This remains an estimate, not a tokenizer.
BYTES_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 4


def message_serialized_bytes(message: AgentMessage) -> int:
    """Estimate all serialized message payload that reaches a provider."""
    parts = [
        message.content or "",
        message.reasoning or "",
        message.tool_call_id or "",
        message.name or "",
    ]
    for tool_call in message.tool_calls:
        parts.extend(
            [
                tool_call.id,
                tool_call.name,
                json.dumps(tool_call.arguments, ensure_ascii=False),
            ]
        )
    for attachment in message.attachments:
        parts.extend([attachment.type, attachment.url])
    return sum(len(part.encode("utf-8")) for part in parts)


def estimate_message_tokens(message: AgentMessage) -> int:
    """Return a conservative token estimate for one serialized message."""
    byte_count = message_serialized_bytes(message)
    payload_tokens = (
        byte_count + BYTES_PER_TOKEN - 1
    ) // BYTES_PER_TOKEN
    return payload_tokens + MESSAGE_OVERHEAD_TOKENS


def estimate_text_tokens(text: str) -> int:
    """Estimate tokens for serialized non-message payload such as tool schemas."""
    if not text:
        return 0
    byte_count = len(text.encode("utf-8"))
    return (byte_count + BYTES_PER_TOKEN - 1) // BYTES_PER_TOKEN


def estimate_messages_tokens(messages: list[AgentMessage]) -> int:
    """Return the shared token estimate for a message sequence."""
    return sum(estimate_message_tokens(message) for message in messages)


def context_groups(messages: list[AgentMessage]) -> list[list[AgentMessage]]:
    """Keep an assistant tool request and its adjacent results atomic."""
    groups: list[list[AgentMessage]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        group = [message]
        index += 1
        if message.role == MessageRole.ASSISTANT and message.tool_calls:
            call_ids = {tool_call.id for tool_call in message.tool_calls}
            while index < len(messages):
                candidate = messages[index]
                if (
                    candidate.role != MessageRole.TOOL
                    or candidate.tool_call_id not in call_ids
                ):
                    break
                group.append(candidate)
                index += 1
        groups.append(group)
    return groups


def sanitize_tool_protocol(messages: list[AgentMessage]) -> list[AgentMessage]:
    """Normalize assistant tool calls and adjacent tool results.

    Orphaned results are removed and missing results are represented by a
    bounded error message.  Keeping this shared prevents compaction and the
    provider-call safety pass from applying different protocol rules.
    """
    result: list[AgentMessage] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.role == MessageRole.TOOL:
            index += 1
            continue
        if message.role != MessageRole.ASSISTANT or not message.tool_calls:
            result.append(message)
            index += 1
            continue

        result.append(message)
        expected = {tool_call.id: tool_call for tool_call in message.tool_calls}
        observed: dict[str, AgentMessage] = {}
        index += 1
        while index < len(messages) and messages[index].role == MessageRole.TOOL:
            tool_message = messages[index]
            if (
                tool_message.tool_call_id in expected
                and tool_message.tool_call_id not in observed
            ):
                observed[tool_message.tool_call_id] = tool_message
            index += 1

        for tool_call in message.tool_calls:
            result.append(
                observed.get(tool_call.id)
                or AgentMessage(
                    role=MessageRole.TOOL,
                    content=f"Error: tool result for {tool_call.name} was lost.",
                    tool_call_id=tool_call.id,
                    name=tool_call.name,
                    metadata={"is_error": True, "missing": True},
                )
            )

    return result
