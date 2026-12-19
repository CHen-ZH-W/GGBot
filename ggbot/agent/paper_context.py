"""Select local paper evidence for a conversation turn."""

from __future__ import annotations

import logging
import re

from ggbot.agent.context import reference_message
from ggbot.bus.events import AgentMessage, InboundMessage, MessageRole, ToolCall
from ggbot.tools.base import ToolContext
from ggbot.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


_PAPER_LIBRARY_FOLLOWUP_RE = re.compile(
    r"这篇|那篇|该论文|该文献|第[一二三四五六七八九十百\d]+篇|前一篇|后一篇|"
    r"前者|后者|它(?:的|有|是|讲|用)|"
    r"\b(?:this|that|the|previous|next|first|second|third)\s+paper\b",
    re.IGNORECASE,
)


def _recent_conversation_texts(
    messages: list[AgentMessage],
    *,
    current_text: str,
    limit: int,
) -> list[str]:
    """Return only the nearest prior user/assistant messages.

    The current user message is already present at the end of the context,
    so skip it once. Keeping this window small prevents one old research
    request from triggering automatic paper retrieval indefinitely.
    """
    recent: list[str] = []
    skipped_current = False
    current = current_text.strip()
    for message in reversed(messages):
        if message.metadata.get("context_reference") or message.role not in {MessageRole.USER, MessageRole.ASSISTANT}:
            continue
        content = (message.content or "").strip()
        if (
            not skipped_current
            and message.role == MessageRole.USER
            and content == current
        ):
            skipped_current = True
            continue
        if content:
            recent.append(content)
            if len(recent) >= limit:
                break
    return recent

def should_search(
    tool_registry: ToolRegistry,
    inbound: InboundMessage,
    messages: list[AgentMessage] | None = None,
) -> bool:
    """Use a cheap local matcher before paying for a RAG embedding query."""
    metadata = inbound.metadata or {}
    if (
        metadata.get("background_run")
        or metadata.get("watcher_task_id")
        or metadata.get("watcher_report_type")
        or metadata.get("deepresearch_run_id")
        or metadata.get("is_heartbeat")
        or inbound.channel.startswith("deepresearch")
    ):
        return False

    tool = tool_registry.get_tool("paper_search")
    matcher = getattr(tool, "should_auto_search", None) if tool is not None else None
    if not callable(matcher):
        return False
    try:
        if matcher(inbound.text or ""):
            return True
        if not messages or not _PAPER_LIBRARY_FOLLOWUP_RE.search(inbound.text or ""):
            return False
        return any(
            matcher(previous)
            for previous in _recent_conversation_texts(
                messages,
                current_text=inbound.text or "",
                limit=4,
            )
        )
    except Exception:
        logger.exception("Paper-library routing check failed; continuing without automatic RAG")
        return False


def _automatic_paper_search_query(
    tool_registry: ToolRegistry,
    inbound: InboundMessage,
    messages: list[AgentMessage],
) -> str:
    current = (inbound.text or "").strip()
    if not _PAPER_LIBRARY_FOLLOWUP_RE.search(current):
        return current
    tool = tool_registry.get_tool("paper_search")
    matcher = getattr(tool, "should_auto_search", None) if tool is not None else None
    if not callable(matcher):
        return current
    for previous in _recent_conversation_texts(
        messages,
        current_text=current,
        limit=4,
    ):
        try:
            if matcher(previous):
                return f"{previous}\nFollow-up question: {current}"
        except Exception:
            break
    return current


async def append_evidence(
    inbound: InboundMessage,
    *,
    messages: list[AgentMessage],
    tool_registry: ToolRegistry,
    tool_context: ToolContext,
) -> bool:
    """Execute paper_search once and attach its evidence to the user turn.

    This is application-side retrieval, not a tool call chosen by the
    model.  Representing it as an assistant tool call breaks providers
    such as DeepSeek thinking mode, which require every assistant tool
    call to carry provider-generated ``reasoning_content``.
    """
    if tool_registry.get_tool("paper_search") is None:
        return False
    query = _automatic_paper_search_query(tool_registry, inbound, messages)
    if not query:
        return False
    tool_call = ToolCall(
        id=f"auto_paper_search_{int(inbound.timestamp * 1000)}",
        name="paper_search",
        arguments={"query": query, "top_k": 8},
    )
    result = await tool_registry.execute(tool_call, tool_context)
    if result.is_error:
        logger.warning("Automatic local search failed. Continuing without injected evidence.")
        return False
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.role != MessageRole.USER or message.metadata.get("context_reference"):
            continue
        ref = reference_message("Local paper evidence", result.output)
        ref.metadata["automatic_local_rag"] = True
        messages.insert(index, ref)
        return True
    logger.warning("Automatic paper search produced evidence without a user message")
    return False
