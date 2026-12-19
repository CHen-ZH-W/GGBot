"""Consolidator — compresses long conversation history.

When a session exceeds the context budget (with buffer) the consolidator:

1. Archives the current full history (raw).
2. Uses an LLM to summarise the oldest messages.
3. Stores a summary checkpoint for projection without rewriting the transcript.
4. Keeps the most recent ~N tokens of messages intact for context continuity.

Compression is triggered when estimated tokens exceed
``context_budget * buffer_ratio`` (default 85%).  The remaining 15% is
reserved for the LLM response.

If the LLM summary fails the raw archive is preserved so no data is
lost; the session simply keeps its full history.
"""

from __future__ import annotations

import json
import logging

from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.memory.context_budget import (
    context_groups,
    estimate_messages_tokens,
)
from ggbot.providers.base import LLMProvider
from ggbot.session.session import Session
from ggbot.session.store import MemoryStore

logger = logging.getLogger(__name__)

_SUMMARY_MAX_SOURCE_CHARS = 60000
_SUMMARY_MAX_MESSAGE_CHARS = 4000


class Consolidator:
    """Compresses session history by summarising old messages."""

    def __init__(
        self,
        provider: LLMProvider,
        store: MemoryStore,
        context_budget: int = 65536,
        keep_recent_tokens: int = 20000,
        buffer_ratio: float = 0.85,
    ) -> None:
        self.provider = provider
        self.store = store
        self.context_budget = context_budget
        self.keep_recent_tokens = keep_recent_tokens
        self.buffer_ratio = buffer_ratio

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def consolidate_if_needed(
        self,
        session: Session,
        *,
        projected_messages: list[AgentMessage] | None = None,
        projected_extra_tokens: int = 0,
        force: bool = False,
    ) -> bool:
        """Check budget and consolidate if over the buffer threshold.

        Trigger when estimated tokens exceed ``context_budget * buffer_ratio``
        (default 85% of 65536), leaving headroom for the LLM response.
        ``projected_messages`` may include the next user message and dynamically
        injected system context, while ``projected_extra_tokens`` accounts for
        non-message payloads such as tool schemas.  This lets compaction happen
        before a provider-side emergency trim.  ``force`` is used by ``/dream``.

        Returns ``True`` if consolidation happened.
        """
        estimated_tokens = self._estimate_tokens(
            projected_messages if projected_messages is not None else session.context_messages()
        ) + max(0, projected_extra_tokens)
        threshold = int(self.context_budget * self.buffer_ratio)
        if not force and estimated_tokens <= threshold:
            return False
        if not session.messages:
            return False

        logger.info(
            "Session %s %s (~%d estimated tokens, threshold %d), consolidating...",
            session.session_key,
            "force consolidation requested" if force else "over buffer threshold",
            estimated_tokens,
            threshold,
        )
        return await self._consolidate(session, force=force)

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    async def _consolidate(self, session: Session, *, force: bool = False) -> bool:
        """Archive raw history, summarise the old part and store its coverage."""
        messages = session.context_messages()
        if not messages or (len(messages) == 1 and messages[0].metadata.get("history_checkpoint")):
            return False

        # 2. Partition by token count: keep recent ~keep_recent_tokens tokens,
        #    summarise everything before that.
        keep_index = self._find_keep_index(messages)
        to_keep = messages[keep_index:]
        to_summarise = messages[:keep_index]

        if force and not to_summarise:
            groups = context_groups(messages)
            if len(groups) > 1:
                to_summarise = [message for group in groups[:-1] for message in group]
                to_keep = list(groups[-1])
            else:
                to_summarise = messages
                to_keep = []

        if not to_summarise:
            logger.debug(
                "Nothing to summarise, only ~%d tokens of recent context",
                self._estimate_tokens(messages),
            )
            return False

        # The boundary must point to a real message, never a synthesized result.
        raw_positions = {id(message): i for i, message in enumerate(session.messages)}
        covered = next((raw_positions[id(m)] for m in to_keep if id(m) in raw_positions),
                       len(session.messages))
        previous = session.metadata.get("history_checkpoint")
        if (isinstance(previous, dict) and messages[0].metadata.get("history_checkpoint")
                and covered <= previous["covered"]):
            return False
        self.store.archive_raw(session, suffix="pre_consolidation")
        # 3. Generate summary via LLM
        summary_text = await self._generate_summary(to_summarise, session.session_key)

        if summary_text is None:
            # LLM failed — we already archived raw, so just log and keep full history
            logger.warning(
                "Summary failed for session %s; raw archive preserved. "
                "Keeping full history.",
                session.session_key,
            )
            return False

        # A checkpoint is only a model view. Keep raw messages available to
        # history, citations, and future re-summarisation.
        session.metadata["history_checkpoint"] = {"covered": covered, "summary": summary_text}
        try:
            self.store.save(session)
        except Exception:
            if previous is None:
                session.metadata.pop("history_checkpoint", None)
            else:
                session.metadata["history_checkpoint"] = previous
            raise
        logger.info(
            "Consolidated session %s: %d messages → summary + %d messages",
            session.session_key,
            len(messages),
            len(to_keep),
        )
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _estimate_tokens(self, messages: list[AgentMessage]) -> int:
        """Estimate serialized tokens using the shared request estimator."""
        return estimate_messages_tokens(messages)

    def _find_keep_index(self, messages: list[AgentMessage]) -> int:
        """Return the index where we start keeping messages intact.

        Walks backward from the end, accumulating estimated token counts
        until ``keep_recent_tokens`` is reached.  Everything before that
        index will be summarised.
        """
        groups = context_groups(messages)
        acc = 0
        keep_group_index = len(groups)
        while keep_group_index > 0 and acc < self.keep_recent_tokens:
            keep_group_index -= 1
            acc += self._estimate_tokens(groups[keep_group_index])
        return sum(len(group) for group in groups[:keep_group_index])

    async def _generate_summary(
        self, messages: list[AgentMessage], session_key: str
    ) -> str | None:
        """Ask the LLM to summarise a block of messages.

        Returns the summary text, or *None* on failure.
        """
        history_parts: list[str] = []
        per_message_budget = max(
            256,
            min(
                _SUMMARY_MAX_MESSAGE_CHARS,
                _SUMMARY_MAX_SOURCE_CHARS // max(1, len(messages)),
            ),
        )
        for m in messages:
            payload_parts = [m.content or ""]
            if m.tool_calls:
                calls = [
                    {
                        "id": tool_call.id,
                        "name": tool_call.name,
                        "arguments": tool_call.arguments,
                    }
                    for tool_call in m.tool_calls
                ]
                payload_parts.append(
                    "[tool_calls] " + json.dumps(calls, ensure_ascii=False)
                )
            content = "\n".join(part for part in payload_parts if part)
            truncated = self._balanced_excerpt(content, per_message_budget)
            history_parts.append(f"[{m.role.value}] {truncated}")
        history_text = "\n\n".join(history_parts)
        history_text = self._balanced_excerpt(history_text, _SUMMARY_MAX_SOURCE_CHARS)

        prompt_messages = [
            AgentMessage(
                role=MessageRole.SYSTEM,
                content=(
                    "You are a conversation summariser. "
                    "Summarise the following conversation history into a concise paragraph. "
                    "Preserve key facts, decisions, and user preferences. "
                    "Do not invent information not present in the history."
                ),
            ),
            AgentMessage(
                role=MessageRole.USER,
                content=f"Conversation history to summarise:\n\n{history_text}",
            ),
        ]

        try:
            response = await self.provider.chat(
                prompt_messages,
                temperature=0.3,
                max_tokens=1200,
            )
            if response.content:
                return response.content.strip()
            return None
        except Exception:
            logger.exception("Summary generation failed for %s", session_key)
            return None

    @staticmethod
    def _balanced_excerpt(text: str, limit: int) -> str:
        """Keep both ends of long evidence instead of silently losing the tail."""
        if len(text) <= limit:
            return text
        marker = f"\n... (truncated, total {len(text)} chars) ...\n"
        available = max(0, limit - len(marker))
        head = available // 2
        tail = available - head
        return f"{text[:head]}{marker}{text[-tail:] if tail else ''}"
