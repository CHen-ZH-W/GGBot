"""Consolidator — compresses long conversation history.

When a session exceeds the context budget (with buffer) the consolidator:

1. Archives the current full history (raw).
2. Uses an LLM to summarise the oldest messages.
3. Replaces the summarised block with a single summary message.
4. Keeps the most recent ~N tokens of messages intact for context continuity.

Compression is triggered when estimated tokens exceed
``context_budget * buffer_ratio`` (default 85%).  The remaining 15% is
reserved for the LLM response.

If the LLM summary fails the raw archive is preserved so no data is
lost; the session simply keeps its full history.
"""

from __future__ import annotations

import logging

from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.providers.base import LLMProvider
from ggbot.session.session import Session
from ggbot.session.store import MemoryStore

logger = logging.getLogger(__name__)

# Rough heuristic: ~3 chars per token for mixed Chinese/English text
CHARS_PER_TOKEN = 3


class Consolidator:
    """Compresses session history by summarising old messages."""

    def __init__(
        self,
        provider: LLMProvider,
        store: MemoryStore,
        context_budget: int = 200000,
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

    async def consolidate_if_needed(self, session: Session) -> bool:
        """Check budget and consolidate if over the buffer threshold.

        Trigger when estimated tokens exceed ``context_budget * buffer_ratio``
        (default 85% of 200k = 170k), leaving headroom for the LLM response.

        Returns ``True`` if consolidation happened.
        """
        estimated_tokens = self._estimate_tokens(session.messages)
        threshold = int(self.context_budget * self.buffer_ratio)
        if estimated_tokens <= threshold:
            return False

        logger.info(
            "Session %s over buffer threshold (~%d tokens > %d), consolidating...",
            session.session_key,
            estimated_tokens,
            threshold,
        )
        await self._consolidate(session)
        return True

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    async def _consolidate(self, session: Session) -> None:
        """Archive raw history, summarise old part, replace in session."""
        # 1. Always archive the raw history first (data safety)
        self.store.archive_raw(session, suffix="pre_consolidation")

        messages = list(session.messages)

        # 2. Partition by token count: keep recent ~keep_recent_tokens tokens,
        #    summarise everything before that.
        keep_index = self._find_keep_index(messages)
        to_keep = messages[keep_index:]
        to_summarise = messages[:keep_index]

        if not to_summarise:
            logger.debug(
                "Nothing to summarise, only ~%d tokens of recent context",
                self._estimate_tokens(messages),
            )
            return

        # 3. Generate summary via LLM
        summary_text = await self._generate_summary(to_summarise, session.session_key)

        if summary_text is None:
            # LLM failed — we already archived raw, so just log and keep full history
            logger.warning(
                "Summary failed for session %s; raw archive preserved. "
                "Keeping full history.",
                session.session_key,
            )
            return

        # 4. Build summary message and replace history
        summary_msg = AgentMessage(
            role=MessageRole.SYSTEM,
            content=f"<conversation_summary>\n{summary_text}\n</conversation_summary>",
        )
        session.messages = [summary_msg] + to_keep
        self.store.save(session)
        logger.info(
            "Consolidated session %s: %d messages → summary + %d messages",
            session.session_key,
            len(messages),
            len(to_keep),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _estimate_tokens(self, messages: list[AgentMessage]) -> int:
        """Rough token estimate based on character count."""
        total_chars = sum(len(m.content or "") for m in messages)
        return total_chars // CHARS_PER_TOKEN

    def _estimate_msg_tokens(self, msg: AgentMessage) -> int:
        """Token estimate for a single message."""
        return len(msg.content or "") // CHARS_PER_TOKEN

    def _find_keep_index(self, messages: list[AgentMessage]) -> int:
        """Return the index where we start keeping messages intact.

        Walks backward from the end, accumulating estimated token counts
        until ``keep_recent_tokens`` is reached.  Everything before that
        index will be summarised.
        """
        acc = 0
        i = len(messages) - 1
        while i >= 0 and acc < self.keep_recent_tokens:
            acc += self._estimate_msg_tokens(messages[i])
            i -= 1
        return max(0, i + 1)

    async def _generate_summary(
        self, messages: list[AgentMessage], session_key: str
    ) -> str | None:
        """Ask the LLM to summarise a block of messages.

        Returns the summary text, or *None* on failure.
        """
        history_parts: list[str] = []
        for m in messages:
            content = m.content or ""
            # Keep each message's first 2000 chars — enough for tool output context
            truncated = content[:2000]
            if len(content) > 2000:
                truncated += f"\n... (truncated, total {len(content)} chars)"
            history_parts.append(f"[{m.role.value}] {truncated}")
        history_text = "\n\n".join(history_parts)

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
                max_tokens=500,
            )
            if response.content:
                return response.content.strip()
            return None
        except Exception:
            logger.exception("Summary generation failed for %s", session_key)
            return None
