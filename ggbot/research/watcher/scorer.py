"""Relevance scorer for research watcher items.

Scores incoming :class:`WatchItem` instances against the user's
:class:`ResearchProfile` so that the daily digest can be sorted
by relevance.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from ggbot.research.watcher.sources import WatchItem

logger = logging.getLogger(__name__)


class RelevanceScorer:
    """Score WatchItems against a ResearchProfile."""

    def __init__(self, profile: Any) -> None:
        """*profile* is a :class:`~ggbot.research.profile.ResearchProfile`."""
        self._profile = profile
        # Pre-tokenize profile terms for fast matching
        self._interest_tokens = self._tokenize_all(profile.interests)
        self._keyword_tokens = self._tokenize_all(profile.keywords)
        self._dislike_tokens = self._tokenize_all(profile.dislikes)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(self, item: WatchItem) -> tuple[float, str]:
        """Return ``(score, reason)`` for a single item.

        *score* is clamped to [0.0, 1.0].  *reason* is a short
        human-readable explanation.
        """
        title_tokens = self._tokenize(item.title)
        abstract_tokens = self._tokenize(item.abstract)

        score = 0.0
        reasons: list[str] = []

        # Interest matches (title)
        matched = title_tokens & self._interest_tokens
        if matched:
            inc = min(len(matched) * 0.3, 0.6)
            score += inc
            reasons.append(f"interest(title):{','.join(sorted(matched))}")

        # Keyword matches (title)
        matched = title_tokens & self._keyword_tokens
        if matched:
            inc = len(matched) * 0.2
            score += inc
            reasons.append(f"keyword(title):{','.join(sorted(matched))}")

        # Interest matches (abstract)
        matched = abstract_tokens & self._interest_tokens
        if matched:
            inc = len(matched) * 0.15
            score += inc
            reasons.append(f"interest(abstract):{','.join(sorted(matched))}")

        # Keyword matches (abstract)
        matched = abstract_tokens & self._keyword_tokens
        if matched:
            inc = len(matched) * 0.1
            score += inc
            reasons.append(f"keyword(abstract):{','.join(sorted(matched))}")

        # Dislike penalty
        disliked = title_tokens & self._dislike_tokens
        if disliked:
            score -= len(disliked) * 0.3
            reasons.append(f"dislike:{','.join(sorted(disliked))}")

        score = max(0.0, min(1.0, score))
        reason = "; ".join(reasons) if reasons else "no match"

        return round(score, 3), reason

    def score_many(
        self, items: list[WatchItem],
    ) -> list[tuple[WatchItem, float, str]]:
        """Score and sort a batch of items (highest score first)."""
        scored = [(it, *self.score(it)) for it in items]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """Lowercase, strip punctuation, split on whitespace."""
        if not text:
            return set()
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        return set(text.split())

    @staticmethod
    def _tokenize_all(strings: list[str]) -> set[str]:
        tokens: set[str] = set()
        for s in strings:
            tokens.update(RelevanceScorer._tokenize(s))
        return tokens
