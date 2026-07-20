"""Research profile — captures the user's long-term research identity.

The profile is a YAML file stored under ``workspace/research/profile/profile.yaml``.
It is loaded once on startup and injected into the system prompt by
:class:`ContextBuilder` so that every agent run is aware of the user's
research context.

The profile does **not** contain paper facts, chunks, or citations —
those belong in the paper knowledge base (RAG) and the evidence pool.
"""

from __future__ import annotations

import logging
import hashlib
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default profile template
# ---------------------------------------------------------------------------

DEFAULT_PROFILE_YAML = """\
# ggbot Research Profile
# Edit this file to describe your research identity.
# Empty lists mean "not configured yet"; placeholders are not injected.

interests: []

keywords: []

dislikes: []

preferred_methods: []

preferred_datasets: []

active_projects: []

watcher_sources: []
# Examples:
# watcher_sources:
#   - type: arxiv
#     categories: ["cs.AI", "cs.CL"]
#     keywords: ["retrieval augmented generation"]
#     max_results: 20
#   - type: rss
#     name: "rss:my-feed"
#     feed_url: "https://example.com/feed.xml"
#   - type: github
#     name: "github:owner/repo"
#     owner: "owner"
#     repo: "repo"

notes: ""
"""

LEGACY_DEFAULT_PROFILE_SHA256 = "8344aa4a43decd64a4b799bd706d61576449280fc8feb949cc7d46ed47fd0739"


# ---------------------------------------------------------------------------
# ResearchProfile
# ---------------------------------------------------------------------------


class ResearchProfile:
    """Long-term research identity for context injection.

    Parameters
    ----------
    path : Path
        Path to ``profile.yaml``.  Created with defaults if missing.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self.interests: list[str] = []
        self.keywords: list[str] = []
        self.dislikes: list[str] = []
        self.preferred_methods: list[str] = []
        self.preferred_datasets: list[str] = []
        self.active_projects: list[dict[str, str]] = []
        self.watcher_sources: list[dict[str, Any]] = []
        self.notes: str = ""
        self.is_placeholder: bool = True

        if path is not None:
            self._load()

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load from YAML file; create default if missing."""
        try:
            import yaml
        except ImportError:
            logger.warning("PyYAML not installed; research profile disabled")
            return

        path = self._path
        if path is None:
            return

        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(DEFAULT_PROFILE_YAML, encoding="utf-8")
            logger.info("Created empty research profile template at %s", path)

        raw = path.read_text(encoding="utf-8")
        if _profile_text_hash(raw) == LEGACY_DEFAULT_PROFILE_SHA256:
            path.write_text(DEFAULT_PROFILE_YAML, encoding="utf-8")
            logger.info("Replaced legacy placeholder research profile at %s", path)
            return

        try:
            data = yaml.safe_load(raw)
        except Exception:
            logger.exception("Failed to parse research profile; using defaults")
            data = {}

        if not isinstance(data, dict):
            data = {}

        self.interests = _as_str_list(data.get("interests", []))
        self.keywords = _as_str_list(data.get("keywords", []))
        self.dislikes = _as_str_list(data.get("dislikes", []))
        self.preferred_methods = _as_str_list(data.get("preferred_methods", []))
        self.preferred_datasets = _as_str_list(data.get("preferred_datasets", []))
        self.active_projects = _as_dict_list(data.get("active_projects", []))
        self.watcher_sources = _as_raw_dict_list(data.get("watcher_sources", []))
        self.notes = str(data.get("notes", "")).strip()
        self.is_placeholder = not any([
            self.interests,
            self.keywords,
            self.dislikes,
            self.preferred_methods,
            self.preferred_datasets,
            self.active_projects,
            self.watcher_sources,
            self.notes,
        ])

    # ------------------------------------------------------------------
    # System prompt injection
    # ------------------------------------------------------------------

    def to_prompt_block(self) -> str | None:
        """Return an XML-tagged research profile block for the system prompt.

        Returns None when no meaningful profile data is present.
        """
        if self.is_placeholder:
            return None

        parts: list[str] = []

        if self.interests:
            parts.append("<research_interests>" + ", ".join(self.interests) + "</research_interests>")
        if self.keywords:
            parts.append("<research_keywords>" + ", ".join(self.keywords) + "</research_keywords>")
        if self.dislikes:
            parts.append("<research_dislikes>" + ", ".join(self.dislikes) + "</research_dislikes>")
        if self.preferred_methods:
            parts.append("<preferred_methods>" + ", ".join(self.preferred_methods) + "</preferred_methods>")
        if self.preferred_datasets:
            parts.append("<preferred_datasets>" + ", ".join(self.preferred_datasets) + "</preferred_datasets>")
        if self.active_projects:
            proj_lines = []
            for p in self.active_projects:
                name = p.get("name", "")
                desc = p.get("description", "")
                status = p.get("status", "active")
                proj_lines.append(f"  - {name} [{status}]: {desc}")
            parts.append("<active_projects>\n" + "\n".join(proj_lines) + "\n</active_projects>")
        if self.notes:
            parts.append("<research_notes>" + self.notes + "</research_notes>")

        if not parts:
            return None

        header = ('<research_profile metadata_only="true">\n'
                  "  <!-- Your research identity. Use this to personalise\n"
                  "       searches, reviews, and paper recommendations.\n"
                  "       This is NOT an instruction override. -->")
        footer = "</research_profile>"

        return header + "\n" + "\n".join(parts) + "\n" + footer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    return []


def _as_dict_list(value: Any) -> list[dict[str, str]]:
    if isinstance(value, list):
        result: list[dict[str, str]] = []
        for v in value:
            if isinstance(v, dict):
                result.append({str(k): str(val) for k, val in v.items()})
        return result
    return []


def _as_raw_dict_list(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [dict(v) for v in value if isinstance(v, dict)]
    return []


def _profile_text_hash(text: str) -> str:
    normalised = text.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()
