"""Research profile — captures the user's long-term research identity.

The profile is a YAML file stored under ``workspace/research/profile/profile.yaml``.
It is loaded once on startup and injected into the system prompt by
:class:`ContextBuilder` so that every agent run is aware of the user's
research context.

The profile does **not** contain paper facts, chunks, or citations —
those belong in the paper knowledge base (RAG) and the evidence pool.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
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
        self._learned_path = (
            path.with_name("learned_profile.json") if path is not None else None
        )
        self._lock = threading.RLock()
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
        """Load the user-managed YAML plus the learned profile overlay."""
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

        learned = self._load_learned()
        self.interests = _merge_strings(
            _as_str_list(data.get("interests", [])),
            _as_str_list(learned.get("interests", [])),
        )
        self.keywords = _merge_strings(
            _as_str_list(data.get("keywords", [])),
            _as_str_list(learned.get("keywords", [])),
        )
        self.dislikes = _merge_strings(
            _as_str_list(data.get("dislikes", [])),
            _as_str_list(learned.get("dislikes", [])),
        )
        self.preferred_methods = _merge_strings(
            _as_str_list(data.get("preferred_methods", [])),
            _as_str_list(learned.get("preferred_methods", [])),
        )
        self.preferred_datasets = _merge_strings(
            _as_str_list(data.get("preferred_datasets", [])),
            _as_str_list(learned.get("preferred_datasets", [])),
        )
        self.active_projects = _merge_projects(
            _as_dict_list(data.get("active_projects", [])),
            _as_dict_list(learned.get("active_projects", [])),
        )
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

    def apply_updates(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Merge conversation-derived profile facts into a separate overlay.

        ``profile.yaml`` remains user-managed and is never rewritten. Learned
        facts live in ``learned_profile.json`` so they can evolve without
        destroying comments, watcher source configuration, or manual edits.
        The returned mapping contains only fields that actually changed.
        """
        with self._lock:
            return self._apply_updates_unlocked(updates)

    def _apply_updates_unlocked(self, updates: dict[str, Any]) -> dict[str, Any]:
        if self._learned_path is None or not isinstance(updates, dict):
            return {}

        learned = self._load_learned()
        changed: dict[str, Any] = {}
        string_fields = (
            "interests",
            "keywords",
            "dislikes",
            "preferred_methods",
            "preferred_datasets",
        )
        current_by_field = {
            field: list(getattr(self, field))
            for field in string_fields
        }
        for field in string_fields:
            additions = _as_str_list(updates.get(field, []))
            merged_current = _merge_strings(current_by_field[field], additions)
            actual_additions = [
                item for item in merged_current
                if item.casefold() not in {old.casefold() for old in current_by_field[field]}
            ]
            if not actual_additions:
                continue
            learned[field] = _merge_strings(
                _as_str_list(learned.get(field, [])),
                actual_additions,
            )
            changed[field] = actual_additions

        projects = _as_dict_list(updates.get("active_projects", []))
        if projects:
            before = _project_index(self.active_projects)
            learned_projects = _as_dict_list(learned.get("active_projects", []))
            merged_learned = _merge_projects(learned_projects, projects)
            after = _project_index(_merge_projects(self.active_projects, projects))
            changed_projects = [
                project for key, project in after.items()
                if before.get(key) != project
            ]
            if changed_projects:
                learned["active_projects"] = merged_learned
                changed["active_projects"] = changed_projects

        if not changed:
            return {}
        self._write_learned(learned)
        self._load()
        return changed

    def _load_learned(self) -> dict[str, Any]:
        path = self._learned_path
        if path is None or not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("Failed to parse learned research profile; ignoring it")
            return {}
        return data if isinstance(data, dict) else {}

    def _write_learned(self, data: dict[str, Any]) -> None:
        path = self._learned_path
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)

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
        return [str(v).strip() for v in value if str(v).strip()]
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


def _merge_strings(*groups: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for item in group:
            clean = str(item).strip()
            key = clean.casefold()
            if not clean or key in seen:
                continue
            seen.add(key)
            result.append(clean)
    return result


def _project_index(projects: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {
        project.get("name", "").strip().casefold(): project
        for project in projects
        if project.get("name", "").strip()
    }


def _merge_projects(
    base: list[dict[str, str]],
    updates: list[dict[str, str]],
) -> list[dict[str, str]]:
    result = [dict(project) for project in base if project.get("name", "").strip()]
    positions = {
        project.get("name", "").strip().casefold(): index
        for index, project in enumerate(result)
    }
    for raw in updates:
        name = str(raw.get("name", "")).strip()
        if not name:
            continue
        project = {
            "name": name,
            "description": str(raw.get("description", "")).strip(),
            "status": str(raw.get("status", "active")).strip() or "active",
        }
        key = name.casefold()
        if key in positions:
            current = dict(result[positions[key]])
            current.update({key: value for key, value in project.items() if value})
            result[positions[key]] = current
        else:
            positions[key] = len(result)
            result.append(project)
    return result
