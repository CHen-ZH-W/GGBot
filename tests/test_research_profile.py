"""Tests for research profile defaults and watcher source configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from ggbot.research.profile import ResearchProfile
from ggbot.research.watcher.sources import ArxivSource, GitHubSource, RSSSource, create_default_sources


pytest.importorskip("yaml")


LEGACY_DEFAULT_PROFILE_YAML = (
    "# " + "GG" + """bot Research Profile
# Edit this file to describe your research identity.
# This is injected into the system prompt for every agent run.

interests:
  - "Machine Learning"
  - "Natural Language Processing"

keywords:
  - "transformer"
  - "attention mechanism"
  - "RAG"

dislikes:
  - "blockchain"

preferred_methods:
  - "PyTorch"
  - "JAX"

preferred_datasets:
  - "ImageNet"
  - "SQuAD"

active_projects:
  - name: "RAG Enhancement"
    description: "Improving retrieval-augmented generation accuracy"
    status: "active"

notes: |
  I prefer papers with reproducible code and clear ablation studies.
"""
)


def test_missing_profile_creates_empty_placeholder(tmp_path: Path):
    path = tmp_path / "research" / "profile" / "profile.yaml"

    profile = ResearchProfile(path)

    assert path.exists()
    assert profile.is_placeholder is True
    assert profile.to_prompt_block() is None
    assert profile.keywords == []
    assert profile.active_projects == []


def test_legacy_default_profile_is_migrated_to_empty_placeholder(tmp_path: Path):
    path = tmp_path / "profile.yaml"
    path.write_text(LEGACY_DEFAULT_PROFILE_YAML, encoding="utf-8")

    profile = ResearchProfile(path)

    assert profile.is_placeholder is True
    assert profile.to_prompt_block() is None
    text = path.read_text(encoding="utf-8")
    assert "RAG Enhancement" not in text
    assert "Machine Learning" not in text


def test_explicit_profile_is_prompt_visible(tmp_path: Path):
    path = tmp_path / "profile.yaml"
    path.write_text(
        """
interests:
  - mechanistic interpretability
keywords:
  - sparse autoencoder
active_projects:
  - name: feature circuits
    description: tracing features
    status: active
notes: prefer reproducible experiments
""",
        encoding="utf-8",
    )

    profile = ResearchProfile(path)
    block = profile.to_prompt_block()

    assert profile.is_placeholder is False
    assert block is not None
    assert "mechanistic interpretability" in block
    assert "feature circuits" in block


def test_conversation_updates_use_learned_overlay_without_rewriting_manual_yaml(tmp_path: Path):
    path = tmp_path / "profile.yaml"
    original = "interests:\n  - information retrieval\nwatcher_sources: []\n"
    path.write_text(original, encoding="utf-8")
    profile = ResearchProfile(path)

    changed = profile.apply_updates({
        "interests": ["Agent Memory", "information retrieval"],
        "preferred_methods": ["controlled ablation"],
        "active_projects": [{
            "name": "Layered Memory",
            "description": "Connect conversations and shared evidence",
            "status": "active",
        }],
    })

    assert path.read_text(encoding="utf-8") == original
    assert changed["interests"] == ["Agent Memory"]
    assert (tmp_path / "learned_profile.json").exists()
    assert profile.interests == ["information retrieval", "Agent Memory"]
    assert "controlled ablation" in profile.to_prompt_block()

    reloaded = ResearchProfile(path)
    assert reloaded.active_projects[0]["name"] == "Layered Memory"


def test_watcher_sources_are_empty_until_explicitly_configured(tmp_path: Path):
    profile = ResearchProfile(tmp_path / "profile.yaml")

    assert create_default_sources(profile) == []


def test_watcher_sources_use_explicit_profile_config(tmp_path: Path):
    path = tmp_path / "profile.yaml"
    path.write_text(
        """
keywords:
  - retrieval augmented generation
watcher_sources:
  - type: arxiv
    categories: ["cs.IR"]
    max_results: 5
  - type: rss
    name: "rss:custom"
    feed_url: "https://example.com/rss.xml"
  - type: github
    owner: "owner"
    repo: "repo"
""",
        encoding="utf-8",
    )
    profile = ResearchProfile(path)

    sources = create_default_sources(profile)

    assert [type(source) for source in sources] == [ArxivSource, RSSSource, GitHubSource]
    assert sources[0].keywords == ["retrieval augmented generation"]
    assert sources[0].max_results == 5
    assert sources[1].name == "rss:custom"
    assert sources[2].name == "github:owner/repo"
