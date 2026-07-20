"""Tests for ggbot.skills.loader and skills.tool."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from ggbot.skills.loader import SkillLoader, SkillSpec, _parse_skill_md
from ggbot.skills.tool import SkillLoadTool
from ggbot.tools.base import ToolContext

# ---------------------------------------------------------------------------
# SkillSpec
# ---------------------------------------------------------------------------


class TestSkillSpec:
    def test_basic(self) -> None:
        spec = SkillSpec(name="test-skill", description="A test skill", path=Path("/tmp/test"))
        assert spec.name == "test-skill"
        assert spec.description == "A test skill"
        assert spec.when_to_use is None

    def test_with_when_to_use(self) -> None:
        spec = SkillSpec(
            name="x", description="d",
            path=Path("/tmp/x"),
            when_to_use="When user asks about X",
        )
        assert spec.when_to_use == "When user asks about X"


# ---------------------------------------------------------------------------
# _parse_skill_md
# ---------------------------------------------------------------------------


class TestParseSkillMd:
    def test_valid(self) -> None:
        md = """---
name: code-review
description: Systematic code review checklist
when_to_use: When asked to review code
---

# Code Review

Check these items:
- Tests pass
- No lint errors
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write(md)
            path = Path(f.name)
        try:
            spec = _parse_skill_md(path)
            assert spec.name == "code-review"
            assert spec.description == "Systematic code review checklist"
            assert spec.when_to_use == "When asked to review code"
        finally:
            path.unlink()

    def test_missing_frontmatter(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write("No frontmatter here")
            path = Path(f.name)
        try:
            with pytest.raises(ValueError, match="YAML frontmatter"):
                _parse_skill_md(path)
        finally:
            path.unlink()

    def test_missing_name(self) -> None:
        md = """---
description: A skill without a name
---
# No name
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write(md)
            path = Path(f.name)
        try:
            with pytest.raises(ValueError, match="name"):
                _parse_skill_md(path)
        finally:
            path.unlink()

    def test_missing_description(self) -> None:
        md = """---
name: no-desc
---
# No description
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write(md)
            path = Path(f.name)
        try:
            with pytest.raises(ValueError, match="description"):
                _parse_skill_md(path)
        finally:
            path.unlink()


# ---------------------------------------------------------------------------
# SkillLoader
# ---------------------------------------------------------------------------


def _create_skill_md(dir_path: Path, name: str, description: str) -> Path:
    """Write a minimal SKILL.md in a subdirectory and return its path."""
    skill_dir = dir_path / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    content = f"""---
name: {name}
description: {description}
---

# {name}

This is the full content of {name}.
"""
    md_path = skill_dir / "SKILL.md"
    md_path.write_text(content, encoding="utf-8")
    return md_path


class TestSkillLoader:
    def test_empty_dir(self) -> None:
        loader = SkillLoader(Path("/nonexistent-skills-dir"))
        loader.scan()
        assert loader.summary == ""
        assert loader.list_skills() == []

    def test_scan_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skills_dir = Path(tmp)
            _create_skill_md(skills_dir, "git-workflow", "Helps with git operations")
            _create_skill_md(skills_dir, "code-review", "Code review checklist")

            loader = SkillLoader(skills_dir)
            loader.scan()

            names = loader.list_skills()
            assert set(names) == {"code-review", "git-workflow"}

            summary = loader.summary
            assert "code-review" in summary
            assert "git-workflow" in summary
            assert "skill_load" in summary

    def test_load_skill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skills_dir = Path(tmp)
            _create_skill_md(skills_dir, "test-skill", "Test skill desc")

            loader = SkillLoader(skills_dir)
            content = loader.load_skill("test-skill")
            assert content is not None
            assert "full content of test-skill" in content

    def test_load_unknown_skill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            loader = SkillLoader(Path(tmp))
            assert loader.load_skill("nonexistent") is None

    def test_content_cached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skills_dir = Path(tmp)
            md_path = _create_skill_md(skills_dir, "cached-skill", "Cached desc")

            loader = SkillLoader(skills_dir)
            first = loader.load_skill("cached-skill")
            # Modify file on disk
            md_path.write_text("changed content", encoding="utf-8")
            second = loader.load_skill("cached-skill")
            # Should return cached version
            assert first is not None
            assert second is not None
            assert first == second
            assert "changed" not in (second or "")


# ---------------------------------------------------------------------------
# SkillLoadTool
# ---------------------------------------------------------------------------


@pytest.fixture
def skill_loader_with_skills() -> SkillLoader:
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = Path(tmp)
        _create_skill_md(skills_dir, "example", "An example skill")
        loader = SkillLoader(skills_dir)
        loader.scan()
        yield loader


@pytest.fixture
def tool_ctx() -> ToolContext:
    return ToolContext(workspace=Path("/tmp"))


class TestSkillLoadTool:
    def test_tool_name(self, skill_loader_with_skills: SkillLoader) -> None:
        tool = SkillLoadTool(skill_loader_with_skills)
        assert tool.name == "skill_load"

    def test_tool_read_only(self, skill_loader_with_skills: SkillLoader) -> None:
        tool = SkillLoadTool(skill_loader_with_skills)
        assert tool.read_only is True

    async def test_load_existing(self, skill_loader_with_skills: SkillLoader, tool_ctx: ToolContext) -> None:
        tool = SkillLoadTool(skill_loader_with_skills)
        result = await tool.execute({"name": "example"}, tool_ctx)
        assert result.is_error is False
        assert "full content of example" in result.output

    async def test_load_unknown(self, skill_loader_with_skills: SkillLoader, tool_ctx: ToolContext) -> None:
        tool = SkillLoadTool(skill_loader_with_skills)
        result = await tool.execute({"name": "unknown"}, tool_ctx)
        assert result.is_error is True
        assert "Unknown skill" in result.output

    async def test_load_empty_name(self, skill_loader_with_skills: SkillLoader, tool_ctx: ToolContext) -> None:
        tool = SkillLoadTool(skill_loader_with_skills)
        result = await tool.execute({"name": ""}, tool_ctx)
        assert result.is_error is True
        assert "required" in result.output.lower()
