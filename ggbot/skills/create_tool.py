"""SkillCreateTool — allows the agent to create a new skill correctly."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.skills.loader import SkillLoader
from ggbot.tools.base import Tool, ToolContext


class SkillCreateTool(Tool):
    """Create a new skill with proper YAML frontmatter and SKILL.md naming.

    Handles all the details (directory creation, uppercase filename,
    YAML frontmatter generation) so the agent does not need to know
    the exact conventions.
    """

    def __init__(self, loader: SkillLoader, skills_dir: Path) -> None:
        self._loader = loader
        self._dir = skills_dir

    @property
    def name(self) -> str:
        return "skill_create"

    @property
    def description(self) -> str:
        return (
            "Create a new skill (reusable operation manual) with correct "
            "YAML frontmatter and directory structure. "
            "The skill is immediately available to the agent after creation."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "Unique skill name. Use lowercase letters, digits and hyphens. "
                        "Example: 'code-review', 'grayscale-converter'."
                    ),
                },
                "description": {
                    "type": "string",
                    "description": "One-line description of what the skill does.",
                },
                "when_to_use": {
                    "type": "string",
                    "description": (
                        "Optional. Describe when the agent should consider using this skill. "
                        "Example: 'When asked to review code or run code quality checks.'"
                    ),
                },
                "content": {
                    "type": "string",
                    "description": (
                        "The full Markdown body of the skill. Include step-by-step "
                        "instructions, examples, and any relevant reference information."
                    ),
                },
            },
            "required": ["name", "description", "content"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(arguments.get("name", "")).strip()
        description = str(arguments.get("description", "")).strip()
        when_to_use = str(arguments.get("when_to_use", "")).strip() or None
        content = str(arguments.get("content", "")).strip()

        # Validate name
        if not name:
            return _err("skill_create", "Skill name is required.")
        if not re.match(r"^[a-z0-9][a-z0-9_-]*$", name):
            return _err(
                "skill_create",
                f"Invalid skill name '{name}'. Use lowercase letters, digits, hyphens and underscores.",
            )

        # Validate description
        if not description:
            return _err("skill_create", "Skill description is required.")

        # Validate content
        if not content:
            return _err("skill_create", "Skill content is required.")

        # Build the skill directory
        skill_dir = self._dir / name
        skill_file = skill_dir / "SKILL.md"

        if skill_file.exists():
            return _err(
                "skill_create",
                f"Skill '{name}' already exists at {skill_file}. Use skill_load to view it.",
            )

        # Build YAML frontmatter
        frontmatter_lines = [
            "---",
            f"name: {name}",
            f"description: {description}",
        ]
        if when_to_use:
            when_escaped = json.dumps(when_to_use, ensure_ascii=False)
            frontmatter_lines.append(f"when_to_use: {when_escaped}")
        frontmatter_lines.append("---")

        # Assemble full file
        full_content = "\n".join(frontmatter_lines) + "\n\n" + content + "\n"

        try:
            skill_dir.mkdir(parents=True, exist_ok=True)
            skill_file.write_text(full_content, encoding="utf-8")
        except OSError as e:
            return _err("skill_create", f"Failed to write skill file: {e}")

        # Rescan so the new skill is immediately available
        self._loader.scan()

        return ToolResult(
            tool_call_id="",
            name="skill_create",
            output=(
                f"Skill '{name}' created successfully.\n"
                f"Location: {skill_file}\n"
                f"Description: {description}"
            ),
            is_error=False,
        )


def _err(name: str, msg: str) -> ToolResult:
    return ToolResult(tool_call_id="", name=name, output=msg, is_error=True)
