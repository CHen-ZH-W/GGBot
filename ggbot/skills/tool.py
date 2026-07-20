"""SkillLoadTool — allows the agent to load a skill's full content on demand."""

from __future__ import annotations

from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.skills.loader import SkillLoader
from ggbot.tools.base import Tool, ToolContext


class SkillLoadTool(Tool):
    """Load the full content of a skill by name.

    The skill summary is already injected into the system prompt.
    When the agent needs the full operation manual for a specific
    skill, it calls ``skill_load(name)``.
    """

    def __init__(self, loader: SkillLoader, read_only: bool = True) -> None:
        self._loader = loader
        self._read_only = read_only

    @property
    def name(self) -> str:
        return "skill_load"

    @property
    def description(self) -> str:
        return (
            "Load the full content of a skill by its name. "
            "Use this when you need detailed instructions for a specific skill. "
            "The skill name must match one listed in the skills_summary."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the skill to load (must match a skill listed in skills_summary).",
                }
            },
            "required": ["name"],
        }

    @property
    def read_only(self) -> bool:
        return self._read_only

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(arguments.get("name", "")).strip()
        if not name:
            return ToolResult(
                tool_call_id="",
                name="skill_load",
                output="Error: skill name is required.",
                is_error=True,
            )

        # Validate skill exists
        known = self._loader.list_skills()
        if name not in known:
            return ToolResult(
                tool_call_id="",
                name="skill_load",
                output=f"Unknown skill '{name}'. Available: {', '.join(known) if known else '(none)'}",
                is_error=True,
            )

        content = self._loader.load_skill(name)
        if content is None:
            return ToolResult(
                tool_call_id="",
                name="skill_load",
                output=f"Failed to load skill '{name}'.",
                is_error=True,
            )

        return ToolResult(
            tool_call_id="",
            name="skill_load",
            output=content,
            is_error=False,
        )
