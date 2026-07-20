"""GoalManager — manages long-term goals for a session.

A goal is stored in ``session.metadata["active_goal"]`` and is injected
into every system prompt so that the agent remains aware of it across
multiple turns.  Checklist items let the agent track sub-tasks.
"""

from __future__ import annotations

import logging

from ggbot.session.session import Session

logger = logging.getLogger(__name__)


class GoalManager:
    """Manages active goals and checklists per session."""

    @staticmethod
    def set_goal(session: Session, text: str) -> None:
        """Set (or overwrite) the active goal for a session."""
        session.metadata["active_goal"] = text
        session.metadata.setdefault("goal_checklist", [])
        session.metadata.setdefault("completed_goals", [])
        logger.info("Goal set for %s: %s", session.session_key, text)

    @staticmethod
    def get_goal(session: Session) -> str | None:
        """Return the current active goal, or *None*."""
        return session.metadata.get("active_goal")

    @staticmethod
    def complete_goal(session: Session) -> bool:
        """Mark the active goal as completed.

        Moves it from ``active_goal`` to ``completed_goals`` and clears
        the checklist.
        """
        goal = session.metadata.pop("active_goal", None)
        if goal is None:
            return False
        session.metadata.setdefault("completed_goals", []).append(goal)
        session.metadata.pop("goal_checklist", None)
        logger.info("Goal completed for %s", session.session_key)
        return True

    @staticmethod
    def set_checklist(session: Session, items: list[str]) -> None:
        """Replace the entire checklist."""
        session.metadata["goal_checklist"] = items

    @staticmethod
    def get_checklist(session: Session) -> list[str]:
        """Return the current checklist (may be empty)."""
        return list(session.metadata.get("goal_checklist", []))

    @staticmethod
    def toggle_checklist_item(session: Session, index: int) -> bool:
        """Toggle an item between checked and unchecked.

        Items are stored as ``"[ ] text"`` or ``"[x] text"`` strings.
        """
        items: list[str] = session.metadata.get("goal_checklist", [])
        if index < 0 or index >= len(items):
            return False
        line = items[index]
        if line.startswith("[x] "):
            items[index] = "[ ] " + line[4:]
        elif line.startswith("[ ] "):
            items[index] = "[x] " + line[4:]
        else:
            # Normalise bare text
            items[index] = "[x] " + line
        session.metadata["goal_checklist"] = items
        return True

    @staticmethod
    def format_goal_block(session: Session) -> str | None:
        """Return a formatted goal block for injection into the system prompt.

        Returns *None* if there is no active goal.
        """
        goal = session.metadata.get("active_goal")
        if not goal:
            return None

        lines = ["<active_goal>"]
        lines.append(f"  {goal}")
        checklist = session.metadata.get("goal_checklist", [])
        if checklist:
            lines.append("  Checklist:")
            for item in checklist:
                lines.append(f"    - {item}")
        lines.append("</active_goal>")
        return "\n".join(lines)
