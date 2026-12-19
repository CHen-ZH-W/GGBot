"""Tests for ggbot.core.goal_manager"""

from __future__ import annotations

from ggbot.session.goal import GoalManager
from ggbot.session.session import Session


class TestGoalManager:
    def test_set_and_get_goal(self):
        session = Session(session_key="test")
        GoalManager.set_goal(session, "Learn Python")
        assert GoalManager.get_goal(session) == "Learn Python"
        assert "goal_checklist" in session.metadata

    def test_get_goal_none(self):
        session = Session(session_key="test")
        assert GoalManager.get_goal(session) is None

    def test_complete_goal(self):
        session = Session(session_key="test")
        GoalManager.set_goal(session, "Build a house")
        assert GoalManager.complete_goal(session) is True
        assert GoalManager.get_goal(session) is None
        assert "Build a house" in session.metadata["completed_goals"]

    def test_complete_goal_no_active(self):
        session = Session(session_key="test")
        assert GoalManager.complete_goal(session) is False

    def test_checklist(self):
        session = Session(session_key="test")
        GoalManager.set_goal(session, "Learn Rust")
        GoalManager.set_checklist(session, ["[ ] Read book", "[ ] Write code"])
        assert GoalManager.get_checklist(session) == ["[ ] Read book", "[ ] Write code"]

    def test_toggle_checklist_item(self):
        session = Session(session_key="test")
        GoalManager.set_goal(session, "Learn Go")
        GoalManager.set_checklist(session, ["[ ] Read docs", "[ ] Build project"])
        assert GoalManager.toggle_checklist_item(session, 0) is True
        assert session.metadata["goal_checklist"][0] == "[x] Read docs"
        assert GoalManager.toggle_checklist_item(session, 0) is True
        assert session.metadata["goal_checklist"][0] == "[ ] Read docs"

    def test_toggle_invalid_index(self):
        session = Session(session_key="test")
        GoalManager.set_checklist(session, ["[ ] A"])
        assert GoalManager.toggle_checklist_item(session, 5) is False

    def test_format_goal_block_no_goal(self):
        session = Session(session_key="test")
        assert GoalManager.format_goal_block(session) is None

    def test_format_goal_block_simple(self):
        session = Session(session_key="test")
        GoalManager.set_goal(session, "Write a novel")
        block = GoalManager.format_goal_block(session)
        assert "## Active goal" in block
        assert "Write a novel" in block

    def test_format_goal_block_with_checklist(self):
        session = Session(session_key="test")
        GoalManager.set_goal(session, "Build app")
        GoalManager.set_checklist(session, ["[ ] Design", "[x] Code"])
        block = GoalManager.format_goal_block(session)
        assert "Checklist:" in block
        assert "[ ] Design" in block
        assert "[x] Code" in block
