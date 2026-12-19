"""Tests for ggbot.memory (store + session + session_manager)"""

from __future__ import annotations

from pathlib import Path

import pytest

from ggbot.bus.events import AgentMessage, MessageRole, ToolCall
from ggbot.session.manager import SessionManager
from ggbot.session.session import Session
from ggbot.session.store import MemoryStore


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path)


@pytest.fixture
def manager(store: MemoryStore) -> SessionManager:
    return SessionManager(store)


# ---------------------------------------------------------------------------
# Session model
# ---------------------------------------------------------------------------

class TestSession:
    def test_metadata_roundtrip(self):
        s = Session(session_key="cli:t1", channel="cli", metadata={"goal": "test"})
        d = s.to_metadata_dict()
        assert d["_type"] == "metadata"
        assert d["session_key"] == "cli:t1"
        s2 = Session.from_metadata_dict(d)
        assert s2.session_key == "cli:t1"
        assert s2.metadata["goal"] == "test"


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------

class TestMemoryStore:
    def test_colliding_legacy_names_have_separate_storage(self, store: MemoryStore):
        for key in ("webui:a/b", "webui:a_b", "webui:a:b", "webui:a?b"):
            session = Session(session_key=key)
            session.messages = [AgentMessage(role=MessageRole.USER, content=key)]
            store.save(session)
        assert len(store.list_sessions()) == 4
        for key in store.list_sessions():
            assert store.load(key).messages[0].content == key

    def test_legacy_collision_cannot_read_delete_or_overwrite_owner(self, store: MemoryStore):
        owner = "webui:a/b"
        other = "webui:a_b"
        old = store._legacy_session_path(owner)
        old.write_text('{"_type":"metadata","session_key":"webui:a/b"}\n')
        assert store.load(other) is None
        assert not store.delete(other)
        store.save(Session(session_key=other))
        assert old.exists()
        assert store.load(owner).session_key == owner
        assert store.load(other).session_key == other

    def test_verified_legacy_session_migrates_on_save(self, store: MemoryStore):
        key = "webui:legacy"
        old = store._legacy_session_path(key)
        old.write_text(
            '{"_type":"metadata","session_key":"webui:legacy"}\n'
            '{"role":"user","content":"preserved"}\n'
        )
        session = store.load(key)
        assert session.messages[0].content == "preserved"
        assert old.exists()  # Reads alone never rewrite user data.
        store.save(session)
        assert not old.exists()
        assert store.load(key).messages[0].content == "preserved"
        assert store.list_sessions() == [key]

    def test_unverifiable_legacy_identity_is_preserved(self, store: MemoryStore):
        old = store._legacy_session_path("webui:unknown")
        old.write_text('broken metadata\n{"role":"user","content":"private"}\n')
        assert store.load("webui:unknown") is None
        assert store.repair("webui:unknown") is None
        assert not store.delete("webui:unknown")
        assert old.exists()

    def test_new_file_with_wrong_identity_is_refused(self, store: MemoryStore):
        path = store._session_path("webui:requested")
        path.write_text('{"_type":"metadata","session_key":"webui:different"}\n')
        assert store.load("webui:requested") is None
        assert not store.delete("webui:requested")

    def test_new_filename_cannot_collide_with_a_legacy_key(self, store: MemoryStore):
        from ggbot.session.store import _safe_key

        key = "webui:new"
        legacy_key = _safe_key(key)
        old = store._legacy_session_path(legacy_key)
        import json
        old.write_text(json.dumps(Session(session_key=legacy_key).to_metadata_dict()) + "\n")
        store.save(Session(session_key=key))
        assert store.load(legacy_key).session_key == legacy_key
        assert store.load(key).session_key == key
        assert old.exists()

    def test_save_and_load(self, store: MemoryStore):
        session = Session(session_key="cli:t1", channel="cli")
        session.messages = [
            AgentMessage(role=MessageRole.USER, content="hello"),
            AgentMessage(role=MessageRole.ASSISTANT, content="hi there"),
        ]
        path = store.save(session)
        assert path.exists()

        loaded = store.load("cli:t1")
        assert loaded is not None
        assert loaded.session_key == "cli:t1"
        assert len(loaded.messages) == 2
        assert loaded.messages[0].content == "hello"
        assert loaded.messages[1].role == MessageRole.ASSISTANT

    def test_atomic_write_no_tmp_left(self, store: MemoryStore):
        session = Session(session_key="cli:t1")
        session.messages = [AgentMessage(role=MessageRole.USER, content="x")]
        store.save(session)
        # No .tmp file should remain
        assert not list(store.sessions_dir.glob("*.tmp"))

    def test_load_missing_returns_none(self, store: MemoryStore):
        assert store.load("nonexistent") is None

    def test_list_sessions(self, store: MemoryStore):
        s1 = Session(session_key="a", channel="cli")
        s2 = Session(session_key="b", channel="api")
        store.save(s1)
        store.save(s2)
        keys = store.list_sessions()
        assert "a" in keys
        assert "b" in keys

    def test_delete(self, store: MemoryStore):
        s = Session(session_key="delme")
        store.save(s)
        assert store.delete("delme") is True
        assert store.load("delme") is None
        assert store.delete("delme") is False

    def test_repair_skips_corrupt_lines(self, store: MemoryStore):
        path = store._session_path("bad")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '{"_type":"metadata","session_key":"bad","channel":"cli"}\n'
            '{"role":"user","content":"ok"}\n'
            'this is not json\n'
            '{"role":"assistant","content":"good"}\n',
            encoding="utf-8",
        )
        session = store.repair("bad")
        assert session is not None
        assert session.session_key == "bad"
        assert len(session.messages) == 2
        assert session.messages[0].content == "ok"
        assert session.messages[1].content == "good"

    def test_repair_corrupt_metadata(self, store: MemoryStore):
        path = store._session_path("badmeta")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            'not json metadata\n'
            '{"role":"user","content":"msg"}\n',
            encoding="utf-8",
        )
        session = store.repair("badmeta")
        assert session is not None
        # Should create fallback metadata with the key
        assert session.session_key == "badmeta"
        assert len(session.messages) == 1
        assert session.messages[0].content == "msg"

    def test_archive_raw(self, store: MemoryStore):
        session = Session(session_key="arch")
        session.messages = [
            AgentMessage(role=MessageRole.USER, content="u1"),
            AgentMessage(role=MessageRole.ASSISTANT, content="a1"),
        ]
        path = store.archive_raw(session, suffix="test")
        assert path.exists()
        text = path.read_text(encoding="utf-8")
        assert "u1" in text
        assert "a1" in text
        assert path.name.endswith("_test.jsonl")

    def test_archive_raw_never_reuses_a_path(self, store: MemoryStore):
        session = Session(
            session_key="arch-unique",
            messages=[AgentMessage(role=MessageRole.USER, content="preserve me")],
        )

        first = store.archive_raw(session, suffix="pre_consolidation")
        second = store.archive_raw(session, suffix="pre_consolidation")

        assert first != second
        assert first.exists()
        assert second.exists()

    def test_save_with_tool_calls(self, store: MemoryStore):
        session = Session(session_key="tc")
        session.messages = [
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content="",
                reasoning="Need to call echo.",
                tool_calls=[ToolCall(id="c1", name="echo", arguments={"x": 1})],
            ),
            AgentMessage(role=MessageRole.TOOL, content="result", tool_call_id="c1"),
        ]
        store.save(session)
        loaded = store.load("tc")
        assert loaded is not None
        assert len(loaded.messages) == 2
        assert loaded.messages[0].tool_calls[0].id == "c1"
        assert loaded.messages[0].reasoning == "Need to call echo."
        assert loaded.messages[1].tool_call_id == "c1"

    def test_empty_session_file(self, store: MemoryStore):
        path = store._session_path("empty")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        assert store.load("empty") is None


# ---------------------------------------------------------------------------
# SessionManager
# ---------------------------------------------------------------------------

class TestSessionManager:
    def test_create_or_load_new(self, manager: SessionManager):
        s = manager.create_or_load("new_key", channel="cli")
        assert s.session_key == "new_key"
        assert s.channel == "cli"
        assert len(s.messages) == 0

    def test_create_or_load_existing(self, manager: SessionManager, store: MemoryStore):
        s = Session(session_key="existing", channel="cli")
        s.messages = [AgentMessage(role=MessageRole.USER, content="hi")]
        store.save(s)
        loaded = manager.create_or_load("existing")
        assert loaded.session_key == "existing"
        assert len(loaded.messages) == 1

    def test_save_and_get(self, manager: SessionManager):
        s = manager.create_or_load("save_test")
        manager.append_message(s, AgentMessage(role=MessageRole.USER, content="hello"))
        retrieved = manager.get("save_test")
        assert retrieved is not None
        assert len(retrieved.messages) == 1

    def test_get_history_filters_orphan_tool(self, manager: SessionManager):
        s = manager.create_or_load("orphan")
        s.messages = [
            AgentMessage(role=MessageRole.TOOL, content="orphan1", tool_call_id="x"),
            AgentMessage(role=MessageRole.TOOL, content="orphan2", tool_call_id="y"),
            AgentMessage(role=MessageRole.USER, content="real start"),
            AgentMessage(role=MessageRole.ASSISTANT, content="response"),
        ]
        hist = manager.get_history(s)
        assert len(hist) == 2
        assert hist[0].role == MessageRole.USER
        assert hist[0].content == "real start"

    def test_get_history_keeps_tool_after_assistant(self, manager: SessionManager):
        s = manager.create_or_load("with_tools")
        s.messages = [
            AgentMessage(role=MessageRole.USER, content="q"),
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=[ToolCall(id="c1", name="echo", arguments={})],
            ),
            AgentMessage(role=MessageRole.TOOL, content="r", tool_call_id="c1"),
        ]
        hist = manager.get_history(s)
        assert len(hist) == 3
        assert hist[0].role == MessageRole.USER

    def test_delete(self, manager: SessionManager):
        s = manager.create_or_load("del")
        manager.save(s)
        assert manager.delete("del") is True
        assert manager.get("del") is None

    def test_list_active_sessions(self, manager: SessionManager):
        s1 = manager.create_or_load("s1", channel="cli")
        s2 = manager.create_or_load("s2", channel="api")
        manager.save(s1)
        manager.save(s2)
        active = manager.list_active_sessions()
        keys = {a["session_key"] for a in active}
        assert "s1" in keys
        assert "s2" in keys

    def test_auto_save_on_append(self, manager: SessionManager, store: MemoryStore):
        s = manager.create_or_load("autosave")
        manager.append_message(s, AgentMessage(role=MessageRole.USER, content="auto"))
        # Should be saved to disk
        loaded = store.load("autosave")
        assert loaded is not None
        assert loaded.messages[0].content == "auto"

    def test_cancel_keeps_completed_tool_result(self, manager: SessionManager, store: MemoryStore):
        """Simulate: user message → assistant tool_call → tool result → cancel.
        The tool result must be persisted."""
        s = manager.create_or_load("cancel_test")
        manager.append_message(s, AgentMessage(role=MessageRole.USER, content="do it"))
        manager.append_message(s, AgentMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": "hi"})],
        ))
        # Tool executes and returns result
        manager.append_message(s, AgentMessage(role=MessageRole.TOOL, content="hi", tool_call_id="c1"))
        # Now simulate "cancel" — the session is already saved after each append
        loaded = store.load("cancel_test")
        assert loaded is not None
        assert len(loaded.messages) == 3
        assert loaded.messages[2].role == MessageRole.TOOL
        assert loaded.messages[2].content == "hi"
