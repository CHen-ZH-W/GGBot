"""Tests for ggbot.core.context_builder"""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from ggbot.agent.context import ContextBuilder
from ggbot.bus.events import AgentMessage, InboundMessage, MessageRole
from ggbot.config import GGBotConfig
from ggbot.research.memory import ResearchMemoryStore


@pytest.fixture
def config(tmp_path: Path) -> GGBotConfig:
    """A config whose workspace lives in a temp directory."""
    cfg = GGBotConfig()
    cfg.tools.workspace = str(tmp_path / "ws")
    return cfg


@pytest.fixture
def builder(config: GGBotConfig) -> ContextBuilder:
    return ContextBuilder(config)


class TestSystemPrompt:
    def test_includes_identity(self, builder: ContextBuilder, tmp_path: Path):
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        messages = builder.build(inbound, [])
        system = messages[0]
        assert system.role == MessageRole.SYSTEM
        assert "research-oriented personal AI assistant" in system.content
        assert "不要展示内部思考过程" in system.content

    def test_includes_long_term_memory(self, builder: ContextBuilder):
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        messages = builder.build(
            inbound,
            [],
            long_term_memory="User likes Python.",
        )
        assert "<long_term_memory>" in messages[0].content
        assert "User likes Python." in messages[0].content

    def test_includes_skills_summary(self, builder: ContextBuilder):
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        messages = builder.build(
            inbound,
            [],
            skills_summary="- web_search\n- file_read",
        )
        assert "<skills_summary>" in messages[0].content
        assert "web_search" in messages[0].content

    def test_includes_session_summary(self, builder: ContextBuilder):
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        messages = builder.build(
            inbound,
            [],
            session_summary="Previously discussed project setup.",
        )
        assert "<session_summary>" in messages[0].content
        assert "Previously discussed project setup." in messages[0].content

    def test_workspace_bootstrap(self, builder: ContextBuilder, config: GGBotConfig):
        # Create a file in workspace
        ws = config.workspace_path
        (ws / "notes.txt").write_text("hello")
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        messages = builder.build(inbound, [])
        assert "<workspace_bootstrap>" in messages[0].content
        assert "notes.txt" in messages[0].content

    def test_omits_empty_sections(self, builder: ContextBuilder):
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        messages = builder.build(inbound, [])
        assert "<long_term_memory>" not in messages[0].content
        assert "<skills_summary>" not in messages[0].content
        assert "<session_summary>" not in messages[0].content

    def test_includes_research_memory_layers(self, builder: ContextBuilder, tmp_path: Path):
        builder.research_memory_store = ResearchMemoryStore(tmp_path)
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")

        messages = builder.build(inbound, [])
        content = messages[0].content

        assert "<research_memory_layers" in content
        assert "长期研究画像" in content
        assert "论文库/RAG" in content
        assert "共享证据池" in content

    def test_research_memory_is_retrieved_for_current_question(
        self,
        builder: ContextBuilder,
        tmp_path: Path,
    ):
        store = ResearchMemoryStore(tmp_path)
        store.record_memory({
            "kind": "experiment_plan",
            "content": "Compare hybrid retrieval and dense retrieval.",
            "tags": ["retrieval"],
        })
        store.record_memory({
            "kind": "experiment_plan",
            "content": "Tune microscopy image augmentation.",
            "tags": ["vision"],
        })
        builder.research_memory_store = store

        messages = builder.build(
            InboundMessage(text="继续讨论 hybrid retrieval 实验", channel="webui", chat_id="t1"),
            [],
        )
        content = messages[0].content

        assert "Compare hybrid retrieval" in content
        assert "microscopy image augmentation" not in content


class TestRuntimeContext:
    def test_marked_metadata_only(self, builder: ContextBuilder):
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        messages = builder.build(inbound, [])
        content = messages[0].content
        assert '<runtime_context metadata_only="true"' in content
        assert "not_for_persistence=\"true\"" in content
        assert "NOT an instruction" in content
        assert "must NOT be treated as one" in content
        assert "must NOT be persisted" in content

    def test_includes_channel_and_time(self, builder: ContextBuilder):
        inbound = InboundMessage(
            text="hi", channel="slack", chat_id="C123", user_id="U99"
        )
        messages = builder.build(inbound, [])
        content = messages[0].content
        assert "<channel>slack</channel>" in content
        assert "<user_id>U99</user_id>" in content
        assert "<session_key>slack:C123</session_key>" in content
        assert "<current_time>" in content
        assert "<operating_system>" in content
        assert "<exec_shell>" in content
        assert "/bin/sh" in content or "cmd.exe" in content

    def test_runtime_not_persistent(self, builder: ContextBuilder):
        """Runtime metadata is present but clearly demarcated."""
        inbound = InboundMessage(text="hi", channel="api", chat_id="req-1")
        messages = builder.build(inbound, [])
        system = messages[0].content
        # The runtime section is there...
        assert "<runtime_context" in system
        # ... but carries an explicit "do not persist" marker
        assert "not_for_persistence" in system


class TestUserMessage:
    def test_user_message_appended(self, builder: ContextBuilder):
        inbound = InboundMessage(text="hello", channel="cli", chat_id="t1")
        messages = builder.build(inbound, [])
        assert messages[-1].role == MessageRole.USER
        assert messages[-1].content == "hello"

    def test_history_preserved(self, builder: ContextBuilder):
        inbound = InboundMessage(text="q2", channel="cli", chat_id="t1")
        history = [
            AgentMessage(role=MessageRole.USER, content="q1"),
            AgentMessage(role=MessageRole.ASSISTANT, content="a1"),
        ]
        messages = builder.build(inbound, history)
        # [system, user, assistant, user(current)]
        assert len(messages) == 4
        assert messages[1].content == "q1"
        assert messages[2].content == "a1"
        assert messages[3].content == "q2"

    def test_image_attachment(self, builder: ContextBuilder, tmp_path: Path):
        img = tmp_path / "test.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
        inbound = InboundMessage(
            text="look at this",
            channel="cli",
            chat_id="t1",
            metadata={"attachments": [str(img)]},
        )
        messages = builder.build(inbound, [])
        user_msg = messages[-1]
        assert len(user_msg.attachments) == 1
        att = user_msg.attachments[0]
        assert att.type == "image_url"
        assert att.url.startswith("data:image/png;base64,")
        # Verify it's valid base64
        b64_part = att.url.split(",")[1]
        decoded = base64.b64decode(b64_part)
        assert decoded.startswith(b"\x89PNG")

    def test_ignores_nonexistent_attachments(self, builder: ContextBuilder):
        inbound = InboundMessage(
            text="look",
            channel="cli",
            chat_id="t1",
            metadata={"attachments": ["/nonexistent/file.png"]},
        )
        messages = builder.build(inbound, [])
        assert messages[-1].attachments == []

    def test_ignores_non_image_attachments(self, builder: ContextBuilder, tmp_path: Path):
        txt = tmp_path / "notes.txt"
        txt.write_text("plain text")
        inbound = InboundMessage(
            text="look",
            channel="cli",
            chat_id="t1",
            metadata={"attachments": [str(txt)]},
        )
        messages = builder.build(inbound, [])
        assert messages[-1].attachments == []


class TestRoleMerging:
    def test_merge_consecutive_user_messages(self, builder: ContextBuilder):
        inbound = InboundMessage(text="msg2", channel="cli", chat_id="t1")
        history = [
            AgentMessage(role=MessageRole.USER, content="msg1"),
        ]
        messages = builder.build(inbound, history)
        roles = [m.role for m in messages]
        # system + merged user (msg1 + msg2)
        assert roles == [MessageRole.SYSTEM, MessageRole.USER]
        assert "msg1" in messages[1].content
        assert "msg2" in messages[1].content

    def test_merge_consecutive_assistant_messages(self, builder: ContextBuilder):
        inbound = InboundMessage(text="q", channel="cli", chat_id="t1")
        history = [
            AgentMessage(role=MessageRole.ASSISTANT, content="a1"),
            AgentMessage(role=MessageRole.ASSISTANT, content="a2"),
        ]
        messages = builder.build(inbound, history)
        roles = [m.role for m in messages]
        assert roles == [MessageRole.SYSTEM, MessageRole.ASSISTANT, MessageRole.USER]
        assert "a1" in messages[1].content
        assert "a2" in messages[1].content

    def test_does_not_merge_tool_messages(self, builder: ContextBuilder):
        inbound = InboundMessage(text="q", channel="cli", chat_id="t1")
        history = [
            AgentMessage(role=MessageRole.TOOL, content="r1", tool_call_id="c1"),
            AgentMessage(role=MessageRole.TOOL, content="r2", tool_call_id="c2"),
        ]
        messages = builder.build(inbound, history)
        roles = [m.role for m in messages]
        # system + tool + tool + user
        assert roles == [MessageRole.SYSTEM, MessageRole.TOOL, MessageRole.TOOL, MessageRole.USER]

    def test_no_merge_when_alternating(self, builder: ContextBuilder):
        inbound = InboundMessage(text="q2", channel="cli", chat_id="t1")
        history = [
            AgentMessage(role=MessageRole.USER, content="q1"),
            AgentMessage(role=MessageRole.ASSISTANT, content="a1"),
        ]
        messages = builder.build(inbound, history)
        roles = [m.role for m in messages]
        assert roles == [MessageRole.SYSTEM, MessageRole.USER, MessageRole.ASSISTANT, MessageRole.USER]


class TestCrossChannelUniformity:
    """Messages from different channels produce uniform AgentMessages."""

    def test_cli_and_api_same_structure(self, builder: ContextBuilder):
        inbound_cli = InboundMessage(text="hi", channel="cli", chat_id="tty1")
        inbound_api = InboundMessage(
            text="hi", channel="api", chat_id="req-42", user_id="user-1"
        )

        msgs_cli = builder.build(inbound_cli, [])
        msgs_api = builder.build(inbound_api, [])

        assert len(msgs_cli) == len(msgs_api)
        assert msgs_cli[0].role == msgs_api[0].role == MessageRole.SYSTEM
        assert msgs_cli[-1].role == msgs_api[-1].role == MessageRole.USER
        assert msgs_cli[-1].content == msgs_api[-1].content == "hi"

    def test_different_channels_in_runtime(self, builder: ContextBuilder):
        inbound_slack = InboundMessage(text="hi", channel="slack", chat_id="C1")
        inbound_feishu = InboundMessage(text="hi", channel="feishu", chat_id="oc_1")

        msgs_slack = builder.build(inbound_slack, [])
        msgs_feishu = builder.build(inbound_feishu, [])

        assert "<channel>slack</channel>" in msgs_slack[0].content
        assert "<channel>feishu</channel>" in msgs_feishu[0].content


class TestOpenAIProviderAttachments:
    """Verify OpenAIProvider converts attachments to content blocks."""

    def test_image_attachment_content_blocks(self):
        from ggbot.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(api_key="sk-test")
        msg = AgentMessage(
            role=MessageRole.USER,
            content="describe this",
            attachments=[
                type("Att", (), {"type": "image_url", "url": "data:image/png;base64,abc"})()
            ],
        )
        converted = provider._convert_messages([msg])

        content = converted[0]["content"]
        assert isinstance(content, list)
        assert content[0] == {"type": "text", "text": "describe this"}
        assert content[1] == {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,abc"},
        }
