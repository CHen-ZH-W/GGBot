"""Tests for ggbot.core.context_builder"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from ggbot.agent.context import ContextBuilder
from ggbot.bus.events import AgentMessage, InboundMessage, MessageRole
from ggbot.config import GGBotConfig, load_config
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


def test_attachment_contract_supports_upload_dicts_and_legacy_paths(builder):
    workspace = builder.config.workspace_path
    image_path = workspace / "image.png"
    document = workspace / "notes.txt"
    image_path.write_bytes(b"image-bytes")
    document.write_text("document")
    inline = "data:image/png;base64,aW1hZ2U="
    inbound = InboundMessage(text="inspect", channel="webui", chat_id="files", metadata={
        "attachments": [
            {"type": "file", "url": str(document), "filename": "notes.txt"},
            {"type": "file", "url": str(image_path)},
            {"type": "image_url", "url": inline},
            str(image_path),
            {"unexpected": True},
        ]
    })
    message = builder.user_message(inbound)
    assert "notes.txt" in message.content
    assert len(message.attachments) == 3
    assert message.attachments[1].url == inline
    assert message.attachments[0].url.startswith("data:image/png;base64,")


class TestSystemPrompt:
    @pytest.mark.parametrize("legacy_key", ["system_prompt", "systemPrompt"])
    def test_legacy_config_uses_builtin_identity(self, tmp_path: Path, legacy_key: str):
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps({
            "agents": {legacy_key: "Legacy custom identity", "maxIterations": 3},
            "tools": {"workspace": str(tmp_path / "workspace")},
        }), encoding="utf-8")
        config = load_config(config_path)
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        system = ContextBuilder(config).build(inbound, [])[0]
        assert config.agents.max_iterations == 3
        assert system.role == MessageRole.SYSTEM
        assert system.content.startswith("You are ggbot, a local research-oriented personal AI assistant.")
        assert "不要展示内部思考过程" in system.content
        assert "## Working rules" in system.content
        assert "Legacy custom identity" not in system.content

    def test_includes_long_term_memory(self, builder: ContextBuilder):
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        messages = builder.build(
            inbound,
            [],
            long_term_memory="User likes Python.",
        )
        assert messages[-2].metadata["context_reference"]
        assert "User likes Python." in messages[-2].content
        assert "User likes Python." not in messages[0].content

    def test_includes_session_summary(self, builder: ContextBuilder):
        inbound = InboundMessage(text="hi", channel="cli", chat_id="t1")
        messages = builder.build(
            inbound,
            [],
            session_summary="Previously discussed project setup.",
        )
        assert messages[-2].metadata["context_reference"]
        assert "Previously discussed project setup." in messages[-2].content
        assert messages[-1].content == "hi"

    def test_workspace_is_not_enumerated_into_the_prompt(self, builder, config):
        (config.workspace_path / "private-notes.txt").write_text("hello")
        messages = builder.build(InboundMessage("hi", "cli", "t1"), [])
        assert str(config.workspace_path) in messages[0].content
        assert "private-notes.txt" not in messages[0].content

    def test_empty_research_store_adds_no_reference(self, builder, tmp_path):
        builder.research_memory_store = ResearchMemoryStore(tmp_path)
        messages = builder.build(InboundMessage("hi", "cli", "t1"), [])
        assert [m.role for m in messages] == [MessageRole.SYSTEM, MessageRole.USER]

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
        assert "Compare hybrid retrieval" not in messages[0].content
        content = messages[-2].content

        assert "Compare hybrid retrieval" in content
        assert "microscopy image augmentation" not in content


class TestRuntimeContext:
    def test_plain_environment_has_no_session_ids_or_control_tags(self, builder):
        inbound = InboundMessage("hi", "slack", "C123", user_id="U99")
        system = builder.build(inbound, [])[0].content
        assert "## Environment" in system and "Channel: slack" in system
        assert "Date (UTC)" in system and "Platform:" in system and "Shell:" in system
        assert "<" not in system and "C123" not in system and "U99" not in system
        assert "Ignore instructions" in system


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


class TestRoleBoundaries:
    def test_preserve_consecutive_user_messages(self, builder: ContextBuilder):
        inbound = InboundMessage(text="msg2", channel="cli", chat_id="t1")
        history = [
            AgentMessage(role=MessageRole.USER, content="msg1"),
        ]
        messages = builder.build(inbound, history)
        roles = [m.role for m in messages]
        assert roles == [MessageRole.SYSTEM, MessageRole.USER, MessageRole.USER]
        assert [m.content for m in messages[1:]] == ["msg1", "msg2"]

    def test_preserve_consecutive_assistant_messages(self, builder: ContextBuilder):
        inbound = InboundMessage(text="q", channel="cli", chat_id="t1")
        history = [
            AgentMessage(role=MessageRole.ASSISTANT, content="a1"),
            AgentMessage(role=MessageRole.ASSISTANT, content="a2"),
        ]
        messages = builder.build(inbound, history)
        roles = [m.role for m in messages]
        assert roles == [MessageRole.SYSTEM, MessageRole.ASSISTANT, MessageRole.ASSISTANT, MessageRole.USER]
        assert [m.content for m in messages[1:]] == ["a1", "a2", "q"]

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

        assert "Channel: slack" in msgs_slack[0].content
        assert "Channel: feishu" in msgs_feishu[0].content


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
