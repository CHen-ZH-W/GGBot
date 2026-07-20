"""Tests for ggbot.core.message"""

from __future__ import annotations

import pytest

from ggbot.bus.events import (
    AgentMessage,
    ChatResponse,
    InboundMessage,
    MessageRole,
    OutboundMessage,
    OutboundMessageType,
    ToolCall,
    ToolResult,
)


class TestInboundMessage:
    def test_basic_fields(self):
        msg = InboundMessage(text="hello", channel="cli", chat_id="tty1")
        assert msg.text == "hello"
        assert msg.channel == "cli"
        assert msg.chat_id == "tty1"
        assert msg.session_key is None

    def test_derive_session_key_default(self):
        msg = InboundMessage(text="hi", channel="telegram", chat_id="12345")
        assert msg.derive_session_key() == "telegram:12345"

    def test_derive_session_key_override(self):
        msg = InboundMessage(
            text="hi",
            channel="telegram",
            chat_id="12345",
            session_key="custom_key",
        )
        assert msg.derive_session_key() == "custom_key"

    def test_frozen(self):
        msg = InboundMessage(text="x", channel="cli", chat_id="1")
        with pytest.raises(AttributeError):
            msg.text = "y"


class TestOutboundMessage:
    def test_from_inbound_copies_routing(self):
        inbound = InboundMessage(
            text="hi",
            channel="slack",
            chat_id="C123",
            message_id="m-42",
            user_id="U99",
        )
        out = OutboundMessage.from_inbound(inbound, text="Hello back!")
        assert out.text == "Hello back!"
        assert out.session_key == "slack:C123"
        assert out.channel == "slack"
        assert out.chat_id == "C123"
        assert out.reply_to == "m-42"
        assert out.message_type == OutboundMessageType.TEXT

    def test_from_inbound_with_type(self):
        inbound = InboundMessage(text="x", channel="api", chat_id="req-1")
        out = OutboundMessage.from_inbound(
            inbound,
            text="Error!",
            message_type=OutboundMessageType.ERROR,
        )
        assert out.message_type == OutboundMessageType.ERROR

    def test_default_fields(self):
        out = OutboundMessage(text="ok")
        assert out.message_type == OutboundMessageType.TEXT
        assert out.session_key == ""
        assert out.metadata == {}


class TestAgentMessage:
    def test_basic(self):
        msg = AgentMessage(role=MessageRole.USER, content="hello")
        assert msg.role == MessageRole.USER
        assert msg.content == "hello"
        assert msg.tool_calls == []
        assert msg.tool_call_id is None

    def test_tool_message(self):
        msg = AgentMessage(
            role=MessageRole.TOOL,
            content='{"result": 42}',
            tool_call_id="call_1",
            name="calculator",
        )
        assert msg.role == MessageRole.TOOL
        assert msg.name == "calculator"


class TestToolCallAndResult:
    def test_tool_call(self):
        tc = ToolCall(id="call_1", name="read_file", arguments={"path": "/tmp/x"})
        assert tc.name == "read_file"
        assert tc.arguments["path"] == "/tmp/x"

    def test_tool_result(self):
        tr = ToolResult(tool_call_id="call_1", name="read_file", output="hello")
        assert not tr.is_error

    def test_tool_result_error(self):
        tr = ToolResult(
            tool_call_id="call_2",
            name="shell",
            output="Permission denied",
            is_error=True,
        )
        assert tr.is_error


class TestChatResponse:
    def test_defaults(self):
        resp = ChatResponse(content="Hi")
        assert resp.content == "Hi"
        assert resp.reasoning is None
        assert resp.tool_calls == []
        assert resp.finish_reason == "stop"
        assert resp.usage == {}

    def test_with_tool_calls(self):
        resp = ChatResponse(
            content=None,
            tool_calls=[
                ToolCall(id="c1", name="search", arguments={"query": "python"})
            ],
            finish_reason="tool_calls",
        )
        assert resp.content is None
        assert len(resp.tool_calls) == 1
        assert resp.finish_reason == "tool_calls"
