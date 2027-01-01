# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from beeai_framework.backend import (
    AssistantMessage,
    CustomMessage,
    CustomMessageContent,
    MessageFileContent,
    MessageReasoningContent,
    MessageTextContent,
    MessageToolResultContent,
    SystemMessage,
    ToolMessage,
    UserMessage,
)

"""
Unit Tests
"""


@pytest.mark.unit
def test_user_message() -> None:
    text = "this is a user message"
    message = UserMessage(text)
    content = message.content
    assert isinstance(message, UserMessage)
    assert len(content) == 1
    assert isinstance(content[0], MessageTextContent)
    assert content[0].text == text


@pytest.mark.unit
def test_system_message() -> None:
    text = "this is a system message"
    message = SystemMessage(text)
    content = message.content
    assert isinstance(message, SystemMessage)
    assert len(content) == 1
    assert content[0].text == text


@pytest.mark.unit
def test_assistant_message() -> None:
    text = "this is an assistant message"
    message = AssistantMessage(text)
    content = message.content
    assert isinstance(message, AssistantMessage)
    assert len(content) == 1
    assert isinstance(content[0], MessageTextContent)
    assert content[0].text == text


@pytest.mark.unit
def test_assistant_message_with_reasoning() -> None:
    reasoning = "Let me think about this..."
    text = "The answer is 42."
    message = AssistantMessage([MessageReasoningContent(text=reasoning), MessageTextContent(text=text)])
    content = message.content
    assert isinstance(message, AssistantMessage)
    assert len(content) == 2
    assert isinstance(content[0], MessageReasoningContent)
    assert isinstance(content[1], MessageTextContent)
    assert message.reasoning == content[0].text == reasoning
    assert message.text == content[1].text == text
    assert len(message.get_reasoning_messages()) == 1
    assert len(message.get_text_messages()) == 1


@pytest.mark.unit
def test_tool_message() -> None:
    tool_result = {
        "type": "tool-result",
        "result": "this is a tool message",
        "tool_name": "tool_name",
        "tool_call_id": "tool_call_id",
    }
    message = ToolMessage(json.dumps(tool_result))
    content = message.content
    assert len(content) == 1
    assert isinstance(message, ToolMessage)
    assert content[0].model_dump() == tool_result


@pytest.mark.unit
def test_custom_message() -> None:
    text = "this is a custom message"
    message = CustomMessage(content=text, role="custom")
    content = message.content
    assert isinstance(message, CustomMessage)
    assert len(content) == 1
    assert content[0].model_dump()["text"] == text
    assert message.role == "custom"


@pytest.mark.unit
def test_custom_message_text() -> None:
    message = CustomMessage(
        "developer",
        [
            CustomMessageContent(type="text", text="always answer "),
            CustomMessageContent(type="image_url", image_url={"url": "https://example.com/a.png"}),
            CustomMessageContent(type="text", text="in French"),
        ],
    )

    assert message.text == "always answer in French"
    assert [part.text for part in message.get_texts()] == ["always answer ", "in French"]
    assert CustomMessage("developer", "hello").text == "hello"


@pytest.mark.unit
@pytest.mark.parametrize(
    "message",
    [
        UserMessage("hello", {"source": "original"}, id="msg-1"),
        AssistantMessage("hello", {"source": "original"}, id="msg-1"),
        SystemMessage("hello", {"source": "original"}, id="msg-1"),
        ToolMessage(
            MessageToolResultContent(result="ok", tool_name="review", tool_call_id="call-1"),
            {"source": "original"},
            id="msg-1",
        ),
    ],
)
def test_message_clone_keeps_id_and_is_independent(
    message: UserMessage | AssistantMessage | SystemMessage | ToolMessage,
) -> None:
    clone = message.clone()

    assert clone.id == message.id
    assert clone.content is not message.content
    assert clone.content[0] is not message.content[0]
    assert clone.meta is not message.meta

    clone.content.clear()
    clone.meta["source"] = "clone"

    assert len(message.content) == 1
    assert message.meta["source"] == "original"


@pytest.mark.unit
def test_custom_message_clone_keeps_fields() -> None:
    message = CustomMessage("critic", "looks good", {"source": "review"}, id="msg-1")

    clone = message.clone()

    assert clone.role == message.role
    assert clone.text == message.text
    assert clone.meta == message.meta
    assert clone.id == message.id
    assert clone.content is not message.content
    assert clone.content[0] is not message.content[0]
    assert clone.meta is not message.meta

    clone.content.clear()
    clone.meta["source"] = "clone"

    assert message.content[0].model_dump()["text"] == "looks good"
    assert message.meta["source"] == "review"


@pytest.mark.unit
def test_custom_message_subclass_clone_with_custom_init() -> None:
    class CriticMessage(CustomMessage):
        def __init__(self, content: str, meta: dict[str, object] | None = None) -> None:
            super().__init__("critic", content, meta)

    message = CriticMessage("looks good", {"source": "review"})
    message.id = "msg-1"

    clone = message.clone()

    assert isinstance(clone, CriticMessage)
    assert clone.id == "msg-1"
    assert clone.role == "critic"
    assert clone.content[0].model_dump()["text"] == "looks good"
    assert clone.meta == message.meta


@pytest.mark.unit
def test_user_message_with_file_id() -> None:
    file_part = MessageFileContent(file_id="https://example.com/file.pdf", format="application/pdf")
    message = UserMessage([file_part])
    assert isinstance(message.content[0], MessageFileContent)
    assert message.content[0].file_id is not None and message.content[0].file_id.endswith("file.pdf")
    assert message.to_plain()["content"][0]["type"] == "file"


@pytest.mark.unit
def test_user_message_with_file_data() -> None:
    file_part = MessageFileContent(file_data="data:application/pdf;base64,AAA", format="application/pdf")
    message = UserMessage([file_part])
    assert isinstance(message.content[0], MessageFileContent)
    assert message.content[0].file_data is not None and message.content[0].file_data.startswith("data:application/pdf")
    assert message.to_plain()["content"][0]["type"] == "file"


@pytest.mark.unit
def test_user_message_with_file_dict() -> None:
    file_part = {"type": "file", "file_id": "https://example.com/file.pdf", "format": "application/pdf"}
    message = UserMessage([MessageFileContent.model_validate(file_part)])
    assert isinstance(message.content[0], MessageFileContent)
    assert message.content[0].file_id is not None and message.content[0].file_id.endswith("file.pdf")
    assert message.to_plain()["content"][0]["type"] == "file"


@pytest.mark.unit
def test_message_file_content_validation_error() -> None:
    with pytest.raises(ValueError, match="Either 'file_id' or 'file_data' must be provided for MessageFileContent"):
        MessageFileContent()
