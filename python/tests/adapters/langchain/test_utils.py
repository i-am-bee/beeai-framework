# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest
from langchain_core.messages import AIMessage, HumanMessage, convert_to_openai_data_block

from beeai_framework.adapters.langchain.backend._utils import (
    to_beeai_message_content,
    to_beeai_messages,
    to_lc_message_content,
    to_lc_messages,
)
from beeai_framework.backend.message import (
    AssistantMessage,
    MessageFileContent,
    MessageImageContent,
    MessageTextContent,
    MessageToolCallContent,
    UserMessage,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lc_content", "beeai_url"),
    [
        ({"type": "image", "source_type": "url", "url": "https://example.com/cat.png"}, "https://example.com/cat.png"),
        (
            {"type": "image", "source_type": "base64", "mime_type": "image/png", "data": "AQID"},
            "data:image/png;base64,AQID",
        ),
        ({"type": "image", "mime_type": "image/png", "base64": "AQID"}, "data:image/png;base64,AQID"),
    ],
)
def test_langchain_image_to_beeai(lc_content: dict[str, str], beeai_url: str) -> None:
    result = to_beeai_message_content(lc_content)

    assert isinstance(result, MessageImageContent)
    assert result.image_url["url"] == beeai_url


@pytest.mark.unit
def test_langchain_base64_image_without_mime_type_is_unsupported() -> None:
    assert to_beeai_message_content({"type": "image", "base64": "AQID"}) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("beeai_url", "lc_content"),
    [
        (
            "https://example.com/cat.png",
            {"type": "image", "source_type": "url", "url": "https://example.com/cat.png"},
        ),
        (
            "data:image/png;base64,AQID",
            {"type": "image", "source_type": "base64", "mime_type": "image/png", "data": "AQID"},
        ),
    ],
)
def test_beeai_image_to_langchain(beeai_url: str, lc_content: dict[str, str]) -> None:
    image = UserMessage.from_image(beeai_url).content[0]

    assert to_lc_message_content(image) == lc_content


@pytest.mark.unit
@pytest.mark.parametrize("url", ["https://example.com/cat.png", "data:image/png;base64,AQID"])
def test_image_message_round_trip(url: str) -> None:
    original = UserMessage.from_image(url)

    result = to_beeai_messages(to_lc_messages([original]))

    assert isinstance(result[0].content[0], MessageImageContent)
    assert result[0].content[0].image_url["url"] == url


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw_args", "expected_args"),
    [
        ('{"city": "Prague"}', {"city": "Prague"}),
        ("", {}),
        ("{invalid json", {}),
        ('{"city": "Prague"', {"city": "Prague"}),
        ("null", {}),
        ("[1, 2]", {}),
    ],
)
def test_to_lc_messages_handles_malformed_tool_call_args(raw_args: str, expected_args: dict[str, str]) -> None:
    message = AssistantMessage(
        MessageToolCallContent(id="call_1", tool_name="get_weather", args=raw_args),
    )

    result = to_lc_messages([message])

    assert len(result) == 1
    assert isinstance(result[0], AIMessage)
    assert result[0].tool_calls == [{"name": "get_weather", "args": expected_args, "id": "call_1", "type": "tool_call"}]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("file", "lc_content"),
    [
        (
            MessageFileContent(
                file_data="data:application/pdf;base64,AQID", format="application/pdf", filename="report.pdf"
            ),
            {
                "type": "file",
                "source_type": "base64",
                "mime_type": "application/pdf",
                "data": "AQID",
                "filename": "report.pdf",
            },
        ),
        # The media type of the data URI wins over "format", and its parameters are left out.
        (
            MessageFileContent(file_data="data:text/plain;charset=utf-8;base64,AQID", format="text"),
            {"type": "file", "source_type": "base64", "mime_type": "text/plain", "data": "AQID"},
        ),
        (
            MessageFileContent(file_data="AQID", format="application/pdf"),
            {"type": "file", "source_type": "base64", "mime_type": "application/pdf", "data": "AQID"},
        ),
        (
            MessageFileContent(file_data="AQID", format="pdf"),
            {"type": "file", "source_type": "base64", "mime_type": "application/pdf", "data": "AQID"},
        ),
        (
            MessageFileContent(file_data="AQID"),
            {"type": "file", "source_type": "base64", "mime_type": "application/octet-stream", "data": "AQID"},
        ),
        (
            MessageFileContent(file_id="https://example.com/report.pdf", format="application/pdf"),
            {
                "type": "file",
                "source_type": "url",
                "url": "https://example.com/report.pdf",
                "mime_type": "application/pdf",
            },
        ),
        (MessageFileContent(file_id="file-abc123"), {"type": "file", "file_id": "file-abc123"}),
    ],
)
def test_beeai_file_to_langchain(file: MessageFileContent, lc_content: dict[str, str]) -> None:
    assert to_lc_message_content(file) == lc_content


@pytest.mark.unit
def test_inline_file_reaches_openai_with_its_data() -> None:
    message = UserMessage.from_file(
        file_data="data:application/pdf;base64,AQID", format="application/pdf", filename="report.pdf"
    )

    [lc_message] = to_lc_messages([message])

    assert isinstance(lc_message.content[0], dict)
    assert convert_to_openai_data_block(lc_message.content[0]) == {
        "type": "file",
        "file": {"file_data": "data:application/pdf;base64,AQID", "filename": "report.pdf"},
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    "file",
    [
        MessageFileContent(
            file_data="data:application/pdf;base64,AQID", format="application/pdf", filename="report.pdf"
        ),
        MessageFileContent(file_id="https://example.com/report.pdf", format="application/pdf"),
        MessageFileContent(file_id="file-abc123", format="application/pdf"),
    ],
)
def test_file_message_round_trip(file: MessageFileContent) -> None:
    result = to_beeai_messages(to_lc_messages([UserMessage(file)]))

    assert result[0].content == [file]


@pytest.mark.unit
def test_langchain_file_to_beeai() -> None:
    file = {"type": "file", "base64": "AQID", "mime_type": "application/pdf"}

    [user_message, assistant_message] = to_beeai_messages(
        [HumanMessage([file]), AIMessage([{"type": "text", "text": "Done"}, file])]
    )

    assert user_message.content == [
        MessageFileContent(file_data="data:application/pdf;base64,AQID", format="application/pdf")
    ]
    # An assistant message has no file parts, so only the text is kept.
    assert assistant_message.content == [MessageTextContent(text="Done")]
