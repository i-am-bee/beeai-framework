# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
import json
import mimetypes
import re
from typing import Any

from langchain_core.messages import AIMessage as LCAIMessage
from langchain_core.messages import AIMessageChunk as LCAIMessageChunk
from langchain_core.messages import BaseMessage as LCBaseMessage
from langchain_core.messages import HumanMessage as LCUserMessage
from langchain_core.messages import SystemMessage as LCSystemMessage
from langchain_core.messages import ToolCall as LCToolCall
from langchain_core.messages import ToolMessage as LCToolMessage
from langchain_core.tools import StructuredTool

from beeai_framework.backend import (
    AnyMessage,
    AssistantMessage,
    MessageImageContent,
    MessageTextContent,
    MessageToolCallContent,
    MessageToolResultContent,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from beeai_framework.backend.message import MessageFileContent, MessageImageContentImageUrl
from beeai_framework.backend.utils import parse_broken_json
from beeai_framework.tools import AnyTool
from beeai_framework.utils.lists import cast_list, remove_falsy
from beeai_framework.utils.strings import to_json


def to_beeai_message_content(
    content: str | dict[str, Any],
) -> MessageTextContent | MessageImageContent | MessageFileContent | None:
    """Convert a raw LangChain message content entry to a BeeAI message content model.

    Args:
        content: Raw content (string or LC dict representation)

    Returns:
        A concrete content part model or None if unsupported.
    """
    if isinstance(content, str):
        return MessageTextContent(text=content)
    elif content.get("type") == "text":
        return MessageTextContent(text=content.get("text") or "")
    elif content.get("type") == "image":
        url = content.get("url")
        mime_type = content.get("mime_type")
        data = content.get("base64") or content.get("data")
        if not url and not (mime_type and data):
            return None
        return MessageImageContent(
            image_url=MessageImageContentImageUrl(
                url=url or f"data:{mime_type};base64,{data}",
                format=mime_type or "",
            )
        )
    elif content.get("type") == "file":
        mime_type = content.get("mime_type")
        data = content.get("base64") or content.get("data")
        file_id = content.get("file_id") or content.get("url")
        file_data = f"data:{mime_type};base64,{data}" if mime_type and data else None
        if not (file_id or file_data):
            return None
        return MessageFileContent(
            file_id=file_id,
            file_data=file_data,
            filename=content.get("filename"),
            format=mime_type or content.get("format"),
        )

    else:
        return None


def _to_beeai_tool_calls(message: LCAIMessage) -> list[MessageToolCallContent]:
    # A streamed chunk carries raw argument fragments that only parse once merged, which the core does
    # (a tool call without an id continues the previous one), so keep them as they are.
    if isinstance(message, LCAIMessageChunk) and message.tool_call_chunks:
        return [
            MessageToolCallContent(id=chunk["id"] or "", tool_name=chunk["name"] or "", args=chunk["args"] or "")
            for chunk in message.tool_call_chunks
        ]

    return [
        MessageToolCallContent(
            id=tool_call["id"] or "",
            tool_name=tool_call["name"],
            args=to_json(tool_call["args"], sort_keys=False),
        )
        for tool_call in message.tool_calls
    ]


def to_beeai_messages(messages: list[LCBaseMessage]) -> list[AnyMessage]:
    output_messages: list[AnyMessage] = []
    for message in messages:
        meta = dict(message.response_metadata)
        content = remove_falsy([to_beeai_message_content(content) for content in cast_list(message.content)])  # type: ignore

        if isinstance(message, LCUserMessage):
            # pyrefly: ignore [bad-argument-type]
            output_messages.append(UserMessage(content, meta, id=message.id))
        elif isinstance(message, LCAIMessage):
            output_messages.append(
                AssistantMessage(
                    # pyrefly: ignore [bad-argument-type]
                    [
                        # An assistant message has no file parts.
                        *(part for part in content if not isinstance(part, MessageFileContent)),
                        *_to_beeai_tool_calls(message),
                    ],
                    meta,
                    id=message.id,
                )
            )
        elif isinstance(message, LCSystemMessage):
            # pyrefly: ignore [bad-argument-type]
            output_messages.append(SystemMessage(content, meta, id=message.id))
        elif isinstance(message, LCToolMessage):
            output_messages.append(
                ToolMessage(
                    MessageToolResultContent(
                        result=message.text() or to_json(message.artifact),
                        tool_name=meta.get("tool_name") or "",
                        tool_call_id=message.tool_call_id,
                    ),
                    id=message.id,
                    meta=meta,
                )
            )
        else:
            raise ValueError(f"Unsupported message type: {type(message)}")
    return output_messages


def _to_mime_type(content: MessageFileContent) -> str:
    """The format is a MIME type or a short name such as "pdf"."""
    if content.format and "/" in content.format:
        return content.format
    name = f"file.{content.format}" if content.format else content.filename or ""
    return mimetypes.guess_type(name)[0] or "application/octet-stream"


def _to_lc_file_content(content: MessageFileContent) -> dict[str, Any]:
    source = content.file_data or content.file_id or ""
    payload: dict[str, Any] = {"type": "file"}
    if re.match(r"https?://", source, re.IGNORECASE):
        payload |= {"source_type": "url", "url": source}
        if content.format:
            payload["mime_type"] = _to_mime_type(content)
    elif content.file_data:
        mime_type, data = "", content.file_data
        if data.startswith("data:") and ";base64," in data:
            header, data = data[5:].split(";base64,", 1)
            mime_type = header.split(";", 1)[0]
        payload |= {"source_type": "base64", "mime_type": mime_type or _to_mime_type(content), "data": data}
    else:
        payload["file_id"] = content.file_id
        if content.format:
            payload["format"] = content.format
    if content.filename:
        payload["filename"] = content.filename
    return payload


def to_lc_message_content(
    content: Any,
) -> dict[str, Any] | None:
    if isinstance(content, MessageTextContent):
        return {"type": "text", "text": content.text}
    elif isinstance(content, MessageImageContent):
        url = content.image_url["url"]
        if url.startswith("data:") and ";base64," in url:
            mime_type, data = url[5:].split(";base64,", 1)
            return {"type": "image", "source_type": "base64", "mime_type": mime_type, "data": data}
        return {"type": "image", "source_type": "url", "url": url}
    elif isinstance(content, MessageFileContent):
        return _to_lc_file_content(content)
    else:
        return None


def _parse_tool_call_args(raw_args: str) -> dict[str, Any]:
    if not raw_args or not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
    except (json.JSONDecodeError, TypeError):
        parsed = parse_broken_json(raw_args, fallback={})
    return parsed if isinstance(parsed, dict) else {}


def to_lc_messages(messages: list[AnyMessage]) -> list[LCBaseMessage]:
    output_messages: list[LCBaseMessage] = []
    for message in messages:
        # Note: type extended to satisfy mypy
        content: list[str | dict[Any, Any]] = remove_falsy(
            [to_lc_message_content(content) for content in message.content]
        )

        if isinstance(message, UserMessage):
            output_messages.append(LCUserMessage(content=content, id=message.id))
        elif isinstance(message, AssistantMessage):
            output_messages.append(
                LCAIMessage(
                    content,
                    id=message.id,
                    tool_calls=[
                        LCToolCall(name=t.tool_name, args=_parse_tool_call_args(t.args), id=t.id)
                        for t in message.get_tool_calls()
                    ],
                )
            )
        elif isinstance(message, ToolMessage):
            for chunk in message.content:
                output_messages.append(
                    LCToolMessage(
                        id=message.id,
                        content=chunk.result,
                        tool_call_id=chunk.tool_call_id,
                        response_metadata={"tool_name": chunk.tool_name},
                    )
                )
        elif isinstance(message, SystemMessage):
            output_messages.append(LCSystemMessage(content, id=message.id))
        else:
            raise ValueError(f"Unsupported message type: {type(message)}")

    return output_messages


def beeai_tool_to_lc_tool(tool: AnyTool) -> StructuredTool:
    async def wrapper(**kwargs: Any) -> Any:
        return await tool.run(kwargs)

    return StructuredTool.from_function(
        coroutine=wrapper,
        name=tool.name,
        description=tool.description,
        args_schema=tool.input_schema,
        infer_schema=False,
        response_format="content",
        parse_docstring=False,
        error_on_invalid_docstring=False,
    )
