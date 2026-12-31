# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
from typing import Any

from beeai_framework.backend import AnyMessage, AssistantMessage, MessageToolCallContent, ToolMessage
from beeai_framework.memory import BaseMemory
from beeai_framework.utils.lists import find_index


def extract_last_tool_call_pair(memory: BaseMemory) -> tuple[AssistantMessage, ToolMessage] | None:
    tool_call_index = find_index(
        memory.messages,
        lambda msg: bool(isinstance(msg, AssistantMessage) and msg.get_tool_calls()),
        reverse_traversal=True,
        fallback=-1,
    )
    if tool_call_index < 0:
        return None

    tool_call: AssistantMessage = memory.messages[tool_call_index]  # type: ignore
    tool_call_id = tool_call.get_tool_calls()[-1].id

    tool_response_index = find_index(
        memory.messages,
        lambda msg: bool(
            isinstance(msg, ToolMessage) and any(result.tool_call_id == tool_call_id for result in msg.content)
        ),
        reverse_traversal=True,
        fallback=-1,
    )

    if tool_response_index < 0:
        return None

    tool_response: ToolMessage = memory.messages[tool_response_index]  # type: ignore
    return tool_call, tool_response


def extract_last_tool_exchange(memory: BaseMemory) -> list[AnyMessage]:
    """Returns the last assistant message with tool calls and every following tool message that answers one of them.

    With parallel tool calls the assistant message holds several calls and each one may be answered by its own
    tool message. Chat APIs (OpenAI, Anthropic) reject a tool call without its result, so the exchange is kept whole.
    """

    tool_call_index = find_index(
        memory.messages,
        lambda msg: bool(isinstance(msg, AssistantMessage) and msg.get_tool_calls()),
        reverse_traversal=True,
        fallback=-1,
    )
    if tool_call_index < 0:
        return []

    tool_call: AssistantMessage = memory.messages[tool_call_index]  # type: ignore
    tool_call_ids = {call.id for call in tool_call.get_tool_calls()}

    return [
        tool_call,
        *(
            msg
            for msg in memory.messages[tool_call_index + 1 :]
            if isinstance(msg, ToolMessage) and any(result.tool_call_id in tool_call_ids for result in msg.content)
        ),
    ]


def omit_unanswered_tool_calls(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Returns the messages without the tool calls that have no result yet.

    A tool that reads the conversation runs before its own call has a result, and the calls next to it may be
    unfinished too. Chat APIs (OpenAI, Anthropic) reject a tool call without its result.
    """

    answered = {
        result.tool_call_id for msg in messages if isinstance(msg, ToolMessage) for result in msg.get_tool_results()
    }
    kept: list[AnyMessage] = []
    for msg in messages:
        if isinstance(msg, AssistantMessage) and any(call.id not in answered for call in msg.get_tool_calls()):
            if not any(call.id in answered for call in msg.get_tool_calls()):
                continue
            msg = msg.clone()
            msg.content = [
                content
                for content in msg.content
                if not isinstance(content, MessageToolCallContent) or content.id in answered
            ]
        kept.append(msg)
    return kept


async def delete_messages_by_meta_key(memory: BaseMemory, *, key: str, value: Any | None = None) -> None:
    messages_to_delete: list[AnyMessage] = []
    for msg in memory.messages:
        if key not in msg.meta:
            continue

        if value is None or msg.meta.get(key) == value:
            messages_to_delete.append(msg)

    await memory.delete_many(messages_to_delete)


TEMP_MESSAGE_META_KEY = "tempMessage"
