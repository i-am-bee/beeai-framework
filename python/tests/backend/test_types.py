# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.backend import AssistantMessage, ChatModelOutput, MessageToolCallContent, UserMessage
from beeai_framework.backend.errors import EmptyChatModelResponseError
from beeai_framework.backend.message import MessageFileContent
from beeai_framework.backend.types import ChatModelUsage
from tests.agents._scripted import ScriptedChatModel, tool_call_message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_empty_text_is_an_empty_response() -> None:
    model = ScriptedChatModel([[AssistantMessage("")]])

    with pytest.raises(EmptyChatModelResponseError):
        await model.run([UserMessage("hi")], max_retries=0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "result",
    [
        ChatModelOutput(output=[tool_call_message("weather", {})]),
        ChatModelOutput(output=[AssistantMessage("")], output_structured={}),
        ChatModelOutput(output=[AssistantMessage(""), UserMessage(MessageFileContent(file_id="doc"))]),
    ],
)
def test_non_text_output_is_not_empty(result: ChatModelOutput) -> None:
    assert not result.is_empty()


@pytest.mark.unit
def test_merge_keeps_cached_token_counts() -> None:
    target = ChatModelOutput(
        output=[AssistantMessage("Hello")],
        usage=ChatModelUsage(
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
            cached_prompt_tokens=8,
            cached_creation_tokens=64,
        ),
    )
    other = ChatModelOutput(
        output=[],
        usage=ChatModelUsage(
            prompt_tokens=120,
            completion_tokens=30,
            total_tokens=150,
            cached_prompt_tokens=96,
            cached_creation_tokens=24,
        ),
    )

    target.merge(other)

    assert target.usage.prompt_tokens == 120
    assert target.usage.completion_tokens == 30
    assert target.usage.total_tokens == 150
    assert target.usage.cached_prompt_tokens == 96
    assert target.usage.cached_creation_tokens == 64


@pytest.mark.unit
def test_from_chunks_keeps_cached_token_counts() -> None:
    chunks = [
        ChatModelOutput(output=[AssistantMessage("Hel")]),
        ChatModelOutput(output=[AssistantMessage("lo")]),
        ChatModelOutput(
            output=[],
            usage=ChatModelUsage(
                prompt_tokens=120,
                completion_tokens=30,
                total_tokens=150,
                cached_prompt_tokens=96,
                cached_creation_tokens=24,
            ),
        ),
    ]

    result = ChatModelOutput.from_chunks(chunks)

    assert result.usage.total_tokens == 150
    assert result.usage.cached_prompt_tokens == 96
    assert result.usage.cached_creation_tokens == 24


@pytest.mark.unit
def test_from_chunks_keeps_message_id() -> None:
    chunks = [
        ChatModelOutput(output=[AssistantMessage("Hel", id="msg-1")]),
        ChatModelOutput(output=[AssistantMessage("lo", id="msg-1")]),
    ]

    result = ChatModelOutput.from_chunks(chunks)

    assert len(result.output) == 1
    assert result.output[0].text == "Hello"
    assert result.output[0].id == "msg-1"


@pytest.mark.unit
def test_parse_litellm_usage_keeps_reasoning_tokens() -> None:
    from litellm.types.utils import CompletionTokensDetailsWrapper, Usage

    from beeai_framework.adapters.litellm.utils import parse_chat_model_usage

    usage = Usage(
        prompt_tokens=10,
        completion_tokens=50,
        total_tokens=60,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=32),
    )

    assert parse_chat_model_usage(usage).reasoning_tokens == 32
    assert parse_chat_model_usage(Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3)).reasoning_tokens == 0


@pytest.mark.unit
def test_usage_merge_and_output_merge_keep_reasoning_tokens() -> None:
    assert ChatModelUsage(reasoning_tokens=5).merge(ChatModelUsage(reasoning_tokens=7)).reasoning_tokens == 12

    target = ChatModelOutput(output=[AssistantMessage("Hello")], usage=ChatModelUsage(reasoning_tokens=3))
    target.merge(ChatModelOutput(output=[], usage=ChatModelUsage(reasoning_tokens=9)))

    assert target.usage.reasoning_tokens == 9


@pytest.mark.unit
@pytest.mark.parametrize("tool_call_id", ["call_1", ""])
def test_output_joins_tool_call_chunks_of_one_message_with_the_same_id(tool_call_id: str) -> None:
    # used to append to the message it was iterating over and never finish
    result = ChatModelOutput(
        output=[
            AssistantMessage("Let me check."),
            AssistantMessage(
                [
                    MessageToolCallContent(id=tool_call_id, tool_name="weather", args='{"city":'),
                    MessageToolCallContent(id=tool_call_id, tool_name="", args='"Prague"}'),
                ]
            ),
        ]
    )

    assert result.get_text_content() == "Let me check."
    assert [(call.tool_name, call.args) for call in result.get_tool_calls()] == [("weather", '{"city":"Prague"}')]
