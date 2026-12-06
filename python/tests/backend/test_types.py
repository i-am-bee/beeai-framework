# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.backend import AssistantMessage, ChatModelOutput
from beeai_framework.backend.types import ChatModelUsage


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
