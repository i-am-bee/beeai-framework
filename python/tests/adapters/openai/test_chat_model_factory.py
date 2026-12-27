# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator

import pytest

from beeai_framework.adapters.openai.serve._factories import _chat_model_factory
from beeai_framework.backend import AssistantMessage, ChatModel, ChatModelOutput
from beeai_framework.backend.message import UserMessage
from beeai_framework.backend.types import ChatModelInput
from beeai_framework.context import RunContext


class _StreamingChatModel(ChatModel):
    model_id = "fake-model"
    # pyrefly: ignore [bad-override]
    provider_id = "ollama"

    # pyrefly: ignore [bad-param-name-override]
    async def _create(self, input: ChatModelInput, _: RunContext) -> ChatModelOutput:
        raise NotImplementedError

    # pyrefly: ignore [bad-param-name-override]
    async def _create_stream(self, input: ChatModelInput, _: RunContext) -> AsyncGenerator[ChatModelOutput]:
        yield ChatModelOutput(output=[AssistantMessage("Hello")], finish_reason="stop")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_chat_model_factory_stream_emits_finish_reason() -> None:
    model = _chat_model_factory(_StreamingChatModel())
    events = [event async for event in model.stream([UserMessage("hi")])]

    assert len(events) == 2
    assert events[0].text == "Hello"
    assert events[0].finish_reason is None
    assert events[1].append is True
    assert events[1].text == ""
    assert events[1].finish_reason == "stop"
