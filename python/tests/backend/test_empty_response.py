# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.backend import AssistantMessage, UserMessage
from beeai_framework.backend.errors import EmptyChatModelResponseError
from tests.agents._scripted import ScriptedChatModel


@pytest.mark.unit
@pytest.mark.asyncio
async def test_retries_empty_response() -> None:
    model = ScriptedChatModel([[], [AssistantMessage("ok")]])
    model.retry_on_empty_response = True

    result = await model.run([UserMessage("hi")], max_retries=1)

    assert result.get_text_content() == "ok"
    assert model.call_count == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_empty_response_retry_disabled() -> None:
    model = ScriptedChatModel([[], [AssistantMessage("ok")]])
    model.retry_on_empty_response = False

    with pytest.raises(EmptyChatModelResponseError):
        await model.run([UserMessage("hi")], max_retries=1)
    assert model.call_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_non_empty_response_is_not_retried() -> None:
    model = ScriptedChatModel([[AssistantMessage("ok")]])

    result = await model.run([UserMessage("hi")], max_retries=1)

    assert result.get_text_content() == "ok"
    assert model.call_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_empty_response_exhausts_retries() -> None:
    model = ScriptedChatModel([[], [], [AssistantMessage("too late")]])

    with pytest.raises(EmptyChatModelResponseError):
        await model.run([UserMessage("hi")], max_retries=1)
    assert model.call_count == 2
