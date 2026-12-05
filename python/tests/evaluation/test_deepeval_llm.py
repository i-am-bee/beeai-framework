# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest
from litellm import ModelResponse as LiteLLMModelResponse
from litellm.types.utils import Choices, Message

from beeai_framework.adapters.anthropic.backend.chat import AnthropicChatModel
from beeai_framework.evaluation.adapters.deepeval_llm import DeepEvalLLM


async def _captured_request(model_id: str, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> LiteLLMModelResponse:
        captured.update(kwargs)
        return LiteLLMModelResponse(
            id="chatcmpl-test",
            model="test",
            choices=[Choices(finish_reason="stop", index=0, message=Message(content="hello", role="assistant"))],
        )

    monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", fake_acompletion)
    await DeepEvalLLM(AnthropicChatModel(model_id, api_key="test")).a_generate("hi")
    return captured


@pytest.mark.unit
@pytest.mark.asyncio
async def test_judge_without_sampling_params_gets_no_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = await _captured_request("claude-opus-4-7", monkeypatch)

    assert "temperature" not in captured


@pytest.mark.unit
@pytest.mark.asyncio
async def test_judge_keeps_the_default_zero_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = await _captured_request("claude-sonnet-4-6", monkeypatch)

    assert captured["temperature"] == 0
