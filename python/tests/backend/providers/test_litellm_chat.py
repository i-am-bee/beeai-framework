# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import contextlib
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any, ClassVar, cast
from unittest.mock import MagicMock

import litellm
import pytest
from litellm import ModelResponse as LiteLLMModelResponse
from litellm import ModelResponseStream
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Choices,
    Delta,
    Message,
    PromptTokensDetailsWrapper,
    StreamingChoices,
    Usage,
)

from beeai_framework.adapters.amazon_bedrock.backend.chat import AmazonBedrockChatModel
from beeai_framework.adapters.anthropic.backend.chat import AnthropicChatModel
from beeai_framework.adapters.gemini.backend.chat import GeminiChatModel
from beeai_framework.adapters.litellm.chat import (
    _DEFAULT_TIMEOUT_FALLBACK,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    LiteLLMChatModel,
    _parse_timeout_env,
)
from beeai_framework.adapters.ollama.backend.chat import OllamaChatModel
from beeai_framework.adapters.openai.backend.chat import OpenAIChatModel
from beeai_framework.adapters.vertexai.backend.chat import VertexAIChatModel
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.errors import ChatModelError
from beeai_framework.backend.events import ChatModelNewTokenEvent
from beeai_framework.backend.message import (
    AssistantMessage,
    MessageReasoningContent,
    MessageTextContent,
    MessageToolCallContent,
    UserMessage,
)
from beeai_framework.backend.types import ChatModelInput, ChatModelParameters
from beeai_framework.tools import tool


class DummyLiteLLMChatModel(LiteLLMChatModel):
    def __init__(self) -> None:
        super().__init__("test-model", provider_id="openai")

    @property
    def provider_id(self) -> ProviderName:
        return "openai"


class ModelDumpNamespace(SimpleNamespace):
    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {key: value for key, value in vars(self).items() if value is not None}


class _ModelResponse(dict[str, Any]):
    choices: list[Any]
    id: str

    def __init__(self, message: Any) -> None:
        super().__init__(model="test-model", usage=None)
        self.id = "response-id"
        self.choices = [SimpleNamespace(message=message, finish_reason="tool_calls")]


@pytest.mark.unit
def test_transform_output_preserves_text_with_tool_calls() -> None:
    message = ModelDumpNamespace(
        content="I will call the tool.",
        tool_calls=[
            SimpleNamespace(
                id="call-id",
                function=SimpleNamespace(name="search", arguments='{"query":"bee"}'),
            )
        ],
    )

    output = DummyLiteLLMChatModel()._transform_output(cast(LiteLLMModelResponse, _ModelResponse(message)))

    assert len(output.output) == 1
    msg = cast(AssistantMessage, output.output[0])
    assert msg.text == "I will call the tool."
    tool_call = msg.get_tool_calls()[0]
    assert tool_call.id == "call-id"
    assert tool_call.tool_name == "search"
    assert tool_call.args == '{"query":"bee"}'


@pytest.mark.unit
def test_transform_output_handles_missing_reasoning_content() -> None:
    message = ModelDumpNamespace(content=None, tool_calls=None, role="assistant")

    output = DummyLiteLLMChatModel()._transform_output(cast(LiteLLMModelResponse, _ModelResponse(message)))

    assert output.output == []


class _TestLiteLLMChatModel(LiteLLMChatModel):
    @property
    def provider_id(self) -> ProviderName:
        return "openai"

    def __init__(self) -> None:
        super().__init__("gpt-4o", provider_id="openai")


@pytest.fixture(scope="module")
def model() -> _TestLiteLLMChatModel:
    return _TestLiteLLMChatModel()


def _make_tool_call(
    call_id: str = "call_1",
    name: str = "search",
    arguments: str = '{"q": "test"}',
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function={"name": name, "arguments": arguments},
    )


def _proxied_response(*, response_cost: float | None) -> LiteLLMModelResponse:
    """Build a response the way litellm does for a proxy call.

    The proxy's `x-litellm-response-cost` header lands in `_hidden_params`, never as a
    top-level attribute, so tests must place it there to exercise the real code path.
    """
    response = LiteLLMModelResponse(
        id="chatcmpl-cost",
        model="test",
        choices=[Choices(finish_reason="stop", index=0, message=Message(content="hello", role="assistant"))],
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    if response_cost is not None:
        response._hidden_params["response_cost"] = response_cost
    return response


class TestTransformOutput:
    @pytest.mark.unit
    def test_proxy_response_cost_overrides_local_estimate(
        self,
        model: _TestLiteLLMChatModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            "beeai_framework.adapters.litellm.chat.cost_per_token",
            lambda **_: (0.01, 0.02),
        )
        response = _proxied_response(response_cost=0.123)

        result = model._transform_output(response)

        assert result.cost.prompt_tokens_usd == pytest.approx(0.01)
        assert result.cost.completion_tokens_cost_usd == pytest.approx(0.02)
        assert result.cost.total_cost_usd == pytest.approx(0.123)

    @pytest.mark.unit
    def test_proxy_response_cost_applies_when_local_estimate_fails(
        self,
        model: _TestLiteLLMChatModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The common proxy case: a non-OpenAI model served through `provider_id="openai"` is not in
        litellm's local price map, so `cost_per_token()` raises. The proxy's own cost must still apply."""

        def unmapped(**_: object) -> tuple[float, float]:
            raise Exception("This model isn't mapped yet. model=claude-sonnet-4-5, custom_llm_provider=openai.")

        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.cost_per_token", unmapped)

        result = model._transform_output(_proxied_response(response_cost=0.0421))

        assert result.cost.total_cost_usd == pytest.approx(0.0421)

    @pytest.mark.unit
    def test_local_estimate_used_without_proxy_cost(
        self,
        model: _TestLiteLLMChatModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            "beeai_framework.adapters.litellm.chat.cost_per_token",
            lambda **_: (0.01, 0.02),
        )

        result = model._transform_output(_proxied_response(response_cost=None))

        assert result.cost.total_cost_usd == pytest.approx(0.03)

    @pytest.mark.unit
    def test_local_estimate_prices_cached_prompt_tokens_at_the_cache_rate(self, model: _TestLiteLLMChatModel) -> None:
        prices = litellm.model_cost["gpt-4o"]
        response = LiteLLMModelResponse(
            id="chatcmpl-cached",
            model="gpt-4o",
            choices=[Choices(finish_reason="stop", index=0, message=Message(content="hello", role="assistant"))],
            usage=Usage(
                prompt_tokens=1000,
                completion_tokens=10,
                total_tokens=1010,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=800),
            ),
        )

        result = model._transform_output(response)

        expected_prompt_cost = 200 * prices["input_cost_per_token"] + 800 * prices["cache_read_input_token_cost"]
        assert result.cost.prompt_tokens_usd == pytest.approx(expected_prompt_cost)
        assert result.cost.completion_tokens_cost_usd == pytest.approx(10 * prices["output_cost_per_token"])

    @pytest.mark.unit
    def test_content_only(self, model: _TestLiteLLMChatModel) -> None:
        response = LiteLLMModelResponse(
            id="chatcmpl-1",
            model="test",
            choices=[Choices(finish_reason="stop", index=0, message=Message(content="hello", role="assistant"))],
        )
        result = model._transform_output(response)

        assert len(result.output) == 1
        msg = result.output[0]
        texts = msg.get_by_type(MessageTextContent)
        assert len(texts) == 1
        assert texts[0].text == "hello"
        assert msg.get_by_type(MessageToolCallContent) == []

    @pytest.mark.unit
    def test_reasoning_content_only(self, model: _TestLiteLLMChatModel) -> None:
        response = LiteLLMModelResponse(
            id="chatcmpl-2",
            model="test",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content=None, role="assistant", reasoning_content="thinking deeply"),
                )
            ],
        )
        result = model._transform_output(response)

        assert len(result.output) == 1
        reasoning = result.output[0].get_by_type(MessageReasoningContent)
        assert len(reasoning) == 1
        assert reasoning[0].text == "thinking deeply"

    @pytest.mark.unit
    def test_tool_calls_only(self, model: _TestLiteLLMChatModel) -> None:
        response = LiteLLMModelResponse(
            id="chatcmpl-3",
            model="test",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(content=None, role="assistant", tool_calls=[_make_tool_call()]),
                )
            ],
        )
        result = model._transform_output(response)

        assert len(result.output) == 1
        msg = result.output[0]
        tool_calls = msg.get_by_type(MessageToolCallContent)
        assert len(tool_calls) == 1
        assert tool_calls[0].tool_name == "search"
        assert tool_calls[0].args == '{"q": "test"}'
        assert msg.get_by_type(MessageTextContent) == []

    @pytest.mark.unit
    def test_content_and_reasoning_content(self, model: _TestLiteLLMChatModel) -> None:
        response = LiteLLMModelResponse(
            id="chatcmpl-4",
            model="test",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="the answer is 42", role="assistant", reasoning_content="let me think"),
                )
            ],
        )
        result = model._transform_output(response)

        assert len(result.output) == 1
        reasoning = result.output[0].get_by_type(MessageReasoningContent)
        texts = result.output[0].get_by_type(MessageTextContent)
        assert len(reasoning) == 1
        assert reasoning[0].text == "let me think"
        assert len(texts) == 1
        assert texts[0].text == "the answer is 42"

    @pytest.mark.unit
    def test_tool_calls_with_content(self, model: _TestLiteLLMChatModel) -> None:
        response = LiteLLMModelResponse(
            id="chatcmpl-5",
            model="test",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content="I'll search for that",
                        role="assistant",
                        tool_calls=[_make_tool_call()],
                    ),
                )
            ],
        )
        result = model._transform_output(response)

        assert len(result.output) == 1
        msg = result.output[0]
        texts = msg.get_by_type(MessageTextContent)
        tool_calls = msg.get_by_type(MessageToolCallContent)
        assert len(texts) == 1
        assert texts[0].text == "I'll search for that"
        assert len(tool_calls) == 1
        assert tool_calls[0].tool_name == "search"

    @pytest.mark.unit
    def test_tool_calls_with_reasoning(self, model: _TestLiteLLMChatModel) -> None:
        """Core regression test: reasoning must not be dropped when tool calls are present."""
        response = LiteLLMModelResponse(
            id="chatcmpl-6",
            model="test",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        reasoning_content="I need to search for this",
                        tool_calls=[_make_tool_call()],
                    ),
                )
            ],
        )
        result = model._transform_output(response)

        assert len(result.output) == 1
        msg = result.output[0]
        reasoning = msg.get_by_type(MessageReasoningContent)
        tool_calls = msg.get_by_type(MessageToolCallContent)
        assert len(reasoning) == 1
        assert reasoning[0].text == "I need to search for this"
        assert len(tool_calls) == 1
        assert tool_calls[0].tool_name == "search"

    @pytest.mark.unit
    def test_all_three_present(self, model: _TestLiteLLMChatModel) -> None:
        response = LiteLLMModelResponse(
            id="chatcmpl-7",
            model="test",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content="searching now",
                        role="assistant",
                        reasoning_content="I should look this up",
                        tool_calls=[_make_tool_call()],
                    ),
                )
            ],
        )
        result = model._transform_output(response)

        assert len(result.output) == 1
        msg = result.output[0]
        reasoning = msg.get_by_type(MessageReasoningContent)
        texts = msg.get_by_type(MessageTextContent)
        tool_calls = msg.get_by_type(MessageToolCallContent)
        assert len(reasoning) == 1
        assert reasoning[0].text == "I should look this up"
        assert len(texts) == 1
        assert texts[0].text == "searching now"
        assert len(tool_calls) == 1

    @pytest.mark.unit
    def test_empty_update(self, model: _TestLiteLLMChatModel) -> None:
        response = LiteLLMModelResponse(
            id="chatcmpl-8",
            model="test",
            choices=[Choices(finish_reason="stop", index=0, message=Message(content=None, role="assistant"))],
        )
        result = model._transform_output(response)

        assert result.output == []

    @pytest.mark.unit
    def test_streaming_reasoning_and_tool_calls(self, model: _TestLiteLLMChatModel) -> None:
        response = ModelResponseStream(
            id="chatcmpl-9",
            model="test",
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        content=None,
                        reasoning_content="analyzing the query",
                        tool_calls=[
                            {
                                "index": 0,
                                "type": "function",
                                "function": {"name": "search", "arguments": '{"q": "test"}'},
                            }
                        ],
                    ),
                )
            ],
        )
        result = model._transform_output(response)

        assert len(result.output) == 1
        msg = result.output[0]
        reasoning = msg.get_by_type(MessageReasoningContent)
        tool_calls = msg.get_by_type(MessageToolCallContent)
        assert len(reasoning) == 1
        assert reasoning[0].text == "analyzing the query"
        assert len(tool_calls) == 1

    @pytest.mark.unit
    def test_no_reasoning_attribute(self, model: _TestLiteLLMChatModel) -> None:
        """Litellm deletes reasoning_content attr when None; getattr must handle this."""
        response = LiteLLMModelResponse(
            id="chatcmpl-10",
            model="test",
            choices=[Choices(finish_reason="stop", index=0, message=Message(content="plain", role="assistant"))],
        )
        msg = response.choices[0].message
        assert not hasattr(msg, "reasoning_content")

        result = model._transform_output(response)
        texts = result.output[0].get_by_type(MessageTextContent)
        assert len(texts) == 1
        assert texts[0].text == "plain"


class _CustomTimeoutLiteLLMChatModel(LiteLLMChatModel):
    def __init__(self) -> None:
        super().__init__("test-model", provider_id="openai", settings={"timeout": 42})

    @property
    def provider_id(self) -> ProviderName:
        return "openai"


@pytest.fixture()
def timeout_model() -> _TestLiteLLMChatModel:
    """Function-scoped fixture to avoid scope mismatch with function-scoped monkeypatch."""
    return _TestLiteLLMChatModel()


class TestRequestTimeout:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_non_streaming_uses_default_timeout(
        self,
        timeout_model: _TestLiteLLMChatModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}

        async def fake_acompletion(**kwargs: Any) -> LiteLLMModelResponse:
            captured.update(kwargs)
            return LiteLLMModelResponse(
                id="chatcmpl-timeout",
                model="test",
                choices=[Choices(finish_reason="stop", index=0, message=Message(content="hello", role="assistant"))],
            )

        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", fake_acompletion)

        response = await timeout_model.run([UserMessage("hi")])

        assert captured["timeout"] == DEFAULT_REQUEST_TIMEOUT_SECONDS
        assert response.get_text_content() == "hello"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_streaming_uses_default_timeout(
        self,
        timeout_model: _TestLiteLLMChatModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}

        # Returns an async generator wrapper (not itself a generator) to match
        # acompletion(stream=True) behavior which returns an awaitable async iterator.
        async def fake_acompletion_stream(**kwargs: Any) -> AsyncGenerator[ModelResponseStream]:
            captured.update(kwargs)

            async def _gen() -> AsyncGenerator[ModelResponseStream]:
                yield ModelResponseStream(
                    id="chatcmpl-stream-timeout",
                    model="test",
                    choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content="hello"))],
                )

            return _gen()

        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", fake_acompletion_stream)

        response = await timeout_model.run([UserMessage("hi")], stream=True)

        assert captured["timeout"] == DEFAULT_REQUEST_TIMEOUT_SECONDS
        assert response.get_text_content() == "hello"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_settings_override_takes_precedence(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}

        async def fake_acompletion(**kwargs: Any) -> LiteLLMModelResponse:
            captured.update(kwargs)
            return LiteLLMModelResponse(
                id="chatcmpl-custom-timeout",
                model="test",
                choices=[Choices(finish_reason="stop", index=0, message=Message(content="hello", role="assistant"))],
            )

        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", fake_acompletion)

        custom_model = _CustomTimeoutLiteLLMChatModel()
        response = await custom_model.run([UserMessage("hi")])

        assert captured["timeout"] == 42
        assert response.get_text_content() == "hello"


class _DefaultStopSequencesLiteLLMChatModel(LiteLLMChatModel):
    def __init__(self) -> None:
        super().__init__("gpt-4o", provider_id="openai", parameters=ChatModelParameters(stop_sequences=["quit"]))

    @property
    def provider_id(self) -> ProviderName:
        return "openai"


class TestStopSequences:
    """`stop_sequences` must reach the provider as LiteLLM's `stop` parameter."""

    @staticmethod
    def _capturing_acompletion(captured: dict[str, Any]) -> Any:
        async def fake_acompletion(**kwargs: Any) -> LiteLLMModelResponse:
            captured.update(kwargs)
            return LiteLLMModelResponse(
                id="chatcmpl-stop",
                model="test",
                choices=[Choices(finish_reason="stop", index=0, message=Message(content="hello", role="assistant"))],
            )

        return fake_acompletion

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_per_run_stop_sequences_are_forwarded(
        self,
        timeout_model: _TestLiteLLMChatModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}
        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", self._capturing_acompletion(captured))

        await timeout_model.run([UserMessage("hi")], stop_sequences=["q", "quit"])

        assert captured["stop"] == ["q", "quit"]
        assert "stop_sequences" not in captured

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_default_parameters_stop_sequences_are_forwarded(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}
        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", self._capturing_acompletion(captured))

        await _DefaultStopSequencesLiteLLMChatModel().run([UserMessage("hi")])

        assert captured["stop"] == ["quit"]
        assert "stop_sequences" not in captured

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_per_run_value_overrides_default_parameters(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}
        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", self._capturing_acompletion(captured))

        await _DefaultStopSequencesLiteLLMChatModel().run([UserMessage("hi")], stop_sequences=["stop now"])

        assert captured["stop"] == ["stop now"]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_no_stop_sequences_sends_nothing(
        self,
        timeout_model: _TestLiteLLMChatModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}
        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", self._capturing_acompletion(captured))

        await timeout_model.run([UserMessage("hi")])

        assert "stop" not in captured
        assert "stop_sequences" not in captured


class TestParseTimeoutEnv:
    """Tests for the guarded BEEAI_DEFAULT_REQUEST_TIMEOUT env var parsing."""

    @pytest.mark.unit
    def test_valid_float_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BEEAI_DEFAULT_REQUEST_TIMEOUT", "300.5")
        assert _parse_timeout_env() == 300.5

    @pytest.mark.unit
    def test_valid_int_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BEEAI_DEFAULT_REQUEST_TIMEOUT", "120")
        assert _parse_timeout_env() == 120.0

    @pytest.mark.unit
    def test_unset_returns_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("BEEAI_DEFAULT_REQUEST_TIMEOUT", raising=False)
        assert _parse_timeout_env() == _DEFAULT_TIMEOUT_FALLBACK

    @pytest.mark.unit
    def test_garbage_string_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BEEAI_DEFAULT_REQUEST_TIMEOUT", "not-a-number")
        assert _parse_timeout_env() == _DEFAULT_TIMEOUT_FALLBACK

    @pytest.mark.unit
    def test_empty_string_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BEEAI_DEFAULT_REQUEST_TIMEOUT", "")
        assert _parse_timeout_env() == _DEFAULT_TIMEOUT_FALLBACK

    @pytest.mark.unit
    def test_negative_value_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BEEAI_DEFAULT_REQUEST_TIMEOUT", "-10")
        assert _parse_timeout_env() == _DEFAULT_TIMEOUT_FALLBACK

    @pytest.mark.unit
    def test_zero_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BEEAI_DEFAULT_REQUEST_TIMEOUT", "0")
        assert _parse_timeout_env() == _DEFAULT_TIMEOUT_FALLBACK

    @pytest.mark.unit
    def test_nan_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BEEAI_DEFAULT_REQUEST_TIMEOUT", "nan")
        assert _parse_timeout_env() == _DEFAULT_TIMEOUT_FALLBACK

    @pytest.mark.unit
    def test_inf_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BEEAI_DEFAULT_REQUEST_TIMEOUT", "inf")
        assert _parse_timeout_env() == _DEFAULT_TIMEOUT_FALLBACK


class TestAnthropicImplicitTemperature:
    """The implicit `temperature=0` must not turn a valid Anthropic request into a 400."""

    @staticmethod
    async def _captured_request(model_id: str = "claude-sonnet-4-6", **run_kwargs: Any) -> dict[str, Any]:
        captured: dict[str, Any] = {}
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            "beeai_framework.adapters.litellm.chat.acompletion",
            TestStopSequences._capturing_acompletion(captured),
        )
        try:
            await AnthropicChatModel(model_id, api_key="test").run([UserMessage("hi")], **run_kwargs)
        finally:
            monkeypatch.undo()
        return captured

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_reasoning_effort_drops_the_implicit_temperature(self) -> None:
        captured = await self._captured_request(reasoning_effort="low")

        assert "temperature" not in captured
        assert captured["reasoning_effort"] == "low"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_top_p_drops_the_implicit_temperature(self) -> None:
        captured = await self._captured_request(top_p=0.9)

        assert "temperature" not in captured
        assert captured["top_p"] == 0.9

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_explicit_temperature_is_kept(self) -> None:
        captured = await self._captured_request(temperature=0.3, top_p=0.9)

        assert captured["temperature"] == 0.3

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_temperature_is_still_sent_by_default(self) -> None:
        captured = await self._captured_request()

        assert captured["temperature"] == 0

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model_id",
        [
            "claude-opus-4-7",
            "claude-sonnet-5",
            "claude-opus-5-5",
            "claude-sonnet-5-5-20261101",
            "claude-haiku-5-5",
            "claude-fable-5-1",
            "claude-mythos-5-1",
        ],
    )
    async def test_models_without_sampling_params_drop_the_implicit_temperature(self, model_id: str) -> None:
        captured = await self._captured_request(model_id)

        assert "temperature" not in captured

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_models_without_sampling_params_keep_an_explicit_temperature(self) -> None:
        captured = await self._captured_request("claude-sonnet-5", temperature=1)

        assert captured["temperature"] == 1


class TestClonePromptCaching:
    """Agents and the serve adapters run a clone of the model, so the clone must keep `allow_prompt_caching`."""

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_cls", "allow_prompt_caching"),
        # each value is the opposite of the provider's default
        [(AmazonBedrockChatModel, False), (GeminiChatModel, True)],
    )
    async def test_clone_keeps_allow_prompt_caching(
        self,
        model_cls: type[AmazonBedrockChatModel | GeminiChatModel],
        allow_prompt_caching: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}
        monkeypatch.setattr(
            "beeai_framework.adapters.litellm.chat.acompletion", TestStopSequences._capturing_acompletion(captured)
        )
        model = model_cls(api_key="test", allow_prompt_caching=allow_prompt_caching)

        cloned = await model.clone()
        # RequirementAgent sends these with every request
        options: dict[str, Any] = {"cache_control_injection_points": [{"location": "message", "index": 0}]}
        await cloned.run([UserMessage("hi")], **options)

        assert cloned.allow_prompt_caching is allow_prompt_caching
        assert ("cache_control_injection_points" in captured) is allow_prompt_caching


class TestCloneToolChoiceSupport:
    """The clone must keep the tool choices the instance supports, not reset them to the class default."""

    @staticmethod
    def _tool() -> Any:
        @tool
        def get_weather(city: str) -> str:
            """Get the weather of a city."""
            return "sunny"

        return get_weather

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "make_model",
        [
            # narrowed by the adapter: forced tool use is rejected with HTTP 400
            lambda: AnthropicChatModel("claude-opus-5-5", api_key="test"),
            lambda: TestClaudeOnCloudProvidersImplicitTemperature._bedrock("us.anthropic.claude-opus-5-5-v1:0"),
            # narrowed by the adapter: OpenAI-compatible servers often lack `required`
            lambda: OpenAIChatModel("my-model", api_key="test", base_url="http://localhost:8000/v1"),
            # narrowed by the caller
            lambda: OpenAIChatModel("gpt-4o", api_key="test", tool_choice_support={"auto", "none"}),
        ],
    )
    async def test_clone_keeps_tool_choice_support(self, make_model: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        model = make_model()
        cloned = await model.clone()
        assert cloned._tool_choice_support == model._tool_choice_support

        captured: dict[str, Any] = {}
        monkeypatch.setattr(
            "beeai_framework.adapters.litellm.chat.acompletion", TestStopSequences._capturing_acompletion(captured)
        )
        with contextlib.suppress(Exception):
            await cloned.run([UserMessage("hi")], tools=[self._tool()], tool_choice="required")

        assert captured.get("tool_choice") != "required"


class TestCloneTextCompletion:
    """A model created with `text_completion=True` must not switch to the chat completions API when cloned."""

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_cls", [OpenAIChatModel, OllamaChatModel])
    @pytest.mark.parametrize("text_completion", [True, False])
    async def test_clone_keeps_text_completion(
        self,
        model_cls: type[OpenAIChatModel | OllamaChatModel],
        text_completion: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}
        monkeypatch.setattr(
            "beeai_framework.adapters.litellm.chat.acompletion", TestStopSequences._capturing_acompletion(captured)
        )
        model = model_cls("my-model", api_key="test", text_completion=text_completion)

        cloned = await model.clone()
        await cloned.run([UserMessage("hi")])

        provider = "text-completion-openai" if text_completion else "openai"
        assert captured["model"] == f"{provider}/my-model"


class TestClaudeOnCloudProvidersImplicitTemperature:
    """Claude on Bedrock and Vertex rejects `temperature` next to `top_p` just like the Anthropic API."""

    @staticmethod
    def _bedrock(model_id: str, **kwargs: Any) -> AmazonBedrockChatModel:
        return AmazonBedrockChatModel(model_id, access_key_id="k", secret_access_key="s", region="us-east-1", **kwargs)

    @staticmethod
    def _vertex(model_id: str, **kwargs: Any) -> VertexAIChatModel:
        return VertexAIChatModel(model_id, project="p", location="us-east5", **kwargs)

    @staticmethod
    async def _captured_request(model: Any, **run_kwargs: Any) -> dict[str, Any]:
        captured: dict[str, Any] = {}
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            "beeai_framework.adapters.litellm.chat.acompletion",
            TestStopSequences._capturing_acompletion(captured),
        )
        try:
            await model.run([UserMessage("hi")], **run_kwargs)
        finally:
            monkeypatch.undo()
        return captured

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "make_model",
        [
            lambda: TestClaudeOnCloudProvidersImplicitTemperature._bedrock("anthropic.claude-sonnet-4-5-v1:0"),
            lambda: TestClaudeOnCloudProvidersImplicitTemperature._vertex("claude-sonnet-4-5"),
        ],
    )
    async def test_top_p_drops_the_implicit_temperature(self, make_model: Any) -> None:
        captured = await self._captured_request(make_model(), top_p=0.9)

        assert "temperature" not in captured
        assert captured["top_p"] == 0.9

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "make_model",
        [
            lambda: TestClaudeOnCloudProvidersImplicitTemperature._bedrock("anthropic.claude-sonnet-4-5-v1:0"),
            lambda: TestClaudeOnCloudProvidersImplicitTemperature._vertex("claude-sonnet-4-5"),
        ],
    )
    async def test_reasoning_effort_drops_the_implicit_temperature(self, make_model: Any) -> None:
        captured = await self._captured_request(make_model(), reasoning_effort="low")

        assert "temperature" not in captured
        assert captured["reasoning_effort"] == "low"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_explicit_temperature_is_kept(self) -> None:
        captured = await self._captured_request(
            self._bedrock("anthropic.claude-sonnet-4-5-v1:0"), temperature=0.3, top_p=0.9
        )

        assert captured["temperature"] == 0.3

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_temperature_passed_in_model_parameters_is_kept(self) -> None:
        model = self._bedrock("anthropic.claude-sonnet-4-5-v1:0", parameters=ChatModelParameters(temperature=0.4))
        captured = await self._captured_request(model, top_p=0.9)

        assert captured["temperature"] == 0.4

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_temperature_is_still_sent_by_default(self) -> None:
        captured = await self._captured_request(self._bedrock("anthropic.claude-sonnet-4-5-v1:0"))

        assert captured["temperature"] == 0

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "make_model",
        [
            lambda: TestClaudeOnCloudProvidersImplicitTemperature._bedrock("us.anthropic.claude-sonnet-5-v1:0"),
            lambda: TestClaudeOnCloudProvidersImplicitTemperature._vertex("claude-opus-5-5@20261101"),
        ],
    )
    async def test_models_without_sampling_params_drop_the_implicit_temperature(self, make_model: Any) -> None:
        captured = await self._captured_request(make_model())

        assert "temperature" not in captured

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_non_claude_models_keep_the_implicit_temperature(self) -> None:
        captured = await self._captured_request(self._bedrock("meta.llama3-70b-instruct-v1:0"), top_p=0.9)

        assert captured["temperature"] == 0


class TestAnthropicForcedToolChoice:
    """Claude 5.5-era and newer models answer a forced `tool_choice` with a 400, so it must never reach LiteLLM."""

    AFFECTED: ClassVar[list[str]] = [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
        "claude-mythos-5-1",
        "claude-opus-5-5-20261101",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-fable-5-2",
        "claude-mythos-5-2",
    ]

    @staticmethod
    def _tool() -> Any:
        @tool
        def get_weather(city: str) -> str:
            """Get the weather of a city."""
            return "sunny"

        return get_weather

    @staticmethod
    async def _captured_request(model: AnthropicChatModel, **run_kwargs: Any) -> dict[str, Any]:
        captured: dict[str, Any] = {}
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            "beeai_framework.adapters.litellm.chat.acompletion",
            TestStopSequences._capturing_acompletion(captured),
        )
        try:
            await model.run([UserMessage("hi")], **run_kwargs)
        except Exception:
            pass
        finally:
            monkeypatch.undo()
        return captured

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_id", AFFECTED)
    async def test_required_is_sent_as_structured_output(self, model_id: str) -> None:
        captured = await self._captured_request(
            AnthropicChatModel(model_id, api_key="test"), tools=[self._tool()], tool_choice="required"
        )

        assert "tool_choice" not in captured
        assert "tools" not in captured
        assert "response_format" not in captured
        assert captured["output_config"]["format"]["type"] == "json_schema"

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_id", AFFECTED)
    async def test_single_tool_is_sent_as_structured_output(self, model_id: str) -> None:
        t = self._tool()
        captured = await self._captured_request(AnthropicChatModel(model_id, api_key="test"), tools=[t], tool_choice=t)

        assert "tool_choice" not in captured
        assert "tools" not in captured
        assert captured["output_config"]["format"]["type"] == "json_schema"

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model_id", ["claude-opus-5", "claude-sonnet-5", "claude-haiku-5-5", "claude-fable-5-20261101"]
    )
    async def test_unaffected_models_still_force_the_tool(self, model_id: str) -> None:
        captured = await self._captured_request(
            AnthropicChatModel(model_id, api_key="test"), tools=[self._tool()], tool_choice="required"
        )

        assert captured["tool_choice"] == "required"
        assert "output_config" not in captured

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_auto_is_kept_on_affected_models(self) -> None:
        captured = await self._captured_request(
            AnthropicChatModel("claude-opus-5-5", api_key="test"), tools=[self._tool()], tool_choice="auto"
        )

        assert captured["tool_choice"] == "auto"
        assert captured["tools"]

    @pytest.mark.unit
    def test_support_is_narrowed_only_for_affected_models(self) -> None:
        assert AnthropicChatModel("claude-opus-5-5", api_key="t")._tool_choice_support == {"auto", "none"}
        assert AnthropicChatModel("claude-opus-5", api_key="t")._tool_choice_support >= {"required", "single"}

    @pytest.mark.unit
    def test_explicit_tool_choice_support_is_kept(self) -> None:
        model = AnthropicChatModel("claude-opus-5-5", api_key="t", tool_choice_support={"required", "auto"})

        assert model._tool_choice_support == {"required", "auto"}


class TestAnthropicRequestBody:
    """Checks the HTTP body LiteLLM sends, after it has filtered the kwargs passed to `acompletion`."""

    @staticmethod
    def _tools() -> list[Any]:
        @tool
        def get_weather(city: str) -> str:
            """Get the weather of a city."""
            return "sunny"

        @tool
        def get_time(city: str) -> str:
            """Get the time of a city."""
            return "noon"

        return [get_weather, get_time]

    @staticmethod
    async def _sent_body(model_id: str, **run_kwargs: Any) -> dict[str, Any]:
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        bodies: list[dict[str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 (name required by BaseHTTPRequestHandler)
                bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                reply = json.dumps(
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": model_id,
                        "content": [{"type": "text", "text": "{}"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = AnthropicChatModel(model_id, api_key="test", base_url=f"http://127.0.0.1:{server.server_port}")
            with contextlib.suppress(Exception):
                await model.run([UserMessage("hi")], **run_kwargs)
        finally:
            server.shutdown()
            server.server_close()
        assert bodies, "no request reached the server"
        return bodies[0]

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model_id",
        [
            "claude-sonnet-5-5",
            "anthropic/claude-opus-5-5-20261101",
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-fable-5-2",
        ],
    )
    async def test_required_with_several_tools_reaches_the_api_as_output_config(self, model_id: str) -> None:
        body = await self._sent_body(model_id, tools=self._tools(), tool_choice="required")

        assert "tools" not in body
        assert "tool_choice" not in body
        schema = body["output_config"]["format"]["schema"]
        assert body["output_config"]["format"]["type"] == "json_schema"
        assert "anyOf" in schema

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("known_key", "model_id"),
        [
            ("claude-sonnet-5-5", "claude-sonnet-5-5"),
            ("anthropic/claude-opus-5-5-x", "claude-opus-5-5-x"),
        ],
    )
    def test_registration_does_not_overwrite_a_known_model(
        self, monkeypatch: pytest.MonkeyPatch, known_key: str, model_id: str
    ) -> None:
        sentinel = {"litellm_provider": "anthropic", "mode": "chat", "sentinel": True, "supports_output_config": True}
        monkeypatch.setattr(litellm, "model_cost", {known_key: sentinel})
        register = MagicMock()
        monkeypatch.setattr(litellm, "register_model", register)

        AnthropicChatModel(model_id, api_key="t")

        register.assert_not_called()
        assert litellm.model_cost == {known_key: sentinel}

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("known_key", "model_id"),
        [
            ("claude-sonnet-5-5", "claude-sonnet-5-5"),
            ("anthropic/claude-opus-5-5-x", "claude-opus-5-5-x"),
        ],
    )
    def test_known_model_without_the_capability_gets_it_merged(
        self, monkeypatch: pytest.MonkeyPatch, known_key: str, model_id: str
    ) -> None:
        """LiteLLM's remote model map can list a model with `supports_native_structured_output: False` only."""
        # start from the bundled map so the result does not depend on the remote one fetched at import
        monkeypatch.setattr(litellm, "model_cost", GetModelCostMap.load_local_model_cost_map())
        entry = {
            "litellm_provider": "anthropic",
            "mode": "chat",
            "input_cost_per_token": 1e-06,
            "supports_native_structured_output": False,
        }
        litellm.model_cost[known_key] = entry

        AnthropicChatModel(model_id, api_key="t")

        merged = litellm.model_cost[known_key]
        assert merged["supports_output_config"] is True
        assert merged["input_cost_per_token"] == 1e-06
        assert merged["supports_native_structured_output"] is False

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_response_format_without_schema_is_not_dropped(self) -> None:
        model = AnthropicChatModel("claude-sonnet-5-5", api_key="test")
        params = model._transform_input(
            ChatModelInput(messages=[UserMessage("hi")], response_format={"type": "json_object"})  # type: ignore[arg-type]
        )

        assert "output_config" not in params
        assert params["response_format"] == {"type": "json_object"}


class TestClaudeOnCloudProvidersForcedToolChoice:
    """Claude 5.5-era and newer models on Bedrock and Vertex reject a forced `tool_choice` like on the Anthropic API."""

    AFFECTED: ClassVar[list[tuple[str, str]]] = [
        ("bedrock", "us.anthropic.claude-opus-5-5-v1:0"),
        ("bedrock", "anthropic.claude-sonnet-5-5-v1:0"),
        ("bedrock", "eu.anthropic.claude-fable-5-1-v1:0"),
        ("vertex", "claude-opus-5-5@20261101"),
        ("vertex", "claude-sonnet-5-5"),
        ("vertex", "claude-mythos-5-1@20261101"),
        ("bedrock", "global.anthropic.claude-opus-5-6"),
        ("bedrock", "us.anthropic.claude-sonnet-5-6"),
        ("bedrock", "global.anthropic.claude-fable-5-2"),
        ("vertex", "claude-opus-5-6"),
        ("vertex", "claude-sonnet-5-6"),
        ("vertex", "claude-mythos-5-2"),
    ]

    @staticmethod
    def _make(kind: str, model_id: str, **kwargs: Any) -> Any:
        if kind == "bedrock":
            return AmazonBedrockChatModel(
                model_id, access_key_id="k", secret_access_key="s", region="us-east-1", **kwargs
            )
        return VertexAIChatModel(model_id, project="p", location="us-east5", **kwargs)

    @staticmethod
    def _tool() -> Any:
        @tool
        def get_weather(city: str) -> str:
            """Get the weather of a city."""
            return "sunny"

        return get_weather

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("kind", "model_id"), AFFECTED)
    async def test_required_is_sent_as_structured_output(self, kind: str, model_id: str) -> None:
        captured = await TestAnthropicForcedToolChoice._captured_request(
            self._make(kind, model_id), tools=[self._tool()], tool_choice="required"
        )

        assert "tool_choice" not in captured
        assert "tools" not in captured
        assert "response_format" not in captured
        assert captured["output_config"]["format"]["type"] == "json_schema"

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("kind", "model_id"), AFFECTED)
    async def test_single_tool_is_sent_as_structured_output(self, kind: str, model_id: str) -> None:
        t = self._tool()
        captured = await TestAnthropicForcedToolChoice._captured_request(
            self._make(kind, model_id), tools=[t], tool_choice=t
        )

        assert "tool_choice" not in captured
        assert "tools" not in captured
        assert captured["output_config"]["format"]["type"] == "json_schema"

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("kind", "model_id"), AFFECTED)
    async def test_output_config_survives_litellm_param_mapping(self, kind: str, model_id: str) -> None:
        captured = await TestAnthropicForcedToolChoice._captured_request(
            self._make(kind, model_id), tools=[self._tool()], tool_choice="required"
        )
        provider = "bedrock" if kind == "bedrock" else "vertex_ai"
        params = litellm.get_optional_params(
            model=model_id, custom_llm_provider=provider, output_config=captured["output_config"]
        )

        assert params["output_config"]["format"]["type"] == "json_schema"

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("kind", "model_id"),
        [
            ("bedrock", "us.anthropic.claude-sonnet-5-v1:0"),
            ("bedrock", "anthropic.claude-sonnet-4-5-v1:0"),
            ("vertex", "claude-opus-5@20261101"),
            ("vertex", "claude-fable-5@20261101"),
        ],
    )
    async def test_unaffected_models_still_force_the_tool(self, kind: str, model_id: str) -> None:
        captured = await TestAnthropicForcedToolChoice._captured_request(
            self._make(kind, model_id), tools=[self._tool()], tool_choice="required"
        )

        assert captured["tool_choice"] == "required"
        assert "output_config" not in captured

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_non_claude_models_are_untouched(self) -> None:
        captured = await TestAnthropicForcedToolChoice._captured_request(
            self._make("bedrock", "meta.llama3-70b-instruct-v1:0"), tools=[self._tool()], tool_choice="required"
        )

        assert captured["tool_choice"] == "required"

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("kind", "model_id"), AFFECTED[:1] + AFFECTED[3:4])
    async def test_auto_is_kept_on_affected_models(self, kind: str, model_id: str) -> None:
        captured = await TestAnthropicForcedToolChoice._captured_request(
            self._make(kind, model_id), tools=[self._tool()], tool_choice="auto"
        )

        assert captured["tool_choice"] == "auto"
        assert captured["tools"]

    @pytest.mark.unit
    def test_explicit_tool_choice_support_is_kept(self) -> None:
        model = self._make("bedrock", "us.anthropic.claude-opus-5-5-v1:0", tool_choice_support={"required", "auto"})

        assert model._tool_choice_support == {"required", "auto"}


class _FakeLiteLLMStream:
    """Like LiteLLM's stream wrapper, it stays open until `aclose` is called."""

    def __init__(self, *, fail_after: int | None = None) -> None:
        self.read = 0
        self.closed = False
        self._fail_after = fail_after

    def __aiter__(self) -> "_FakeLiteLLMStream":
        return self

    async def __anext__(self) -> ModelResponseStream:
        if self.read == self._fail_after:
            raise RuntimeError("connection lost")
        if self.read == 5:
            raise StopAsyncIteration
        self.read += 1
        return ModelResponseStream(
            id="chatcmpl-stream-close",
            model="test-model",
            choices=[StreamingChoices(index=0, delta=Delta(content=f"{self.read} ", role="assistant"))],
        )

    async def aclose(self) -> None:
        self.closed = True


class TestStreamIsClosed:
    @staticmethod
    def _use_stream(monkeypatch: pytest.MonkeyPatch, stream: _FakeLiteLLMStream) -> None:
        async def fake_acompletion(**kwargs: Any) -> _FakeLiteLLMStream:
            return stream

        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", fake_acompletion)

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_when_a_listener_aborts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = _FakeLiteLLMStream()
        self._use_stream(monkeypatch, stream)

        def stop_early(data: ChatModelNewTokenEvent, _: Any) -> None:
            if stream.read == 2:
                data.abort()

        response = await DummyLiteLLMChatModel().run([UserMessage("hi")], stream=True).on("new_token", stop_early)

        assert response.get_text_content() == "1 2 "
        assert stream.read == 2
        assert stream.closed

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_when_the_stream_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = _FakeLiteLLMStream(fail_after=2)
        self._use_stream(monkeypatch, stream)

        with pytest.raises(ChatModelError):
            await DummyLiteLLMChatModel().run([UserMessage("hi")], stream=True)

        assert stream.closed


@tool
def list_files() -> str:
    """List the files in the workspace."""
    return "a.txt"


class TestToolCallWithoutArguments:
    """OpenAI-compatible servers can send `arguments: ""` for a tool that takes no parameters."""

    @staticmethod
    async def _call(monkeypatch: pytest.MonkeyPatch, *, finish_reason: str, **options: Any) -> list[tuple[str, str]]:
        tool_call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "list_files", "arguments": ""},
        }

        async def fake_acompletion(**kwargs: Any) -> LiteLLMModelResponse | AsyncGenerator[ModelResponseStream]:
            if not kwargs["stream"]:
                message = Message(content=None, role="assistant", tool_calls=[tool_call])
                return LiteLLMModelResponse(
                    id="chatcmpl-1",
                    model="test-model",
                    choices=[Choices(finish_reason=finish_reason, index=0, message=message)],
                )

            async def chunks() -> AsyncGenerator[ModelResponseStream]:
                for delta, reason in ((Delta(tool_calls=[tool_call]), None), (Delta(), finish_reason)):
                    choice = StreamingChoices(finish_reason=reason, index=0, delta=delta)
                    yield ModelResponseStream(id="chatcmpl-1", model="test-model", choices=[choice])

            return chunks()

        monkeypatch.setattr("beeai_framework.adapters.litellm.chat.acompletion", fake_acompletion)
        response = await DummyLiteLLMChatModel().run([UserMessage("What is here?")], tools=[list_files], **options)
        return [(call.tool_name, call.args) for call in response.get_tool_calls()]

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "options",
        [{"stream": False}, {"stream": True}, {"stream": True, "stream_partial_tool_calls": True}],
    )
    async def test_empty_arguments_become_an_empty_object(
        self, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
    ) -> None:
        assert await self._call(monkeypatch, finish_reason="tool_calls", **options) == [("list_files", "{}")]

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "options",
        [{"stream": False}, {"stream": True}, {"stream": True, "stream_partial_tool_calls": True}],
    )
    async def test_cut_off_arguments_are_not_filled_in(
        self, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
    ) -> None:
        with pytest.raises(ChatModelError):
            await self._call(monkeypatch, finish_reason="length", **options)
