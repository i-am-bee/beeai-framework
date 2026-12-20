# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import pytest_asyncio

from beeai_framework.adapters.litellm.chat import litellm
from beeai_framework.adapters.openai import OpenAIChatModel
from beeai_framework.backend import ChatModelParameters, UserMessage
from beeai_framework.backend.types import ChatModelInput
from beeai_framework.tools import tool

GATEWAY_URL = "https://gateway.example.com/v1"


def _tool() -> Any:
    @tool
    def get_weather(city: str) -> str:
        """Get the weather in a city."""
        return "sunny"

    return get_weather


def _request(model: OpenAIChatModel, **kwargs: Any) -> dict[str, Any]:
    return model._transform_input(ChatModelInput(messages=[UserMessage("Hello")], **kwargs))


class FakeOpenAI:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.urls: list[str] = []

    async def respond(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        self.urls.append(str(request.url))
        if request.url.path.endswith("/responses"):
            return httpx.Response(
                200,
                request=request,
                json={
                    "id": "resp-test",
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": body["model"],
                    "output": [
                        {
                            "id": "msg-test",
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Hello", "annotations": []}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 4,
                        "total_tokens": 14,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            )
        forced_tool = body.get("tool_choice") not in (None, "none", "auto")
        message = (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-test",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                    }
                ],
            }
            if forced_tool
            else {"role": "assistant", "content": "Hello"}
        )
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if forced_tool else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            },
        )


@pytest_asyncio.fixture
async def openai_http(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeOpenAI]:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    fake = FakeOpenAI()
    previous_client = litellm.aclient_session
    litellm.in_memory_llm_clients_cache.flush_cache()
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.respond)) as client:
        responses_client = AsyncHTTPHandler()
        await responses_client.close()
        responses_client.client = client
        monkeypatch.setattr(
            "litellm.llms.custom_httpx.llm_http_handler.get_async_httpx_client",
            lambda *args, **kwargs: responses_client,
        )
        litellm.aclient_session = client
        yield fake
    litellm.aclient_session = previous_client
    litellm.in_memory_llm_clients_cache.flush_cache()
    await GLOBAL_LOGGING_WORKER.stop()


class TestOpenAIChatModel:
    @pytest.fixture(autouse=True)
    def _no_custom_endpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
            monkeypatch.delenv(name, raising=False)

    @pytest.mark.unit
    def test_default_model_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_CHAT_MODEL", raising=False)

        assert OpenAIChatModel(api_key="test").model_id == "gpt-6-luna"

    @pytest.mark.unit
    def test_model_id_from_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_CHAT_MODEL", "custom-model")

        assert OpenAIChatModel(api_key="test").model_id == "custom-model"

    @pytest.mark.unit
    def test_tools_disable_reasoning_on_custom_base_url(self) -> None:
        params = _request(OpenAIChatModel("gpt-6-luna", api_key="test", base_url=GATEWAY_URL), tools=[_tool()])

        assert params["reasoning_effort"] == "none"

    @pytest.mark.unit
    def test_request_without_tools_does_not_set_reasoning_effort(self) -> None:
        params = _request(OpenAIChatModel("gpt-6-luna", api_key="test", base_url=GATEWAY_URL))

        assert "reasoning_effort" not in params

    @pytest.mark.unit
    def test_explicit_reasoning_effort_from_settings_wins(self) -> None:
        model = OpenAIChatModel(
            "gpt-6-luna", api_key="test", base_url=GATEWAY_URL, settings={"reasoning_effort": "high"}
        )

        assert _request(model, tools=[_tool()])["reasoning_effort"] == "high"

    @pytest.mark.unit
    def test_explicit_reasoning_effort_from_parameters_wins(self) -> None:
        model = OpenAIChatModel(
            "gpt-6-luna",
            api_key="test",
            base_url=GATEWAY_URL,
            parameters=ChatModelParameters(reasoning_effort="low"),
        )

        assert _request(model, tools=[_tool()])["reasoning_effort"] == "low"

    @pytest.mark.unit
    def test_explicit_reasoning_effort_from_run_input_wins(self) -> None:
        model = OpenAIChatModel("gpt-6-luna", api_key="test", base_url=GATEWAY_URL)

        assert _request(model, tools=[_tool()], reasoning_effort="medium")["reasoning_effort"] == "medium"

    @pytest.mark.unit
    def test_other_model_with_tools_does_not_set_reasoning_effort(self) -> None:
        params = _request(OpenAIChatModel("custom-model", api_key="test", base_url=GATEWAY_URL), tools=[_tool()])

        assert "reasoning_effort" not in params

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_choice", "expected"),
        [
            ("required", "required"),
            ("single", {"type": "function", "function": {"name": "get_weather"}}),
            ("none", "none"),
        ],
    )
    async def test_tool_choice_reaches_http_body(
        self, openai_http: FakeOpenAI, tool_choice: str, expected: object
    ) -> None:
        weather = _tool()
        choice: Any = weather if tool_choice == "single" else tool_choice

        output = await OpenAIChatModel(
            "gpt-6-luna",
            api_key="test",
            base_url=GATEWAY_URL,
            tool_choice_support={"required", "single", "none", "auto"},
        ).run(
            [UserMessage("Hello")],
            tools=[weather],
            tool_choice=choice,
        )

        body = openai_http.bodies[-1]
        assert body["tools"]
        assert body["tool_choice"] == expected
        assert body["reasoning_effort"] == "none"
        assert output.cost.total_cost_usd > 0

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_http_body_without_tools_omits_sampling_and_effort(self, openai_http: FakeOpenAI) -> None:
        await OpenAIChatModel("gpt-6-luna", api_key="test").run([UserMessage("Hello")], stop_sequences=["stop"])

        body = openai_http.bodies[-1]
        assert "reasoning_effort" not in body
        assert "temperature" not in body
        assert "stop" not in body

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_explicit_sampling_with_tools_reaches_http_body(self, openai_http: FakeOpenAI) -> None:
        await OpenAIChatModel("gpt-6-luna", api_key="test", base_url=GATEWAY_URL).run(
            [UserMessage("Hello")], tools=[_tool()], temperature=0.3, top_p=0.8
        )

        body = openai_http.bodies[-1]
        assert body["reasoning_effort"] == "none"
        assert body["temperature"] == 0.3
        assert body["top_p"] == 0.8

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_tools_keep_reasoning_on_the_openai_endpoint(self, openai_http: FakeOpenAI) -> None:
        output = await OpenAIChatModel("gpt-6-luna", api_key="test").run(
            [UserMessage("Hello")], tools=[_tool()], tool_choice="auto"
        )

        body = openai_http.bodies[-1]
        assert openai_http.urls[-1] == "https://api.openai.com/v1/responses"
        assert body["tools"]
        assert "reasoning" not in body
        assert "temperature" not in body
        assert output.cost.total_cost_usd > 0
