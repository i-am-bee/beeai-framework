# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import pytest_asyncio
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

from beeai_framework.adapters.deepseek import DeepseekChatModel
from beeai_framework.backend.chat import ChatModelParameters
from beeai_framework.backend.message import AssistantMessage, MessageToolResultContent, ToolMessage, UserMessage
from beeai_framework.tools import tool

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

TOOL_CALL = {
    "role": "assistant",
    "content": None,
    "reasoning_content": "I should look up the weather.",
    "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    ],
}
ANSWER = {"role": "assistant", "content": "It is sunny.", "reasoning_content": "The tool said sunny."}


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return "sunny"


class FakeDeepSeek:
    def __init__(self) -> None:
        self.replies: list[dict[str, Any]] = []
        self.bodies: list[dict[str, Any]] = []

    async def respond(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content)
        self.bodies.append(body)
        message = self.replies.pop(0)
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
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )


@pytest_asyncio.fixture
async def deepseek(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeDeepSeek]:
    for name in ("DEEPSEEK_CHAT_MODEL", "DEEPSEEK_API_BASE", "DEEPSEEK_API_HEADERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    fake = FakeDeepSeek()

    # Keep the real LiteLLM and OpenAI SDK serialization; replace only HTTP I/O.
    async def send(client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        return await fake.respond(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    yield fake
    await GLOBAL_LOGGING_WORKER.stop()


async def test_default_model_is_current(deepseek: FakeDeepSeek) -> None:
    deepseek.replies = [ANSWER]

    await DeepseekChatModel().run([UserMessage("Hello")])

    assert deepseek.bodies[0]["model"] == "deepseek-flash"


async def test_tool_loop_sends_reasoning_content_back(deepseek: FakeDeepSeek) -> None:
    deepseek.replies = [TOOL_CALL, ANSWER]
    model = DeepseekChatModel("deepseek-flash")
    messages: list[Any] = [UserMessage("What is the weather in Paris?")]

    first = await model.run(messages, tools=[get_weather])
    messages.extend(first.output)
    call = first.get_tool_calls()[0]
    messages.append(
        ToolMessage(MessageToolResultContent(result="sunny", tool_name=call.tool_name, tool_call_id=call.id))
    )
    second = await model.run(messages, tools=[get_weather])

    assert second.get_text_content() == "It is sunny."
    assistant = [m for m in deepseek.bodies[1]["messages"] if m["role"] == "assistant"]
    assert len(assistant) == 1
    assert assistant[0]["reasoning_content"] == "I should look up the weather."
    assert assistant[0]["tool_calls"][0]["id"] == "call_1"


async def test_assistant_message_without_reasoning_gets_empty_reasoning_content(deepseek: FakeDeepSeek) -> None:
    deepseek.replies = [ANSWER]

    await DeepseekChatModel("deepseek-flash").run(
        [UserMessage("Hi"), AssistantMessage("Hello!"), UserMessage("Weather in Paris?")], tools=[get_weather]
    )

    assistant = [m for m in deepseek.bodies[0]["messages"] if m["role"] == "assistant"]
    assert assistant[0]["reasoning_content"] == ""


@pytest.mark.parametrize("tool_choice", ["required", "single"])
async def test_forced_tool_choice_disables_thinking(deepseek: FakeDeepSeek, tool_choice: str) -> None:
    deepseek.replies = [TOOL_CALL]

    await DeepseekChatModel("deepseek-flash").run(
        [UserMessage("Weather in Paris?")],
        tools=[get_weather],
        tool_choice=get_weather if tool_choice == "single" else "required",
    )

    body = deepseek.bodies[0]
    assert body["tool_choice"] == (
        {"type": "function", "function": {"name": "get_weather"}} if tool_choice == "single" else "required"
    )
    assert body["thinking"] == {"type": "disabled"}


async def test_auto_tool_choice_keeps_default_thinking(deepseek: FakeDeepSeek) -> None:
    deepseek.replies = [ANSWER]

    await DeepseekChatModel("deepseek-flash").run([UserMessage("Hi")], tools=[get_weather], tool_choice="auto")

    assert "thinking" not in deepseek.bodies[0]


async def test_forced_tool_choice_keeps_explicit_reasoning_effort(deepseek: FakeDeepSeek) -> None:
    deepseek.replies = [TOOL_CALL]
    model = DeepseekChatModel("deepseek-flash", parameters=ChatModelParameters(reasoning_effort="high"))

    await model.run([UserMessage("Weather in Paris?")], tools=[get_weather], tool_choice="required")

    assert deepseek.bodies[0]["thinking"] == {"type": "enabled"}
