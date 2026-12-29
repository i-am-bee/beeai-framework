# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import pytest_asyncio
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

from beeai_framework.adapters.anthropic import AnthropicChatModel
from beeai_framework.backend.message import AnyMessage, MessageToolResultContent, ToolMessage, UserMessage
from beeai_framework.tools import tool

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

# A Claude tool turn with two thinking blocks (reasoning, then a progress update) before the tool call
THINKING = {"type": "thinking", "thinking": "", "signature": "sig-reasoning"}
PROGRESS = {"type": "thinking", "thinking": "", "signature": "sig-progress"}
REDACTED = {"type": "redacted_thinking", "data": "encrypted-thinking"}
TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
ANSWER = [{"type": "text", "text": "It is sunny."}]


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return "sunny"


def _sse(content: list[dict[str, Any]], stop_reason: str) -> bytes:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-6",
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    events: list[dict[str, Any]] = [{"type": "message_start", "message": message}]
    for index, block in enumerate(content):
        if block["type"] == "thinking":
            start = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [{"type": "signature_delta", "signature": block["signature"]}]
        elif block["type"] == "tool_use":
            start = {**block, "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        elif block["type"] == "text":
            start = {"type": "text", "text": ""}
            deltas = [{"type": "text_delta", "text": block["text"]}]
        else:  # redacted_thinking arrives whole
            start, deltas = block, []
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events.extend({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas)
        events.append({"type": "content_block_stop", "index": index})
    events.append({"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 1}})
    events.append({"type": "message_stop"})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class FakeAnthropic:
    def __init__(self) -> None:
        self.replies: list[list[dict[str, Any]]] = []
        self.bodies: list[dict[str, Any]] = []

    async def respond(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/messages")
        body = json.loads(request.content)
        self.bodies.append(body)
        content = self.replies.pop(0)
        stop_reason = "tool_use" if any(block["type"] == "tool_use" for block in content) else "end_turn"
        if body.get("stream"):
            return httpx.Response(
                200, request=request, headers={"content-type": "text/event-stream"}, content=_sse(content, stop_reason)
            )
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": content,
                "stop_reason": stop_reason,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )


@pytest_asyncio.fixture
async def anthropic(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeAnthropic]:
    for name in ("ANTHROPIC_CHAT_MODEL", "ANTHROPIC_API_BASE", "ANTHROPIC_API_HEADERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    fake = FakeAnthropic()

    # Keep the real LiteLLM serialization and stream parsing; replace only HTTP I/O.
    async def send(client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        return await fake.respond(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    yield fake
    await GLOBAL_LOGGING_WORKER.stop()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "thinking_blocks",
    [[THINKING, PROGRESS], [THINKING, REDACTED]],
    ids=["two-thinking-blocks", "thinking-and-redacted"],
)
async def test_tool_loop_sends_every_thinking_block_back(
    anthropic: FakeAnthropic, thinking_blocks: list[dict[str, Any]], stream: bool
) -> None:
    anthropic.replies = [[*thinking_blocks, TOOL_USE], ANSWER]
    model = AnthropicChatModel("claude-sonnet-5-6")
    messages: list[AnyMessage] = [UserMessage("What is the weather in Paris?")]

    response = await model.run(messages, tools=[get_weather], stream=stream)
    messages.extend(response.output)
    for call in response.get_tool_calls():
        messages.append(
            ToolMessage(MessageToolResultContent(result="sunny", tool_name=call.tool_name, tool_call_id=call.id))
        )
    await model.run(messages, tools=[get_weather], stream=stream)

    assistant = anthropic.bodies[1]["messages"][1]
    assert assistant["role"] == "assistant"
    sent_thinking = [block for block in assistant["content"] if block["type"] in ("thinking", "redacted_thinking")]
    assert sent_thinking == thinking_blocks
