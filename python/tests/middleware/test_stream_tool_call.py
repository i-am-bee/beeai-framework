# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gc
import json
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from pydantic import BaseModel

from beeai_framework.backend import (
    AssistantMessage,
    ChatModel,
    ChatModelOutput,
    MessageTextContent,
    MessageToolCallContent,
    UserMessage,
)
from beeai_framework.backend.types import ChatModelInput
from beeai_framework.context import Run, RunContext
from beeai_framework.emitter import Emitter
from beeai_framework.middleware.stream_tool_call import (
    StreamToolCallMiddleware,
    StreamToolCallMiddlewareUpdateEvent,
)
from beeai_framework.tools import StringToolOutput, Tool
from beeai_framework.tools.types import ToolRunOptions
from beeai_framework.utils.strings import to_safe_word

# ---------------------------------------------------------------------------
# Minimal tool fixture
# ---------------------------------------------------------------------------


class SearchInput(BaseModel):
    query: str


class FakeSearchTool(Tool[SearchInput, ToolRunOptions, StringToolOutput]):
    name = "FakeSearchTool"
    description = "Fake tool used in tests."
    input_schema = SearchInput

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(
            namespace=["tool", "custom", to_safe_word(self.name)],
            creator=self,
        )

    async def _run(self, input: SearchInput, options: ToolRunOptions | None, context: RunContext) -> StringToolOutput:
        return StringToolOutput(result=input.query)


# ---------------------------------------------------------------------------
# Init & state
# ---------------------------------------------------------------------------


class TestStreamToolCallMiddlewareInit:
    def test_initial_buffers_are_empty(self) -> None:
        tool = FakeSearchTool()
        m = StreamToolCallMiddleware(tool, key="query")
        assert m._buffers == {}
        assert m._delta == ""

    def test_cleanups_list_starts_empty(self) -> None:
        tool = FakeSearchTool()
        m = StreamToolCallMiddleware(tool, key="query")
        assert m._cleanups == []

    def test_match_nested_default_is_false(self) -> None:
        tool = FakeSearchTool()
        m = StreamToolCallMiddleware(tool, key="query")
        assert m._match_nested is False

    def test_force_streaming_default_is_false(self) -> None:
        tool = FakeSearchTool()
        m = StreamToolCallMiddleware(tool, key="query")
        assert m._force_streaming is False

    def test_custom_flags_stored(self) -> None:
        tool = FakeSearchTool()
        m = StreamToolCallMiddleware(tool, key="query", match_nested=True, force_streaming=True)
        assert m._match_nested is True
        assert m._force_streaming is True


# ---------------------------------------------------------------------------
# unbind
# ---------------------------------------------------------------------------


class TestUnbind:
    def test_unbind_drains_cleanups(self) -> None:
        tool = FakeSearchTool()
        m = StreamToolCallMiddleware(tool, key="query")

        called: list[str] = []
        m._cleanups.append(lambda: called.append("a"))
        m._cleanups.append(lambda: called.append("b"))

        m.unbind()

        assert called == ["a", "b"]
        assert m._cleanups == []

    def test_unbind_is_idempotent(self) -> None:
        tool = FakeSearchTool()
        m = StreamToolCallMiddleware(tool, key="query")
        m.unbind()
        m.unbind()  # Should not raise


@pytest.mark.unit
class TestDestroy:
    def test_destroy_unbinds_and_releases_the_emitter(self) -> None:
        m = StreamToolCallMiddleware(FakeSearchTool(), key="query")
        called: list[str] = []
        m._cleanups.append(lambda: called.append("unbound"))
        gc.collect()  # a collected emitter leaves the root, so collect leftovers before counting
        root_children = len(Emitter.root()._cleanups)
        m.emitter.on("update", lambda data, meta: None)
        assert len(Emitter.root()._cleanups) == root_children + 1

        m.destroy()

        assert called == ["unbound"]
        assert len(Emitter.root()._cleanups) == root_children

    def test_destroy_does_not_create_an_unused_emitter(self) -> None:
        m = StreamToolCallMiddleware(FakeSearchTool(), key="query")
        gc.collect()
        root_children = len(Emitter.root()._cleanups)

        m.destroy()

        assert "emitter" not in vars(m)
        assert len(Emitter.root()._cleanups) == root_children


# ---------------------------------------------------------------------------
# _process — matching and non-matching tool names
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.unit
async def test_process_emits_update_for_matching_tool() -> None:
    tool = FakeSearchTool()
    m = StreamToolCallMiddleware(tool, key="query")

    received: list[StreamToolCallMiddlewareUpdateEvent] = []

    @m.emitter.on("update")
    def capture(event: StreamToolCallMiddlewareUpdateEvent, meta: Any) -> None:
        received.append(event)

    await m._process(tool.name, {"query": "hello world"})

    assert len(received) == 1
    assert received[0].output == "hello world"
    assert received[0].delta == "hello world"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_process_does_not_emit_for_wrong_tool_name() -> None:
    tool = FakeSearchTool()
    m = StreamToolCallMiddleware(tool, key="query")

    received: list[Any] = []

    @m.emitter.on("update")
    def capture(event: Any, meta: Any) -> None:
        received.append(event)

    await m._process("OtherTool", {"query": "hello"})

    assert len(received) == 0


@pytest.mark.asyncio
@pytest.mark.unit
async def test_process_delta_tracks_incremental_output() -> None:
    tool = FakeSearchTool()
    m = StreamToolCallMiddleware(tool, key="query")

    events: list[StreamToolCallMiddlewareUpdateEvent] = []

    @m.emitter.on("update")
    def capture(event: StreamToolCallMiddlewareUpdateEvent, meta: Any) -> None:
        events.append(event)

    await m._process(tool.name, {"query": "hello"})
    await m._process(tool.name, {"query": "hello world"})

    assert len(events) == 2
    assert events[0].delta == "hello"
    assert events[1].delta == " world"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_process_skips_emit_when_delta_is_empty() -> None:
    tool = FakeSearchTool()
    m = StreamToolCallMiddleware(tool, key="query")

    events: list[Any] = []

    @m.emitter.on("update")
    def capture(event: Any, meta: Any) -> None:
        events.append(event)

    await m._process(tool.name, {"query": "hello"})
    await m._process(tool.name, {"query": "hello"})  # same content, delta == ""

    assert len(events) == 1


# ---------------------------------------------------------------------------
# Binding — runs sharing one ChatModel
# ---------------------------------------------------------------------------


class _StreamingSearchModel(ChatModel):
    """Streams a FakeSearchTool call whose query is the text of the last user message."""

    model_id = "streaming_search_model"
    # pyrefly: ignore [bad-override]
    provider_id = "ollama"

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        raise NotImplementedError

    async def _create_stream(self, input: ChatModelInput, run: RunContext) -> AsyncGenerator[ChatModelOutput]:
        query = input.messages[-1].text
        args = json.dumps({"query": query})
        for start in range(0, len(args), 3):
            await asyncio.sleep(0)  # let the other run stream in between
            chunk = MessageToolCallContent(id=f"call_{query}", tool_name="FakeSearchTool", args=args[start : start + 3])
            yield ChatModelOutput(output=[AssistantMessage(chunk)])


@pytest.mark.asyncio
@pytest.mark.unit
async def test_concurrent_runs_of_a_shared_model_do_not_mix_streams() -> None:
    model = _StreamingSearchModel()
    tool = FakeSearchTool()

    async def stream(query: str) -> str:
        middleware = StreamToolCallMiddleware(tool, key="query")
        deltas: list[str] = []
        middleware.emitter.on("update", lambda data, _: deltas.append(data.delta))
        try:
            await model.run([UserMessage(query)], tools=[tool], stream=True).middleware(middleware)
        finally:
            middleware.destroy()
        return "".join(deltas)

    first, second = await asyncio.gather(stream("first question"), stream("second question"))

    assert first == "first question"
    assert second == "second question"


# ---------------------------------------------------------------------------
# Multi-step nested runs & native vs. text-fallback dispatch
# ---------------------------------------------------------------------------


class _SequentialToolModel(ChatModel):
    """Plays back a scripted list of non-streaming responses or streaming chunk sequences."""

    model_id = "sequential_tool_model"
    # pyrefly: ignore [bad-override]
    provider_id = "ollama"

    def __init__(
        self,
        responses: list[ChatModelOutput] | None = None,
        stream_chunks: list[list[ChatModelOutput]] | None = None,
    ) -> None:
        super().__init__()
        self._responses = list(responses or [])
        self._stream_chunks = list(stream_chunks or [])

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        return self._responses.pop(0)

    async def _create_stream(self, input: ChatModelInput, run: RunContext) -> AsyncGenerator[ChatModelOutput]:
        for chunk in self._stream_chunks.pop(0):
            yield chunk


class _MultiStepRunner:
    """Minimal RunInstance that invokes a ChatModel multiple times within one run."""

    def __init__(self, model: ChatModel) -> None:
        self._model = model
        self.emitter = Emitter.root().child(namespace=["agent", "multi_step_test"], creator=self)

    def run(self, steps: int, *, stream: bool) -> Run[None]:
        async def handler(context: RunContext) -> None:
            for index in range(steps):
                await self._model.run([UserMessage(f"step {index}")], stream=stream)

        return RunContext.enter(self, handler, run_params={})


@pytest.mark.asyncio
@pytest.mark.unit
async def test_match_nested_resets_state_across_non_streaming_calls() -> None:
    tool = FakeSearchTool()
    model = _SequentialToolModel(
        responses=[
            ChatModelOutput(
                output=[AssistantMessage(MessageToolCallContent(id="c1", tool_name="OtherTool", args="{}"))]
            ),
            ChatModelOutput(
                output=[
                    AssistantMessage(
                        MessageToolCallContent(id="c2", tool_name=tool.name, args='{"query": "final answer"}')
                    )
                ]
            ),
        ]
    )
    runner = _MultiStepRunner(model)
    middleware = StreamToolCallMiddleware(tool, key="query", match_nested=True)
    deltas: list[str] = []
    middleware.emitter.on("update", lambda data, _: deltas.append(data.delta))
    try:
        await runner.run(steps=2, stream=False).middleware(middleware)
    finally:
        middleware.destroy()
        runner.emitter.destroy()

    assert deltas == ["final answer"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_match_nested_resets_state_across_streaming_calls() -> None:
    tool = FakeSearchTool()

    def make_chunks(call_id: str, query: str) -> list[ChatModelOutput]:
        args = json.dumps({"query": query})
        return [
            ChatModelOutput(
                output=[AssistantMessage(MessageToolCallContent(id=call_id, tool_name=tool.name, args=args[i : i + 4]))]
            )
            for i in range(0, len(args), 4)
        ]

    model = _SequentialToolModel(
        stream_chunks=[
            make_chunks("c1", "first much longer query"),
            make_chunks("c2", "second query"),
        ]
    )
    runner = _MultiStepRunner(model)
    middleware = StreamToolCallMiddleware(tool, key="query", match_nested=True)
    events: list[StreamToolCallMiddlewareUpdateEvent] = []
    middleware.emitter.on("update", lambda data, _: events.append(data))
    try:
        await runner.run(steps=2, stream=True).middleware(middleware)
    finally:
        middleware.destroy()
        runner.emitter.destroy()

    assert "".join(event.delta for event in events) == "first much longer querysecond query"
    assert events[-1].output == "second query"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_native_tool_calls_skip_text_json_fallback() -> None:
    tool = FakeSearchTool()
    middleware = StreamToolCallMiddleware(tool, key="query")
    events: list[StreamToolCallMiddlewareUpdateEvent] = []
    middleware.emitter.on("update", lambda data, _: events.append(data))
    try:
        # Native tool call is present (for OtherTool), so JSON-like assistant text must not be parsed as a tool call.
        await middleware.add(
            ChatModelOutput(
                output=[
                    AssistantMessage(
                        [
                            MessageTextContent(text='{"name": "FakeSearchTool", "parameters": {"query": "from_text"}}'),
                            MessageToolCallContent(id="c1", tool_name="OtherTool", args="{}"),
                        ]
                    )
                ]
            )
        )
        assert events == []

        # When no native tool calls are present, text-JSON fallback still works.
        middleware._reset()
        await middleware.add(
            ChatModelOutput(
                output=[AssistantMessage('{"name": "FakeSearchTool", "parameters": {"query": "fallback_query"}}')]
            )
        )
    finally:
        middleware.destroy()

    assert [event.output for event in events] == ["fallback_query"]


# ---------------------------------------------------------------------------
# Values that are not text
# ---------------------------------------------------------------------------


class _Point(BaseModel):
    x: int


class _ValueInput(BaseModel):
    query: int | bool | list[str] | _Point | None


class _ValueTool(FakeSearchTool):
    # pyrefly: ignore [bad-override]
    input_schema = _ValueInput


_NON_TEXT_VALUES = [
    pytest.param("123", id="number"),
    pytest.param("0", id="zero"),
    pytest.param("false", id="boolean"),
    pytest.param('["a","b"]', id="list"),
    pytest.param("[]", id="empty-list"),
    pytest.param('{"x":1}', id="object"),
]


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("as_text", [False, True], ids=["tool-call", "text"])
@pytest.mark.parametrize("value", _NON_TEXT_VALUES)
async def test_non_text_value_is_emitted_once_as_json(value: str, as_text: bool) -> None:
    tool = _ValueTool()
    args = f'{{"query": {value}}}'
    text = f'{{"name": "{tool.name}", "parameters": {args}}}' if as_text else args
    model = _SequentialToolModel(
        stream_chunks=[
            [
                ChatModelOutput(
                    output=[
                        AssistantMessage(
                            char if as_text else MessageToolCallContent(id="c1", tool_name=tool.name, args=char)
                        )
                    ]
                )
                for char in text
            ]
        ]
    )
    middleware = StreamToolCallMiddleware(tool, key="query")
    events: list[StreamToolCallMiddlewareUpdateEvent] = []
    middleware.emitter.on("update", lambda data, _: events.append(data))
    try:
        await model.run([UserMessage("hi")], stream=True).middleware(middleware)
    finally:
        middleware.destroy()

    assert [(event.delta, event.output) for event in events] == [(value, value)]


# ---------------------------------------------------------------------------
# Several calls of the target tool in one response
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
async def test_parallel_calls_of_the_target_tool_do_not_share_state(stream: bool) -> None:
    tool = FakeSearchTool()
    queries = ["find flights to Prague", "book a hotel"]

    def call(call_id: str, args: str) -> MessageToolCallContent:
        return MessageToolCallContent(id=call_id, tool_name=tool.name, args=args)

    calls = [(f"c{index}", json.dumps({"query": query})) for index, query in enumerate(queries)]
    model = _SequentialToolModel(
        responses=[ChatModelOutput(output=[AssistantMessage([call(call_id, args) for call_id, args in calls])])],
        stream_chunks=[
            [
                ChatModelOutput(output=[AssistantMessage(call(call_id, args[i : i + 4]))])
                for call_id, args in calls
                for i in range(0, len(args), 4)
            ]
        ],
    )
    middleware = StreamToolCallMiddleware(tool, key="query")
    events: list[StreamToolCallMiddlewareUpdateEvent] = []
    middleware.emitter.on("update", lambda data, _: events.append(data))
    try:
        await model.run([UserMessage("hi")], stream=stream).middleware(middleware)
    finally:
        middleware.destroy()

    assert "".join(event.delta for event in events) == "".join(queries)
    assert [event.output for event in events if event.output in queries] == queries
