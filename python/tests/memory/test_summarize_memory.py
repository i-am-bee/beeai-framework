# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import AsyncGenerator

import pytest

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import (
    AssistantMessage,
    ChatModel,
    ChatModelOutput,
    ChatModelParameters,
    MessageToolCallContent,
    MessageToolResultContent,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.types import ChatModelInput
from beeai_framework.context import RunContext
from beeai_framework.errors import FrameworkError
from beeai_framework.memory.summarize_memory import SummarizeMemory
from tests.agents._scripted import ScriptedChatModel, weather_tool


class _StubSummaryModel(ChatModel):
    """Minimal ChatModel that returns a fixed summary and records the prompts it received."""

    def __init__(self, summary: str = "SUMMARY", parameters: ChatModelParameters | None = None) -> None:
        if parameters is None:
            super().__init__()
        else:
            super().__init__(parameters=parameters)
        self._summary = summary
        self.prompts: list[str] = []

    @property
    def model_id(self) -> str:
        return "stub-summary"

    @property
    def provider_id(self) -> ProviderName:
        return "ollama"

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        self.prompts.append(input.messages[-1].text)
        return ChatModelOutput(output=[AssistantMessage(self._summary)])

    async def _create_stream(self, input: ChatModelInput, run: RunContext) -> AsyncGenerator[ChatModelOutput]:
        yield await self._create(input, run)


class _StreamingSummaryModel(_StubSummaryModel):
    """Streams the summary token by token, as providers do with stream=True."""

    async def _create_stream(self, input: ChatModelInput, run: RunContext) -> AsyncGenerator[ChatModelOutput]:
        for token in ["The ", "user ", "said ", "hello."]:
            yield ChatModelOutput(output=[AssistantMessage(token, id="summary")])


class _PausingSummaryModel(_StubSummaryModel):
    """Echo the whole prompt so a missing message cannot be due to summarization."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        prompt = input.messages[-1].text
        self.prompts.append(prompt)
        if "slow-note" in prompt:
            self.started.set()
            await self.release.wait()
        return ChatModelOutput(output=[AssistantMessage(prompt)])


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("operation", ["add", "reset", "delete"])
async def test_pending_summary_respects_intervening_changes(batch: bool, operation: str) -> None:
    model = _PausingSummaryModel()
    memory = SummarizeMemory(model)
    if operation == "delete":
        await memory.add(UserMessage("old-note"))

    slow = UserMessage("slow-note")
    write = memory.add_many(iter([slow, UserMessage("batch-note")])) if batch else memory.add(slow)
    pending = asyncio.create_task(write)
    try:
        await asyncio.wait_for(model.started.wait(), timeout=5)
        if operation == "reset":
            memory.reset()
        elif operation == "delete":
            assert await memory.delete(memory.messages[0])
        await asyncio.wait_for(memory.add(UserMessage("fast-note")), timeout=5)
        assert "fast-note" in memory.messages[0].text
    finally:
        model.release.set()
        await pending

    assert len(memory.messages) == 1
    summary = memory.messages[0].text
    await memory.add(UserMessage("next-note"))
    assert "next-note" in model.prompts[-1]
    for text in (summary, model.prompts[-1]):
        assert "fast-note" in text
        assert "old-note" not in text
        # Only reset drops the pending write. Deleting another message must not lose it.
        assert ("slow-note" in text) == (operation != "reset")
        assert ("batch-note" in text) == (operation != "reset" and batch)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_sequential_writes_summarize_once_per_write() -> None:
    model = _StubSummaryModel()
    memory = SummarizeMemory(model)
    template = (
        "Summarize the following conversation. Be concise but include all key information.\n\n"
        "Previous messages:\n{}\n\nSummary:"
    )

    await memory.add(UserMessage("one"))
    assert memory.messages[0].text == "SUMMARY"
    await memory.add_many([UserMessage("two"), AssistantMessage("three")])

    assert memory.messages[0].text == "SUMMARY"
    assert model.prompts == [
        template.format("user: one"),
        template.format("system: SUMMARY\nuser: two\nassistant: three"),
    ]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streamed_summary_keeps_every_chunk() -> None:
    memory = SummarizeMemory(_StreamingSummaryModel(parameters=ChatModelParameters(stream=True)))

    await memory.add(UserMessage("hello"))

    assert memory.messages[0].text == "The user said hello."


@pytest.mark.asyncio
@pytest.mark.unit
async def test_add_replaces_messages_with_summary() -> None:
    memory = SummarizeMemory(_StubSummaryModel("the summary"))

    await memory.add(UserMessage("hello"))

    assert len(memory.messages) == 1
    assert isinstance(memory.messages[0], SystemMessage)
    assert memory.messages[0].text == "the summary"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_summary_prompt_includes_prior_messages() -> None:
    model = _StubSummaryModel()
    memory = SummarizeMemory(model)

    await memory.add(UserMessage("first message"))
    await memory.add(UserMessage("second message"))

    # The second summarization must see both the prior summary and the new message.
    last_prompt = model.prompts[-1]
    assert "SUMMARY" in last_prompt
    assert "second message" in last_prompt


@pytest.mark.asyncio
@pytest.mark.unit
async def test_summary_prompt_includes_tool_calls_and_results() -> None:
    model = _StubSummaryModel()
    memory = SummarizeMemory(model)

    await memory.add_many(
        [
            UserMessage("What's the weather in Prague?"),
            AssistantMessage(MessageToolCallContent(id="c1", tool_name="weather", args='{"city": "Prague"}')),
            ToolMessage(MessageToolResultContent(tool_call_id="c1", tool_name="weather", result="18C and raining")),
            AssistantMessage(
                MessageToolCallContent(id="c2", tool_name="final_answer", args='{"response": "It is 18C in Prague."}')
            ),
            ToolMessage(MessageToolResultContent(tool_call_id="c2", tool_name="final_answer", result={"ok": True})),
        ]
    )

    prompt = model.prompts[-1]
    assert 'weather({"city": "Prague"})' in prompt
    assert "18C and raining" in prompt
    assert "It is 18C in Prague." in prompt
    assert '{"ok": true}' in prompt


@pytest.mark.asyncio
@pytest.mark.unit
async def test_requirement_agent_answer_reaches_the_summary() -> None:
    agent_llm = ScriptedChatModel(
        [
            [AssistantMessage(MessageToolCallContent(id="c1", tool_name="weather_tool", args='{"city": "Prague"}'))],
            [
                AssistantMessage(
                    MessageToolCallContent(
                        id="c2", tool_name="final_answer", args='{"response": "It is 18C and raining in Prague."}'
                    )
                )
            ],
        ]
    )
    summarizer = _StubSummaryModel()
    agent = RequirementAgent(llm=agent_llm, tools=[weather_tool], memory=SummarizeMemory(summarizer))

    await agent.run("What's the weather in Prague?")

    assert "It is 18C and raining in Prague." in summarizer.prompts[-1]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_add_many_summarizes_into_single_message() -> None:
    model = _StubSummaryModel()
    memory = SummarizeMemory(model)

    await memory.add_many([UserMessage("alpha"), UserMessage("beta")])

    assert len(memory.messages) == 1
    assert isinstance(memory.messages[0], SystemMessage)
    assert "alpha" in model.prompts[-1]
    assert "beta" in model.prompts[-1]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_delete_and_reset() -> None:
    memory = SummarizeMemory(_StubSummaryModel())
    await memory.add(UserMessage("hello"))

    summary_message = memory.messages[0]
    assert await memory.delete(summary_message) is True
    assert await memory.delete(summary_message) is False

    await memory.add(UserMessage("again"))
    memory.reset()
    assert memory.messages == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_clone_is_independent() -> None:
    memory = SummarizeMemory(_StubSummaryModel())
    await memory.add(UserMessage("hello"))

    clone = await memory.clone()
    clone.reset()

    assert len(memory.messages) == 1
    assert clone.messages == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_empty_batch_preserves_memory_without_resummarizing() -> None:
    model = _StubSummaryModel()
    memory = SummarizeMemory(model)

    await memory.add_many([])
    assert memory.is_empty()

    await memory.add(UserMessage("hello"))
    previous = memory.messages[0]
    await memory.add_many(iter(()))

    assert memory.messages == [previous]
    assert memory.messages[0] is previous
    assert len(model.prompts) == 1


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("failure", ["cancel", "error"])
@pytest.mark.parametrize("intervening", ["none", "reset", "replace"])
async def test_failed_replace_respects_newer_reset_or_replace(failure: str, intervening: str) -> None:
    class FailingModel(_PausingSummaryModel):
        async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
            result = await super()._create(input, run)
            if "slow-note" in input.messages[-1].text:
                raise ValueError("summary failed")
            return result

    model = FailingModel()
    memory = SummarizeMemory(model)
    await memory.add(UserMessage("original"))
    original = memory.messages.copy()
    pending = asyncio.create_task(memory.replace([UserMessage("slow-note")]))
    try:
        await asyncio.wait_for(model.started.wait(), timeout=5)
        if intervening == "reset":
            memory.reset()
        elif intervening == "replace":
            await memory.replace([UserMessage("newer")])
        expected = original if intervening == "none" else memory.messages.copy()
        if failure == "cancel":
            pending.cancel()
        else:
            model.release.set()
        with pytest.raises(asyncio.CancelledError if failure == "cancel" else FrameworkError):
            await pending
        assert memory.messages == expected
    finally:
        model.release.set()
        if not pending.done():
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("first_cancelled", [False, True])
async def test_overlapping_failed_replacements_restore_original(first_cancelled: bool) -> None:
    model = _PausingSummaryModel()
    memory = SummarizeMemory(model)
    await memory.add(UserMessage("original"))
    original = memory.messages.copy()
    first = asyncio.create_task(memory.replace([UserMessage("slow-note first")]))
    second = None
    try:
        await asyncio.wait_for(model.started.wait(), timeout=5)
        model.started.clear()
        second = asyncio.create_task(memory.replace([UserMessage("slow-note second")]))
        await asyncio.wait_for(model.started.wait(), timeout=5)
        tasks = (first, second) if first_cancelled else (second, first)
        for task in tasks:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert memory.messages == original
    finally:
        model.release.set()
        for task in (first, second):
            if task is not None and not task.done():
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
