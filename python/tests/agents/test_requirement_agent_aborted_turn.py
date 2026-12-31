# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import (
    AnyMessage,
    AssistantMessage,
    ChatModelOutput,
    MessageToolCallContent,
    MessageToolResultContent,
    ToolMessage,
    UserMessage,
)
from beeai_framework.backend.types import ChatModelInput
from beeai_framework.context import RunContext
from beeai_framework.errors import AbortError
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.tools import Tool, tool
from beeai_framework.utils import AbortController
from tests.agents._scripted import ScriptedChatModel, tool_call_message


def make_email_tool(sent: list[str], *, abort_on: str | None = None) -> Tool:  # type: ignore[type-arg]
    @tool
    def send_email(customer: str) -> str:
        """Send an email to a customer."""
        if customer == abort_on:
            raise AbortError("Stopped by the user")
        sent.append(customer)
        return f"email sent to {customer}"

    return send_email


class AbortOnCallChatModel(ScriptedChatModel):
    """Aborts the run's signal when the model is asked for the n-th response."""

    def __init__(self, responses: list[list[AnyMessage]], controller: AbortController, abort_on_call: int) -> None:
        super().__init__(responses)
        self._controller = controller
        self._abort_on_call = abort_on_call

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        if self.call_count + 1 == self._abort_on_call:
            self._controller.abort("Stopped by the user")
        return await super()._create(input, run)


def tool_results(memory: UnconstrainedMemory) -> list[str]:
    return [
        str(result.result)
        for message in memory.messages
        if isinstance(message, ToolMessage)
        for result in message.get_tool_results()
    ]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_an_aborted_run_keeps_the_finished_tool_calls() -> None:
    sent: list[str] = []
    controller = AbortController()
    llm = AbortOnCallChatModel(
        [
            [tool_call_message("send_email", {"customer": "1"}, call_id="call_1")],
            [tool_call_message("send_email", {"customer": "2"}, call_id="call_2")],
            [tool_call_message("final_answer", {"response": "done"}, call_id="call_3")],
        ],
        controller,
        abort_on_call=3,
    )
    memory = UnconstrainedMemory()
    agent = RequirementAgent(llm=llm, tools=[make_email_tool(sent)], memory=memory)

    with pytest.raises(AbortError):
        await agent.run("email customers 1 to 5", signal=controller.signal)

    assert sent == ["1", "2"]
    assert any(isinstance(message, UserMessage) for message in memory.messages)
    assert tool_results(memory) == ["email sent to 1", "email sent to 2"]
    note = memory.messages[-1]
    assert isinstance(note, AssistantMessage) and not note.get_tool_calls()
    assert "stopped" in note.text


@pytest.mark.asyncio
@pytest.mark.unit
async def test_an_aborted_run_keeps_finished_calls_of_an_interrupted_message() -> None:
    sent: list[str] = []
    two_calls = AssistantMessage(
        [
            MessageToolCallContent(id="call_1", tool_name="send_email", args='{"customer": "1"}'),
            MessageToolCallContent(id="call_2", tool_name="send_email", args='{"customer": "2"}'),
        ]
    )
    llm = ScriptedChatModel([[two_calls]])
    llm.allow_parallel_tool_calls = True
    memory = UnconstrainedMemory()
    agent = RequirementAgent(llm=llm, tools=[make_email_tool(sent, abort_on="2")], memory=memory)

    with pytest.raises(AbortError):
        await agent.run("email customers 1 and 2")

    assert sent == ["1"]
    assert tool_results(memory) == ["email sent to 1"]
    note = memory.messages[-1]
    assert isinstance(note, AssistantMessage)
    assert "stopped" in note.text
    # The finished call to the same tool is in the memory, so the note has to tell the two apart.
    assert 'send_email({"customer": "2"}) was interrupted' in note.text


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("split", [False, True], ids=["one-message", "message-per-call"])
async def test_the_note_names_only_the_call_that_was_running(split: bool) -> None:
    sent: list[str] = []
    calls = [
        MessageToolCallContent(id=f"call_{i}", tool_name="send_email", args=f'{{"customer": "{i}"}}') for i in (2, 3)
    ]
    step: list[AnyMessage] = [AssistantMessage(call) for call in calls] if split else [AssistantMessage([*calls])]
    llm = ScriptedChatModel([[tool_call_message("send_email", {"customer": "1"}, call_id="call_1")], step])
    llm.allow_parallel_tool_calls = True
    memory = UnconstrainedMemory()
    agent = RequirementAgent(llm=llm, tools=[make_email_tool(sent, abort_on="2")], memory=memory)

    with pytest.raises(AbortError):
        await agent.run("email customers 1 to 3")

    assert sent == ["1"]
    assert [type(message) for message in memory.messages] == [
        UserMessage,
        AssistantMessage,
        ToolMessage,
        AssistantMessage,
    ]
    note = memory.messages[-1].text
    assert 'send_email({"customer": "2"}) was interrupted' in note
    assert '"3"' not in note


@pytest.mark.asyncio
@pytest.mark.unit
async def test_an_interrupted_call_that_reuses_an_id_is_left_out() -> None:
    llm = ScriptedChatModel(
        [
            [tool_call_message("send_email", {"customer": "1"}, call_id="call_0")],
            [tool_call_message("send_email", {"customer": "2"}, call_id="call_0")],
        ]
    )
    memory = UnconstrainedMemory()
    agent = RequirementAgent(llm=llm, tools=[make_email_tool([], abort_on="2")], memory=memory)

    with pytest.raises(AbortError):
        await agent.run("email customers 1 and 2")

    calls = [
        call.args
        for message in memory.messages
        if isinstance(message, AssistantMessage)
        for call in message.get_tool_calls()
    ]
    assert calls == ['{"customer": "1"}']
    assert 'send_email({"customer": "2"}) was interrupted' in memory.messages[-1].text


@pytest.mark.asyncio
@pytest.mark.unit
async def test_tool_results_in_the_input_do_not_count_as_finished_calls() -> None:
    memory = UnconstrainedMemory()
    llm = ScriptedChatModel([[tool_call_message("send_email", {"customer": "1"}, call_id="call_2")]])
    agent = RequirementAgent(llm=llm, tools=[make_email_tool([], abort_on="1")], memory=memory)

    with pytest.raises(AbortError):
        await agent.run(
            [
                tool_call_message("lookup", {}, call_id="call_1"),
                ToolMessage(MessageToolResultContent(tool_name="lookup", tool_call_id="call_1", result="found")),
                UserMessage("email customer 1"),
            ]
        )

    assert memory.messages == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_task_cancellation_from_outside_saves_nothing() -> None:
    # Cancelling the task that runs the agent is not an abort through the run's signal:
    # the memory stays as it was and the CancelledError propagates.
    import asyncio

    class SlowChatModel(ScriptedChatModel):
        async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
            await asyncio.sleep(60)
            return await super()._create(input, run)

    llm = SlowChatModel([[tool_call_message("final_answer", {"response": "done"}, call_id="call_1")]])
    memory = UnconstrainedMemory()
    agent = RequirementAgent(llm=llm, tools=[make_email_tool([])], memory=memory)

    async def run_agent() -> None:
        await agent.run("email customers 1 to 5")

    task = asyncio.create_task(run_agent())
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert memory.messages == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_an_aborted_run_without_finished_tool_calls_saves_nothing() -> None:
    controller = AbortController()
    llm = AbortOnCallChatModel(
        [[tool_call_message("final_answer", {"response": "done"}, call_id="call_1")]],
        controller,
        abort_on_call=1,
    )
    memory = UnconstrainedMemory()
    agent = RequirementAgent(llm=llm, tools=[make_email_tool([])], memory=memory)

    with pytest.raises(AbortError):
        await agent.run("email customers 1 to 5", signal=controller.signal)

    assert memory.messages == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_an_aborted_run_saves_nothing_when_intermediate_steps_are_disabled() -> None:
    sent: list[str] = []
    controller = AbortController()
    llm = AbortOnCallChatModel(
        [
            [tool_call_message("send_email", {"customer": "1"}, call_id="call_1")],
            [tool_call_message("final_answer", {"response": "done"}, call_id="call_2")],
        ],
        controller,
        abort_on_call=2,
    )
    memory = UnconstrainedMemory()
    agent = RequirementAgent(llm=llm, tools=[make_email_tool(sent)], memory=memory, save_intermediate_steps=False)

    with pytest.raises(AbortError):
        await agent.run("email customers 1 to 5", signal=controller.signal)

    assert sent == ["1"]
    assert memory.messages == []
