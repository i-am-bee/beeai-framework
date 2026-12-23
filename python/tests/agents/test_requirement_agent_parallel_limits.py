# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.requirements.conditional import ConditionalRequirement
from beeai_framework.backend import AnyMessage, AssistantMessage, MessageToolCallContent, ToolMessage
from beeai_framework.tools import Tool, ToolError, tool
from beeai_framework.tools.think import ThinkTool
from tests.agents._scripted import ScriptedChatModel, tool_call_message

written: list[str] = []


@tool()
def write_note(name: str) -> str:
    """Write a note."""

    if name.startswith("bad"):
        raise ToolError(f"Cannot write {name}.")
    written.append(name)
    return "ok"


def _calls(*names: str) -> list[AnyMessage]:
    return [
        AssistantMessage(
            [
                MessageToolCallContent(id=f"call_{name}", tool_name="write_note", args=json.dumps({"name": name}))
                for name in names
            ]
        )
    ]


def _answer() -> list[AnyMessage]:
    return [
        AssistantMessage(
            MessageToolCallContent(id="call_answer", tool_name="final_answer", args=json.dumps({"response": "Done."}))
        )
    ]


async def _run(names: list[str], max_invocations: int) -> list[ToolMessage]:
    written.clear()
    llm = ScriptedChatModel([_calls(*names), _answer()])
    llm.allow_parallel_tool_calls = True
    agent = RequirementAgent(
        llm=llm,
        tools=[write_note],
        requirements=[ConditionalRequirement(write_note, max_invocations=max_invocations)],
    )
    result = await agent.run("Write the notes.")
    assert result.last_message.text == "Done."
    return [m for m in agent.memory.messages if isinstance(m, ToolMessage)]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_max_invocations_counts_calls_in_the_same_message() -> None:
    results = await _run(["a1", "a2"], max_invocations=1)

    assert written == ["a1"]
    # The refused call still gets a result, so the exchange stays valid for the model.
    notes = [r for m in results for r in m.get_tool_results() if r.tool_name == "write_note"]
    assert [r.tool_call_id for r in notes] == ["call_a1", "call_a2"]
    assert notes[0].result == "ok"
    assert "write_note" in notes[1].result and notes[1].result != "ok"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_calls_in_the_same_message_run_up_to_the_limit() -> None:
    await _run(["a1", "a2", "a3"], max_invocations=2)

    assert written == ["a1", "a2"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_failed_call_does_not_use_up_the_limit() -> None:
    await _run(["bad1", "a2", "a3"], max_invocations=1)

    assert written == ["a2"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_tool_forced_after_a_call_does_not_refuse_the_rest_of_the_message() -> None:
    written.clear()
    llm = ScriptedChatModel(
        [
            [tool_call_message("think", {"thoughts": "Write both.", "next_step": ["write_note"]})],
            _calls("a1", "a2"),
            [tool_call_message("think", {"thoughts": "Done.", "next_step": ["answer"]}, call_id="call_think")],
            _answer(),
        ]
    )
    llm.allow_parallel_tool_calls = True
    agent = RequirementAgent(
        llm=llm,
        tools=[ThinkTool(), write_note],
        requirements=[ConditionalRequirement(ThinkTool, force_at_step=1, force_after=Tool, consecutive_allowed=False)],
    )

    await agent.run("Write the notes.")

    assert written == ["a1", "a2"]
