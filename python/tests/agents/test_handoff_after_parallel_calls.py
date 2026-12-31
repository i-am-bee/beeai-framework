# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

import pytest

from beeai_framework.agents import BaseAgent
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.tool_calling import ToolCallingAgent
from beeai_framework.backend import AnyMessage, AssistantMessage, MessageToolCallContent, ToolMessage
from beeai_framework.tools import tool
from beeai_framework.tools.handoff import HandoffTool
from beeai_framework.workflows.agent import AgentWorkflow, AgentWorkflowInput
from tests.agents._scripted import ScriptedChatModel, final_answer_message


@tool()
def lookup() -> str:
    """Look up an order."""

    return "Order 42 is late."


def _calls(*calls: tuple[str, dict[str, Any]]) -> AssistantMessage:
    return AssistantMessage(
        [
            MessageToolCallContent(id=f"call_{index}", tool_name=name, args=json.dumps(args))
            for index, (name, args) in enumerate(calls)
        ]
    )


LOOKUP = ("lookup", {})
HANDOFF = ("expert", {"task": "Explain the result."})
ANSWER = ("final_answer", {"response": "Order 42 is late."})


def _call_ids(messages: list[AnyMessage]) -> list[str]:
    return [call.id for msg in messages if isinstance(msg, AssistantMessage) for call in msg.get_tool_calls()]


def _result_ids(messages: list[AnyMessage]) -> list[str]:
    return [result.tool_call_id for msg in messages if isinstance(msg, ToolMessage) for result in msg.content]


class SharedChatModel(ScriptedChatModel):
    """Records the requests of the agents that a handoff or a workflow clones."""

    def __init__(self, responses: list[list[AnyMessage]]) -> None:
        super().__init__(responses)
        self.allow_parallel_tool_calls = True

    async def clone(self) -> "SharedChatModel":
        return self


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("agent_cls", [RequirementAgent, ToolCallingAgent])
@pytest.mark.parametrize("calls", [[LOOKUP, HANDOFF], [HANDOFF, LOOKUP]], ids=["handoff-last", "handoff-first"])
async def test_handoff_passes_no_call_without_a_result(
    agent_cls: type[BaseAgent[Any]], calls: list[tuple[str, dict[str, Any]]]
) -> None:
    expert_llm = SharedChatModel([[final_answer_message("Expert answer")]])
    expert = RequirementAgent(llm=expert_llm, name="expert", description="An expert.")
    llm = SharedChatModel([[_calls(*calls)], [final_answer_message("Done")]])
    lead = agent_cls(llm=llm, tools=[lookup, HandoffTool(expert, name="expert")])  # type: ignore[call-arg]

    await lead.run("Why is my order late?")

    messages = expert_llm.inputs[0].messages
    assert _call_ids(messages) == _result_ids(messages)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("agent_cls", [RequirementAgent, ToolCallingAgent])
@pytest.mark.parametrize("calls", [[LOOKUP, ANSWER], [ANSWER, LOOKUP]], ids=["answer-last", "answer-first"])
async def test_workflow_passes_the_whole_last_exchange_to_the_next_agent(
    agent_cls: type[BaseAgent[Any]], calls: list[tuple[str, dict[str, Any]]]
) -> None:
    first_llm = SharedChatModel([[_calls(*calls)]])
    second_llm = SharedChatModel([[final_answer_message("Done")]])
    workflow = AgentWorkflow()
    workflow.add_agent(agent_cls(llm=first_llm, tools=[lookup]))  # type: ignore[call-arg]
    workflow.add_agent(agent_cls(llm=second_llm, tools=[]))  # type: ignore[call-arg]

    await workflow.run(
        [AgentWorkflowInput(prompt="Why is my order late?"), AgentWorkflowInput(prompt="Explain it to Ann.")]
    )

    messages = second_llm.inputs[0].messages
    assert _call_ids(messages) == ["call_0", "call_1"]
    assert _result_ids(messages) == ["call_0", "call_1"]
