# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import pytest

from beeai_framework.adapters.a2a.agents import A2AAgent
from beeai_framework.adapters.acp.agents import ACPAgent
from beeai_framework.adapters.watsonx_orchestrate.agents import WatsonxOrchestrateAgent
from beeai_framework.agents.tool_calling import ToolCallingAgent
from beeai_framework.context import RunContext
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.tools.handoff import HandoffTool
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    "create_agent",
    [
        lambda: ToolCallingAgent(llm=ScriptedChatModel([]), memory=UnconstrainedMemory()),
        lambda: A2AAgent(url="http://localhost", memory=UnconstrainedMemory()),
        lambda: ACPAgent("agent", url="http://localhost", memory=UnconstrainedMemory()),
        lambda: WatsonxOrchestrateAgent(agent_id="agent", instance_url="http://localhost", api_key="key"),
    ],
    ids=["tool_calling", "a2a", "acp", "watsonx_orchestrate"],
)
async def test_clone_keeps_its_own_list_of_the_middlewares(
    create_agent: Callable[[], ToolCallingAgent | A2AAgent | ACPAgent | WatsonxOrchestrateAgent],
) -> None:
    def middleware(_: RunContext) -> None:
        pass

    agent = create_agent()
    agent.middlewares.append(middleware)

    cloned = await agent.clone()

    assert cloned.middlewares == [middleware]
    cloned.middlewares.clear()
    assert agent.middlewares == [middleware]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_middleware_of_an_agent_runs_when_it_is_the_target_of_a_handoff() -> None:
    runs: list[RunContext] = []
    expert = ToolCallingAgent(
        llm=ScriptedChatModel([[final_answer_message("expert done")]]), memory=UnconstrainedMemory()
    )
    expert.middlewares.append(runs.append)
    lead = ToolCallingAgent(
        llm=ScriptedChatModel(
            [[tool_call_message("expert", {"task": "find it"})], [final_answer_message("lead done")]]
        ),
        memory=UnconstrainedMemory(),
        tools=[HandoffTool(expert, name="expert", description="Finds things.")],
    )

    await lead.run("go")

    assert len(runs) == 1
