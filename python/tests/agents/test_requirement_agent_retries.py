# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.agents import AgentError
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.tools import tool
from tests.agents._scripted import ScriptedChatModel, tool_call_message

calls: list[str] = []


@tool()
def alpha(value: str) -> str:
    """Always fails."""

    calls.append("alpha")
    raise ValueError("alpha exploded")


@tool()
def beta(value: str) -> str:
    """Always fails."""

    calls.append("beta")
    raise ValueError("beta exploded")


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("total_max_retries", [0, 1])
async def test_total_max_retries_budgets_the_whole_run(total_max_retries: int) -> None:
    """A run makes `total_max_retries + 1` failing tool calls, and the error names that budget.

    `max_retries_per_step` caps the retries of one step and must not raise the run's budget: a
    caller who asks for no retries gets none, and one who asks for one gets exactly one.
    """
    calls.clear()
    script = [[tool_call_message("alpha", {"value": "1"})], [tool_call_message("beta", {"value": "1"})]]
    model = ScriptedChatModel([script[index % 2] for index in range(10)])

    with pytest.raises(AgentError, match=rf"global retries \({total_max_retries}\)"):
        await RequirementAgent(llm=model, tools=[alpha, beta]).run("go", total_max_retries=total_max_retries)

    assert len(calls) == total_max_retries + 1
