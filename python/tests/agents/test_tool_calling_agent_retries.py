# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.agents import AgentOptions
from beeai_framework.agents.tool_calling.agent import ToolCallingAgent
from beeai_framework.backend import ChatModelError, ChatModelOutput
from beeai_framework.backend.types import ChatModelInput
from beeai_framework.context import RunContext
from tests.agents._scripted import ScriptedChatModel, final_answer_message

# ToolCallingAgent is deprecated in favour of RequirementAgent but still shipped; we test it
# intentionally, so silence the expected deprecation warning for this module.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class FailingChatModel(ScriptedChatModel):
    """Fails the given number of requests before it replies."""

    def __init__(self, failures: int) -> None:
        super().__init__([[final_answer_message("recovered")]])
        self._failures = failures
        self.attempts = 0

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        self.attempts += 1
        if self.attempts <= self._failures:
            raise ValueError("temporarily overloaded")
        return await super()._create(input, run)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("options", [{}, {"max_retries_per_step": 2}])
async def test_retries_failed_model_calls(options: AgentOptions) -> None:
    model = FailingChatModel(failures=2)

    output = await ToolCallingAgent(llm=model).run("hello", **options)

    assert output.last_message.text == "recovered"
    assert model.attempts == 3


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("max_retries_per_step", [0, 1])
async def test_stops_when_max_retries_per_step_is_used_up(max_retries_per_step: int) -> None:
    model = FailingChatModel(failures=2)

    with pytest.raises(ChatModelError):
        await ToolCallingAgent(llm=model).run("hello", max_retries_per_step=max_retries_per_step)

    assert model.attempts == max_retries_per_step + 1
