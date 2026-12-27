# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest
from pydantic import BaseModel, create_model

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.events import RequirementAgentFinalAnswerEvent
from tests.agents._scripted import ScriptedChatModel, tool_call_message


class Item(BaseModel):
    name: str


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    ("field_type", "value", "text"),
    [
        (int, 5, "5"),
        (bool, False, "false"),
        (list[str], ["a", "b"], '["a","b"]'),
        (dict[str, int], {"a": 1}, '{"a":1}'),
        (Item, {"name": "bee"}, '{"name":"bee"}'),
    ],
)
async def test_expected_output_with_a_response_field_that_is_not_text(field_type: Any, value: Any, text: str) -> None:
    schema = create_model("Output", response=(field_type, ...))
    agent = RequirementAgent(llm=ScriptedChatModel([[tool_call_message("final_answer", {"response": value})]]))
    outputs: list[str] = []

    def on_final_answer(data: RequirementAgentFinalAnswerEvent, _: Any) -> None:
        outputs.append(data.output)

    response = await agent.run("hi", expected_output=schema).on("final_answer", on_final_answer)

    assert response.output_structured == schema(response=value)
    assert outputs == [text]
