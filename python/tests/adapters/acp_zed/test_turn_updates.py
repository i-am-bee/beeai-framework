# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("acp", reason="Optional module [acp_zed] not installed.")

from acp.schema import TextContentBlock

from beeai_framework.adapters.acp_zed.serve.server import ACPZedServer
from beeai_framework.agents import AnyAgent
from beeai_framework.agents.lite import LiteAgent
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import AssistantMessage
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message, weather_tool


class _RecordingConn:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def session_update(self, *, session_id: str, update: Any) -> None:
        self.texts.append(update.content.text)


def _turn_script(city: str, answer: str, *, final_as_tool: bool) -> list[list[Any]]:
    final = final_answer_message(answer) if final_as_tool else AssistantMessage(answer)
    return [[tool_call_message(weather_tool.name, {"city": city}, call_id=f"call_{city}")], [final]]


async def _run_two_turns(agent: AnyAgent) -> tuple[list[str], list[str]]:
    server = ACPZedServer()
    server.register(agent)
    wrapper = type(server)._factories[type(agent)](agent, server=server)  # type: ignore[index]
    session = await wrapper._session_factory("s1")
    first, second = _RecordingConn(), _RecordingConn()
    await wrapper._run_turn("s1", [TextContentBlock(type="text", text="Weather in Paris?")], first, session)
    await wrapper._run_turn("s1", [TextContentBlock(type="text", text="Weather in Rome?")], second, session)
    return first.texts, second.texts


@pytest.mark.asyncio
@pytest.mark.unit
async def test_lite_agent_second_turn_does_not_replay_first_turn() -> None:
    model = ScriptedChatModel(
        _turn_script("Paris", "Paris is sunny.", final_as_tool=False)
        + _turn_script("Rome", "Rome is sunny.", final_as_tool=False)
    )
    first, second = await _run_two_turns(LiteAgent(llm=model, tools=[weather_tool]))

    assert any("Paris" in text for text in first)
    assert not any("Paris" in text for text in second), second
    assert any("sunny in Rome" in text for text in second), second


@pytest.mark.asyncio
@pytest.mark.unit
async def test_requirement_agent_second_turn_does_not_replay_first_turn() -> None:
    model = ScriptedChatModel(
        _turn_script("Paris", "Paris is sunny.", final_as_tool=True)
        + _turn_script("Rome", "Rome is sunny.", final_as_tool=True)
    )
    first, second = await _run_two_turns(RequirementAgent(llm=model, tools=[weather_tool]))

    assert any("Paris" in text for text in first)
    assert not any("Paris" in text for text in second), second
    assert any("Rome is sunny." in text for text in second), second
