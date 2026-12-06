# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel

from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter
from beeai_framework.tools import StringToolOutput, Tool, ToolError, ToolInputValidationError, ToolRunOptions
from examples.tools.mcp.battle_training_arena import (
    DEFAULT_MCP_URL,
    MUTATING_TOOLS,
    READ_ONLY_TOOLS,
    ArenaTelemetrySummaryInput,
    ArenaTelemetrySummaryTool,
    build_arena_agent,
    build_arena_requirements,
    select_arena_tools,
    summarize_match_payload,
    validate_endpoint,
)
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message

pytestmark = pytest.mark.unit


SAMPLE_MATCH_PAYLOAD: dict[str, Any] = {
    "id": "m_78be04bdbca9",
    "ladder": "payday-cup-dec-2026",
    "status": "done",
    "ticks": 9480,
    "reason": "set 0-2",
    "winner": 1,
    "score": [6559, 7282],
    "watch_url": "https://battle.training/watch?match=m_78be04bdbca9",
    "a": {
        "bot": "flash-vanguard",
        "version": "chloe-v3",
        "rating_before": 1630,
        "rating_after": 1621,
    },
    "b": {
        "bot": "gamermoney",
        "version": "v6",
        "rating_before": 1712,
        "rating_after": 1722,
    },
    "games": [
        {"g": 1, "winner": 1, "reason": "hill_locked", "ticks": 4756, "score": [3205, 3470]},
        {"g": 2, "winner": 1, "reason": "hill_locked", "ticks": 4724, "score": [3354, 3812]},
    ],
    "stats": [
        {
            "fires": 4,
            "hits": 4,
            "damageDealt": 560,
            "damageTaken": 220,
            "unitsLost": 1,
            "refused": 0,
            "blocked": 131,
            "kills": [
                {"tick": 785, "killer": "missile", "victim": "drone", "game": 1},
                {"tick": 797, "killer": "missile", "victim": "drone", "game": 1},
            ],
            "sandbox": {"ticks": 9480, "failures": 0, "timeouts": 0, "exceptions": 0},
        },
        {
            "fires": 20,
            "hits": 6,
            "damageDealt": 900,
            "damageTaken": 560,
            "unitsLost": 2,
            "refused": 3,
            "blocked": 620,
            "kills": [
                {"tick": 1020, "killer": "tank", "victim": "scout", "game": 1},
            ],
            "sandbox": {"ticks": 9480, "failures": 1, "timeouts": 1, "exceptions": 0},
        },
    ],
}


class _EmptyInput(BaseModel):
    pass


class _StubMCPTool(Tool[_EmptyInput, ToolRunOptions, StringToolOutput]):
    input_schema = _EmptyInput

    def __init__(self, tool_name: str, payload: str = "{}") -> None:
        self._tool_name = tool_name
        self._payload = payload
        self.calls = 0
        super().__init__()

    @property
    def name(self) -> str:
        return self._tool_name

    @property
    def description(self) -> str:
        return f"Stub MCP tool {self._tool_name}."

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["test", "stub_mcp", self._tool_name], creator=self)

    async def _run(
        self,
        input: _EmptyInput,
        options: ToolRunOptions | None,
        context: RunContext,
    ) -> StringToolOutput:
        self.calls += 1
        return StringToolOutput(result=self._payload)


class TestValidateEndpoint:
    def test_accepts_default_https_endpoint(self) -> None:
        assert validate_endpoint(f"  {DEFAULT_MCP_URL}  ") == DEFAULT_MCP_URL

    @pytest.mark.parametrize(
        "bad_url",
        [
            "http://api.battle.training/mcp",
            "ftp://api.battle.training/mcp",
            "https://",
            "https://user:pass@api.battle.training/mcp",
            "/mcp",
        ],
    )
    def test_rejects_unsafe_or_non_https_endpoints(self, bad_url: str) -> None:
        with pytest.raises(ValueError):
            validate_endpoint(bad_url)


class TestSelectArenaTools:
    def test_filters_to_read_only_tools_by_default(self) -> None:
        all_names = sorted(READ_ONLY_TOOLS | MUTATING_TOOLS | {"unexpected_shell_exec"})
        discovered = [_StubMCPTool(name) for name in all_names]

        selected = select_arena_tools(discovered)
        selected_names = {tool.name for tool in selected}

        assert selected_names == READ_ONLY_TOOLS
        assert selected_names.isdisjoint(MUTATING_TOOLS)
        assert "unexpected_shell_exec" not in selected_names

    def test_opt_in_mutations_still_excludes_unknown_tools(self) -> None:
        all_names = sorted(READ_ONLY_TOOLS | MUTATING_TOOLS | {"unexpected_shell_exec"})
        discovered = [_StubMCPTool(name) for name in all_names]

        selected = select_arena_tools(discovered, allow_mutations=True)
        selected_names = {tool.name for tool in selected}

        assert selected_names == (READ_ONLY_TOOLS | MUTATING_TOOLS)
        assert "unexpected_shell_exec" not in selected_names


class TestArenaTelemetrySummaryTool:
    def test_summarize_match_payload_computes_metrics_and_flags(self) -> None:
        summary = summarize_match_payload(SAMPLE_MATCH_PAYLOAD)

        assert summary["match_id"] == "m_78be04bdbca9"
        assert summary["games_played"] == 2
        assert summary["winner"] == "gamermoney"

        side_a, side_b = summary["sides"]
        assert side_a["bot"] == "flash-vanguard"
        assert side_a["hit_rate_pct"] == 100.0
        assert side_a["damage_per_shot"] == 140.0
        assert side_a["net_damage"] == 340
        assert side_a["rating_delta"] == -9
        assert side_a["kills"] == 2
        assert side_a["diagnostic_flags"] == []

        assert side_b["bot"] == "gamermoney"
        assert side_b["won"] is True
        assert side_b["hit_rate_pct"] == 30.0
        assert side_b["rating_delta"] == 10
        assert set(side_b["diagnostic_flags"]) == {
            "sandbox_errors",
            "refused_orders",
            "low_accuracy",
            "path_blocking",
        }

    def test_handles_zero_fires_without_division_error(self) -> None:
        summary = summarize_match_payload({"id": "m_zero", "ticks": 0, "stats": [{"fires": 0, "hits": 0}, {}]})
        assert summary["sides"][0]["hit_rate_pct"] == 0.0
        assert summary["sides"][0]["damage_per_shot"] == 0.0

    @pytest.mark.asyncio
    async def test_tool_run_returns_formatted_json(self) -> None:
        tool = ArenaTelemetrySummaryTool()
        output = await tool.run(ArenaTelemetrySummaryInput(match_json=json.dumps(SAMPLE_MATCH_PAYLOAD)))
        parsed = json.loads(output.get_text_content())
        assert parsed["match_id"] == "m_78be04bdbca9"
        assert parsed["sides"][1]["won"] is True

    @pytest.mark.asyncio
    async def test_tool_rejects_malformed_json_and_non_objects(self) -> None:
        tool = ArenaTelemetrySummaryTool()
        with pytest.raises(ToolError, match="Invalid match JSON"):
            await tool.run(ArenaTelemetrySummaryInput(match_json="{not-json"))
        with pytest.raises(ToolError, match="JSON object"):
            await tool.run(ArenaTelemetrySummaryInput(match_json="[1, 2, 3]"))

    @pytest.mark.asyncio
    async def test_tool_validates_input_schema(self) -> None:
        tool = ArenaTelemetrySummaryTool()
        with pytest.raises(ToolInputValidationError):
            await tool.run(input={"wrong_field": "abc"})


class TestArenaRequirementAgent:
    def test_build_arena_agent_rejects_empty_allowed_set(self) -> None:
        llm = ScriptedChatModel([])
        with pytest.raises(ValueError, match=r"No allowed battle\.training MCP tools"):
            build_arena_agent(llm=llm, mcp_tools=[_StubMCPTool("upload_version")], allow_mutations=False)

    def test_requirements_wire_rules_first_and_telemetry_after_match(self) -> None:
        tools = [
            _StubMCPTool("get_rules"),
            _StubMCPTool("get_match"),
            _StubMCPTool("list_ladders"),
            ArenaTelemetrySummaryTool(),
        ]
        requirements = build_arena_requirements(tools)
        assert len(requirements) == 4

    @pytest.mark.asyncio
    async def test_requirement_agent_enforces_ordered_scouting_offline(self) -> None:
        match_json = json.dumps(SAMPLE_MATCH_PAYLOAD)
        rules_tool = _StubMCPTool("get_rules", json.dumps({"theater": "armor", "tick_rate_hz": 20}))
        match_tool = _StubMCPTool("get_match", match_json)
        mutating_tool = _StubMCPTool("upload_version", json.dumps({"ok": True}))

        llm = ScriptedChatModel(
            [
                [tool_call_message("get_rules", {}, call_id="c1")],
                [tool_call_message("get_match", {}, call_id="c2")],
                [
                    tool_call_message(
                        ArenaTelemetrySummaryTool.name,
                        {"match_json": match_json},
                        call_id="c3",
                    )
                ],
                [final_answer_message("Match m_78be04bdbca9 won by gamermoney (rating +10, 1 sandbox timeout).")],
            ]
        )

        agent = build_arena_agent(llm=llm, mcp_tools=[rules_tool, match_tool, mutating_tool])
        result = await agent.run("Scout match m_78be04bdbca9.")

        assert rules_tool.calls == 1
        assert match_tool.calls == 1
        assert mutating_tool.calls == 0
        assert "m_78be04bdbca9" in result.last_message.text
        # Before get_rules runs, get_match must be withheld by ConditionalRequirement.
        first_step_tools = {t.name for t in (llm.inputs[0].tools or [])}
        assert "get_rules" in first_step_tools
        assert "get_match" not in first_step_tools
        assert "upload_version" not in first_step_tools
