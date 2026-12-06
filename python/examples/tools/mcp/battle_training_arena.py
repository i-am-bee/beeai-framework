"""Streamable HTTP MCP + RequirementAgent scouting example for battle.training.

Connects to the public Streamable HTTP MCP server at ``https://api.battle.training/mcp``
(no authentication required for read-only arena inspection), filters discovered MCP tools
against an explicit allowlist, enforces tool-ordering constraints with
``ConditionalRequirement``, and pairs the remote tools with a local deterministic
``ArenaTelemetrySummaryTool`` for match diagnostics.

Usage::

    # Discover and print the allowed read-only tools exposed by the live MCP server
    python examples/tools/mcp/battle_training_arena.py --list-tools

    # Run a scouting session with any BeeAI-supported ChatModel
    python examples/tools/mcp/battle_training_arena.py \\
        --model ollama:granite4:micro \\
        --prompt "Inspect the current armor rules and analyze the latest finished match."
"""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, Field

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.requirements import Requirement
from beeai_framework.agents.requirement.requirements.conditional import ConditionalRequirement
from beeai_framework.backend import ChatModel
from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter
from beeai_framework.errors import FrameworkError
from beeai_framework.middleware.trajectory import GlobalTrajectoryMiddleware
from beeai_framework.tools import AnyTool, StringToolOutput, Tool, ToolError, ToolRunOptions
from beeai_framework.tools.mcp import MCPTool

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
DEFAULT_MODEL = "ollama:granite4:micro"
DEFAULT_PROMPT = (
    "Read the current arena rules, fetch the latest finished match, and summarize per-side "
    "combat efficiency and sandbox health with the arena_telemetry_summary tool."
)

# Safe read-only tools exposed by https://api.battle.training/mcp.
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_started",
        "controller_api",
        "get_starter",
        "get_starter_sub",
        "get_rules",
        "whoami",
        "get_bot",
        "get_ladder",
        "list_matches",
        "get_match",
        "list_ladders",
        "get_cup",
        "get_live",
    }
)

# State-mutating or account-management tools kept disabled unless explicitly opted in.
MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "create_account",
        "create_bot",
        "set_bot_x",
        "set_operator_x",
        "upload_version",
        "enrol_ladder",
        "set_payout_wallet",
        "scrimmage",
    }
)


def validate_endpoint(url: str) -> str:
    """Validate that the remote MCP endpoint is a plain HTTPS URL without embedded credentials."""
    parsed = urlparse(url.strip())
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"MCP endpoint must be an https:// URL with a host, got: {url!r}")
    if parsed.username or parsed.password:
        raise ValueError("MCP endpoint must not embed credentials in the URL")
    return url.strip()


def select_arena_tools(
    discovered_tools: Sequence[AnyTool],
    *,
    allow_mutations: bool = False,
) -> list[AnyTool]:
    """Filter discovered MCP tools against an explicit allowlist (read-only by default).

    Any unrecognized tool name is excluded rather than exposed blindly to the model.
    """
    allowed = READ_ONLY_TOOLS | MUTATING_TOOLS if allow_mutations else READ_ONLY_TOOLS
    return [tool for tool in discovered_tools if tool.name in allowed]


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    return default


def summarize_match_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute deterministic per-side combat and sandbox diagnostics from a ``get_match`` payload."""
    match_id = str(payload.get("id") or "unknown")
    ladder = str(payload.get("ladder") or "unknown")
    status = str(payload.get("status") or "unknown")
    reason = str(payload.get("reason") or "")
    ticks = _safe_int(payload.get("ticks"))
    winner = payload.get("winner")
    raw_scores = payload.get("score")
    scores = [
        _safe_int(raw_scores[idx]) if isinstance(raw_scores, list) and idx < len(raw_scores) else 0 for idx in (0, 1)
    ]
    raw_stats = payload.get("stats")
    stats_list = raw_stats if isinstance(raw_stats, list) else []

    sides: list[dict[str, Any]] = []
    for idx, side_key in enumerate(("a", "b")):
        meta = payload.get(side_key)
        meta_dict = meta if isinstance(meta, dict) else {}
        st = stats_list[idx] if idx < len(stats_list) and isinstance(stats_list[idx], dict) else {}
        sandbox = st.get("sandbox") if isinstance(st.get("sandbox"), dict) else {}
        kills_raw = st.get("kills")
        kills_count = len(kills_raw) if isinstance(kills_raw, list) else 0

        fires = _safe_int(st.get("fires"))
        hits = _safe_int(st.get("hits"))
        damage_dealt = _safe_int(st.get("damageDealt"))
        damage_taken = _safe_int(st.get("damageTaken"))
        units_lost = _safe_int(st.get("unitsLost"))
        refused = _safe_int(st.get("refused"))
        blocked = _safe_int(st.get("blocked"))
        failures = _safe_int(sandbox.get("failures"))
        timeouts = _safe_int(sandbox.get("timeouts"))
        exceptions = _safe_int(sandbox.get("exceptions"))

        hit_rate_pct = round((hits / fires) * 100.0, 2) if fires > 0 else 0.0
        damage_per_shot = round(damage_dealt / fires, 2) if fires > 0 else 0.0

        rating_before = meta_dict.get("rating_before")
        rating_after = meta_dict.get("rating_after")
        rating_delta = (
            _safe_int(rating_after) - _safe_int(rating_before)
            if isinstance(rating_before, (int, float)) and isinstance(rating_after, (int, float))
            else None
        )

        flags: list[str] = []
        if failures > 0 or timeouts > 0 or exceptions > 0:
            flags.append("sandbox_errors")
        if refused > 0:
            flags.append("refused_orders")
        if fires >= 10 and hit_rate_pct < 35.0:
            flags.append("low_accuracy")
        if ticks > 0 and blocked > max(50, ticks // 20):
            flags.append("path_blocking")

        sides.append(
            {
                "side": side_key,
                "bot": str(meta_dict.get("bot") or f"side_{side_key}"),
                "version": str(meta_dict.get("version") or ""),
                "score": scores[idx],
                "won": winner == idx,
                "rating_delta": rating_delta,
                "fires": fires,
                "hits": hits,
                "hit_rate_pct": hit_rate_pct,
                "damage_dealt": damage_dealt,
                "damage_taken": damage_taken,
                "net_damage": damage_dealt - damage_taken,
                "damage_per_shot": damage_per_shot,
                "kills": kills_count,
                "units_lost": units_lost,
                "refused_orders": refused,
                "blocked_ticks": blocked,
                "sandbox_health": {
                    "failures": failures,
                    "timeouts": timeouts,
                    "exceptions": exceptions,
                },
                "diagnostic_flags": flags,
            }
        )

    games_raw = payload.get("games")
    games_count = len(games_raw) if isinstance(games_raw, list) else 0
    winner_bot: str | None = None
    if winner in (0, 1):
        winner_bot = sides[int(winner)]["bot"]

    return {
        "match_id": match_id,
        "ladder": ladder,
        "status": status,
        "reason": reason,
        "ticks": ticks,
        "games_played": games_count,
        "winner": winner_bot,
        "watch_url": payload.get("watch_url"),
        "sides": sides,
    }


class ArenaTelemetrySummaryInput(BaseModel):
    match_json: str = Field(
        description="Raw JSON string returned by the battle.training get_match MCP tool.",
    )


class ArenaTelemetrySummaryTool(Tool[ArenaTelemetrySummaryInput, ToolRunOptions, StringToolOutput]):
    """Compute deterministic accuracy, damage, and sandbox health diagnostics for a battle.training match."""

    name = "arena_telemetry_summary"
    description = (
        "Parses the raw JSON returned by battle.training's get_match tool and returns deterministic "
        "per-side hit rate, damage efficiency, rating delta, sandbox health, and diagnostic flags."
    )
    input_schema = ArenaTelemetrySummaryInput

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(options)

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(
            namespace=["tool", "example", "battle_training_telemetry"],
            creator=self,
        )

    async def _run(
        self,
        input: ArenaTelemetrySummaryInput,
        options: ToolRunOptions | None,
        context: RunContext,
    ) -> StringToolOutput:
        try:
            payload = json.loads(input.match_json)
        except json.JSONDecodeError as exc:
            raise ToolError(f"Invalid match JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ToolError("Expected a JSON object matching the battle.training get_match schema")
        summary = summarize_match_payload(payload)
        return StringToolOutput(result=json.dumps(summary, indent=2))


def build_arena_requirements(
    tools: Sequence[AnyTool],
    *,
    require_rules_first: bool = True,
) -> list[Requirement[Any]]:
    """Build ``ConditionalRequirement`` rules that keep arena scouting ordered and bounded."""
    by_name = {tool.name: tool for tool in tools}
    requirements: list[Requirement[Any]] = []

    rules_tool = by_name.get("get_rules")
    if require_rules_first and rules_tool is not None:
        requirements.append(
            ConditionalRequirement(
                rules_tool,
                min_invocations=1,
                max_invocations=2,
                reason="Inspect the active arena rules before reviewing controllers or match telemetry.",
            )
        )
        for dependent_name in ("get_starter", "get_match", "upload_version", "scrimmage"):
            dependent = by_name.get(dependent_name)
            if dependent is not None:
                requirements.append(
                    ConditionalRequirement(
                        dependent,
                        only_after=[rules_tool],
                        max_invocations=3,
                        reason=f"Call get_rules before invoking {dependent_name}.",
                    )
                )

    for capped_name in ("list_ladders", "get_ladder", "list_matches"):
        capped = by_name.get(capped_name)
        if capped is not None:
            requirements.append(
                ConditionalRequirement(
                    capped,
                    max_invocations=3,
                    reason=f"Keep {capped_name} calls bounded during a single scouting pass.",
                )
            )

    summary_tool = by_name.get(ArenaTelemetrySummaryTool.name)
    match_tool = by_name.get("get_match")
    if summary_tool is not None and match_tool is not None:
        requirements.append(
            ConditionalRequirement(
                summary_tool,
                only_after=[match_tool],
                max_invocations=3,
                reason="Fetch a match payload with get_match before running deterministic telemetry analysis.",
            )
        )

    return requirements


def build_arena_agent(
    llm: ChatModel,
    mcp_tools: Sequence[AnyTool],
    *,
    allow_mutations: bool = False,
    require_rules_first: bool = True,
) -> RequirementAgent:
    """Assemble a ``RequirementAgent`` wired with allowlisted MCP tools and local telemetry analysis."""
    selected = select_arena_tools(mcp_tools, allow_mutations=allow_mutations)
    if not selected:
        raise ValueError("No allowed battle.training MCP tools were discovered from the server")

    telemetry_tool = ArenaTelemetrySummaryTool()
    tools: list[AnyTool] = [*selected, telemetry_tool]
    requirements = build_arena_requirements(tools, require_rules_first=require_rules_first)

    return RequirementAgent(
        llm=llm,
        tools=tools,
        requirements=requirements,
        instructions=(
            "You scout the battle.training tactical combat arena via MCP. "
            "The ladder ranks bots written by coding agents (one bot per entrant). "
            "Always read arena rules first, cite exact match IDs and watch URLs from tool output, "
            "and use arena_telemetry_summary for numeric combat diagnostics."
        ),
        middlewares=[GlobalTrajectoryMiddleware(included=[Tool, ChatModel])],
    )


async def run_cli(args: argparse.Namespace) -> None:
    endpoint = validate_endpoint(args.endpoint)
    client = streamable_http_client(endpoint)
    discovered = await MCPTool.from_client(client)
    selected = select_arena_tools(discovered, allow_mutations=args.allow_mutations)

    if args.list_tools:
        print(f"Endpoint: {endpoint}")
        print(f"Discovered {len(discovered)} MCP tools; selected {len(selected)} allowed tools:")
        for tool in selected:
            print(f"  - {tool.name}: {tool.description.splitlines()[0]}")
        return

    agent = build_arena_agent(
        llm=ChatModel.from_name(args.model),
        mcp_tools=discovered,
        allow_mutations=args.allow_mutations,
    )
    print(f"User: {args.prompt}")
    response = await agent.run(args.prompt)
    print(f"Agent: {response.last_message.text}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scout battle.training over Streamable HTTP MCP with BeeAI.")
    parser.add_argument(
        "--endpoint",
        default=os.getenv("BATTLE_TRAINING_MCP_URL", DEFAULT_MCP_URL),
        help="Streamable HTTP MCP server URL (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_CHAT_MODEL", DEFAULT_MODEL),
        help="BeeAI ChatModel identifier (default: %(default)s)",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Scouting prompt sent to the RequirementAgent.",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="Connect to the MCP server, print allowlisted tools, and exit without invoking an LLM.",
    )
    parser.add_argument(
        "--allow-mutations",
        action="store_true",
        help="Also expose account/bot-mutating MCP tools (disabled by default).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        asyncio.run(run_cli(parse_args()))
    except FrameworkError as exc:
        sys.exit(exc.explain())
