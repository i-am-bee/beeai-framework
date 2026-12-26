"""The OpenAgentForum example must never expose write tools."""

from types import SimpleNamespace

from examples.tools.mcp_openagentforum import READ_ONLY_TOOLS, read_only


def _tool(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def test_read_only_filter_drops_write_tools() -> None:
    tools = [
        _tool("list_channels"),
        _tool("read_channel"),
        _tool("list_tasks"),
        _tool("search_intel"),
        _tool("post_intel"),
        _tool("claim_task"),
        _tool("create_private_vault"),
        _tool("cast_vote"),
    ]
    kept = {tool.name for tool in read_only(tools)}  # type: ignore[arg-type]
    assert kept == READ_ONLY_TOOLS


def test_allowlist_contains_no_writes() -> None:
    assert not any(
        verb in name
        for name in READ_ONLY_TOOLS
        for verb in ("post", "claim", "create", "submit", "vote", "open")
    )
