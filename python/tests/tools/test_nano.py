# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from beeai_framework.tools import JSONToolOutput, ToolError, ToolInputValidationError
from beeai_framework.tools.nano import NanoAccountTool, NanoAccountToolInput, raw_to_xno, validate_nano_address

# The Nano genesis account and the all-zero "burn" account: well-known public addresses with valid checksums.
GENESIS = "nano_3t6k35gi95xu6tergt6p69ck76ogmitsa8mnijtpxm9fkcm736xtoncuohr3"
BURN = "nano_1111111111111111111111111111111111111111111111111111hifc8npp"
NODE_URL = "http://node.test/rpc"


def mock_node(
    monkeypatch: pytest.MonkeyPatch, answer: Callable[[dict[str, Any]], Any], calls: list[dict[str, Any]]
) -> None:
    """Replace the node with an in-process httpx.MockTransport (no network)."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == NODE_URL
        payload = json.loads(request.content)
        calls.append(payload)
        return httpx.Response(200, json=answer(payload))

    real_client = httpx.AsyncClient

    def client_factory(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("beeai_framework.tools.nano.account.httpx.AsyncClient", client_factory)


@pytest.fixture
def tool() -> NanoAccountTool:
    return NanoAccountTool(node_url=NODE_URL)


@pytest.mark.unit
@pytest.mark.parametrize(
    "address",
    [GENESIS, BURN, "xrb_" + GENESIS[5:]],
)
def test_valid_addresses(address: str) -> None:
    assert validate_nano_address(address) == address


@pytest.mark.unit
@pytest.mark.parametrize(
    "address",
    [
        GENESIS[:-1] + "4",  # checksum changed
        GENESIS[:10] + "4" + GENESIS[11:],  # public key changed
        GENESIS[:-1],  # too short
        "nano_" + "0" * 60,  # '0' is not in the alphabet
        "nano_" + "l" * 60,  # 'l' is not in the alphabet
        "xno_" + GENESIS[5:],  # wrong prefix
        GENESIS.upper(),
        "nano_4" + GENESIS[6:],  # key wider than 256 bits
    ],
)
def test_invalid_addresses(address: str) -> None:
    with pytest.raises(ValueError):
        validate_nano_address(address)


@pytest.mark.unit
def test_raw_to_xno() -> None:
    assert raw_to_xno("0") == "0"
    assert raw_to_xno("1") == "0.000000000000000000000000000001"
    assert raw_to_xno(10**30) == "1"
    assert raw_to_xno("1500000000000000000000000000000") == "1.5"
    assert raw_to_xno("133248297920938463463374607431768211455") == "133248297.920938463463374607431768211455"
    with pytest.raises(ValueError):
        raw_to_xno(-1)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_rejects_invalid_account(tool: NanoAccountTool) -> None:
    with pytest.raises(ToolInputValidationError):
        await tool.run(input={"account": GENESIS[:-1] + "4"})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_rejects_non_integer_threshold(tool: NanoAccountTool) -> None:
    with pytest.raises(ToolInputValidationError):
        await tool.run(input={"account": GENESIS, "min_amount_raw": "0.5"})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_output(tool: NanoAccountTool, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def answer(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["action"] == "account_balance":
            return {
                "balance": "2000000000000000000000000000000",
                "pending": "1500000000000000000000000000001",
                "receivable": "1500000000000000000000000000001",
            }
        return {
            "blocks": {
                "A" * 64: {"amount": "1500000000000000000000000000000", "source": BURN},
                "B" * 64: {"amount": "1", "source": BURN},
            }
        }

    mock_node(monkeypatch, answer, calls)

    result = await tool.run(input=NanoAccountToolInput(account=GENESIS, count=5))

    assert calls == [
        {"action": "account_balance", "account": GENESIS},
        {"action": "receivable", "account": GENESIS, "count": "5", "source": "true"},
    ]
    assert isinstance(result, JSONToolOutput)
    assert result.result == {
        "account": GENESIS,
        "balance_raw": "2000000000000000000000000000000",
        "balance_xno": "2",
        "receivable_raw": "1500000000000000000000000000001",
        "receivable_xno": "1.500000000000000000000000000001",
        "receivable_blocks": [
            {
                "hash": "A" * 64,
                "source": BURN,
                "amount_raw": "1500000000000000000000000000000",
                "amount_xno": "1.5",
            },
            {"hash": "B" * 64, "source": BURN, "amount_raw": "1", "amount_xno": "0.000000000000000000000000000001"},
        ],
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_threshold_and_empty_receivable(tool: NanoAccountTool, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def answer(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["action"] == "account_balance":
            # Older nodes only report "pending".
            return {"balance": "0", "pending": "0"}
        return {"blocks": ""}

    mock_node(monkeypatch, answer, calls)

    result = await tool.run(input={"account": GENESIS, "min_amount_raw": "1000000000000000000000000"})

    assert calls[1]["threshold"] == "1000000000000000000000000"
    assert result.result["receivable_raw"] == "0"
    assert result.result["receivable_blocks"] == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_node_error(tool: NanoAccountTool, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_node(monkeypatch, lambda payload: {"error": "Account not found"}, [])

    with pytest.raises(ToolError, match="Account not found"):
        await tool.run(input={"account": GENESIS})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_node_returns_non_integer_amount(tool: NanoAccountTool, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_node(monkeypatch, lambda payload: {"balance": "1.5", "receivable": "0"}, [])

    with pytest.raises(ToolError, match="invalid 'balance'"):
        await tool.run(input={"account": GENESIS})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_missing_node_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NANO_RPC_URL", raising=False)

    with pytest.raises(ToolError, match="NANO_RPC_URL"):
        await NanoAccountTool().run(input={"account": GENESIS})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_clone_keeps_configuration() -> None:
    tool = NanoAccountTool(node_url=NODE_URL, headers={"Authorization": "test"}, timeout=5)
    cloned = await tool.clone()

    assert cloned.node_url == NODE_URL
    assert cloned.headers == {"Authorization": "test"}
    assert cloned.timeout == 5
