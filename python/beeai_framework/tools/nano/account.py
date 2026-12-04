# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookup of a Nano (XNO) account through a Nano node's JSON RPC.

The tool never signs or publishes blocks and never handles keys: it reads the confirmed balance and the
receivable (incoming, not yet received) blocks of an account, so an agent can check whether a payment arrived.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Self

import httpx
from pydantic import BaseModel, Field, field_validator

from beeai_framework.context import RunContext
from beeai_framework.emitter.emitter import Emitter
from beeai_framework.tools import JSONToolOutput, ToolError
from beeai_framework.tools.tool import Tool
from beeai_framework.tools.types import ToolRunOptions

RAW_PER_XNO = 10**30
_ALPHABET = "13456789abcdefghijkmnopqrstuwxyz"
_DECODE = {char: index for index, char in enumerate(_ALPHABET)}


def validate_nano_address(address: str) -> str:
    """Return the address if it is a well-formed Nano address with a valid checksum, else raise ValueError.

    An address is ``nano_`` (or the legacy ``xrb_``) followed by 60 base32 characters: 52 encode the
    256-bit public key (with 4 leading zero bits) and 8 encode a 40-bit Blake2b checksum of the key,
    stored byte-reversed.
    """
    if not isinstance(address, str):
        raise ValueError("A Nano address must be a string.")
    if address.startswith("nano_"):
        body = address[5:]
    elif address.startswith("xrb_"):
        body = address[4:]
    else:
        raise ValueError("A Nano address starts with 'nano_' (or the legacy 'xrb_').")
    if len(body) != 60 or any(char not in _DECODE for char in body):
        raise ValueError("A Nano address has 60 characters from the Nano base32 alphabet after its prefix.")
    if body[0] not in "13":
        raise ValueError("Invalid Nano address: the public key does not fit in 256 bits.")

    key_bits = 0
    for char in body[:52]:
        key_bits = (key_bits << 5) | _DECODE[char]
    checksum_bits = 0
    for char in body[52:]:
        checksum_bits = (checksum_bits << 5) | _DECODE[char]

    public_key = key_bits.to_bytes(32, "big")
    expected = hashlib.blake2b(public_key, digest_size=5).digest()[::-1]
    if checksum_bits.to_bytes(5, "big") != expected:
        raise ValueError("Invalid Nano address: the checksum does not match.")
    return address


def raw_to_xno(raw: int | str) -> str:
    """Format an amount in raw (1 XNO = 10^30 raw) as an exact decimal XNO string."""
    value = int(raw)
    if value < 0:
        raise ValueError("A Nano amount cannot be negative.")
    whole, fraction = divmod(value, RAW_PER_XNO)
    if fraction == 0:
        return str(whole)
    return f"{whole}.{str(fraction).rjust(30, '0').rstrip('0')}"


def _parse_raw(value: Any, field: str) -> int:
    if not isinstance(value, str) or not value.isdigit():
        raise ToolError(f"The Nano node returned an invalid '{field}' amount.")
    return int(value)


class NanoAccountToolInput(BaseModel):
    account: str = Field(description="The Nano account to look up, e.g. 'nano_1...' (60 characters after 'nano_').")
    min_amount_raw: str | None = Field(
        description="Only list receivable blocks of at least this many raw (1 XNO = 10^30 raw).",
        default=None,
        pattern=r"^[0-9]{1,39}$",
    )
    count: int = Field(description="Maximum number of receivable blocks to list.", default=10, ge=1, le=100)

    @field_validator("account")
    @classmethod
    def _validate_account(cls, value: str) -> str:
        return validate_nano_address(value)


class NanoAccountTool(Tool[NanoAccountToolInput, ToolRunOptions, JSONToolOutput[dict[str, Any]]]):
    name = "NanoAccount"
    description = (
        "Look up a Nano (XNO) account: its confirmed balance and the incoming payments that have not been "
        "received yet (receivable blocks with sender and amount). Read-only; amounts are given in raw and XNO."
    )
    input_schema = NanoAccountToolInput

    def __init__(
        self,
        node_url: str | None = None,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 30,
        options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(options)
        self.node_url = node_url or os.environ.get("NANO_RPC_URL")
        self.headers = dict(headers or {})
        self.timeout = timeout

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(
            namespace=["tool", "nano", "account"],
            creator=self,
        )

    async def clone(self) -> Self:
        tool = self.__class__(
            node_url=self.node_url,
            headers=self.headers,
            timeout=self.timeout,
            options=self.options,
        )
        tool.name = self.name
        tool.description = self.description
        tool.middlewares.extend(self.middlewares)
        tool._cache = await self.cache.clone()
        return tool

    async def _rpc(self, client: httpx.AsyncClient, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.node_url is not None
        try:
            response = await client.post(self.node_url, json=payload, headers=self.headers)
            response.raise_for_status()
            data = response.json()
        except Exception as error:
            raise ToolError(f"Error calling the Nano node ({payload['action']}).") from error
        if not isinstance(data, dict):
            raise ToolError(f"The Nano node returned an unexpected response to '{payload['action']}'.")
        if "error" in data:
            raise ToolError(f"The Nano node returned an error for '{payload['action']}': {data['error']}")
        return data

    async def _run(
        self, input: NanoAccountToolInput, options: ToolRunOptions | None, context: RunContext
    ) -> JSONToolOutput[dict[str, Any]]:
        if not self.node_url:
            raise ToolError("A Nano node RPC URL is required (pass node_url or set NANO_RPC_URL).")

        receivable_request: dict[str, Any] = {
            "action": "receivable",
            "account": input.account,
            "count": str(input.count),
            "source": "true",
        }
        if input.min_amount_raw is not None:
            receivable_request["threshold"] = input.min_amount_raw

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            balance = await self._rpc(client, {"action": "account_balance", "account": input.account})
            receivable = await self._rpc(client, receivable_request)

        balance_raw = _parse_raw(balance.get("balance"), "balance")
        receivable_raw = _parse_raw(balance.get("receivable", balance.get("pending")), "receivable")

        # A node answers {"blocks": ""} when nothing is receivable.
        blocks = receivable.get("blocks") or {}
        if not isinstance(blocks, dict):
            raise ToolError("The Nano node returned unexpected receivable blocks.")
        receivable_blocks = []
        for block_hash, block in blocks.items():
            if not isinstance(block, dict):
                raise ToolError("The Nano node returned a receivable block without amount and source.")
            amount = _parse_raw(block.get("amount"), "amount")
            receivable_blocks.append(
                {
                    "hash": block_hash,
                    "source": block.get("source"),
                    "amount_raw": str(amount),
                    "amount_xno": raw_to_xno(amount),
                }
            )

        return JSONToolOutput(
            {
                "account": input.account,
                "balance_raw": str(balance_raw),
                "balance_xno": raw_to_xno(balance_raw),
                "receivable_raw": str(receivable_raw),
                "receivable_xno": raw_to_xno(receivable_raw),
                "receivable_blocks": receivable_blocks,
            }
        )
