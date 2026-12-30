# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.backend.message import UserMessage
from beeai_framework.memory.unconstrained_memory import UnconstrainedMemory


@pytest.mark.asyncio
@pytest.mark.unit
async def test_delete_many_with_filtered_memory_iterator() -> None:
    memory = UnconstrainedMemory()
    keep = UserMessage("keep")
    await memory.add_many([UserMessage("old"), UserMessage("old"), keep])

    await memory.delete_many(message for message in memory if message.text == "old")

    assert memory.messages == [keep]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_splice_with_negative_delete_count_deletes_nothing() -> None:
    memory = UnconstrainedMemory()
    messages = [UserMessage("a"), UserMessage("b"), UserMessage("c")]
    await memory.add_many(messages)

    deleted = await memory.splice(0, -1)

    assert deleted == []
    assert memory.messages == messages


@pytest.mark.asyncio
@pytest.mark.unit
async def test_read_only_memory_isolates_list_mutations_and_reflects_source_updates() -> None:
    memory = UnconstrainedMemory()
    first = UserMessage("first")
    await memory.add(first)
    view = memory.as_read_only()

    view.messages.clear()
    assert memory.messages == [first]

    second = UserMessage("second")
    await memory.add(second)
    assert view.messages == [first, second]
