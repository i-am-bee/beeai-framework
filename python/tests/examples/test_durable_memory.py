# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the durable memory example."""

import socket
from pathlib import Path
from typing import Any

import pytest

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import ToolMessage
from beeai_framework.tools import ToolError
from examples.memory.durable_memory import FactStore, RecallInput, RecallTool, RememberInput, RememberTool
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Tests must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


def test_facts_survive_a_new_store_on_the_same_file(tmp_path: Path) -> None:
    path = tmp_path / "memory.sqlite"
    assert FactStore(path, namespace="alice").add("Prefers metric units") is True

    # A new store on the same file stands in for a later run.
    assert [fact.text for fact in FactStore(path, namespace="alice").search()] == ["Prefers metric units"]


def test_duplicate_facts_are_stored_once(tmp_path: Path) -> None:
    store = FactStore(tmp_path / "memory.sqlite", namespace="alice")

    assert store.add("Prefers metric units") is True
    assert store.add("  Prefers metric units ") is False
    assert len(store.search()) == 1


def test_namespaces_are_isolated(tmp_path: Path) -> None:
    path = tmp_path / "memory.sqlite"
    FactStore(path, namespace="alice").add("Works on project Apollo")

    assert FactStore(path, namespace="bob").search() == []
    assert FactStore(path, namespace="bob").search("project Apollo") == []


def test_search_ranks_by_shared_words_then_recency(tmp_path: Path) -> None:
    store = FactStore(tmp_path / "memory.sqlite", namespace="alice")
    for text in ["Favourite cuisine is Italian", "Prefers metric units", "Prefers short answers", "Lives in Prague"]:
        store.add(text)

    assert [fact.text for fact in store.search("metric units please")] == ["Prefers metric units"]
    assert [fact.text for fact in store.search("prefers")] == ["Prefers short answers", "Prefers metric units"]
    assert store.search("weather tomorrow") == []
    assert [fact.text for fact in store.search(limit=2)] == ["Lives in Prague", "Prefers short answers"]


@pytest.mark.asyncio
async def test_tools_save_and_recall(tmp_path: Path) -> None:
    store = FactStore(tmp_path / "memory.sqlite", namespace="alice")
    remember, recall = RememberTool(store), RecallTool(store)

    assert (await remember.run(RememberInput(fact="Prefers metric units"))).get_text_content() == "Saved."
    assert (await remember.run(RememberInput(fact="Prefers metric units"))).get_text_content() == "Already saved."

    found = (await recall.run(RecallInput(query="units"))).get_text_content()
    assert found.startswith("- Prefers metric units (saved ")
    assert (await recall.run(RecallInput(query="weather"))).get_text_content() == "No saved facts match."


@pytest.mark.asyncio
async def test_storage_failure_raises_tool_error(tmp_path: Path) -> None:
    store = FactStore(tmp_path / "missing-dir" / "memory.sqlite", namespace="alice")

    with pytest.raises(ToolError, match="memory storage is unavailable"):
        await RememberTool(store).run(RememberInput(fact="Prefers metric units"))
    with pytest.raises(ToolError, match="memory storage is unavailable"):
        await RecallTool(store).run(RecallInput())


@pytest.mark.asyncio
async def test_agent_run_continues_when_storage_fails(tmp_path: Path) -> None:
    store = FactStore(tmp_path / "missing-dir" / "memory.sqlite", namespace="alice")
    model = ScriptedChatModel([[tool_call_message("recall", {"query": "units"})], [final_answer_message("done")]])
    agent = RequirementAgent(llm=model, tools=[RememberTool(store), RecallTool(store)])

    response = await agent.run("What units do I prefer?")

    # The model receives the error as the tool result and goes on to answer.
    assert response.last_message.text == "done"
    sent_results = [
        part.result
        for message in model.inputs[1].messages
        if isinstance(message, ToolMessage)
        for part in message.get_tool_results()
        if part.tool_name == "recall"
    ]
    assert len(sent_results) == 1
    assert "memory storage is unavailable" in sent_results[0]
