"""Remember selected facts across runs with explicit save/recall tools.

``BaseMemory`` holds the messages of one conversation. Facts that should outlive
a run — a user's preference, a project decision — fit better behind two tools:
``remember`` stores one short fact and ``recall`` looks facts up again. Only
what is passed to ``remember`` is persisted; transcripts, prompts and tool
output are not.

``FactStore`` keeps the facts in a local SQLite file (standard library only),
scoped by a ``namespace`` such as a user or project id. Swap it for any other
storage with the same two methods. A storage failure is raised as a
``ToolError``, so the agent sees the error message and the run continues.

Run the example twice: the second run recalls the facts saved by the first.
Set ``DURABLE_MEMORY_PATH`` to choose where the SQLite file is kept.
"""

import asyncio
import os
import re
import sqlite3
import sys
import tempfile
import traceback
from contextlib import closing
from pathlib import Path

from pydantic import BaseModel, Field

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import ChatModel
from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter
from beeai_framework.errors import FrameworkError
from beeai_framework.middleware.trajectory import GlobalTrajectoryMiddleware
from beeai_framework.tools import StringToolOutput, Tool, ToolError, ToolRunOptions

DB_PATH = Path(os.getenv("DURABLE_MEMORY_PATH", Path(tempfile.gettempdir()) / "beeai-durable-memory.sqlite"))


class Fact(BaseModel):
    id: int
    text: str
    created_at: str


class FactStore:
    """Facts in a local SQLite file, one namespace per user or project."""

    def __init__(self, path: Path, *, namespace: str) -> None:
        self.path = Path(path)
        self.namespace = namespace

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS facts ("
            " id INTEGER PRIMARY KEY,"
            " namespace TEXT NOT NULL,"
            " text TEXT NOT NULL,"
            " created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,"
            " UNIQUE (namespace, text))"
        )
        return connection

    def add(self, text: str) -> bool:
        """Store a fact. Returns ``False`` if the namespace already holds it."""
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO facts (namespace, text) VALUES (?, ?)", (self.namespace, text.strip())
            )
            return cursor.rowcount == 1

    def search(self, query: str | None = None, *, limit: int = 5) -> list[Fact]:
        """Return facts that share the most words with *query*, newest first. No query returns the newest."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT id, text, created_at FROM facts WHERE namespace = ? ORDER BY id DESC", (self.namespace,)
            ).fetchall()
        facts = [Fact(id=row[0], text=row[1], created_at=row[2]) for row in rows]

        terms = _words(query or "")
        if not terms:
            return facts[:limit]

        scored = [(len(terms & _words(fact.text)), fact) for fact in facts]
        matches = sorted((item for item in scored if item[0] > 0), key=lambda item: item[0], reverse=True)
        return [fact for _, fact in matches[:limit]]


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"\w+", text.lower()) if len(word) > 2}


class RememberInput(BaseModel):
    fact: str = Field(
        min_length=1,
        max_length=500,
        description="One short, self-contained fact to keep for later runs, e.g. 'Prefers metric units'.",
    )


class RecallInput(BaseModel):
    query: str | None = Field(default=None, description="Words to look for. Omit to get the most recently saved facts.")
    limit: int = Field(default=5, ge=1, le=20, description="Maximum number of facts to return.")


class RememberTool(Tool[RememberInput, ToolRunOptions, StringToolOutput]):
    name = "remember"
    description = (
        "Save one durable fact about the user or project so it is available in later conversations. "
        "Use it only for stable facts the user wants kept. Never save secrets, credentials or whole messages."
    )
    input_schema = RememberInput

    def __init__(self, store: FactStore) -> None:
        super().__init__()
        self.store = store

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["tool", "example", "remember"], creator=self)

    async def _run(self, input: RememberInput, options: ToolRunOptions | None, context: RunContext) -> StringToolOutput:
        try:
            added = await asyncio.to_thread(self.store.add, input.fact)
        except (sqlite3.Error, OSError) as e:
            raise ToolError(f"Could not save the fact, memory storage is unavailable: {e}", cause=e) from e
        return StringToolOutput(result="Saved." if added else "Already saved.")


class RecallTool(Tool[RecallInput, ToolRunOptions, StringToolOutput]):
    name = "recall"
    description = "Look up durable facts saved in earlier conversations about the user or project."
    input_schema = RecallInput

    def __init__(self, store: FactStore) -> None:
        super().__init__()
        self.store = store

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["tool", "example", "recall"], creator=self)

    async def _run(self, input: RecallInput, options: ToolRunOptions | None, context: RunContext) -> StringToolOutput:
        try:
            facts = await asyncio.to_thread(self.store.search, input.query, limit=input.limit)
        except (sqlite3.Error, OSError) as e:
            raise ToolError(f"Could not read saved facts, memory storage is unavailable: {e}", cause=e) from e
        if not facts:
            return StringToolOutput(result="No saved facts match.")
        return StringToolOutput(result="\n".join(f"- {fact.text} (saved {fact.created_at} UTC)" for fact in facts))


async def main() -> None:
    store = FactStore(DB_PATH, namespace="user-123")
    remember, recall = RememberTool(store), RecallTool(store)

    # The application can use the tools directly, without an LLM.
    print(f"Memory file: {DB_PATH}")
    previous = await recall.run(RecallInput())
    print(f"Facts saved by earlier runs:\n{previous.get_text_content()}\n")

    saved = await remember.run(RememberInput(fact="Prefers metric units"))
    print(f"remember('Prefers metric units') -> {saved.get_text_content()}\n")

    # Each agent below starts with empty conversation memory; the facts come from the store.
    def create_agent() -> RequirementAgent:
        return RequirementAgent(
            llm=ChatModel.from_name("ollama:granite4:micro"),
            tools=[remember, recall],
            instructions=[
                "Before you answer, call `recall` to look up what you know about the user.",
                "Call `remember` only when the user asks you to remember something.",
            ],
        )

    for prompt in [
        "Please remember that my favourite cuisine is Italian.",
        "Suggest a dinner for me tonight, and say how much pasta to buy for two in my preferred units.",
    ]:
        print(f"User: {prompt}")
        response = await create_agent().run(prompt).middleware(GlobalTrajectoryMiddleware(pretty=True))
        print("Agent 🤖 : ", response.last_message.text, "\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except FrameworkError as e:
        traceback.print_exc()
        sys.exit(e.explain())
