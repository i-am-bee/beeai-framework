# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from contextvars import Context
from pathlib import Path
from typing import Any

import pytest

from beeai_framework.tools.errors import ToolError, ToolInputValidationError
from beeai_framework.tools.filesystem import (
    FileBackend,
    FileEditTool,
    FileReadTool,
    LocalFileBackend,
    get_file_backend,
    setup_file_backend,
)


@pytest.mark.unit
@pytest.mark.parametrize("operation", ["read", "overwrite", "replace"])
def test_local_default_in_new_context(tmp_path: Path, operation: str) -> None:
    target = tmp_path / "a.txt"
    target.write_text("before\n")

    async def run() -> None:
        if operation == "read":
            result = await FileReadTool().run({"path": str(target)})
            assert result.get_text_content() == "before\n"
        else:
            arguments: dict[str, Any] = {"path": str(target), "mode": operation}
            arguments.update({"content": "after\n"} if operation == "overwrite" else {"old": "before", "new": "after"})
            await FileEditTool().run(arguments)
            assert target.read_text() == "after\n"

    Context().run(asyncio.run, run())


@pytest.mark.unit
def test_backend_cleanup_in_new_context(tmp_path: Path) -> None:
    context = Context()
    backend = LocalFileBackend()
    nested_backend = LocalFileBackend()
    cleanup = context.run(setup_file_backend, backend)
    try:
        assert context.run(get_file_backend) is backend
        assert Context().run(get_file_backend) is not backend
        nested_cleanup = context.run(setup_file_backend, nested_backend)
        try:
            assert context.run(get_file_backend) is nested_backend
        finally:
            context.run(nested_cleanup)
        assert context.run(get_file_backend) is backend
    finally:
        context.run(cleanup)

    target = tmp_path / "a.txt"
    target.write_text("restored\n")

    async def read() -> None:
        result = await FileReadTool().run({"path": str(target)})
        assert result.get_text_content() == "restored\n"

    context.run(asyncio.run, read())


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_local_default(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("line1\nline2\nline3\n")
    result = await FileReadTool().run({"path": str(target)})
    assert result.get_text_content() == "line1\nline2\nline3\n"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_line_and_limit(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("a\nb\nc\nd\n")
    result = await FileReadTool().run({"path": str(target), "line": 2, "limit": 2})
    assert result.get_text_content() == "b\nc\n"


# A form feed (as in GNU-style sources) or U+2028 in a file: `str.splitlines` would break
# there, so read_file(line=N) returned different lines than the line numbers grep reports.
@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["\x0c", "\u2028", "\x85"])
async def test_read_line_numbers_ignore_non_newline_separators(tmp_path: Path, separator: str) -> None:
    target = tmp_path / "a.txt"
    target.write_text(f"alpha\n{separator}beta\ngamma\n", encoding="utf-8", newline="\n")
    result = await FileReadTool().run({"path": str(target), "line": 3, "limit": 1})
    assert result.get_text_content() == "gamma\n"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_diff_line_numbers_ignore_form_feed(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("one\n\x0ctwo\nthree\nfour\n", encoding="utf-8", newline="\n")
    result = await FileEditTool().run({"path": str(target), "mode": "replace", "old": "four", "new": "4"})
    assert "@@ -1,4 +1,4 @@" in result.result["diff"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_requires_absolute_path() -> None:
    with pytest.raises(ToolInputValidationError):
        await FileReadTool().run({"path": "relative.txt"})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="File not found"):
        await FileReadTool().run({"path": str(tmp_path / "missing.txt")})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("old content\n")
    result = await FileEditTool().run({"mode": "overwrite", "path": str(target), "content": "new content\n"})
    assert target.read_text() == "new content\n"
    assert result.to_json_safe()["mode"] == "overwrite"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_replace_single_occurrence(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("x = 1\ny = 'hello'\n")
    result = await FileEditTool().run(
        {"mode": "replace", "path": str(target), "old": "hello", "new": "world", "expected_occurrences": 1}
    )
    assert target.read_text() == "x = 1\ny = 'world'\n"
    diff = result.to_json_safe()["diff"]
    assert "-y = 'hello'" in diff
    assert "+y = 'world'" in diff


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_replace_occurrence_mismatch_fails(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("a\na\n")
    with pytest.raises(ToolError, match="found 2"):
        await FileEditTool().run(
            {"mode": "replace", "path": str(target), "old": "a", "new": "b", "expected_occurrences": 1}
        )
    assert target.read_text() == "a\na\n"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_replace_rejects_empty_old(tmp_path: Path) -> None:
    # An empty old matches between every character, so it would pass the occurrence check and
    # corrupt the file instead of failing.
    target = tmp_path / "a.py"
    target.write_text("hello\n")
    with pytest.raises(ToolInputValidationError):
        await FileEditTool().run(
            {"mode": "replace", "path": str(target), "old": "", "new": "X", "expected_occurrences": 6}
        )
    assert target.read_text() == "hello\n"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_overwrite_accepts_empty_old(tmp_path: Path) -> None:
    # Models often send "" for the arguments of the other mode.
    target = tmp_path / "a.py"
    target.write_text("hello\n")
    await FileEditTool().run({"mode": "overwrite", "path": str(target), "content": "new\n", "old": "", "new": ""})
    assert target.read_text() == "new\n"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_replace_rejects_negative_expected_occurrences(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("hello\n")
    with pytest.raises(ToolInputValidationError):
        await FileEditTool().run(
            {"mode": "replace", "path": str(target), "old": "hello", "new": "world", "expected_occurrences": -1}
        )
    assert target.read_text() == "hello\n"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tools_route_through_installed_backend() -> None:
    """Swap in a stub backend via `setup_file_backend` and confirm both tools use it."""

    class StubBackend(FileBackend):
        def __init__(self) -> None:
            self.reads: list[dict[str, Any]] = []
            self.writes: list[dict[str, Any]] = []
            self.store: dict[str, str] = {"/tmp/virtual.txt": "hello\n"}

        async def read_text(self, path: str, *, line: int | None = None, limit: int | None = None) -> str:
            self.reads.append({"path": path, "line": line, "limit": limit})
            return self.store.get(path, "")

        async def write_text(self, path: str, content: str) -> None:
            self.writes.append({"path": path, "content": content})
            self.store[path] = content

    stub = StubBackend()
    cleanup = setup_file_backend(stub)
    try:
        read = await FileReadTool().run({"path": "/tmp/virtual.txt"})
        assert read.get_text_content() == "hello\n"
        assert stub.reads == [{"path": "/tmp/virtual.txt", "line": None, "limit": None}]

        await FileEditTool().run({"mode": "replace", "path": "/tmp/virtual.txt", "old": "hello", "new": "world"})
        assert stub.writes == [{"path": "/tmp/virtual.txt", "content": "world\n"}]
    finally:
        cleanup()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_local_backend_reads_and_writes_utf8(tmp_path: Path) -> None:
    # The locale encoding (cp1252 on Windows) would hand the model mojibake and reject non-Latin-1 text.
    target = tmp_path / "notes.md"
    target.write_bytes("# Café\nprice: 5 € → 10 €\n日本語\n".encode())

    read = await FileReadTool().run({"path": str(target)})
    assert read.get_text_content() == "# Café\nprice: 5 € → 10 €\n日本語\n"

    await FileEditTool().run({"path": str(target), "mode": "replace", "old": "→ 10 €", "new": "→ 12 € ✓"})
    assert "price: 5 € → 12 € ✓".encode() in target.read_bytes()

    created = tmp_path / "new.md"
    await FileEditTool().run({"path": str(created), "mode": "overwrite", "content": "naïve ✓\n"})
    assert created.read_bytes().decode("utf-8").strip() == "naïve ✓"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
async def test_edit_replace_keeps_line_endings(tmp_path: Path, newline: str) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(newline.join(["one", "two", "three", ""]).encode())

    result = await FileEditTool().run({"path": str(target), "mode": "replace", "old": "two", "new": "2"})

    assert target.read_bytes() == newline.join(["one", "2", "three", ""]).encode()
    assert result.to_json_safe()["diff"].count("\n-") == 1


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
async def test_edit_overwrite_keeps_line_endings(tmp_path: Path, newline: str) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(newline.join(["one", "two", ""]).encode())

    await FileEditTool().run({"path": str(target), "mode": "overwrite", "content": "uno\ndos\n"})

    assert target.read_bytes() == newline.join(["uno", "dos", ""]).encode()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{"line": 0}, {"line": -1}, {"limit": 0}, {"limit": -1}])
async def test_read_rejects_non_positive_line_and_limit(tmp_path: Path, arguments: dict[str, int]) -> None:
    # `line` is 1-based and `limit` caps the lines returned; zero or negative
    # values used to slice from the end of the file instead of failing.
    target = tmp_path / "a.txt"
    target.write_text("a\nb\nc\n")
    with pytest.raises(ToolInputValidationError):
        await FileReadTool().run({"path": str(target), **arguments})
