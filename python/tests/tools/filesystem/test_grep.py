# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from beeai_framework.tools import ToolError, ToolInputValidationError, ToolRunOptions
from beeai_framework.tools.filesystem import GrepTool, grep_tool


@pytest.fixture
def tool() -> GrepTool:
    return GrepTool()


@pytest.fixture
def ripgrep_process(monkeypatch: pytest.MonkeyPatch) -> Mock:
    process = Mock(returncode=None, communicate=AsyncMock(), wait=AsyncMock())
    monkeypatch.setattr(shutil, "which", lambda _: "rg")
    monkeypatch.setattr(grep_tool.asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    return process


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("returncode", [None, 0])
async def test_ripgrep_timeout(tool: GrepTool, ripgrep_process: Mock, returncode: int | None) -> None:
    ripgrep_process.returncode = returncode
    ripgrep_process.communicate.side_effect = asyncio.Event().wait

    with pytest.raises(ToolError, match="timed out"):
        await tool.run({"pattern": "cat"}, ToolRunOptions(timeout=0.05))

    ripgrep_process.communicate.assert_awaited_once()
    if returncode is None:
        ripgrep_process.kill.assert_called_once_with()
    else:
        ripgrep_process.kill.assert_not_called()
    ripgrep_process.wait.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ripgrep_completed_search(tool: GrepTool, ripgrep_process: Mock) -> None:
    ripgrep_process.returncode = 1
    ripgrep_process.communicate.return_value = (b"", b"")

    result = await tool.run({"pattern": "cat"})

    assert result.to_json_safe() == {"matches": [], "truncated": False, "used_ripgrep": True}
    ripgrep_process.kill.assert_not_called()


@pytest.fixture
def fs_tree(tmp_path: Path) -> Path:
    (tmp_path / "a.py").write_text("x = 1\ny = 'hello world'\nz = 3\n")
    (tmp_path / "b.py").write_text("greeting = 'Hello'\n")
    (tmp_path / "c.txt").write_text("hello again\n")
    return tmp_path


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ripgrep_path(tool: GrepTool, fs_tree: Path) -> None:
    pytest.importorskip("shutil")
    import shutil

    if not shutil.which("rg"):
        pytest.skip("ripgrep not installed on this machine")
    result = await tool.run({"pattern": "hello", "root": str(fs_tree)})
    data = result.to_json_safe()
    assert data["used_ripgrep"] is True
    assert data["matches"]
    assert any("a.py" in m["path"] for m in data["matches"])


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("pattern", ["--help", "--version", "-needle"])
async def test_ripgrep_leading_hyphen_pattern(tool: GrepTool, tmp_path: Path, pattern: str) -> None:
    if not shutil.which("rg"):
        pytest.skip("ripgrep not installed on this machine")
    path = tmp_path / "usage.txt"
    path.write_text(f"usage: app {pattern}\n", encoding="utf-8")
    result = await tool.run({"pattern": pattern, "root": str(tmp_path)})
    data = result.to_json_safe()
    assert data["used_ripgrep"] is True
    assert data["matches"] == [{"path": str(path), "line": 1, "text": f"usage: app {pattern}", "match": pattern}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ripgrep_strips_crlf_line_endings(tool: GrepTool, tmp_path: Path) -> None:
    if not shutil.which("rg"):
        pytest.skip("ripgrep not installed on this machine")
    path = tmp_path / "crlf.txt"
    path.write_bytes(b"first\r\nneedle here\r\nlast\r\n")
    result = await tool.run({"pattern": "needle", "root": str(tmp_path), "context_lines": 1})
    data = result.to_json_safe()
    assert data["used_ripgrep"] is True
    assert data["matches"] == [
        {
            "path": str(path),
            "line": 2,
            "text": "needle here",
            "match": "needle",
            "context_before": ["first"],
            "context_after": ["last"],
        }
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ripgrep_returns_matches_when_a_subdirectory_is_unreadable(tool: GrepTool, tmp_path: Path) -> None:
    if sys.platform == "win32":
        pytest.skip("chmod does not make directories unreadable on Windows")
    if not shutil.which("rg"):
        pytest.skip("ripgrep not installed on this machine")

    path = tmp_path / "readable.txt"
    path.write_text("needle\n", encoding="utf-8")
    unreadable = tmp_path / "unreadable"
    unreadable.mkdir()
    (unreadable / "hidden.txt").write_text("needle\n", encoding="utf-8")
    unreadable.chmod(0)
    try:
        if os.access(unreadable, os.R_OK | os.X_OK):
            pytest.skip("process can still read chmod(0) directories")
        result = await tool.run({"pattern": "needle", "root": str(tmp_path)})
    finally:
        unreadable.chmod(0o700)

    data = result.to_json_safe()
    assert data["used_ripgrep"] is True
    assert data["matches"] == [{"path": str(path), "line": 1, "text": "needle", "match": "needle"}]


@pytest.mark.unit
def test_ripgrep_does_not_consume_parent_stdin(tmp_path: Path) -> None:
    if not shutil.which("rg"):
        pytest.skip("ripgrep not installed on this machine")
    script = """
import asyncio
import sys
from beeai_framework.tools.filesystem import GrepTool

async def main():
    await GrepTool().run({"pattern": "needle", "root": "-"})

asyncio.run(main())
sys.stdout.write(sys.stdin.read())
"""
    process = subprocess.run(
        [sys.executable, "-c", script],
        input="needle\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
        cwd=tmp_path,
    )
    assert process.stdout == "needle\n"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stdlib_fallback(tool: GrepTool, fs_tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import beeai_framework.tools.filesystem.grep_tool as grep_mod

    monkeypatch.setattr(grep_mod.shutil, "which", lambda _name: None)
    result = await tool.run({"pattern": "hello", "root": str(fs_tree)})
    data = result.to_json_safe()
    assert data["used_ripgrep"] is False
    matched_paths = {Path(m["path"]).name for m in data["matches"]}
    assert "a.py" in matched_paths
    assert "c.txt" in matched_paths


_LINE_END_CASES = [(r"\s$", [2]), (r"[^a-z]$", [2]), (r"^$", [3]), (r"clean$", [1])]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
@pytest.mark.parametrize("pattern,expected", _LINE_END_CASES)
async def test_ripgrep_line_end_patterns(tool: GrepTool, tmp_path: Path, pattern: str, expected: list[int]) -> None:
    (tmp_path / "a.txt").write_text("clean\ntrailing \n\nend\n", encoding="utf-8")
    data = (await tool.run({"pattern": pattern, "root": str(tmp_path)})).to_json_safe()
    assert data["used_ripgrep"] is True
    assert [m["line"] for m in data["matches"]] == expected


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("pattern,expected", _LINE_END_CASES)
async def test_stdlib_line_end_patterns_match_ripgrep(
    tool: GrepTool, tmp_path: Path, pattern: str, expected: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The newline is not part of the line, so `\\s$` must only match real trailing whitespace."""
    monkeypatch.setattr("shutil.which", lambda _: None)
    (tmp_path / "a.txt").write_text("clean\ntrailing \n\nend\n", encoding="utf-8")
    data = (await tool.run({"pattern": pattern, "root": str(tmp_path)})).to_json_safe()
    assert data["used_ripgrep"] is False
    assert [m["line"] for m in data["matches"]] == expected


@pytest.mark.unit
@pytest.mark.asyncio
async def test_case_insensitive_stdlib(tool: GrepTool, fs_tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import beeai_framework.tools.filesystem.grep_tool as grep_mod

    monkeypatch.setattr(grep_mod.shutil, "which", lambda _name: None)
    result = await tool.run({"pattern": "hello", "root": str(fs_tree), "case_sensitive": False})
    matched_paths = {Path(m["path"]).name for m in result.to_json_safe()["matches"]}
    assert "b.py" in matched_paths  # matched "Hello" with case-insensitive


@pytest.mark.unit
@pytest.mark.asyncio
async def test_max_results_truncates_stdlib(tool: GrepTool, fs_tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import beeai_framework.tools.filesystem.grep_tool as grep_mod

    monkeypatch.setattr(grep_mod.shutil, "which", lambda _name: None)
    result = await tool.run({"pattern": "hello", "root": str(fs_tree), "max_results": 1})
    data = result.to_json_safe()
    assert len(data["matches"]) == 1
    assert data["truncated"] is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_exact_match_count_is_not_reported_as_truncated_stdlib(
    tool: GrepTool, fs_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """max_results reached is not the same as max_results exceeded.

    fs_tree holds exactly two case-sensitive "hello" matches, so a cap of two
    returns every match there is and nothing was cut off.
    """
    monkeypatch.setattr("shutil.which", lambda _: None)

    result = await tool.run({"pattern": "hello", "root": str(fs_tree), "max_results": 2, "case_sensitive": True})
    data = result.to_json_safe()

    assert data["used_ripgrep"] is False
    assert len(data["matches"]) == 2
    assert data["truncated"] is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_more_matches_than_the_cap_is_still_truncated_stdlib(
    tool: GrepTool, fs_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)

    result = await tool.run({"pattern": "hello", "root": str(fs_tree), "max_results": 1, "case_sensitive": True})
    data = result.to_json_safe()

    assert len(data["matches"]) == 1
    assert data["truncated"] is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_exact_match_count_is_not_reported_as_truncated_ripgrep(tool: GrepTool, fs_tree: Path) -> None:
    if not shutil.which("rg"):
        pytest.skip("ripgrep not installed on this machine")

    result = await tool.run({"pattern": "hello", "root": str(fs_tree), "max_results": 2, "case_sensitive": True})
    data = result.to_json_safe()

    assert data["used_ripgrep"] is True
    assert len(data["matches"]) == 2
    assert data["truncated"] is False


@pytest.fixture
def traceback_file(tmp_path: Path) -> Path:
    path = tmp_path / "app.py"
    path.write_text("def handler():\n    setup()\n    raise ValueError('boom')\n    cleanup()\n")
    return path


@pytest.mark.unit
@pytest.mark.asyncio
async def test_context_lines_stdlib(tool: GrepTool, traceback_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)

    result = await tool.run({"pattern": "raise", "root": str(traceback_file.parent), "context_lines": 1})
    data = result.to_json_safe()

    assert data["used_ripgrep"] is False
    assert data["matches"] == [
        {
            "path": str(traceback_file),
            "line": 3,
            "text": "    raise ValueError('boom')",
            "context_before": ["    setup()"],
            "context_after": ["    cleanup()"],
        }
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_context_lines_ripgrep(tool: GrepTool, traceback_file: Path) -> None:
    if not shutil.which("rg"):
        pytest.skip("ripgrep not installed on this machine")

    result = await tool.run({"pattern": "raise", "root": str(traceback_file.parent), "context_lines": 1})
    data = result.to_json_safe()

    assert data["used_ripgrep"] is True
    assert data["matches"] == [
        {
            "path": str(traceback_file),
            "line": 3,
            "text": "    raise ValueError('boom')",
            "match": "raise",
            "context_before": ["    setup()"],
            "context_after": ["    cleanup()"],
        }
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_context_lines_ripgrep_truncated(tool: GrepTool, tmp_path: Path) -> None:
    if not shutil.which("rg"):
        pytest.skip("ripgrep not installed on this machine")

    path = tmp_path / "log.txt"
    path.write_text("a\nb\nHIT one\nHIT two\ne\n")

    result = await tool.run({"pattern": "HIT", "root": str(tmp_path), "context_lines": 2, "max_results": 1})
    data = result.to_json_safe()

    assert data["truncated"] is True
    assert data["matches"] == [
        {
            "path": str(path),
            "line": 3,
            "text": "HIT one",
            "match": "HIT",
            "context_before": ["a", "b"],
            "context_after": ["HIT two", "e"],
        }
    ]


@pytest.fixture
def nested_tree(tmp_path: Path) -> Path:
    for relative in ["top.py", "app.ts", "src/a.py", "src/pkg/b.py", "src/ui/c.tsx", "lib/src/d.py", "tests/t.py"]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("needle\n", encoding="utf-8")
    return tmp_path


_GLOB_CASES = [
    ("*.py", ["lib/src/d.py", "src/a.py", "src/pkg/b.py", "tests/t.py", "top.py"]),
    ("src/*.py", ["src/a.py"]),
    ("src/**/*.py", ["src/a.py", "src/pkg/b.py"]),
    ("*.{ts,tsx}", ["app.ts", "src/ui/c.tsx"]),
    ("!tests/**", ["app.ts", "lib/src/d.py", "src/a.py", "src/pkg/b.py", "src/ui/c.tsx", "top.py"]),
]


def _relative_paths(data: dict[str, Any], root: Path) -> list[str]:
    return sorted(Path(m["path"]).relative_to(root).as_posix() for m in data["matches"])


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
@pytest.mark.parametrize("glob,expected", _GLOB_CASES)
async def test_ripgrep_glob_is_relative_to_root(
    tool: GrepTool, nested_tree: Path, glob: str, expected: list[str]
) -> None:
    """ripgrep anchors a glob with a slash to its working directory, not to the searched root."""
    result = await tool.run({"pattern": "needle", "root": str(nested_tree), "glob": glob})
    data = result.to_json_safe()
    assert data["used_ripgrep"] is True
    assert _relative_paths(data, nested_tree) == expected


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("glob,expected", _GLOB_CASES)
async def test_stdlib_glob_matches_ripgrep(
    tool: GrepTool, nested_tree: Path, glob: str, expected: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import beeai_framework.tools.filesystem.grep_tool as grep_mod

    monkeypatch.setattr(grep_mod.shutil, "which", lambda _name: None)
    result = await tool.run({"pattern": "needle", "root": str(nested_tree), "glob": glob})
    assert _relative_paths(result.to_json_safe(), nested_tree) == expected


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{"max_results": 0}, {"max_results": -1}, {"context_lines": -1}])
async def test_non_positive_counts_are_rejected(tool: GrepTool, fs_tree: Path, arguments: dict[str, int]) -> None:
    # max_results below 1 used to return no matches with truncated=True, and a
    # negative context_lines was passed through to ripgrep as -A/-B.
    with pytest.raises(ToolInputValidationError):
        await tool.run({"pattern": "needle", "root": str(fs_tree), **arguments})
