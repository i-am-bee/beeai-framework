# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from contextlib import suppress
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, Field

from beeai_framework.context import RunContext
from beeai_framework.emitter.emitter import Emitter
from beeai_framework.tools import JSONToolOutput
from beeai_framework.tools.errors import ToolError
from beeai_framework.tools.tool import Tool
from beeai_framework.tools.types import ToolRunOptions

_DEFAULT_SKIP_DIRS = frozenset({".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".tox"})


def _add_context(match: dict[str, Any], lines: dict[int, str], context_lines: int) -> None:
    """Attach up to `context_lines` lines before and after a match, read from `lines` (line number -> text)."""
    line = match["line"]
    match["context_before"] = [lines[n] for n in range(line - context_lines, line) if n in lines]
    match["context_after"] = [lines[n] for n in range(line + 1, line + context_lines + 1) if n in lines]


def _glob_regex(glob: str) -> re.Pattern[str]:
    """Translate one ripgrep (gitignore-style) glob into a regex over a root-relative POSIX path."""
    if "{" in glob and "}" in glob:
        start = glob.index("{")
        end = glob.index("}", start)
        alternatives = "|".join(
            _glob_regex(glob[:start] + alt + glob[end + 1 :]).pattern for alt in glob[start + 1 : end].split(",")
        )
        return re.compile(f"(?:{alternatives})")
    # Like .gitignore, a glob without a slash matches a name at any depth.
    anchored = "/" in glob.rstrip("/")
    glob = glob.strip("/") if anchored else glob.rstrip("/")
    out: list[str] = []
    i = 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        elif glob[i] == "[" and "]" in glob[i + 1 :]:
            end = glob.index("]", i + 1)
            body = glob[i + 1 : end]
            out.append("[" + ("^" + body[1:] if body.startswith("!") else body) + "]")
            i = end + 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return re.compile(("" if anchored else "(?:.*/)?") + "".join(out))


def _glob_matches(relative_path: str, glob: str) -> bool:
    """Match a root-relative POSIX file path against `glob` the way `rg --glob` run from the root does.

    A plain glob keeps only the files it matches; a glob starting with `!` drops
    the files it matches and everything under a directory it matches.
    """
    if glob.startswith("!"):
        regex = _glob_regex(glob[1:])
        parts = relative_path.split("/")
        return not any(regex.fullmatch("/".join(parts[:n])) for n in range(1, len(parts) + 1))
    return _glob_regex(glob).fullmatch(relative_path) is not None


class GrepToolInput(BaseModel):
    pattern: str = Field(description="Regular expression to search for.")
    root: str = Field(default=".", description="Directory to search from.")
    glob: str | None = Field(default=None, description="Optional glob filter (e.g. '*.py').")
    case_sensitive: bool = Field(default=True, description="Match case. Disable for case-insensitive search.")
    max_results: int = Field(default=500, ge=1, description="Cap total matches returned.")
    context_lines: int = Field(default=0, ge=0, description="Lines of context to include before and after each match.")


class GrepTool(Tool[GrepToolInput, ToolRunOptions, JSONToolOutput[dict[str, Any]]]):
    """Recursively search files for a regex pattern.

    Uses ripgrep (`rg`) when it's on `$PATH` for speed and `.gitignore` honoring;
    falls back to a pure-Python walk when it isn't. The output shape is the same
    either way — `{"matches": [{"path", "line", "text"}...], "truncated", "used_ripgrep"}`.
    With `context_lines` set, each match also has `context_before` and `context_after`
    lists holding the text of up to that many neighbouring lines.
    """

    name = "grep"
    description = "Recursively search files for a regex. Uses ripgrep when available, stdlib otherwise."
    input_schema = GrepToolInput

    async def clone(self) -> Self:
        cloned = type(self)(options=self.options)
        cloned._cache = await self.cache.clone()
        cloned.middlewares.extend(self.middlewares)
        return cloned

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["tool", "filesystem", "grep"], creator=self)

    async def _run(
        self, input: GrepToolInput, options: ToolRunOptions | None, context: RunContext
    ) -> JSONToolOutput[dict[str, Any]]:
        if shutil.which("rg"):
            return await self._run_ripgrep(input)
        return await self._run_python(input)

    async def _run_ripgrep(self, input: GrepToolInput) -> JSONToolOutput[dict[str, Any]]:
        # Ask for one more than needed, so a result set that exactly fills
        # max_results is not mistaken for a truncated one.
        args = ["rg", "--json", "--line-number", f"--max-count={input.max_results + 1}"]
        if not input.case_sensitive:
            args.append("-i")
        if input.context_lines:
            args.extend(["-A", str(input.context_lines), "-B", str(input.context_lines)])
        if input.glob:
            args.extend(["--glob", input.glob])
        # ripgrep matches a glob such as "src/**" against paths relative to its
        # working directory, so search "." from inside a root directory.
        root_dir = os.path.expanduser(input.root) if os.path.isdir(os.path.expanduser(input.root)) else None
        args.extend(["--", input.pattern, "." if root_dir else input.root])

        process = await asyncio.create_subprocess_exec(
            *args,
            cwd=root_dir,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        # Keep draining both pipes until the child exits, even if the tool times out.
        communication = asyncio.create_task(process.communicate())
        try:
            stdout_bytes, stderr_bytes = await asyncio.shield(communication)
        except asyncio.CancelledError:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.wait()
            communication.cancel()
            await asyncio.gather(communication, return_exceptions=True)
            raise
        if process.returncode not in (0, 1):
            searches = 0
            for raw_line in stdout_bytes.splitlines():
                try:
                    event = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "summary":
                    searches = event.get("data", {}).get("stats", {}).get("searches", 0) or 0

            # rg can exit 2 after a partial search when some paths are unreadable.
            if searches == 0:
                raise ToolError(f"ripgrep failed (exit {process.returncode}): {stderr_bytes.decode(errors='replace')}")

        matches: list[dict[str, Any]] = []
        # Text of every match and context line ripgrep printed, per file.
        lines_by_path: dict[str, dict[int, str]] = {}
        for raw_line in stdout_bytes.splitlines():
            if not raw_line:
                continue
            try:
                event = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if event.get("type") not in ("match", "context"):
                continue
            data = event.get("data", {})
            path_text = data.get("path", {}).get("text", "")
            if root_dir:
                # Report paths under the root, as a search of the root itself would.
                path_text = os.path.join(root_dir, path_text.removeprefix("." + os.sep))
            # ripgrep keeps the line terminator, including the "\r" of a CRLF file.
            line_text = data.get("lines", {}).get("text", "").removesuffix("\n").removesuffix("\r")
            lines_by_path.setdefault(path_text, {})[data.get("line_number")] = line_text
            # Past the cap, keep reading so the last match still gets its after-context.
            if event["type"] == "context" or len(matches) > input.max_results:
                continue
            for sub in data.get("submatches", []):
                matches.append(
                    {
                        "path": path_text,
                        "line": data.get("line_number"),
                        "text": line_text,
                        "match": sub.get("match", {}).get("text", ""),
                    }
                )
                if len(matches) > input.max_results:
                    break

        truncated = len(matches) > input.max_results
        matches = matches[: input.max_results]
        if input.context_lines:
            for match in matches:
                _add_context(match, lines_by_path[match["path"]], input.context_lines)
        return JSONToolOutput({"matches": matches, "truncated": truncated, "used_ripgrep": True})

    async def _run_python(self, input: GrepToolInput) -> JSONToolOutput[dict[str, Any]]:
        flags = 0 if input.case_sensitive else re.IGNORECASE
        try:
            regex = re.compile(input.pattern, flags)
        except re.error as e:
            raise ToolError(f"Invalid regex: {e}") from e

        root = Path(input.root).expanduser().resolve()
        matches: list[dict[str, Any]] = []
        truncated = False
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if any(part in _DEFAULT_SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            if input.glob and not _glob_matches(path.relative_to(root).as_posix(), input.glob):
                continue
            try:
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    # Like ripgrep, match without the newline, which `\s` and `[^x]` would otherwise match.
                    lines = {n: line.rstrip("\n") for n, line in enumerate(fh, start=1)}
                for line_no, line in lines.items():
                    if regex.search(line):
                        match = {"path": str(path), "line": line_no, "text": line}
                        if input.context_lines:
                            _add_context(match, lines, input.context_lines)
                        matches.append(match)
                        if len(matches) > input.max_results:
                            truncated = True
                            break
            except (OSError, UnicodeError):
                continue
            if truncated:
                break

        return JSONToolOutput({"matches": matches[: input.max_results], "truncated": truncated, "used_ripgrep": False})
