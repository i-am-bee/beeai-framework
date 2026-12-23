# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from beeai_framework.tools.errors import ToolInputValidationError
from beeai_framework.tools.filesystem import GlobTool


@pytest.fixture
def tool() -> GlobTool:
    return GlobTool()


@pytest.fixture
def fs_tree(tmp_path: Path) -> Path:
    (tmp_path / "a.py").write_text("")
    (tmp_path / "b.py").write_text("")
    (tmp_path / "c.txt").write_text("")
    (tmp_path / ".hidden.py").write_text("")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.py").write_text("")
    (tmp_path / ".hiddendir").mkdir()
    (tmp_path / ".hiddendir" / "e.py").write_text("")
    return tmp_path


@pytest.mark.unit
@pytest.mark.asyncio
async def test_recursive_glob(tool: GlobTool, fs_tree: Path) -> None:
    result = await tool.run({"pattern": "**/*.py", "root": str(fs_tree)})
    names = sorted(Path(p).name for p in result.to_json_safe()["matches"])
    assert names == ["a.py", "b.py", "d.py"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_hidden_files_excluded_by_default(tool: GlobTool, fs_tree: Path) -> None:
    result = await tool.run({"pattern": "**/*.py", "root": str(fs_tree)})
    for p in result.to_json_safe()["matches"]:
        assert not any(part.startswith(".") for part in Path(p).relative_to(fs_tree).parts)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_hidden_files_opt_in(tool: GlobTool, fs_tree: Path) -> None:
    result = await tool.run({"pattern": "**/*.py", "root": str(fs_tree), "include_hidden": True})
    names = {Path(p).name for p in result.to_json_safe()["matches"]}
    assert ".hidden.py" in names
    assert "e.py" in names


@pytest.mark.unit
@pytest.mark.asyncio
async def test_limit_truncates(tool: GlobTool, fs_tree: Path) -> None:
    result = await tool.run({"pattern": "**/*", "root": str(fs_tree), "limit": 1})
    data = result.to_json_safe()
    assert len(data["matches"]) == 1
    assert data["truncated"] is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_exact_match_count_is_not_reported_as_truncated(tool: GlobTool, fs_tree: Path) -> None:
    """limit reached is not the same as limit exceeded.

    fs_tree has exactly three non-hidden ``*.py`` files, so a cap of three
    returns every match there is and nothing was cut off.
    """
    result = await tool.run({"pattern": "**/*.py", "root": str(fs_tree), "limit": 3})
    data = result.to_json_safe()
    assert len(data["matches"]) == 3
    assert data["truncated"] is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_more_matches_than_the_cap_is_still_truncated(tool: GlobTool, fs_tree: Path) -> None:
    result = await tool.run({"pattern": "**/*.py", "root": str(fs_tree), "limit": 2})
    data = result.to_json_safe()
    assert len(data["matches"]) == 2
    assert data["truncated"] is True


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1])
async def test_non_positive_limit_is_rejected(tool: GlobTool, fs_tree: Path, limit: int) -> None:
    # A cap below 1 used to return no matches with truncated=True, which reads
    # as "matches exist but were cut off" rather than "the input was invalid".
    with pytest.raises(ToolInputValidationError):
        await tool.run({"pattern": "**/*.py", "root": str(fs_tree), "limit": limit})
