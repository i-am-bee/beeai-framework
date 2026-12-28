# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from typing import Any, TypeVar

from beeai_framework.errors import FrameworkError
from beeai_framework.tools import AnyTool, StringToolOutput, Tool

T = TypeVar("T", bound=Any)

TargetType = str | type[AnyTool] | AnyTool
MultiTargetType = Sequence[TargetType] | TargetType


class ToolCallDeniedOutput(StringToolOutput):
    """Stands in for the output of a tool call that was not permitted, so the tool did not run."""


def _extract_targets(
    target: MultiTargetType | None,
) -> set[str | type | AnyTool]:
    targets = (
        list(target)
        if isinstance(target, Sequence) and not isinstance(target, str)
        else [target]
        if target is not None
        else []
    )
    return set(targets)


_HaystackValue = str | type | AnyTool


def _assert_all_rules_found(
    targets: set[_HaystackValue],
    tools: list[AnyTool],
) -> None:
    for target in targets:
        for tool in tools:
            if _target_seen_in(tool, {target}):
                break
        else:
            raise ValueError(
                f"Tool '{target}' is specified as 'source', 'before', 'after' or 'force_after' but not found."
            )


def _target_seen_in(
    target: AnyTool | None,
    haystack: set[_HaystackValue] | _HaystackValue,
) -> _HaystackValue | None:
    if target is None:
        return None

    if not isinstance(haystack, set):
        haystack = {haystack}

    for needle in haystack:
        if isinstance(needle, str) and needle == target.name:
            return needle
        if isinstance(needle, type) and isinstance(target, needle):
            return needle
        # Agent.clone() and HandoffTool replace the tools with clones, so a tool instance also matches its clones.
        if isinstance(needle, Tool) and (
            needle is target or (type(needle) is type(target) and needle.name == target.name)
        ):
            return needle

    return None


def _assert_targets_exist(
    targets: list[AnyTool],
    allowed: set[str | type | AnyTool],
) -> None:
    """Checks if all in received are in allowed."""

    if not allowed:
        return

    for r in targets:
        for t in allowed:
            if _target_seen_in(r, {t}):
                break
        else:
            raise FrameworkError(f"Tool '{r}' was not found in {allowed}!", is_fatal=True, is_retryable=False)


def _extract_target_name(target: TargetType) -> str:
    if isinstance(target, str):
        return target
    elif isinstance(target, Tool):
        return target.name
    else:
        return target.__qualname__
