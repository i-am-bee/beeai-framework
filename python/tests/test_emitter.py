# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import gc
import re
import time
import weakref
from collections.abc import Callable
from typing import Any

import pytest

from beeai_framework.emitter import EmitterOptions, EventTrace
from beeai_framework.emitter.emitter import Emitter, EventMeta
from beeai_framework.emitter.errors import EmitterError


@pytest.mark.unit
def test_initialization() -> None:
    creator = object()
    emitter = Emitter(group_id="test_group", namespace=["test_namespace"], creator=creator)
    assert emitter._group_id == "test_group"
    assert emitter.namespace == ["test_namespace"]
    assert emitter.creator is creator
    assert emitter.context == {}
    assert emitter.trace is None
    assert emitter.events == {}


@pytest.mark.unit
def test_root_initialization() -> None:
    emitter = Emitter.root()
    assert emitter is Emitter.root()  # caching
    assert emitter.creator is not None
    assert emitter.namespace == []


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("match_nested", [None, False, True])
async def test_pipe_filters_descendant_runs_unless_requested(match_nested: bool | None) -> None:
    source = Emitter(trace=EventTrace(id="group", run_id="parent"))
    child = source.child(trace=EventTrace(id="group", run_id="child", parent_run_id="parent"))
    target = Emitter()
    received: list[str] = []
    target.on("*.*", lambda data, _: received.append(data))
    if match_nested is None:
        source.pipe(target)
    else:
        source.pipe(target, match_nested=match_nested)

    await source.emit("update", "parent")
    await child.emit("update", "child")

    assert received == (["parent", "child"] if match_nested else ["parent"])


@pytest.mark.unit
def test_create_child() -> None:
    creator = object()
    parent_emitter = Emitter(group_id="parent_group", namespace=["parent"], creator=creator)
    child_emitter = parent_emitter.child(
        group_id="child_group", namespace=["child_child_namespace"], context={"key": "value"}
    )
    assert child_emitter._group_id == "child_group"
    assert child_emitter.namespace == ["child_child_namespace", "parent"]
    assert child_emitter.context["key"] == "value"
    assert child_emitter.creator is creator


@pytest.mark.unit
@pytest.mark.asyncio
async def test_emit_invalid_name() -> None:
    emitter = Emitter()

    with pytest.raises(EmitterError):
        await emitter.emit("!!!invalid_name", None)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_clone() -> None:
    emitter = Emitter(group_id="test_group", namespace=["namespace"], context={"key": "value"})
    clone = await emitter.clone()

    assert clone.namespace is not emitter.namespace
    assert clone.context is not emitter.context
    assert clone.events is not emitter.events


@pytest.mark.unit
@pytest.mark.asyncio
async def test_clone_preserves_group_id() -> None:
    emitter = Emitter(group_id="test_group", namespace=["namespace"])
    clone = await emitter.clone()

    assert clone._group_id == "test_group"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_clone_keeps_absent_group_id_absent() -> None:
    # Agents build their emitter without a group id, so the clone must not turn
    # the absent value into something truthy.
    emitter = Emitter(namespace=["namespace"])
    assert emitter._group_id is None

    clone = await emitter.clone()

    assert clone._group_id is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_clone_emits_events_without_a_group_id() -> None:
    emitter = Emitter(namespace=["app"])
    clone = await emitter.clone()

    group_ids: list[str | None] = []
    clone.on("*", lambda _, event: group_ids.append(event.group_id))
    await clone.emit("a", 1)

    assert group_ids == [None]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_child_of_clone_inherits_absent_group_id() -> None:
    emitter = Emitter(namespace=["app"])
    clone = await emitter.clone()

    child = clone.child(namespace=["child"])

    assert child._group_id is None


class TestEventsPropagation:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_events_from_children(self) -> None:
        root_calls = []
        root_all_calls = []
        children_calls = []

        root = Emitter(namespace=["app"])
        assert root.namespace == ["app"]

        root.on("*", lambda data, event: root_calls.append([event.name, data]))
        root.on("*.*", lambda data, event: root_all_calls.append([event.path, data]))
        await root.emit("a", 1)
        assert root_calls == [["a", 1]]
        assert root_all_calls == [["app.a", 1]]

        children = root.child(namespace=["child"])
        assert children.namespace == ["child", "app"]
        children.on("*", lambda data, event: children_calls.append([event.name, data]))
        await children.emit("b", 1)
        assert children_calls == [["b", 1]]
        assert root_calls == [["a", 1]]  # no change
        assert root_all_calls == [["app.a", 1], ["child.app.b", 1]]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_by_name(self) -> None:
        emitter, calls = Emitter(), []

        emitter.on("a", lambda data, __: calls.append(data))
        await emitter.emit("a", 1)
        assert calls == [1], "No events matched"

        emitter.off("a")
        await emitter.emit("a", 1)

        assert calls == [1]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_by_function_decorator(self) -> None:
        emitter, calls = Emitter(), []

        @emitter.on("a")
        def handler(data: Any, __: Any) -> None:
            calls.append(data)

        await emitter.emit("a", 1)
        assert calls == [1]

        emitter.off(callback=handler)
        await emitter.emit("a", 1)

        assert calls == [1]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_no_params(self) -> None:
        emitter, calls = Emitter(), []

        emitter.on(lambda _: True, lambda _, __: calls.append(1))
        emitter.on("*", lambda _, __: calls.append(2))
        emitter.on("*.*", lambda _, __: calls.append(3))

        await emitter.emit("a", "a")
        calls.sort()
        assert calls == [1, 2, 3]

        emitter.off()
        await emitter.emit("a", "a")

        assert calls == [1, 2, 3]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_destroy(self) -> None:
        emitter, calls = Emitter(), []

        emitter.on(lambda _: True, lambda _, __: calls.append(1))
        await emitter.emit("c", "c")
        assert calls == [1]

        emitter.destroy()
        await emitter.emit("c", "c")
        assert calls == [1]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_function(self) -> None:
        emitter, calls = Emitter(), []

        def matcher(_: EventMeta) -> bool:
            return True

        def callback(data: Any, meta: EventMeta) -> None:
            nonlocal calls
            calls.append(data)

        emitter.on(matcher, callback)
        emitter.off(lambda _: True)  # matchers are different

        await emitter.emit("a", 1)
        assert calls == [1]

        emitter.on(matcher, callback)
        emitter.off(matcher, callback=lambda data, __: calls.append(data))  # callbacks are different
        await emitter.emit("a", 2)

        assert calls == [1, 2, 2]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_regex(self) -> None:
        emitter, calls = Emitter(), []

        emitter.on(r"c", lambda data, __: calls.append(data))
        await emitter.emit("c", 1)

        assert calls == [1]
        emitter.off(r"c")

        await emitter.emit("c", "c")
        assert calls == [1]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_off_compiled_regex_only_removes_matching(self) -> None:
        emitter, calls_a, calls_b = Emitter(), [], []
        emitter.on(re.compile("aaa"), lambda data, __: calls_a.append(data))
        emitter.on(re.compile("bbb"), lambda data, __: calls_b.append(data))

        # Removing the "bbb" listener must not remove the unrelated "aaa" one...
        emitter.off(re.compile("bbb"))
        await emitter.emit("aaa", 1)
        # ...and the "bbb" listener must actually be gone (emitting it is a no-op).
        await emitter.emit("bbb", 2)

        assert calls_a == [1]
        assert calls_b == []

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_compiled_regex_matches_anywhere_in_path(self) -> None:
        # A compiled regex should match anywhere in the event path (like the
        # TypeScript sibling's `.test()`), not only when anchored at the start.
        root = Emitter.root()
        hits: list[str] = []
        root.on(
            re.compile(r"watsonx"),
            lambda _, event: hits.append(event.path),
            EmitterOptions(match_nested=True),
        )
        await root.child(namespace=["backend", "watsonx", "chat"]).emit("start", 1)
        assert hits == ["backend.watsonx.chat.start"]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_options(self) -> None:
        emitter, calls = Emitter(), []

        emitter.on(
            "*.*",
            lambda data, __: calls.append(data),
            options=EmitterOptions(match_nested=False, is_blocking=False, once=False),
        )
        emitter.off(
            options=EmitterOptions(match_nested=True, is_blocking=True, once=True),
        )
        emitter.off(options=EmitterOptions())
        await emitter.emit("c", 1)
        assert calls == [1]

        emitter.off(
            options=EmitterOptions(match_nested=False, is_blocking=False, once=False),
        )

        await emitter.emit("c", 1)
        assert calls == [1]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_emitter_listener_priority() -> None:
    emitter = Emitter()
    arr = []
    emitter.on("*.*", lambda _, __: arr.append(5), EmitterOptions(priority=4))
    emitter.on("*.*", lambda _, __: arr.append(1), EmitterOptions(priority=1))
    emitter.on("*.*", lambda _, __: arr.append(2), EmitterOptions(priority=2))
    emitter.on("*.*", lambda _, __: arr.append(4), EmitterOptions(priority=3))
    emitter.on("*.*", lambda _, __: arr.append(3), EmitterOptions(priority=3))
    emitter.on("*.*", lambda _, __: arr.append(-1), EmitterOptions(priority=-1))
    emitter.on("*.*", lambda _, __: arr.append(0))
    await emitter.emit("event", None)
    assert arr == [5, 4, 3, 2, 1, 0, -1]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_clone_preserves_listener_order() -> None:
    emitter = Emitter()
    calls: list[str] = []
    emitter.on("event", lambda _, __: calls.append("a"), EmitterOptions(priority=0, is_blocking=True))
    emitter.on("event", lambda _, __: calls.append("b"), EmitterOptions(priority=0, is_blocking=True))
    emitter.on("event", lambda _, __: calls.append("c"), EmitterOptions(priority=0, is_blocking=True))
    emitter.on("event", lambda _, __: calls.append("high"), EmitterOptions(priority=2, is_blocking=True))
    emitter.on("event", lambda _, __: calls.append("low"), EmitterOptions(priority=-1, is_blocking=True))

    expected = ["high", "a", "b", "c", "low"]
    await emitter.emit("event", None)
    assert calls == expected

    clone = await emitter.clone()
    calls.clear()
    await clone.emit("event", None)
    assert calls == expected

    double_clone = await clone.clone()
    calls.clear()
    await double_clone.emit("event", None)
    assert calls == expected


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("removal", ["cleanup_once", "cleanup_repeating", "off"])
async def test_blocking_listener_skips_listener_removed_during_dispatch(removal: str) -> None:
    emitter = Emitter()
    calls: list[str] = []

    def removed(_: Any, __: Any) -> None:
        calls.append("removed")

    def remove_listener(_: Any, __: Any) -> None:
        calls.append("remover")
        if removal == "off":
            emitter.off(callback=removed)
        else:
            cleanup()

    emitter.on("event", remove_listener, EmitterOptions(is_blocking=True, once=True, priority=3))
    cleanup = emitter.on(
        "event",
        removed,
        EmitterOptions(once=removal == "cleanup_once", priority=2),
    )
    emitter.on("event", lambda *_: calls.append("other"), EmitterOptions(once=True, priority=1))

    await emitter.emit("event", None)
    await emitter.emit("event", None)

    assert calls == ["remover", "other"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_nested_emit_consumes_once_listener_before_outer_dispatch_reaches_it() -> None:
    emitter = Emitter()
    calls: list[str] = []

    async def emit_again(_: Any, __: Any) -> None:
        calls.append("nested")
        await emitter.emit("event", None)

    emitter.on("event", emit_again, EmitterOptions(is_blocking=True, once=True, priority=2))
    emitter.on("event", lambda *_: calls.append("once"), EmitterOptions(once=True, priority=1))

    await emitter.emit("event", None)

    assert calls == ["nested", "once"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_emitter_priority_is_honoured_for_slow_sync_callbacks() -> None:
    """Sync callbacks must run in priority order, not concurrently on worker threads.

    Regression test for listener priority being silently dropped: dispatching sync
    callbacks through a thread pool let them overlap, so the observed order followed
    completion time rather than priority. Here the highest-priority callback sleeps
    longest, so anything that runs them concurrently yields [1, 2, 3] instead of
    [3, 2, 1]. Deterministic on every supported Python version.
    """
    emitter = Emitter()
    order: list[int] = []

    def make(value: int, delay: float) -> Callable[[Any, Any], None]:
        def callback(_: Any, __: Any) -> None:
            time.sleep(delay)
            order.append(value)

        return callback

    emitter.on("*.*", make(3, 0.05), EmitterOptions(priority=3))
    emitter.on("*.*", make(2, 0.02), EmitterOptions(priority=2))
    emitter.on("*.*", make(1, 0.0), EmitterOptions(priority=1))

    await emitter.emit("event", None)
    assert order == [3, 2, 1]


@pytest.mark.unit
def test_child_emitter_destroy_cleans_up_parent_reference() -> None:
    parent = Emitter.root().child(namespace=["parent"])
    initial_cleanups = len(parent._cleanups)

    child = parent.child(namespace=["child"])
    assert len(parent._cleanups) == initial_cleanups + 1

    child.destroy()
    assert len(parent._cleanups) == initial_cleanups


@pytest.mark.unit
def test_multiple_child_emitters_do_not_leak_cleanups() -> None:
    parent = Emitter.root().child(namespace=["parent"])
    initial_cleanups = len(parent._cleanups)

    for i in range(10):
        child = parent.child(namespace=[f"child_{i}"])
        child.destroy()

    assert len(parent._cleanups) == initial_cleanups


@pytest.mark.unit
def test_parent_destroy_cleans_up_all_children() -> None:
    parent = Emitter.root().child(namespace=["parent"])
    child1 = parent.child(namespace=["child1"])
    child2 = parent.child(namespace=["child2"])

    assert len(parent._cleanups) == 3  # root's child + 2 children
    parent.destroy()
    assert len(parent._cleanups) == 0

    child1.destroy()
    child2.destroy()
    assert len(child1._cleanups) == 0
    assert len(child2._cleanups) == 0


@pytest.mark.unit
def test_child_emitter_does_not_keep_its_creator_alive() -> None:
    class Creator:
        emitter: Emitter

    parent = Emitter.root().child(namespace=["parent"])
    initial_cleanups = len(parent._cleanups)
    creator = Creator()
    creator.emitter = parent.child(namespace=["child"], creator=creator)  # the same cycle as a tool and its emitter
    creator_ref = weakref.ref(creator)

    del creator
    gc.collect()

    assert creator_ref() is None
    assert len(parent._cleanups) == initial_cleanups


@pytest.mark.asyncio
@pytest.mark.unit
async def test_parent_destroy_detaches_live_children() -> None:
    parent = Emitter.root().child(namespace=["parent"])
    child = parent.child(namespace=["child"])
    received: list[str] = []
    parent.on("*.*", lambda _, event: received.append(event.name))

    await child.emit("before", None)
    parent.destroy()

    assert received == ["before"]
    assert child._listeners == []
