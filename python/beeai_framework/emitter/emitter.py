# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import bisect
import copy
import functools
import inspect
import re
import uuid
import weakref
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, TypeAlias, overload

from deprecated import deprecated
from pydantic import BaseModel, ConfigDict, InstanceOf

from beeai_framework.emitter.errors import EmitterError
from beeai_framework.emitter.types import EmitterOptions, EventTrace
from beeai_framework.emitter.utils import assert_valid_name, assert_valid_namespace
from beeai_framework.utils.funcs import is_same_function
from beeai_framework.utils.types import MaybeAsync

MatcherFn: TypeAlias = Callable[["EventMeta"], bool]
Matcher: TypeAlias = str | re.Pattern[str] | MatcherFn
Callback: TypeAlias = MaybeAsync[[Any, "EventMeta"], None]
CleanupFn: TypeAlias = Callable[[], None]


class Listener(BaseModel):
    match: MatcherFn
    raw: Matcher
    callback: Callback
    options: InstanceOf[EmitterOptions] | None = None

    model_config = ConfigDict(frozen=True)


class EventMeta(BaseModel):
    id: str
    name: str
    path: str
    created_at: datetime
    source: InstanceOf["Emitter"]
    creator: object
    context: dict[str, Any]
    group_id: str | None = None
    trace: InstanceOf[EventTrace] | None = None
    data_type: type


class Emitter:
    def __init__(
        self,
        group_id: str | None = None,
        namespace: list[str] | None = None,
        creator: object | None = None,
        context: dict[Any, Any] | None = None,
        trace: EventTrace | None = None,
        events: dict[str, type] | None = None,
    ) -> None:
        super().__init__()

        self._listeners: list[Listener] = []
        self._group_id: str | None = group_id
        self.namespace: list[str] = namespace or []
        self.creator: object | None = creator
        self.context: dict[Any, Any] = context or {}
        self.trace: EventTrace | None = trace
        self._cleanups: list[CleanupFn] = []
        self._events: dict[str, type] = events or {}

        assert_valid_namespace(self.namespace)

    @property
    def events(self) -> dict[str, type]:
        return self._events.copy()

    @events.setter
    def events(self, new_events: dict[str, type]) -> None:
        self._events.update(new_events)

    @staticmethod
    @functools.cache
    def root() -> "Emitter":
        return Emitter(creator=object())

    def child(
        self,
        group_id: str | None = None,
        namespace: list[str] | None = None,
        creator: object | None = None,
        context: dict[Any, Any] | None = None,
        trace: EventTrace | None = None,
        events: dict[str, type] | None = None,
    ) -> "Emitter":
        child_emitter = Emitter(
            trace=trace or self.trace,
            group_id=group_id or self._group_id,
            context={**self.context, **(context or {})},
            creator=creator or self.creator,
            namespace=namespace + self.namespace if namespace else self.namespace[:],
            events=events or self.events,
        )

        child_emitter.pipe(self)

        # The child keeps the parent alive through the pipe, but the parent refers to the child only weakly.
        # Otherwise the parent (usually Emitter.root()) keeps every child and its creator alive forever.
        def cleanup() -> None:
            if (child := child_ref()) is not None:
                child.off("*.*", self._invoke)

        def remove_cleanup(_: object = None) -> None:
            if cleanup in self._cleanups:
                self._cleanups.remove(cleanup)

        child_ref = weakref.ref(child_emitter, remove_cleanup)
        self._cleanups.append(cleanup)
        child_emitter._cleanups.append(remove_cleanup)

        return child_emitter

    def pipe(self, target: "Emitter", *, match_nested: bool = False) -> CleanupFn:
        """Forward events to a target, optionally including descendant runs."""
        return self.on(
            "*.*",
            target._invoke,
            EmitterOptions(
                is_blocking=True,
                once=False,
                persistent=True,
                match_nested=match_nested,
            ),
        )

    def destroy(self) -> None:
        self._listeners.clear()
        for cleanup in list(self._cleanups):  # a collected child removes its entry, even during this loop
            cleanup()
        self._cleanups.clear()

    @overload
    def on(
        self, event: Matcher | None = None, callback: None = None, options: EmitterOptions | None = None
    ) -> Callable[[Callback], Callback]: ...
    @overload
    def on(self, event: Matcher, callback: Callback, options: EmitterOptions | None = None) -> CleanupFn: ...
    def on(
        self, event: Matcher | None = None, callback: Callback | None = None, options: EmitterOptions | None = None
    ) -> CleanupFn | Callable[[Callback], Callback]:
        """Registers an event listener for all matched events. Can be used as a decorator.

        Args:
            event: The name or pattern that the every event is tested against.
            callback: Function to be called when the event is triggered.
            options: Additional options for the event listener such as persistence, blocking, etc.

        Returns:
            Either a cleanup function or a decorator function depending on the usage of the method.
        """
        if callback is None:

            def decorator(fn: Callback) -> Callback:
                name = event or str(fn.__name__).removeprefix("on_").removeprefix("handle_")
                self._register(name, fn, options)
                return fn

            return decorator
        else:
            return self._register(event, callback, options)

    def off(
        self, event: Matcher | None = None, callback: Callback | None = None, options: EmitterOptions | None = None
    ) -> None:
        """Removes all listeners based on the provided criteria.
        If no criteria is provided, all listeners will be removed.

        Args:
            event: The name or pattern that the every event is tested against.
            callback: Function to be called when the event is triggered.
            options: Additional options for the event listener such as persistence, blocking, etc.
        """

        for listener in reversed(list(self._listeners)):
            if _match_listener(listener, matcher=event, callback=callback, options=options):
                self._listeners.remove(listener)

    @deprecated(reason="Use `on` instead.")
    def match(self, matcher: Matcher, callback: Callback, options: EmitterOptions | None = None) -> CleanupFn:
        return self.on(matcher, callback, options)

    def _register(
        self, matcher: Matcher | None, callback: Callback, options: EmitterOptions | None = None
    ) -> CleanupFn:
        if not matcher:
            raise ValueError("Cannot listen to events without specifying a matcher.")

        listener = Listener(
            match=self._create_matcher(matcher, options), raw=matcher, callback=callback, options=options
        )

        bisect.insort_left(
            self._listeners,
            listener,
            key=lambda ln: ln.options.priority if ln.options else 0,
        )

        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def _create_matcher(self, matcher: Matcher, options: EmitterOptions | None) -> MatcherFn:
        matchers: list[MatcherFn] = []
        match_nested = options.match_nested if options else None

        if matcher == "*":
            match_nested = False if match_nested is None else match_nested
            matchers.append(lambda event: event.path == ".".join([*self.namespace, event.name]))
        elif matcher == "*.*":
            match_nested = True if match_nested is None else match_nested
            matchers.append(lambda _: True)
        elif isinstance(matcher, re.Pattern):
            match_nested = True if match_nested is None else match_nested
            matchers.append(lambda event: matcher.search(event.path) is not None)
        elif callable(matcher):
            match_nested = False if match_nested is None else match_nested
            matchers.append(matcher)
        elif isinstance(matcher, str):
            if "." in matcher:
                match_nested = True if match_nested is None else match_nested
                matchers.append(lambda event: event.path == matcher)
            else:
                match_nested = False if match_nested is None else match_nested
                matchers.append(
                    lambda event: event.name == matcher and event.path == ".".join([*self.namespace, event.name])
                )
        else:
            raise EmitterError("Invalid matcher provided!")

        if not match_nested:

            def match_same_run(event: EventMeta) -> bool:
                return self.trace is None or (
                    self.trace.run_id == event.trace.run_id if event.trace is not None else False
                )

            matchers.insert(0, match_same_run)

        return lambda event: all(match_fn(event) for match_fn in matchers)

    async def emit(self, name: str, value: Any) -> None:
        """Emit event, preserving the original error context on failure."""
        event = None
        try:
            assert_valid_name(name)
            event = self._create_event(name)
            await self._invoke(value, event)
        except Exception as e:
            event_id = event.path if event else name
            if original_error := getattr(value, "error", None):
                message = f"Error during event emission. Event: {event_id}. Original error: {original_error}"
            else:
                message = f"Error during event emission. Event: {event_id}"
            raise EmitterError.ensure(
                e,
                message=message,
                event=event,
            )

    async def _invoke(self, data: Any, event: EventMeta) -> None:
        async def run(ln: Listener) -> Any:
            try:
                # Invoke the callback directly instead of via ensure_async(), which offloads
                # sync callbacks to a worker thread. Thread-pool scheduling does not preserve
                # the priority order this loop dispatches in, so listener priority silently
                # stopped being honoured on Python >= 3.13. Awaitables are still awaited.
                result = ln.callback(data, event)
                return await result if inspect.isawaitable(result) else result
            except Exception as e:
                raise EmitterError.ensure(
                    e,
                    message=f"One of the provided emitter callbacks has failed. Event: {event.path}",
                    event=event,
                )

        async with asyncio.TaskGroup() as tg:
            for listener in reversed(list(self._listeners)):
                # Blocking callbacks can remove listeners that are still present in this snapshot.
                if listener not in self._listeners:
                    continue

                if not listener.match(event):
                    continue

                if listener.options and listener.options.once:
                    self._listeners.remove(listener)

                task = tg.create_task(run(listener))
                if listener.options and listener.options.is_blocking:
                    _ = await task

    def _create_event(self, name: str) -> EventMeta:
        return EventMeta(
            id=str(uuid.uuid4()),
            group_id=self._group_id,
            name=name,
            path=".".join([*self.namespace, name]),
            created_at=datetime.now(tz=UTC),
            source=self,
            creator=self.creator,
            context={**self.context},
            trace=copy.copy(self.trace),
            data_type=self.events.get(name) or type(Any),
        )

    async def clone(self) -> "Emitter":
        cloned = Emitter(
            group_id=self._group_id,
            namespace=self.namespace.copy(),
            creator=self.creator,
            context=self.context.copy(),
            trace=self.trace.model_copy() if self.trace else None,
            events=self._events.copy(),
        )
        for listener in reversed(self._listeners):
            cloned.on(listener.raw, listener.callback, listener.options.model_copy() if listener.options else None)

        return cloned


def _match_listener(
    listener: Listener,
    *,
    matcher: Matcher | None = None,
    callback: Callback | None = None,
    options: EmitterOptions | None = None,
) -> bool:
    if callback is not None and not is_same_function(listener.callback, callback):
        return False

    if options is not None and listener.options != options:
        return False

    if matcher is not None:
        if type(matcher) is not type(listener.raw):
            return False

        if isinstance(matcher, re.Pattern) and isinstance(listener.raw, re.Pattern):
            if matcher.pattern != listener.raw.pattern or matcher.flags != listener.raw.flags:
                return False
        elif callable(matcher) and callable(listener.raw):
            if not is_same_function(matcher, listener.raw):
                return False
        elif matcher != listener.raw:
            return False

    return True
