# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import functools
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any, Generic, TypeAlias

from pydantic import BaseModel, ConfigDict, InstanceOf
from typing_extensions import ParamSpec, TypedDict, TypeVar, Unpack

from beeai_framework.backend.message import AnyMessage, AssistantMessage
from beeai_framework.context import Run, RunContext, RunMiddlewareType
from beeai_framework.emitter import Emitter
from beeai_framework.utils import AbortSignal
from beeai_framework.utils.dicts import exclude_keys


class RunnableOptions(TypedDict, total=False):
    """Options for a runnable."""

    signal: AbortSignal
    """The runnable's abort signal data."""

    context: dict[str, Any]
    """Context can be used to pass additional context to runnable."""


class RunnableOutput(BaseModel):
    """Runnable output."""

    model_config = ConfigDict(extra="allow")

    output: list[InstanceOf[AnyMessage]]
    """The runnable output."""

    context: dict[str, Any] = {}
    """Context can be used to return additional data by runnable."""

    @property
    def last_message(self) -> AnyMessage:
        """Returns the latest message in output, with a fallback if it is not defined."""

        last_message = self.output[-1] if self.output else None
        return last_message or AssistantMessage("")


R = TypeVar("R", bound=RunnableOutput)
P = ParamSpec("P")


class Runnable(Generic[R], ABC):
    """A unit of work that can be invoked using a stable interface.

    Attributes:
        _middlewares: The list of middleware to be used when executing the runnable.
    """

    def __init__(self, middlewares: list[RunMiddlewareType] | None = None) -> None:
        super().__init__()
        self._middlewares = middlewares or []

    @abstractmethod
    def run(self, input: list[AnyMessage], /, **kwargs: Unpack[RunnableOptions]) -> Run[R]:
        """Execute the runnable.

        Args:
            input: The input to the runnable
            signal: The runnable abort signal
            context: A dictionary that can be used to pass additional context to the runnable

        Returns:
            The runnable output.
        """
        pass

    @property
    @abstractmethod
    def emitter(self) -> Emitter:
        """The event emitter for the runnable."""
        pass

    @property
    def middlewares(self) -> list[RunMiddlewareType]:
        """The list of middleware to be used when executing the runnable."""
        return self._middlewares


def runnable_entry(handler: Callable[P, Awaitable[R]]) -> Callable[P, Run[R]]:
    """A decorator that wraps the runnable into an execution context.

    For example:

        @runnable_entry
        async def run(self, input: list[AnyMessage], /, **kwargs: Unpack[RunnableOptions]) -> RunnableOutput:
            ctx = RunContext.get()
            # ... runnable logic ...
            return RunnableOutput(output=...)
    """

    @functools.wraps(handler)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> Run[R]:
        """Wrapper that automates the call to RunContext.enter()."""

        async def inner(ctx: RunContext) -> R:
            # Middleware may have changed the input or the options, so take both from run_params.
            modified_args = (args[0], ctx.run_params.get("input", args[1]), *args[2:])
            modified_kwargs = exclude_keys(ctx.run_params, {"signal", "input"})
            if "signal" in kwargs:
                modified_kwargs["signal"] = kwargs["signal"]
            # pyrefly: ignore [invalid-param-spec]
            return await handler(*modified_args, **modified_kwargs)

        self = args[0] if args else None
        if not isinstance(self, Runnable):
            raise TypeError("The first argument of a runnable's run method must be a Runnable instance.")

        if len(args) < 2:
            raise ValueError("The positional input argument is required.")

        runnable_kwargs: RunnableOptions = kwargs  # type: ignore
        return (
            RunContext.enter(
                self,
                inner,
                signal=runnable_kwargs.get("signal", None),
                run_params={"input": args[1], **exclude_keys(kwargs, {"signal", "input"})},
            )
            .middleware(*self.middlewares)
            .context(runnable_kwargs.get("context") or {})
        )

    return wrapper


AnyRunnable: TypeAlias = Runnable[Any]
AnyRunnableTypeVar = TypeVar("AnyRunnableTypeVar", bound=Runnable[Any], default=Runnable[Any])
