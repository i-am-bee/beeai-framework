# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Any, Generic, Self, TypeVar, overload

import chevron
from chevron.tokenizer import tokenize
from deprecated import deprecated
from pydantic import BaseModel, Field

from beeai_framework.errors import FrameworkError
from beeai_framework.utils.models import ModelLike, to_model_optional

T = TypeVar("T", bound=BaseModel)


class PromptTemplateInput(BaseModel, Generic[T]):
    input_schema: type[T] = Field(..., alias="schema")
    template: str
    functions: dict[str, Callable[[dict[str, Any]], str]] = {}
    defaults: dict[str, Any] = {}
    name: str | None = None
    description: str | None = None


class PromptTemplate(Generic[T]):
    @overload
    def __init__(
        self,
        *,
        schema: type[T],
        template: str,
        functions: dict[str, Callable[[dict[str, Any]], str]] | None = None,
        defaults: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize an instance of the PromptTemplate class that can be used to render a prompt template.

        Args:
            schema: Pydantic model class that defines the input schema.
            template: Mustache template string.
            functions: Dictionary of custom functions that can be used in the template.
            defaults: Dictionary of default values to be used in the template.

        Example:
            >>> from pydantic import BaseModel
            >>> class UserInput(BaseModel):
            ...     name: str
            ...     age: int
            >>> template = "Hello {{name}}, you are {{age}} years old!"
            >>> prompt = PromptTemplate(schema=UserInput, template=template)
            >>> result = prompt.render({"name": "John", "age": 30})
            >>> print(result)
            Hello John, you are 30 years old!
        """
        ...

    @overload
    @deprecated(reason="Use keyword arguments instead.")
    def __init__(self, config: PromptTemplateInput[T]) -> None: ...

    def __init__(
        self,
        config: PromptTemplateInput[T] | None = None,
        *,
        schema: type[T] | None = None,
        template: str | None = None,
        functions: dict[str, Callable[[dict[str, Any]], str]] | None = None,
        defaults: dict[str, Any] | None = None,
    ) -> None:
        self._config = (
            config
            if config is not None
            else PromptTemplateInput(
                # validation is done in the model
                schema=schema,  # type: ignore
                template=template,  # type: ignore
                functions=functions or {},
                defaults=defaults or {},
            )
        ).model_copy(deep=True)

    def render(self, template_input: ModelLike[T] | None = None, /, **kwargs: Any) -> str:
        if template_input is None and kwargs:
            # Keyword arguments are the schema values, so validate them like a dict.
            template_input = kwargs

        if isinstance(template_input, dict):
            # Apply the defaults before validation, so they can fill required fields too.
            defaults = {k: v for k, v in self._config.defaults.items() if template_input.get(k) is None}
            template_input = {**template_input, **defaults}

        input_model = to_model_optional(self._config.input_schema, template_input)
        data = input_model.model_dump() if input_model else kwargs

        if self._config.defaults:
            for key, value in self._config.defaults.items():
                if data.get(key) is None:
                    data.update({key: value})

        # Apply function derived data
        for key in self._config.functions:
            if key in data:
                raise PromptTemplateError(f"Function named '{key}' clashes with input data field!")
            data[key] = self._config.functions[key](data)

        # A prompt is not HTML: insert every value as is (like `{{&value}}`), as the TypeScript version does.
        tokens = [("no escape" if tag == "variable" else tag, key) for tag, key in tokenize(self._config.template)]
        return chevron.render(template=tokens, data=data)

    def fork(
        self, customizer: Callable[[PromptTemplateInput[Any]], PromptTemplateInput[Any] | None] | None
    ) -> "PromptTemplate[Any]":
        # The customizer gets a copy, so editing it in place cannot change this template
        config = self._config.model_copy(deep=True)
        new_config = customizer(config) if customizer else config
        if new_config is None:
            new_config = config
        if not isinstance(new_config, PromptTemplateInput):
            raise ValueError("Return type from customizer must be a PromptTemplateInput or nothing.")
        # pyrefly: ignore [deprecated]
        return PromptTemplate(new_config)

    def update(
        self,
        *,
        schema: type[T] | None = None,
        template: str | None = None,
        functions: dict[str, Callable[[dict[str, Any]], str]] | None = None,
        defaults: dict[str, Any] | None = None,
    ) -> Self:
        if schema is not None:
            self._config.input_schema = schema
        if template is not None:
            self._config.template = template
        self._config.functions.update(functions or {})
        self._config.defaults.update(defaults or {})
        return self

    @property
    def name(self) -> str:
        return (
            self._config.name
            or self._config.input_schema.model_config.get("title")
            or self._config.input_schema.__name__
            or ""
        )

    @property
    def description(self) -> str:
        return self._config.description or self._config.input_schema.__doc__ or ""

    @property
    def input_schema(self) -> type[T]:
        return self._config.input_schema


class PromptTemplateError(FrameworkError):
    """Represents an error related to prompt templates."""

    def __init__(
        self,
        message: str = "PromptTemplate error",
        *,
        cause: Exception | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, is_fatal=True, is_retryable=False, cause=cause, context=context)


__all__ = ["PromptTemplate", "PromptTemplateError", "PromptTemplateInput"]
