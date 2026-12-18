# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import contextlib
import copy
import functools
import re
from abc import ABC
from collections.abc import Generator, Sequence
from contextlib import suppress
from typing import Annotated, Any, Generic, Literal, Optional, Self, TypeGuard, TypeVar, Union

from pydantic import BaseModel, ConfigDict, Field, GetJsonSchemaHandler, RootModel, ValidationError, create_model
from pydantic.fields import FieldInfo
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, SchemaError, SchemaValidator, core_schema

from beeai_framework.utils.dicts import remap_key
from beeai_framework.utils.schema import simplify_json_schema

T = TypeVar("T", bound=BaseModel)
ModelLike = Union[T, dict[str, Any]]  # noqa: UP007


def _cut_recursive_refs(schema: dict[str, Any]) -> None:
    """Replace the references left by a self-referencing schema with the type of their definition.

    Pydantic cannot emit a custom JSON schema with its own "$defs", so the levels below a cycle
    accept any value of the definition's type.
    """
    defs = schema.pop("$defs", None) or {}

    def cut(node: Any) -> Any:
        if isinstance(node, list):
            return [cut(value) for value in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            target = defs.get(ref.removeprefix("#/$defs/"), {})
            node = {k: v for k, v in node.items() if k != "$ref"}
            for key in ("type", "title"):
                if key in target:
                    node.setdefault(key, target[key])
            if node.get("type") == "object":
                node.setdefault("additionalProperties", True)
        return {k: cut(v) for k, v in node.items()}

    if defs:
        schema.update(cut(schema))


@functools.cache
def _to_pattern(pattern: str | None) -> str | re.Pattern[str] | None:
    """Returns a pattern Pydantic can compile.

    JSON Schema patterns use the ECMA-262 dialect, which has look-around (Zod emits it for hostnames and ISO
    durations). Pydantic's default Rust engine rejects look-around, so such a pattern is compiled with Python's
    `re` instead; a pattern neither engine accepts is skipped rather than failing the whole schema.
    """
    if pattern is None:
        return None
    with suppress(SchemaError):
        SchemaValidator(core_schema.str_schema(pattern=pattern))
        return pattern
    with suppress(re.error):
        return re.compile(pattern)
    return None


def to_model(cls: type[T], obj: ModelLike[T]) -> T:
    return obj if isinstance(obj, cls) else cls.model_validate(obj, strict=False, from_attributes=True)


def to_any_model(classes: Sequence[type[BaseModel]], obj: ModelLike[T]) -> Any:
    if len(classes) == 1:
        return to_model(classes[0], obj)

    for cls in classes:
        with suppress(Exception):
            return to_model(cls, obj)

    class_names = "\n".join(cls.__name__ for cls in classes)
    raise ValueError(f"Failed to create a model instance from the passed object!\n{class_names}")


def to_model_optional(cls: type[T], obj: ModelLike[T] | None) -> T | None:
    return None if obj is None else to_model(cls, obj)


def check_model(model: T) -> None:
    schema_validator = SchemaValidator(schema=model.__pydantic_core_schema__)
    schema_validator.validate_python(model.__dict__)


class JSONSchemaModel(ABC, BaseModel):
    _custom_json_schema: JsonSchemaValue

    model_config = ConfigDict(
        arbitrary_types_allowed=False, validate_default=True, json_schema_mode_override="validation"
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args and not kwargs and type(self).model_fields.keys() == {"root"}:
            kwargs["root"] = args[0]

        super().__init__(**kwargs)

    @classmethod
    def __get_pydantic_json_schema__(
        cls,
        core_schema: CoreSchema,
        handler: GetJsonSchemaHandler,
        /,
    ) -> JsonSchemaValue:
        return cls._custom_json_schema.copy()

    @classmethod
    def create(cls, schema_name: str, schema: dict[str, Any]) -> type["JSONSchemaModel"]:
        from beeai_framework.backend.utils import inline_schema_refs

        schema = inline_schema_refs(copy.deepcopy(schema))
        _cut_recursive_refs(schema)
        simplify_json_schema(schema)

        type_mapping: dict[str, Any] = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "object": dict,
            "array": list,
            "null": type(None),
        }

        fields: dict[str, tuple[type, FieldInfo]] = {}

        def create_field(param_name: str, param: dict[str, Any] | bool, required: set[str]) -> tuple[type, Any]:
            if isinstance(param, bool):
                # JSON Schema allows `true` (any value, like `{}`) and `false` as subschemas.
                # The Go MCP SDK emits `true` for fields of type `any`.
                # `false` (no value allowed) can't be expressed here, so it is treated like `true`.
                param = {}
            any_of = param.get("anyOf")
            one_of = param.get("oneOf")
            default = param.get("default")
            const = param.get("const")
            # With a type list, each keyword is applied below to the types it constrains.
            scoped = isinstance(param.get("type"), list)
            field_default = default if default is not None else const
            # A const or explicit default still lets the key be omitted.
            if param_name in required and "default" not in param and "const" not in param:
                field_default = ...

            def constraints_for(json_type: Any) -> dict[str, Any]:
                # Each keyword only constrains values of its own JSON type;
                # applying it to another Python type makes Pydantic reject
                # every value instead of ignoring the keyword.
                constraints: dict[str, Any] = {}
                if json_type == "string":
                    constraints["pattern"] = _to_pattern(param.get("pattern"))
                    constraints["min_length"] = param.get("minLength")
                    constraints["max_length"] = param.get("maxLength")
                elif json_type in ("integer", "number"):
                    constraints["ge"] = param.get("minimum")
                    constraints["le"] = param.get("maximum")
                    # Draft 4 wrote exclusive bounds as boolean modifiers of
                    # minimum/maximum; later drafts use the bound itself.
                    exclusive_minimum = param.get("exclusiveMinimum")
                    if exclusive_minimum is True:
                        constraints["gt"] = constraints.pop("ge")
                    elif isinstance(exclusive_minimum, int | float) and not isinstance(exclusive_minimum, bool):
                        constraints["gt"] = exclusive_minimum
                    exclusive_maximum = param.get("exclusiveMaximum")
                    if exclusive_maximum is True:
                        constraints["lt"] = constraints.pop("le")
                    elif isinstance(exclusive_maximum, int | float) and not isinstance(exclusive_maximum, bool):
                        constraints["lt"] = exclusive_maximum
                    multiple_of = param.get("multipleOf")
                    if isinstance(multiple_of, int | float) and multiple_of > 0:
                        constraints["multiple_of"] = multiple_of
                elif json_type == "array":
                    constraints["min_length"] = param.get("minItems")
                    constraints["max_length"] = param.get("maxItems")
                elif json_type == "object":
                    constraints["min_length"] = param.get("minProperties")
                    constraints["max_length"] = param.get("maxProperties")
                return {key: value for key, value in constraints.items() if value is not None}

            target_field = Field(
                description=param.get("description"),
                default=field_default,
                **({} if scoped else constraints_for(param.get("type"))),
            )

            if one_of:
                return create_field(param_name, remap_key(param, source="oneOf", target="anyOf"), required)

            if any_of:
                target_types: list[type] = []
                for idx, t in enumerate(param["anyOf"]):
                    tmp_name = f"{param_name}_{idx}"
                    field, field_info = create_field(tmp_name, t, {tmp_name})
                    # Keep branch constraints without field-only attributes such as defaults.
                    # pyrefly: ignore [not-a-type]
                    target_types.append(Annotated[field, *field_info.metadata] if field_info.metadata else field)

                if len(target_types) == 1:
                    return create_field(param_name, remap_key(param, source="anyOf", target="type"), required)

                union_type = Union[*target_types]  # type: ignore
                if param_name not in required and default is None:
                    # An optional property without a default falls back to None, like the other types below.
                    union_type = Optional[union_type]  # noqa: UP007
                return union_type, target_field

            else:
                enum = param.get("enum")
                raw_type = param.get("type")
                target_type: type | Any
                if isinstance(raw_type, list):
                    # A list of types means "any of these types"; "null" is handled by explicitly_nullable below.
                    variants: list[Any] = []
                    for idx, t in enumerate(raw_type):
                        if t == "null":
                            continue
                        constraint_keywords = (
                            "pattern",
                            "minimum",
                            "maximum",
                            "exclusiveMinimum",
                            "exclusiveMaximum",
                            "multipleOf",
                            "minLength",
                            "maxLength",
                            "minItems",
                            "maxItems",
                            "minProperties",
                            "maxProperties",
                        )
                        unscoped = {k: v for k, v in param.items() if k not in constraint_keywords}
                        tmp_name = f"{param_name}_{idx}"
                        variant = create_field(tmp_name, {**unscoped, "type": t}, {tmp_name})[0]
                        constraints = constraints_for(t)
                        # pyrefly: ignore [not-a-type]
                        variants.append(Annotated[variant, Field(**constraints)] if constraints else variant)
                    target_type = Union[*variants] if len(variants) > 1 else variants[0] if variants else type(None)  # type: ignore
                else:
                    target_type = type_mapping.get(raw_type)  # type: ignore[arg-type]

                    if target_type is dict and param.get("properties") is not None:
                        target_type = cls.create(param_name, param)
                    elif target_type is list and param.get("items"):
                        tmp_name = f"{param_name}_tmp"
                        given_field, given_field_info = create_field(tmp_name, param.get("items"), {tmp_name})  # type: ignore
                        if given_field_info.metadata:
                            # pyrefly: ignore [not-a-type]
                            given_field = Annotated[given_field, *given_field_info.metadata]
                        target_type = list[given_field]  # type: ignore

                is_required = param_name in required
                explicitly_nullable = (
                    raw_type == "null"
                    or (isinstance(raw_type, list) and "null" in raw_type)
                    or (any_of and any(t.get("type") == "null" for t in any_of))
                    or (one_of and any(t.get("type") == "null" for t in one_of))
                )

                if enum is not None and isinstance(enum, list):
                    # pyrefly: ignore [invalid-literal]
                    target_type = Literal[tuple(enum)]
                if isinstance(const, str | int | bool):
                    # pyrefly: ignore [not-a-type]
                    target_type = Literal[const]
                if not target_type:
                    # No (known) "type" means any JSON value, e.g. FastMCP's schema for an `Any` parameter.
                    target_type = Any

                if (not is_required and default is None) or explicitly_nullable:
                    target_type = Optional[target_type] if target_type else type(None)  # noqa: UP007

            return (  # type: ignore
                target_type,
                target_field,
            )

        properties = schema.get("properties", {})
        # pyrefly: ignore [bad-keyword-argument, no-matching-overload]
        updated_config = ConfigDict(**cls.model_config, title=schema.get("title", None))
        additional_properties = schema.get("additionalProperties")
        # `true` and any schema (including `{}`, which accepts every value) allow extra keys.
        updated_config["extra"] = (
            "allow" if additional_properties is True or isinstance(additional_properties, dict) else "forbid"
        )
        updated_config["arbitrary_types_allowed"] = True

        if not properties and schema.get("type") != "object":
            properties["root"] = schema

        for param_name, param in properties.items():
            field_type, field_info = create_field(param_name, param, set(schema.get("required", [])))
            field_name = param_name
            if param_name.startswith("_") or (param_name.startswith("model_") and hasattr(BaseModel, param_name)):
                # Pydantic rejects these field names (e.g. "_id"); store the field under another name and keep
                # the property name as its alias for validation and dumping.
                field_name = f"field_{param_name.lstrip('_')}"
                while field_name in properties or field_name in fields:
                    field_name += "_"
                # pyrefly: ignore [not-a-type]
                field_type = Annotated[field_type, Field(alias=param_name)]
                updated_config["validate_by_name"] = True
                updated_config["serialize_by_alias"] = True
            fields[field_name] = (field_type, field_info)

        model: type[JSONSchemaModel] = create_model(  # type: ignore
            schema_name, __base__=cls, **fields, __config__=updated_config
        )

        model._custom_json_schema = schema

        return model


def update_model(target: T, *, sources: list[T | None | bool], exclude_unset: bool = True) -> None:
    for source in sources:
        if not isinstance(source, BaseModel):
            continue

        for k, v in source.model_dump(exclude_unset=exclude_unset, exclude_defaults=True).items():
            setattr(target, k, v)


class ListModel(RootModel[list[T]]):
    root: list[T]

    def __iter__(self) -> Generator[tuple[str, T], None, None]:
        for i, item in enumerate(self.root):
            yield str(i), item

    def __getitem__(self, item: int) -> T:
        return self.root[item]


def to_list_model(target: type[T], field: FieldInfo | None = None) -> type[ListModel[T]]:
    field = field or Field(...)

    class CustomListModel(ListModel[target]):  # type: ignore
        root: list[target] = field  # type: ignore

    return CustomListModel


class WrappedRootModel(BaseModel, Generic[T]):
    item: RootModel[T] = Field(..., title="Item")

    @classmethod
    def model_validate(
        cls,
        obj: Any,
        *,
        strict: bool | None = None,
        from_attributes: bool | None = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
        **kwargs: Any,
    ) -> Self:
        try:
            return super().model_validate(
                obj, strict=strict, from_attributes=from_attributes, context=context, **kwargs
            )
        except ValidationError as e:
            with contextlib.suppress(ValidationError):
                return cls(item=obj)
            raise e


def is_pydantic_model(obj: Any) -> TypeGuard[type[BaseModel]]:
    return isinstance(obj, type) and issubclass(obj, BaseModel)


class AnyModel(BaseModel):
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)
