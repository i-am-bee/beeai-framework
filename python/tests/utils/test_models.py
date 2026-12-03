# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from beeai_framework.utils.models import JSONSchemaModel, to_any_model


class Dog(BaseModel):
    name: str


class Cat(BaseModel):
    name: str


def test_to_any_model_raises_on_invalid() -> None:
    with pytest.raises(ValueError, match="Failed to create a model instance from the passed object!\nDog\nCat"):
        to_any_model([Dog, Cat], {"age": 5})


@pytest.mark.unit
def test_json_schema_model_recursive_schema() -> None:
    # e.g. an MCP tool whose input is a tree
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"root": {"$ref": "#/$defs/Node"}},
        "required": ["root"],
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}},
                },
                "required": ["name"],
            }
        },
    }

    model = JSONSchemaModel.create("tree", schema)

    value = {"root": {"name": "a", "children": [{"name": "b", "children": []}]}}
    assert model.model_validate(value).model_dump(exclude_unset=True) == value
    with pytest.raises(ValidationError):
        model.model_validate({"root": {"children": []}})

    json_schema = json.loads(json.dumps(model.model_json_schema()))
    assert "$defs" not in json_schema
    items = json_schema["properties"]["root"]["properties"]["children"]["items"]
    assert items["type"] == "object"
    assert items["additionalProperties"] is True


# Patterns emitted by Zod 4 (`z.hostname()`, `z.iso.duration()`) for MCP tools written with the TypeScript SDK.
ZOD_HOSTNAME = (
    r"^(?=.{1,253}\.?$)[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    r"(?:\.[a-zA-Z0-9](?:[-0-9a-zA-Z]{0,61}[0-9a-zA-Z])?)*\.?$"
)
ZOD_DURATION = r"^P(?:(\d+W)|(?!.*W)(?=\d|T\d)(\d+Y)?(\d+M)?(\d+D)?(T(?=\d)(\d+H)?(\d+M)?(\d+([.,]\d+)?S)?)?)$"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("property_schema", "valid", "invalid"),
    [
        ({"type": "string", "pattern": ZOD_HOSTNAME}, "example.com", "-bad-.com"),
        ({"type": "string", "pattern": ZOD_DURATION}, "P1DT2H", "P"),
        ({"type": ["string", "null"], "pattern": ZOD_HOSTNAME}, "example.com", "-bad-.com"),
    ],
    ids=["hostname", "duration", "type-list"],
)
def test_json_schema_model_look_around_pattern(property_schema: dict[str, Any], valid: str, invalid: str) -> None:
    model = JSONSchemaModel.create("Input", {"type": "object", "properties": {"value": property_schema}})

    assert model.model_validate({"value": valid}).model_dump() == {"value": valid}
    with pytest.raises(ValidationError):
        model.model_validate({"value": invalid})


@pytest.mark.unit
def test_json_schema_model_skips_pattern_no_engine_supports() -> None:
    # Look-around plus a Unicode property escape: Rust rejects the former, Python's `re` the latter.
    pattern = r"^(?=.*\p{L})\p{L}+$"
    model = JSONSchemaModel.create(
        "Input", {"type": "object", "properties": {"value": {"type": "string", "pattern": pattern}}}
    )

    assert model.model_validate({"value": "abc"}).model_dump() == {"value": "abc"}
