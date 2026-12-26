# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from types import NoneType
from typing import Annotated, Any, Literal, get_args

import pytest
from pydantic import BaseModel, Field, ValidationError, create_model
from pydantic._internal._model_construction import ModelMetaclass

from beeai_framework.utils import JSONSchemaModel
from beeai_framework.utils.schema import simplify_json_schema

"""
Utility functions and classes
"""


@pytest.fixture
def test_json_schema() -> dict[str, list[str] | str | Any]:
    return {
        "title": "User",
        "type": "object",
        "properties": {
            "object": {"const": "user"},
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "is_active": {"type": "boolean", "default": True},
            "address": {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string"},
                    "zipcode": {"type": "integer"},
                },
                "required": ["city"],
            },
            "roles": {"type": "array", "items": {"type": "string", "enum": ["admin", "user", "guest"]}},
            "hobby": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "title": "An Arg"},
            "contact": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        },
        "required": ["name", "age", "contact"],
    }


@pytest.fixture
def schema_with_additional_properties() -> dict[str, list[str] | str | Any]:
    return {
        "properties": {
            "input": {
                "additionalProperties": True,
                "title": "Input",
                "type": "object",
            },
            "config": {
                "type": "object",
                "properties": {
                    "max_retries": {"type": "integer", "default": 3, "title": "Max Retries"},
                },
            },
            "headers": {"type": "object", "description": "Optional headers to include in the request"},
        },
        "required": ["input"],
        "title": "runArguments",
        "type": "object",
    }


@pytest.fixture
def basic() -> dict[str, list[str] | str | Any]:
    return {
        "$id": "https://example.com/person.schema.json",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Person",
        "type": "object",
        "properties": {
            "firstName": {"type": "string", "description": "The person's first name."},
            "lastName": {"type": "string", "description": "The person's last name."},
            "age": {
                "description": "Age in years which must be equal to or greater than zero.",
                "type": "integer",
                "minimum": 0,
            },
        },
    }


@pytest.fixture
def arrays_of_things() -> dict[str, list[str] | str | Any]:
    return {
        "$id": "https://example.com/arrays.schema.json",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "description": "Arrays of strings and objects",
        "title": "Arrays",
        "type": "object",
        "properties": {
            "fruits": {"type": "array", "items": {"type": "string"}},
            "vegetables": {"type": "array", "items": {"$ref": "#/$defs/veggie"}},
        },
        "required": ["fruits", "vegetables"],
        "$defs": {
            "veggie": {
                "type": "object",
                "required": ["veggieName", "veggieLike"],
                "properties": {
                    "veggieName": {"type": "string", "description": "The name of the vegetable."},
                    "veggieLike": {"type": "boolean", "description": "Do I like this vegetable?"},
                },
            }
        },
    }


@pytest.fixture
def enumareted_values() -> dict[str, list[str] | str | Any]:
    return {
        "$id": "https://example.com/enumerated-values.schema.json",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Enumerated Values",
        "type": "object",
        "properties": {"data": {"enum": [42, True, "hello", None, (1, 2, 3)]}},
        "required": ["data"],
    }


@pytest.fixture
def regular_expression() -> dict[str, list[str] | str | Any]:
    return {
        "$id": "https://example.com/regex-pattern.schema.json",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Regular Expression Pattern",
        "type": "object",
        "properties": {"code": {"type": "string", "pattern": "^[A-Z]{3}-\\d{3}$"}},
    }


@pytest.fixture
def complex_object_with_nested_properties() -> dict[str, list[str] | str | Any]:
    return {
        "$id": "https://example.com/complex-object.schema.json",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Complex Object",
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer", "minimum": 0},
            "address": {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string"},
                    "state": {"type": "string"},
                    "postalCode": {"type": "string", "pattern": "\\d{5}"},
                },
                "required": ["street", "city", "state", "postalCode"],
            },
            "hobbies": {"type": "array", "items": {"type": "string"}},
            "size": {
                "enum": ["XS", "S", "M", "L", "XL"],
                "type": "string",
            },
        },
        "required": ["name", "age"],
    }


@pytest.fixture
def conditional_validation_with_if_else() -> dict[str, list[str] | str | Any]:
    return {
        "$id": "https://example.com/conditional-validation-if-else.schema.json",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Conditional Validation with If-Else",
        "type": "object",
        "properties": {"isMember": {"type": "boolean"}, "membershipNumber": {"type": "string"}},
        "required": ["isMember"],
        "if": {"properties": {"isMember": {"const": True}}},
        "then": {"properties": {"membershipNumber": {"type": "string", "minLength": 10, "maxLength": 10}}},
        "else": {"properties": {"membershipNumber": {"type": "string", "minLength": 15}}},
    }


"""
Unit Tests
"""


@pytest.mark.unit
def test_schema_with_additional_properties(schema_with_additional_properties: dict[str, list[str] | str | Any]) -> None:
    model = JSONSchemaModel.create("schema_with_additional_properties", schema_with_additional_properties)
    assert model.model_json_schema()

    with pytest.raises(ValidationError):
        model.model_validate({"config": {"test": "test"}})

    assert model.model_validate({"input": {"query": "test"}})
    assert model.model_validate({"input": {"query": "test"}}).model_dump()["input"] == {"query": "test"}

    input_field = model.model_fields["input"].annotation
    assert type(input_field) is ModelMetaclass
    # pyrefly: ignore [missing-attribute]
    assert input_field.model_config["title"] == "Input"
    # pyrefly: ignore [missing-attribute]
    assert input_field.model_config["extra"] == "allow"
    # pyrefly: ignore [missing-attribute]
    assert input_field.model_config["arbitrary_types_allowed"] is True
    assert get_args(model.model_fields["config"].annotation)[0].model_fields["max_retries"].annotation is int
    assert model.model_validate({"input": {"query": "test query"}})


@pytest.mark.unit
@pytest.mark.parametrize("additional_properties", [True, False])
def test_empty_object_schema(additional_properties: bool) -> None:
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "additionalProperties": additional_properties,
        "properties": {},
        "type": "object",
    }

    model = JSONSchemaModel.create("test_empty_object", schema)
    assert model.model_json_schema()


@pytest.mark.unit
def test_open_object_with_empty_additional_properties_schema() -> None:
    # `additionalProperties: {}` allows any extra key (e.g. zod 4 output for `z.record(z.string(), z.any())`)
    schema = {
        "type": "object",
        "properties": {
            "handle": {
                "type": "object",
                "propertyNames": {"type": "string"},
                "additionalProperties": {},
            }
        },
        "required": ["handle"],
        "additionalProperties": False,
    }

    model = JSONSchemaModel.create("test_open_object", schema)
    value = {"handle": {"id": "abc", "kind": 1}}
    assert model.model_validate(value).model_dump() == value

    with pytest.raises(ValidationError):
        model.model_validate({**value, "unknown": True})


@pytest.mark.unit
@pytest.mark.parametrize("filters", [{"type": "object"}, {"type": "object", "properties": {}}])
def test_nested_object_without_properties_accepts_any_keys(filters: dict[str, Any]) -> None:
    # mcp-go's WithObject emits {"type": "object", "properties": {}} for an object parameter
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "filters": filters},
        "required": ["query", "filters"],
    }

    model = JSONSchemaModel.create("test_nested_open_object", schema)
    value = {"query": "bugs", "filters": {"state": "open", "labels": ["bug"]}}
    assert model.model_validate(value).model_dump() == value

    with pytest.raises(ValidationError):
        model.model_validate({**value, "unknown": True})


@pytest.mark.unit
def test_json_schema_model(test_json_schema: dict[str, list[str] | str | Any]) -> None:
    model = JSONSchemaModel.create("test_json_schema", test_json_schema)
    assert model.model_json_schema()

    with pytest.raises(ValidationError):
        model.model_validate({"name": "aaa"})

    with pytest.raises(ValidationError):
        model.model_validate({"name": "aaa", "age": []})

    with pytest.raises(ValidationError):
        model.model_validate({"name": "aaa", "age": 123, "hobby": 123})

    # should not fail if optional fields are not included
    assert model.model_validate({"name": "aaa", "age": 25, "contact": 123456789})
    assert model.model_validate({"name": "aaa", "age": 25, "hobby": "cycling", "contact": "name@email.com"})
    assert model.model_validate({"name": "aaa", "age": 25, "hobby": None, "contact": "name@email.com"})
    assert model.model_validate(
        {"name": "aaa", "age": 25, "hobby": "cycling", "contact": "name@email.com"}
    ).model_dump() == {
        "object": "user",
        "address": None,
        "age": 25,
        "hobby": "cycling",
        "is_active": True,
        "name": "aaa",
        "roles": None,
        "contact": "name@email.com",
    }

    assert model.model_fields["object"].annotation == Literal["user"] | NoneType
    assert model.model_fields["name"].annotation is str, "Expected annotation to be `str`"
    assert model.model_fields["age"].annotation is int, "Expected annotation to be `int`"
    assert model.model_fields["is_active"].annotation is bool, "Expected annotation to be `bool`"
    assert model.model_fields["roles"].annotation == list[Literal["admin", "user", "guest"]] | NoneType
    assert get_args(model.model_fields["address"].annotation)[0].model_fields["city"].annotation is str
    assert get_args(model.model_fields["address"].annotation)[0].model_fields["street"].annotation == str | NoneType
    assert get_args(model.model_fields["address"].annotation)[0].model_fields["zipcode"].annotation == int | NoneType
    assert model.model_fields["hobby"].annotation == str | NoneType
    assert model.model_fields["contact"].annotation == str | int, "Expected annotation to be `Union[str, int]`"


@pytest.mark.unit
def test_basic_schema(basic: dict[str, list[str] | str | Any]) -> None:
    model = JSONSchemaModel.create("basic", basic)
    assert model.model_json_schema()

    assert model.model_fields["firstName"].annotation == str | NoneType
    assert model.model_fields["lastName"].annotation == str | NoneType
    assert model.model_fields["age"].annotation == int | NoneType


@pytest.mark.unit
def test_arrays_of_things_schema(arrays_of_things: dict[str, list[str] | str | Any]) -> None:
    model = JSONSchemaModel.create("arrays_of_things", arrays_of_things)
    assert model.model_json_schema()

    assert str(model.model_fields["fruits"].annotation) == "list[str]"
    vegetable = get_args(model.model_fields["vegetables"].annotation)[0]
    assert vegetable.model_fields["veggieName"].annotation is str
    assert vegetable.model_fields["veggieLike"].annotation is bool


@pytest.mark.unit
def test_enumareted_values(enumareted_values: dict[str, list[str] | str | Any]) -> None:
    model = JSONSchemaModel.create("enumareted_values", enumareted_values)
    assert model.model_json_schema()

    assert model.model_fields["data"].annotation == Literal[42, True, "hello", None, (1, 2, 3)]  # type: ignore[comparison-overlap]


@pytest.mark.unit
def test_regular_expression(regular_expression: dict[str, list[str] | str | Any]) -> None:
    model = JSONSchemaModel.create("regular_expression", regular_expression)
    assert model.model_json_schema()

    assert model.model_fields["code"].metadata[0].pattern == "^[A-Z]{3}-\\d{3}$"
    assert model.model_fields["code"].annotation == str | NoneType


@pytest.mark.unit
def test_complex_object_with_nested_properties(
    complex_object_with_nested_properties: dict[str, list[str] | str | Any],
) -> None:
    model = JSONSchemaModel.create("complex_object_with_nested_properties", complex_object_with_nested_properties)
    assert model.model_json_schema()

    assert model.model_fields["age"].metadata[0].ge == 0
    assert model.model_fields["age"].annotation is int


@pytest.mark.unit
def test_conditional_validation_with_if_else(
    conditional_validation_with_if_else: dict[str, list[str] | str | Any],
) -> None:
    model = JSONSchemaModel.create("conditional_validation_with_if_else", conditional_validation_with_if_else)
    assert model.model_json_schema()

    assert model.model_fields["isMember"].annotation is bool
    assert model.model_fields["membershipNumber"].annotation == str | NoneType


@pytest.mark.unit
def test_preserve_default_type_not_optional() -> None:
    """
    Regression test for incorrect annotation of defaulted fields.

    Ensures that fields with a default value (but no explicit nullability)
    are treated as non-optional, with the correct type and preserved metadata.
    """
    json_schema = {
        "title": "great_toolArguments",
        "type": "object",
        "properties": {
            "an_arg": {
                "type": "string",
                "default": "default string",
                "description": "great description",
                "title": "An Arg",
            }
        },
        "required": [],
    }

    model = JSONSchemaModel.create("great_toolArguments", json_schema)
    field_info = model.model_fields["an_arg"]

    # should not wrap type in Optional
    assert field_info.annotation is str, "Expected annotation to be `str`, not `Optional[str]`"

    # should preserve the default value
    assert field_info.default == "default string", "Expected default value to be 'default string'"

    # should preserve the description
    assert field_info.description == "great description", "Expected description to be 'great description'"

    # should not mark the field as required
    assert not field_info.is_required(), "Expected field to be optional due to default value"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("json_type", "default", "python_type"),
    [("boolean", False, bool), ("integer", 0, int), ("number", 0.0, float), ("string", "", str)],
)
def test_preserve_falsy_default(json_type: str, default: Any, python_type: type) -> None:
    json_schema = {"type": "object", "properties": {"an_arg": {"type": json_type, "default": default}}}

    model = JSONSchemaModel.create("falsy_defaultArguments", json_schema)
    field_info = model.model_fields["an_arg"]

    assert field_info.annotation is python_type
    assert field_info.default == default
    assert model().model_dump() == {"an_arg": default}


@pytest.mark.unit
def test_simplify_schema() -> None:
    schema = {
        "additionalProperties": False,
        "properties": {
            "parameters": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "additionalProperties": False,
                "properties": {
                    "namespace": {
                        "anyOf": [
                            {"anyOf": [{"not": {}}, {"type": "string"}]},
                            {"anyOf": [{"not": {}}, {"type": "bool"}]},
                            {"type": "number", "min": 5},
                        ],
                    },
                },
                "type": "object",
            },
        },
        "required": ["parameters"],
        "title": "list_application_needs",
        "type": "object",
    }
    simplify_json_schema(schema)
    assert schema == {
        "additionalProperties": False,
        "properties": {
            "parameters": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "additionalProperties": False,
                "properties": {
                    "namespace": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "bool"},
                            {"type": "number", "min": 5},
                        ]
                    },
                },
                "type": "object",
            },
        },
        "required": ["parameters"],
        "title": "list_application_needs",
        "type": "object",
    }


@pytest.mark.unit
@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_simplify_schema_drops_only_branches_that_match_nothing(keyword: str) -> None:
    value = {keyword: [{}, False, {"not": {}}, {"type": "null"}]}
    schema = {"type": "object", "properties": {"value": value}}
    simplify_json_schema(schema)
    assert schema["properties"] == {"value": {keyword: [{}, {"type": "null"}]}}


@pytest.mark.unit
def test_type_list_is_a_union_of_types() -> None:
    model = JSONSchemaModel.create(
        "type_list",
        {
            "type": "object",
            "properties": {
                "title": {"type": ["string", "null"]},
                "id": {"type": ["string", "integer"]},
                "tags": {"type": ["array", "null"], "items": {"type": "string"}},
            },
            "required": ["id"],
        },
    )

    assert model.model_fields["title"].annotation == str | None
    assert model.model_fields["id"].annotation == str | int
    assert model.model_fields["tags"].annotation == list[str] | None

    assert model(title="Dr.", id=5, tags=["a"]).model_dump() == {"title": "Dr.", "id": 5, "tags": ["a"]}
    assert model(title=None, id="x", tags=None).model_dump() == {"title": None, "id": "x", "tags": None}
    with pytest.raises(ValidationError):
        model(title=["Dr."], id=5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("property_schema", "real_value", "omission_allowed", "omitted_value", "none_allowed"),
    [
        ({"type": ["string", "null"]}, "text", False, None, True),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "text", False, None, True),
        ({"oneOf": [{"type": "string"}, {"type": "null"}]}, "text", False, None, True),
        ({"type": "null"}, None, False, None, True),
        ({"type": ["string", "null"], "default": None}, "text", True, None, True),
        ({"const": "fixed"}, "fixed", True, "fixed", False),
        ({"title": "Value"}, "text", False, None, True),
        ({"enum": ["a", None]}, "a", False, None, True),
        (None, "text", False, None, True),
    ],
    ids=[
        "type-list",
        "any-of",
        "one-of",
        "null",
        "explicit-null-default",
        "const",
        "no-type",
        "enum-with-null",
        "pydantic-round-trip",
    ],
)
def test_required_nullable_property(
    property_schema: dict[str, Any] | None,
    real_value: Any,
    omission_allowed: bool,
    omitted_value: Any,
    none_allowed: bool,
) -> None:
    if property_schema is None:

        class NullableModel(BaseModel):
            value: str | None

        schema = NullableModel.model_json_schema()
    else:
        schema = {
            "type": "object",
            "properties": {"value": property_schema},
            "required": ["value"],
        }

    model = JSONSchemaModel.create("required_nullable", schema)

    if omission_allowed:
        assert model.model_validate({}).model_dump()["value"] == omitted_value
    else:
        with pytest.raises(ValidationError):
            model.model_validate({})
    if none_allowed:
        assert model.model_validate({"value": None}).model_dump()["value"] is None
    else:
        with pytest.raises(ValidationError):
            model.model_validate({"value": None})
    if real_value is not None:
        assert model.model_validate({"value": real_value}).model_dump()["value"] == real_value


@pytest.mark.unit
def test_nested_required_nullable_property() -> None:
    model = JSONSchemaModel.create(
        "nested_required_nullable",
        {
            "type": "object",
            "properties": {
                "outer": {
                    "type": "object",
                    "properties": {"value": {"type": ["string", "null"]}},
                    "required": ["value"],
                }
            },
            "required": ["outer"],
        },
    )

    with pytest.raises(ValidationError):
        model.model_validate({"outer": {}})
    assert model.model_validate({"outer": {"value": None}}).model_dump() == {"outer": {"value": None}}


@pytest.mark.unit
def test_property_without_type_accepts_any_value() -> None:
    # FastMCP's schema for a `value: Any` parameter has no "type".
    model = JSONSchemaModel.create(
        "putArguments",
        {
            "type": "object",
            "properties": {"key": {"type": "string"}, "value": {"title": "Value"}, "note": {}},
            "required": ["key", "value"],
        },
    )

    for value in ({"a": 1}, [1, 2], "text", 3, None):
        assert model(key="k", value=value).model_dump() == {"key": "k", "value": value, "note": None}
    assert model(key="k", value=1, note="n").model_dump()["note"] == "n"


@pytest.mark.unit
def test_non_string_const_is_a_literal() -> None:
    model = JSONSchemaModel.create(
        "const_values",
        {
            "type": "object",
            "properties": {"version": {"const": 2}, "enabled": {"const": True}},
            "required": ["version", "enabled"],
        },
    )

    assert model(version=2, enabled=True).model_dump() == {"version": 2, "enabled": True}
    with pytest.raises(ValidationError):
        model(version=3, enabled=True)
    with pytest.raises(ValidationError):
        model(version=2, enabled=False)


@pytest.mark.unit
def test_omitted_const_defaults_to_its_value() -> None:
    model = JSONSchemaModel.create(
        "const_defaults",
        {
            "type": "object",
            "properties": {
                "zero": {"const": 0},
                "off": {"const": False},
                "empty": {"const": ""},
                "two": {"const": 2},
            },
        },
    )

    assert model().model_dump() == {"zero": 0, "off": False, "empty": "", "two": 2}


@pytest.mark.unit
def test_type_list_applies_each_keyword_to_its_own_types() -> None:
    model = JSONSchemaModel.create(
        "scoped_keywords",
        {
            "type": "object",
            "properties": {
                "id": {"type": ["string", "integer"], "minimum": 1, "pattern": "^[a-z]+$"},
                "count": {"type": ["integer", "null"], "minimum": 0},
            },
            "required": ["id"],
        },
    )

    assert model(id="abc").model_dump() == {"id": "abc", "count": None}
    assert model(id=5, count=0).model_dump() == {"id": 5, "count": 0}
    for bad in ("ABC", 0):
        with pytest.raises(ValidationError):
            model(id=bad)
    with pytest.raises(ValidationError):
        model(id="abc", count=-1)


@pytest.mark.unit
def test_any_of_preserves_pydantic_branch_constraints() -> None:
    class Arguments(BaseModel):
        value: Annotated[int, Field(ge=1, le=10)] | Annotated[str, Field(pattern="^item-[0-9]+$")] | None

    schema = Arguments.model_json_schema()
    model = JSONSchemaModel.create("constrained_union", schema)

    for value in (1, 10, "item-12", None):
        assert model(value=value).model_dump() == Arguments(value=value).model_dump()
    for value in (0, 11, "invalid"):
        with pytest.raises(ValidationError):
            Arguments(value=value)
        with pytest.raises(ValidationError):
            model(value=value)
    assert model.model_json_schema() == schema


@pytest.mark.unit
@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_union_preserves_distinct_constraints_on_the_same_type(keyword: str) -> None:
    model = JSONSchemaModel.create(
        "disjoint_ranges",
        {
            "type": "object",
            "properties": {
                "value": {
                    keyword: [
                        {"type": "integer", "minimum": 1, "maximum": 3},
                        {"type": "integer", "minimum": 7, "maximum": 9},
                    ]
                }
            },
            "required": ["value"],
        },
    )

    for value in (1, 3, 7, 9):
        assert model(value=value).model_dump() == {"value": value}
    for value in (0, 5, 10):
        with pytest.raises(ValidationError):
            model(value=value)


@pytest.mark.unit
def test_any_of_preserves_constraints_in_array_items() -> None:
    class Arguments(BaseModel):
        values: list[Annotated[int, Field(ge=1)] | Annotated[str, Field(pattern="^item-[0-9]+$")]]

    model = JSONSchemaModel.create("constrained_items", Arguments.model_json_schema())

    assert model(values=[1, "item-12"]).model_dump() == {"values": [1, "item-12"]}
    for values in ([0], ["invalid"]):
        with pytest.raises(ValidationError):
            model(values=values)


@pytest.mark.unit
def test_property_names_pydantic_reserves_are_aliased() -> None:
    # Search and document-store tools often take "_id" or "_source"; Pydantic rejects such field names.
    model = JSONSchemaModel.create(
        "get_document",
        {
            "type": "object",
            "properties": {
                "_id": {"type": "string"},
                "field_id": {"type": "string"},
                "model_config": {"type": "string"},
                "query": {"type": "object", "properties": {"_op": {"type": "string"}}, "required": ["_op"]},
            },
            "required": ["_id"],
        },
    )

    data = {"_id": "doc-1", "field_id": "other", "model_config": "c", "query": {"_op": "eq"}}
    instance = model.model_validate(data)
    assert instance.model_dump() == data
    assert model.model_validate({"_id": "doc-2"}).model_dump(exclude_unset=True) == {"_id": "doc-2"}
    assert "_id" in model.model_json_schema()["properties"]
    with pytest.raises(ValidationError):
        model.model_validate({})


@pytest.mark.unit
@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_optional_union_property_can_be_omitted(keyword: str) -> None:
    # Zod's z.union([...]).optional() and OpenAPI-derived tools (Notion's API-post-search `sort`) emit this shape.
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "sort": {
                keyword: [
                    {"type": "object", "properties": {"direction": {"type": "string"}}},
                    {"type": "string"},
                ]
            },
        },
        "required": ["query"],
    }
    model = JSONSchemaModel.create("search", schema)

    instance = model.model_validate({"query": "x"})
    assert instance.model_dump(exclude_unset=True) == {"query": "x"}
    # pyrefly: ignore [missing-attribute]
    assert model.model_validate({"query": "x", "sort": "asc"}).sort == "asc"
    # pyrefly: ignore [missing-attribute]
    assert model.model_validate({"query": "x", "sort": {"direction": "asc"}}).sort.direction == "asc"


@pytest.mark.unit
def test_boolean_subschemas_accept_any_value() -> None:
    # The Go MCP SDK (google/jsonschema-go) marshals the schema of an `any` field as `true`.
    model = JSONSchemaModel.create(
        "set_value",
        {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "value": True,
                "tags": {"type": ["null", "array"], "items": True},
            },
            "required": ["key", "value"],
            "additionalProperties": False,
        },
    )

    data = {"key": "k", "value": {"a": [1, 2]}, "tags": ["x", 3]}
    assert model.model_validate(data).model_dump() == data
    assert model.model_fields["value"].annotation is Any


@pytest.mark.unit
@pytest.mark.parametrize("items", [True, [{"type": "number"}, {"type": "string"}]])
def test_array_items_that_are_not_an_object(items: Any) -> None:
    # google/jsonschema-go marshals `[]any` as `{"type": "array", "items": true}`;
    # draft-07 tuples (e.g. from zod-to-json-schema) list one schema per position.
    schema = {"type": "object", "properties": {"values": {"type": "array", "items": items}}, "required": ["values"]}
    model = JSONSchemaModel.create("set_values", schema)

    data = {"values": [1, "x"]}
    assert model.model_validate(data).model_dump() == data
    assert model.model_json_schema()["properties"]["values"]["items"] == items
    with pytest.raises(ValidationError):
        model.model_validate({"values": "x"})


@pytest.mark.unit
@pytest.mark.parametrize("value", ["x", 1, {"a": [1]}, None])
def test_nullable_any_property_accepts_any_value(value: Any) -> None:
    # Pydantic, and so FastMCP, emits `{"anyOf": [{}, {"type": "null"}]}` for `Any | None`.
    source = create_model("Args", required=(Any | None, ...), optional=(Any | None, None), items=(list[Any | None], []))
    schema = source.model_json_schema()
    model = JSONSchemaModel.create("set_value", schema)

    data = {"required": value, "optional": value, "items": [value]}
    assert model.model_validate(data).model_dump() == data
    assert model.model_validate({"required": value}).model_dump(exclude_unset=True) == {"required": value}
    with pytest.raises(ValidationError):
        model.model_validate({})

    # The model must not be told that the parameters only take null.
    assert model.model_json_schema()["properties"] == schema["properties"]
