# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

import pytest
from jsonref import JsonRefError
from pydantic import BaseModel, ValidationError
from syrupy.assertion import SnapshotAssertion

from beeai_framework import adapters as adapters_pkg
from beeai_framework.backend.constants import BackendProviders
from beeai_framework.backend.errors import BackendError
from beeai_framework.backend.utils import generate_tool_union_schema, inline_schema_refs, load_model, load_module
from beeai_framework.tools import AnyTool, tool


@tool()
def tool_sum(a: int, b: int = 0) -> int:
    """Sum tool"""

    return a + b


@tool()
def tool_greet(name: int) -> str:
    """Greet tool"""

    return f"Hello {name}!"


@tool()
def tool_literal(kind: Literal["fixed"]) -> str:
    """Tool with a literal-valued parameter."""

    return kind


@pytest.mark.unit
@pytest.mark.parametrize("strict", [True, False])
def test_generate_tool_union_schema(strict: bool, snapshot: SnapshotAssertion) -> None:
    tools: list[AnyTool] = [tool_sum, tool_greet]
    result, _ = generate_tool_union_schema(
        tools, strict=strict, allow_parallel_tool_calls=False, allow_top_level_union=True
    )

    assert result["json_schema"] == snapshot()


@pytest.mark.unit
@pytest.mark.parametrize("strict", [True, False])
def test_generate_tool_union_schema_non_strict(strict: bool, snapshot: SnapshotAssertion) -> None:
    result, _ = generate_tool_union_schema(
        [tool_sum], strict=strict, allow_parallel_tool_calls=False, allow_top_level_union=True
    )
    assert result["json_schema"] == snapshot()


@pytest.mark.unit
def test_generate_tool_union_wrapped_schema(snapshot: SnapshotAssertion) -> None:
    tools: list[AnyTool] = [tool_sum, tool_greet]
    result, _ = generate_tool_union_schema(
        tools, strict=False, allow_parallel_tool_calls=True, allow_top_level_union=False
    )
    assert result["json_schema"] == snapshot()


class TreeNode(BaseModel):
    name: str
    children: list["TreeNode"] = []


@pytest.mark.unit
def test_inline_schema_refs_non_recursive() -> None:
    schema = {
        "type": "object",
        "properties": {"point": {"$ref": "#/$defs/Point"}},
        "$defs": {"Point": {"type": "object", "properties": {"x": {"type": "number"}}}},
    }

    assert inline_schema_refs(schema) == {
        "type": "object",
        "properties": {"point": {"type": "object", "properties": {"x": {"type": "number"}}}},
    }


@pytest.mark.unit
def test_inline_schema_refs_requires_a_self_contained_schema(tmp_path: Path) -> None:
    other = tmp_path / "point.json"
    other.write_text('{"type": "object"}')
    schema = {"type": "object", "properties": {"point": {"$ref": other.as_uri()}}, "$defs": {}}

    with pytest.raises(JsonRefError, match="Only references within the schema are supported"):
        inline_schema_refs(schema)


@pytest.mark.unit
def test_inline_schema_refs_recursive_model() -> None:
    result = inline_schema_refs(TreeNode.model_json_schema())

    assert type(result) is dict
    assert json.loads(json.dumps(result)) == {
        "type": "object",
        "title": "TreeNode",
        "required": ["name"],
        "properties": {
            "name": {"title": "Name", "type": "string"},
            "children": {"default": [], "items": {"$ref": "#/$defs/TreeNode"}, "title": "Children", "type": "array"},
        },
        "$defs": {"TreeNode": TreeNode.model_json_schema()["$defs"]["TreeNode"]},
    }


@pytest.mark.unit
def test_inline_schema_refs_keeps_only_recursive_definitions() -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"expr": {"$ref": "#/$defs/Expr"}},
        "required": ["expr"],
        "$defs": {
            "Expr": {"anyOf": [{"$ref": "#/$defs/Literal"}, {"$ref": "#/$defs/Op"}]},
            "Op": {
                "type": "object",
                "properties": {"left": {"$ref": "#/$defs/Expr"}, "right": {"$ref": "#/$defs/Expr"}},
            },
            "Literal": {"type": "object", "properties": {"value": {"type": "number"}}},
        },
    }

    result = inline_schema_refs(schema)

    literal = {"type": "object", "properties": {"value": {"type": "number"}}}
    assert set(result["$defs"]) == {"Expr", "Op"}
    assert result["properties"]["expr"] == {"anyOf": [literal, {"$ref": "#/$defs/Op"}]}
    assert result["$defs"]["Expr"] == {"anyOf": [literal, {"$ref": "#/$defs/Op"}]}
    assert result["$defs"]["Op"]["properties"]["left"] == {"$ref": "#/$defs/Expr"}
    json.dumps(result)


@pytest.mark.unit
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("tools", [[tool_sum], [tool_sum, tool_greet]])
@pytest.mark.parametrize(("wrapped", "parallel"), [(False, False), (True, False), (False, True), (True, True)])
def test_guided_tool_names(tools: list[AnyTool], strict: bool, wrapped: bool, parallel: bool) -> None:
    result, validator = generate_tool_union_schema(
        tools,
        strict=strict,
        allow_parallel_tool_calls=parallel,
        allow_top_level_union=not wrapped,
        use_enum_for_tool_names=True,
    )
    schema = result["json_schema"]["schema"]
    multiple = len(tools) > 1
    if multiple and wrapped:
        schema = schema["properties"]["item"]
    if multiple and parallel:
        schema = schema["items"]
    variants = schema.get("anyOf", [schema])
    for variant, expected in zip(variants, tools, strict=True):
        name = variant["properties"]["name"]
        assert name["enum"] == [expected.name]
        assert "const" not in name

    def validate(name: str, arguments: dict[str, int]) -> None:
        call = {"name": name, "parameters": arguments}
        value = [call] if multiple and parallel else call
        validator.model_validate({"item": value} if multiple and wrapped else value)

    validate("tool_sum", {"a": 1, "b": 2})
    with pytest.raises(ValidationError):
        validate("final_answer", {"a": 1, "b": 2})
    if multiple:
        validate("tool_greet", {"name": 1})
        with pytest.raises(ValidationError):
            validate("tool_sum", {"name": 1})


@pytest.mark.unit
def test_guided_tool_parameter_literal_unchanged() -> None:
    def parameters(use_enum: bool) -> dict:
        result, _ = generate_tool_union_schema(
            [tool_literal],
            strict=False,
            allow_parallel_tool_calls=False,
            allow_top_level_union=True,
            use_enum_for_tool_names=use_enum,
        )
        return result["json_schema"]["schema"]["properties"]["parameters"]

    assert parameters(True) == parameters(False)
    assert parameters(True)["properties"]["kind"]["const"] == "fixed"


@pytest.mark.unit
def test_empty_guided_tool_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool_sum, "name", "")
    with pytest.raises(ValueError, match="must not be empty"):
        generate_tool_union_schema(
            [tool_sum],
            strict=False,
            allow_parallel_tool_calls=False,
            allow_top_level_union=True,
            use_enum_for_tool_names=True,
        )


@pytest.mark.unit
@pytest.mark.parametrize("wrapped", [False, True])
def test_parallel_tool_calls_with_fallback_tool(wrapped: bool) -> None:
    _, validator = generate_tool_union_schema(
        [tool_sum, tool_greet],
        strict=False,
        allow_parallel_tool_calls=True,
        allow_top_level_union=not wrapped,
        fallback_tool=tool_sum,
    )

    def validate(value: Any) -> Any:
        result: Any = validator.model_validate(value)
        return (result.item if wrapped else result).model_dump()

    calls = [
        {"name": "tool_sum", "parameters": {"a": 1, "b": 2}},
        {"name": "tool_greet", "parameters": {"name": 3}},
    ]
    expected = [dict(call) for call in calls]
    assert validate([dict(call) for call in calls]) == expected
    if wrapped:
        assert validate({"item": [dict(call) for call in calls]}) == expected

    # A single call or bare parameters still resolve, now as a one-item list.
    assert validate({"name": "tool_sum", "parameters": {"a": 1, "b": 2}}) == [expected[0]]
    assert validate({"a": 1, "b": 2}) == [expected[0]]
    assert validate([{"a": 1, "b": 2}, {"name": "tool_greet", "parameters": {"name": 3}}]) == expected


ADAPTERS_DIR = Path(adapters_pkg.__file__).parent if adapters_pkg.__file__ else Path("")


def _backend_package_importable(module: str) -> bool:
    """True when a provider's backend package can be imported in the current environment.

    In partial installations a provider's parent package may fail to import because one of its
    own optional dependencies is missing; such providers cannot exercise the missing-module path
    and are skipped rather than reported as failures.
    """
    try:
        import_module(f"beeai_framework.adapters.{module}.backend")
    except ModuleNotFoundError:
        return False
    return True


@pytest.mark.unit
@pytest.mark.parametrize("model_type", ["chat", "embedding"])
def test_load_model_without_provider_module_raises_backend_error(
    model_type: Literal["chat", "embedding"],
) -> None:
    """A registered provider that does not ship the requested backend module must fail with a
    BackendError, not leak a ModuleNotFoundError (which misleadingly suggests a missing install).
    """
    for provider in BackendProviders.values():
        module_file = ADAPTERS_DIR / provider.module / "backend" / f"{model_type}.py"
        if module_file.exists() or not _backend_package_importable(provider.module):
            continue
        with pytest.raises(BackendError):
            load_model(f"{provider.module}:some-model", model_type)


@pytest.mark.unit
def test_load_module_without_provider_module_raises_backend_error() -> None:
    """Same guarantee for load_module (e.g. vector stores): unsupported provider -> BackendError."""
    provider = BackendProviders["Ollama"]  # ships chat/embedding only, no vector_store backend
    assert not (ADAPTERS_DIR / provider.module / "backend" / "vector_store.py").exists()
    assert _backend_package_importable(provider.module)
    with pytest.raises(BackendError):
        load_module(f"{provider.module}:SomeVectorStore", "vector_store")


@pytest.mark.unit
def test_load_model_propagates_missing_dependency_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a missing provider backend module maps to BackendError; import errors of the module's
    own dependencies must still propagate unchanged.
    """
    real_import = import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "beeai_framework.adapters.openai.backend.chat":
            raise ModuleNotFoundError("No module named 'some_missing_dep'", name="some_missing_dep")
        return real_import(name, package)

    monkeypatch.setattr("beeai_framework.backend.utils.import_module", fake_import)
    with pytest.raises(ModuleNotFoundError) as exc_info:
        load_model("openai:some-model", "chat")
    assert exc_info.value.name == "some_missing_dep"
