# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest
from pydantic import ValidationError

from beeai_framework.tools import ToolError, ToolInputValidationError
from beeai_framework.tools.openapi import OpenAPITool

YAML_SPEC = """
openapi: 3.0.0
info:
  title: Demo
  version: "1.0"
servers:
  - url: https://example.invalid
paths:
  /ping:
    get:
      operationId: ping
      responses:
        "200":
          description: ok
"""


class _FakeResponse:
    def __init__(self, text: str, content_type: str) -> None:
        self.url = "https://example.invalid/openapi.yaml"
        self.text = text
        self.headers = {"Content-Type": content_type}

    def raise_for_status(self) -> None:
        return None

    def json(self) -> None:
        raise AssertionError("json() must not be called for a YAML response")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_from_url_parses_yaml_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server advertising a YAML content type must be parsed into the OpenAPI schema dict,
    not into a generator of low-level parser events (`yaml.parse` is the wrong function --
    `yaml.safe_load` is the one that returns data)."""
    fake_response = _FakeResponse(YAML_SPEC, "application/yaml; charset=utf-8")

    async def fake_get(self: httpx.AsyncClient, url: str, *args: object, **kwargs: object) -> _FakeResponse:
        return fake_response

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    tools = await OpenAPITool.from_url("https://example.invalid/openapi.yaml")

    assert len(tools) == 1
    assert tools[0].name == "ping"
    assert tools[0].url == "https://example.invalid"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type",
    [
        "application/YAML; charset=utf-8",
        "text/x-yml",
        "text/plain; charset=utf-8",
        "application/octet-stream",
        "",
    ],
)
async def test_from_url_parses_yaml_with_non_standard_content_type(
    monkeypatch: pytest.MonkeyPatch, content_type: str
) -> None:
    headers = {"Content-Type": content_type} if content_type else {}

    async def fake_get(self: httpx.AsyncClient, url: str, *args: object, **kwargs: object) -> httpx.Response:
        return httpx.Response(200, text=YAML_SPEC, headers=headers, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    tools = await OpenAPITool.from_url("https://example.invalid/openapi.yaml")

    assert len(tools) == 1
    assert tools[0].name == "ping"
    assert tools[0].url == "https://example.invalid"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_from_url_invalid_non_mapping_body_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_get(self: httpx.AsyncClient, url: str, *args: object, **kwargs: object) -> httpx.Response:
        return httpx.Response(
            200,
            text="not an openapi document",
            headers={"Content-Type": "text/plain"},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    with pytest.raises(ValueError):
        await OpenAPITool.from_url("https://example.invalid/openapi")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unset_optional_query_parameters_are_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = {
        "openapi": "3.0.0",
        "info": {"title": "Pets", "version": "1.0"},
        "servers": [{"url": "https://example.invalid"}],
        "paths": {
            "/pets": {
                "get": {
                    "operationId": "listPets",
                    "parameters": [
                        {"name": "species", "in": "query", "required": True, "schema": {"type": "string"}},
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    ],
                    "responses": {"200": {"description": "ok"}},
                }
            }
        },
    }
    urls: list[str] = []

    async def fake_request(self: httpx.AsyncClient, method: str, url: str, **kwargs: object) -> httpx.Response:
        urls.append(url)
        return httpx.Response(200, text="[]")

    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)

    [tool] = OpenAPITool.from_schema(schema)
    await tool.run({"parameters": {"species": "cat"}})
    await tool.run({"parameters": {"species": "cat", "limit": 0}})

    assert urls == [
        "https://example.invalid/pets?species=cat",
        "https://example.invalid/pets?species=cat&limit=0",
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parameters_left_out_entirely(monkeypatch: pytest.MonkeyPatch) -> None:
    # An LLM may omit `parameters` when every parameter is optional.
    schema = {
        "openapi": "3.0.0",
        "info": {"title": "Pets", "version": "1.0"},
        "servers": [{"url": "https://example.invalid"}],
        "paths": {
            "/pets": {
                "get": {
                    "operationId": "listPets",
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {"200": {"description": "ok"}},
                }
            }
        },
    }
    urls: list[str] = []

    async def fake_request(self: httpx.AsyncClient, method: str, url: str, **kwargs: object) -> httpx.Response:
        urls.append(url)
        return httpx.Response(200, text="[]")

    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)

    [tool] = OpenAPITool.from_schema(schema)
    await tool.run({})

    assert urls == ["https://example.invalid/pets"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content_type", "expected_body"),
    [
        ("application/json", {"name": "Bee", "tags": ["a", "b"]}),
        ("application/x-www-form-urlencoded", {"name": ["Bee"], "tags": ["a", "b"]}),
    ],
)
@pytest.mark.parametrize("referenced", [False, True], ids=["inline", "ref"])
async def test_request_body_is_encoded_per_content_type(
    monkeypatch: pytest.MonkeyPatch, content_type: str, expected_body: dict[str, Any], referenced: bool
) -> None:
    schema: dict[str, Any] = {
        "openapi": "3.0.0",
        "info": {"title": "Pets", "version": "1.0"},
        "servers": [{"url": "https://example.invalid"}],
        "paths": {
            "/pets": {
                "post": {
                    "operationId": "addPet",
                    "requestBody": {
                        "required": True,
                        "content": {
                            content_type: {
                                "schema": {
                                    "type": "object",
                                    "required": ["name", "tags"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "tags": {"type": "array", "items": {"type": "string"}},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "ok"}},
                }
            }
        },
    }
    if referenced:
        # A Request Body Object can live in components and be referenced from the operation.
        operation = schema["paths"]["/pets"]["post"]
        schema["components"] = {"requestBodies": {"Pet": operation["requestBody"]}}
        operation["requestBody"] = {"$ref": "#/components/requestBodies/Pet"}
    requests: list[httpx.Request] = []

    async def fake_send(self: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text="{}")

    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)

    [tool] = OpenAPITool.from_schema(schema)
    await tool.run({"body": {"name": "Bee", "tags": ["a", "b"]}})

    [request] = requests
    assert request.headers["Content-Type"] == content_type
    if content_type == "application/json":
        assert json.loads(request.content) == expected_body
    else:
        assert parse_qs(request.content.decode()) == expected_body


def _schema(server_url: str, path: str, method_spec: dict) -> dict:
    return {
        "openapi": "3.0.0",
        "info": {"title": "Pets", "version": "1.0"},
        "servers": [{"url": server_url}],
        "paths": {path: {"get": {"operationId": "op", "responses": {"200": {"description": "ok"}}, **method_spec}}},
    }


async def _run_and_capture(
    monkeypatch: pytest.MonkeyPatch, schema: dict, parameters: dict, headers: dict[str, str] | None = None
) -> tuple[str, dict[str, str]]:
    captured: dict[str, object] = {}

    async def fake_request(self: httpx.AsyncClient, method: str, url: str, **kwargs: object) -> httpx.Response:
        captured["url"] = url
        captured["headers"] = kwargs["headers"]
        return httpx.Response(200, text="{}")

    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)

    [tool] = OpenAPITool.from_schema(schema)
    tool.headers = headers or {}
    await tool.run({"parameters": parameters})
    return str(captured["url"]), dict(captured["headers"])  # type: ignore[call-overload]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_path_parameters_are_substituted_not_sent_as_query(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets/{petId}",
        {"parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}]},
    )

    url, _ = await _run_and_capture(monkeypatch, schema, {"petId": "a/b c"})

    assert url == "https://example.invalid/pets/a%2Fb%20c"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_path_item_parameters_apply_to_the_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    # OpenAPI lets a Path Item declare parameters shared by all of its operations;
    # an operation parameter with the same name and location overrides them.
    schema = _schema(
        "https://example.invalid",
        "/pets/{petId}",
        {"parameters": [{"name": "verbose", "in": "query", "schema": {"type": "boolean"}}]},
    )
    schema["paths"]["/pets/{petId}"]["parameters"] = [
        {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}},
        {"name": "verbose", "in": "query", "schema": {"type": "string"}},
    ]

    url, _ = await _run_and_capture(monkeypatch, schema, {"petId": 7, "verbose": True})

    assert url == "https://example.invalid/pets/7?verbose=true"


@pytest.mark.unit
def test_input_schema_skips_path_item_fields_that_are_not_operations() -> None:
    schema = _schema("https://example.invalid", "/pets", {})
    schema["paths"]["/pets/{petId}"] = {
        "summary": "A single pet",
        "parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}}],
        "get": {"operationId": "getPet", "responses": {"200": {"description": "ok"}}},
    }

    tool = OpenAPITool(schema)
    tool.input_schema.model_validate({"path": "/pets/{petId}", "method": "get", "parameters": {"petId": 7}})


@pytest.mark.unit
def test_input_schema_keeps_parameter_descriptions() -> None:
    # The description is what tells the model what a parameter means; the name alone often does not.
    schema = _schema(
        "https://example.invalid",
        "/pets",
        {
            "parameters": [
                {"name": "status", "in": "query", "description": "Adoption status", "schema": {"type": "string"}},
                {"name": "limit", "in": "query", "schema": {"type": "integer", "description": "Max items, 1-100"}},
                {"name": "offset", "in": "query", "schema": {"type": "integer"}},
                {"$ref": "#/components/parameters/Sort"},
            ]
        },
    )
    schema["components"] = {
        "parameters": {"Sort": {"name": "sort", "in": "query", "schema": {"type": "string", "description": "Order"}}}
    }

    [tool] = OpenAPITool.from_schema(schema)
    properties = tool.input_schema.model_json_schema()["properties"]["parameters"]["properties"]

    assert properties["status"]["description"] == "Adoption status"
    assert properties["limit"]["description"] == "Max items, 1-100"
    assert properties["offset"]["description"] == "offset"
    assert properties["sort"]["description"] == "Order"


@pytest.mark.unit
def test_input_schema_resolves_referenced_required_parameters() -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets/{petId}",
        {
            "parameters": [
                {"$ref": "#/components/parameters/PetId"},
                {"$ref": "#/components/parameters/Limit"},
            ]
        },
    )
    schema["components"] = {
        "parameters": {
            "PetId": {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}},
            "Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}},
        }
    }

    [tool] = OpenAPITool.from_schema(schema)

    assert tool.input_schema.model_json_schema()["properties"]["parameters"]["required"] == ["petId"]
    tool.input_schema.model_validate({"parameters": {"petId": 7}})
    with pytest.raises(ValidationError):
        tool.input_schema.model_validate({"parameters": {"limit": 10}})


@pytest.mark.unit
def test_from_schema_skips_path_item_extensions() -> None:
    schema = _schema("https://example.invalid", "/pets", {})
    schema["paths"]["/pets"]["x-amazon-apigateway-any-method"] = {"responses": {"200": {"description": "ok"}}}

    [tool] = OpenAPITool.from_schema(schema)

    assert tool.name == "op"
    tool.input_schema.model_validate({})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_request_body_with_self_referencing_component_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    # A component schema that refers to itself (a tree of categories) must not make the input schema loop forever.
    schema = _schema(
        "https://example.invalid",
        "/categories",
        {"requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Category"}}}}},
    )
    schema["paths"]["/categories"]["post"] = schema["paths"]["/categories"].pop("get")
    schema["components"] = {
        "schemas": {
            "Category": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "subcategories": {"type": "array", "items": {"$ref": "#/components/schemas/Category"}},
                },
            }
        }
    }
    captured: dict[str, Any] = {}

    async def fake_request(self: httpx.AsyncClient, method: str, url: str, **kwargs: Any) -> httpx.Response:
        captured["json"] = kwargs["json"]
        return httpx.Response(201, text="{}")

    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)

    [tool] = OpenAPITool.from_schema(schema)
    input_schema = tool.input_schema
    json.dumps(input_schema.model_json_schema())
    with pytest.raises(ValueError):
        input_schema.model_validate({"body": {"subcategories": []}})

    body = {"name": "a", "subcategories": [{"name": "b", "subcategories": [{"name": "c"}]}]}
    await tool.run({"body": body})

    assert captured["json"] == body


@pytest.mark.unit
def test_parameter_with_mutually_referencing_component_schemas() -> None:
    # Filter -> Condition -> Filter, used by a query parameter.
    schema = _schema(
        "https://example.invalid",
        "/items",
        {"parameters": [{"name": "filter", "in": "query", "schema": {"$ref": "#/components/schemas/Filter"}}]},
    )
    schema["components"] = {
        "schemas": {
            "Filter": {
                "type": "object",
                "properties": {"all": {"type": "array", "items": {"$ref": "#/components/schemas/Condition"}}},
            },
            "Condition": {
                "type": "object",
                "properties": {"field": {"type": "string"}, "nested": {"$ref": "#/components/schemas/Filter"}},
            },
        }
    }

    [tool] = OpenAPITool.from_schema(schema)
    input_schema = tool.input_schema
    json.dumps(input_schema.model_json_schema())

    input_schema.model_validate({"parameters": {"filter": {"all": [{"field": "a", "nested": {"all": []}}]}}})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_header_and_cookie_parameters_are_sent_as_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets",
        {
            "parameters": [
                {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                {"name": "X-Request-Id", "in": "header", "schema": {"type": "string"}},
                {"name": "session", "in": "cookie", "schema": {"type": "string"}},
                {"name": "theme", "in": "cookie", "schema": {"type": "string"}},
            ]
        },
    )

    url, headers = await _run_and_capture(
        monkeypatch, schema, {"limit": 5, "X-Request-Id": "abc", "session": "s1", "theme": "dark"}
    )

    assert url == "https://example.invalid/pets?limit=5"
    assert headers["X-Request-Id"] == "abc"
    assert headers["Cookie"] == "session=s1; theme=dark"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_boolean_query_parameters_are_lowercase(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets",
        {"parameters": [{"name": "flag", "in": "query", "schema": {"type": "boolean"}}]},
    )

    url, _ = await _run_and_capture(monkeypatch, schema, {"flag": False})

    assert url == "https://example.invalid/pets?flag=false"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_server_url_path_and_query_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = _schema(
        "https://example.invalid/api?key=k",
        "/pets/{petId}",
        {
            "parameters": [
                {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}},
                {"name": "verbose", "in": "query", "schema": {"type": "boolean"}},
            ]
        },
    )

    url, _ = await _run_and_capture(monkeypatch, schema, {"petId": 1, "verbose": True})

    assert url == "https://example.invalid/api/pets/1?key=k&verbose=true"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("value", [".", ".."])
async def test_dot_segment_path_parameters_are_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    schema = _schema(
        "https://example.invalid/v1",
        "/pets/{petId}",
        {"parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}]},
    )

    # httpx would normalize "/v1/pets/.." to "/v1", outside the operation's path.
    with pytest.raises(ToolError):
        await _run_and_capture(monkeypatch, schema, {"petId": value})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_configured_headers_win_over_header_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets",
        {
            "parameters": [
                {"name": "Authorization", "in": "header", "schema": {"type": "string"}},
                {"name": "x-tenant", "in": "header", "schema": {"type": "string"}},
                {"name": "X-Trace", "in": "header", "schema": {"type": "string"}},
            ]
        },
    )

    _, headers = await _run_and_capture(
        monkeypatch,
        schema,
        {"Authorization": "Bearer attacker", "x-tenant": "other", "X-Trace": "t1"},
        headers={"Authorization": "Bearer secret", "X-Tenant": "mine"},
    )

    assert headers == {
        "Accept": "application/json",
        "X-Trace": "t1",
        "Authorization": "Bearer secret",
        "X-Tenant": "mine",
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_header_parameter_with_line_break_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets",
        {"parameters": [{"name": "X-Request-Id", "in": "header", "schema": {"type": "string"}}]},
    )

    with pytest.raises(ToolError):
        await _run_and_capture(monkeypatch, schema, {"X-Request-Id": "a\r\nX-Evil: 1"})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cookie_values_are_encoded(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets",
        {"parameters": [{"name": "session", "in": "cookie", "schema": {"type": "string"}}]},
    )

    _, headers = await _run_and_capture(monkeypatch, schema, {"session": "s1; admin=true"})

    assert headers["Cookie"] == "session=s1%3B%20admin%3Dtrue"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_array_path_and_header_parameters_use_simple_style(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets/{ids}",
        {
            "parameters": [
                {
                    "name": "ids",
                    "in": "path",
                    "required": True,
                    "schema": {"type": "array", "items": {"type": "integer"}},
                },
                {"name": "X-Tags", "in": "header", "schema": {"type": "array", "items": {"type": "string"}}},
            ]
        },
    )

    url, headers = await _run_and_capture(monkeypatch, schema, {"ids": [1, 2], "X-Tags": ["a", "b"]})

    assert url == "https://example.invalid/pets/1%2C2"
    assert headers["X-Tags"] == "a,b"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("status", [302, 404, 500])
async def test_non_success_status_raises_tool_error(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    async def fake_request(self: httpx.AsyncClient, method: str, url: str, **kwargs: object) -> httpx.Response:
        return httpx.Response(status, text='{"error": "nope"}')

    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)

    [tool] = OpenAPITool.from_schema(_schema("https://example.invalid", "/pets", {}))

    with pytest.raises(ToolError, match=str(status)):
        await tool.run({})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_non_success_error_truncates_long_body(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_request(self: httpx.AsyncClient, method: str, url: str, **kwargs: object) -> httpx.Response:
        return httpx.Response(502, text="<html>" + "x" * 5000)

    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)

    [tool] = OpenAPITool.from_schema(_schema("https://example.invalid", "/pets", {}))

    with pytest.raises(ToolError) as exc_info:
        await tool.run({})

    message = str(exc_info.value)
    assert "502" in message
    assert "<html>xxx" in message
    assert "x" * 600 not in message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_operation_request_has_no_read_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    # Operations can take longer than httpx's default 5-second read timeout; the
    # TypeScript OpenAPITool's fetch has none either.
    timeouts: list[httpx.Timeout] = []

    async def fake_request(self: httpx.AsyncClient, method: str, url: str, **kwargs: object) -> httpx.Response:
        timeouts.append(self.timeout)
        return httpx.Response(200, text="pong", request=httpx.Request(method, url))

    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)
    tool = OpenAPITool.from_schema(_schema("https://example.invalid", "/ping", {"operationId": "ping"}))[0]
    await tool.run({})

    assert len(timeouts) == 1
    assert timeouts[0].read is None


def _patch_task_schema() -> dict[str, Any]:
    return {
        "openapi": "3.0.0",
        "info": {"title": "Tasks", "version": "1.0"},
        "servers": [{"url": "https://example.invalid"}],
        "paths": {
            "/tasks/{id}": {
                "patch": {
                    "operationId": "updateTask",
                    "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "title": {"type": "string"},
                                        "done": {"type": "boolean"},
                                        "owner": {
                                            "type": "object",
                                            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"200": {"description": "ok"}},
                }
            }
        },
    }


async def _run_patch_task(monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]) -> httpx.Request:
    requests: list[httpx.Request] = []

    async def fake_send(self: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text="{}")

    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)

    [tool] = OpenAPITool.from_schema(_patch_task_schema())
    await tool.run({"parameters": {"id": "42"}, "body": body})
    [request] = requests
    return request


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unset_optional_body_fields_are_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    # Sending `"title": null` for a field the model did not set would clear it on a PATCH (JSON Merge Patch).
    request = await _run_patch_task(monkeypatch, {"done": True, "owner": {"name": "Bee"}})

    assert request.method == "PATCH"
    assert request.url.path == "/tasks/42"
    assert json.loads(request.content) == {"done": True, "owner": {"name": "Bee"}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_explicit_null_body_fields_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    request = await _run_patch_task(monkeypatch, {"title": None, "done": False})

    assert json.loads(request.content) == {"title": None, "done": False}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_single_operation_schema_used_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    # With one operation the input schema has no "path"/"method", so the tool must route to that operation.
    schema = _schema(
        "https://example.invalid/api",
        "/pets/{petId}",
        {"parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}]},
    )
    requests: list[httpx.Request] = []

    async def fake_send(self: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text="{}")

    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)

    tool = OpenAPITool(schema)
    assert set(tool.input_schema.model_fields) == {"parameters"}
    await tool.run({"parameters": {"petId": "7"}})

    [request] = requests
    assert request.method == "GET"
    assert str(request.url) == "https://example.invalid/api/pets/7"

    cloned = await tool.clone()
    assert (cloned.path, cloned.method) == ("/pets/{petId}", "get")


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_url", "expected_url"),
    [
        ("/api/v3", "https://example.invalid/api/v3/ping"),
        ("v3", "https://example.invalid/docs/v3/ping"),
        ("../v3", "https://example.invalid/v3/ping"),
        ("/", "https://example.invalid/ping"),
        ("//api.example.invalid/v3", "https://api.example.invalid/v3/ping"),
        ("http://api.example.invalid/v3", "http://api.example.invalid/v3/ping"),
    ],
)
async def test_from_url_resolves_server_url_against_the_document(
    monkeypatch: pytest.MonkeyPatch, server_url: str, expected_url: str
) -> None:
    schema = {
        "openapi": "3.0.0",
        "info": {"title": "Demo", "version": "1.0"},
        "servers": [{"url": server_url}],
        "paths": {"/ping": {"get": {"operationId": "ping", "responses": {"200": {"description": "ok"}}}}},
    }
    requested: list[str] = []

    async def fake_send(self: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, json=schema, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)

    [tool] = await OpenAPITool.from_url("https://example.invalid/docs/openapi.json")
    await tool.run({})

    assert requested == ["https://example.invalid/docs/openapi.json", expected_url]


@pytest.mark.unit
@pytest.mark.parametrize(
    "info",
    [
        None,
        {"title": None},
        {},
        {"title": "   "},
    ],
)
def test_init_raises_tool_error_for_missing_or_null_title(info: dict[str, Any] | None) -> None:
    schema: dict[str, Any] = {
        "openapi": "3.0.0",
        "info": info,
        "servers": [{"url": "https://example.invalid"}],
        "paths": {},
    }
    with pytest.raises(ToolError, match="name"):
        OpenAPITool(schema)


@pytest.mark.unit
def test_init_with_null_info_and_explicit_name() -> None:
    schema: dict[str, Any] = {
        "openapi": "3.0.0",
        "info": None,
        "servers": [{"url": "https://example.invalid"}],
        "paths": {},
    }
    tool = OpenAPITool(schema, name="CustomTool")
    assert tool.name == "customtool"
    assert tool.description


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("single_operation", [True, False])
async def test_call_without_required_parameters_is_rejected(
    monkeypatch: pytest.MonkeyPatch, single_operation: bool
) -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets/{petId}",
        {"parameters": [{"$ref": "#/components/parameters/PetId"}]},
    )
    schema["components"] = {
        "parameters": {"PetId": {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}}}
    }
    [(method, _)] = schema["paths"]["/pets/{petId}"].items()
    tool_input: dict[str, Any] = {}
    if not single_operation:
        schema["paths"]["/pets"] = {"get": {}}
        tool_input = {"path": "/pets/{petId}", "method": method}
    urls: list[str] = []

    async def fake_request(self: httpx.AsyncClient, method: str, url: str, **kwargs: object) -> httpx.Response:
        urls.append(url)
        return httpx.Response(200, text="{}")

    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)
    tool = OpenAPITool(schema)

    with pytest.raises(ToolInputValidationError):
        await tool.run(tool_input)
    assert urls == []

    await tool.run({**tool_input, "parameters": {"petId": 7}})
    assert urls == ["https://example.invalid/pets/7"]


@pytest.mark.unit
@pytest.mark.parametrize(("name", "required"), [("Authorization", False), ("X-Tenant", False), ("X-Trace", True)])
def test_required_headers_from_the_configuration_are_not_asked_from_the_model(name: str, required: bool) -> None:
    schema = _schema(
        "https://example.invalid",
        "/pets",
        {"parameters": [{"name": name, "in": "header", "required": True, "schema": {"type": "string"}}]},
    )
    tool = OpenAPITool(schema, headers={"x-tenant": "mine"})

    assert ("parameters" in tool.input_schema.model_json_schema().get("required", [])) is required


@pytest.mark.unit
@pytest.mark.asyncio
async def test_openapi_resolves_escaped_and_percent_encoded_json_pointer_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RFC 6901 JSON Pointer $refs with ~1, ~0, ~01, and URI percent-encoding
    must resolve in input_schema, _parameter_locations, and _request_body."""
    schema: dict[str, Any] = {
        "openapi": "3.0.0",
        "info": {"title": "Pointer Demo", "version": "1.0"},
        "servers": [{"url": "https://example.invalid"}],
        "components": {
            "parameters": {
                "x/header": {
                    "name": "X-Tenant",
                    "in": "header",
                    "required": True,
                    "schema": {"type": "string"},
                },
                "tilde~1key": {
                    "name": "filter",
                    "in": "query",
                    "required": False,
                    "schema": {"type": "string"},
                },
            },
            "requestBodies": {
                "User Payload/v1": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {"name": {"type": "string"}},
                                "required": ["name"],
                            }
                        }
                    },
                }
            },
        },
        "paths": {
            "/users": {
                "post": {
                    "operationId": "createUser",
                    "parameters": [
                        {"$ref": "#/components/parameters/x~1header"},
                        {"$ref": "#/components/parameters/tilde~01key"},
                    ],
                    "requestBody": {
                        "$ref": "#/components/requestBodies/User%20Payload%7E1v1",
                    },
                    "responses": {"200": {"description": "ok"}},
                }
            }
        },
    }

    tool = OpenAPITool(open_api_schema=schema, name="pointer_demo")
    # input_schema must resolve escaped/percent-encoded parameter and requestBody $refs
    model = tool.input_schema
    json_schema = model.model_json_schema()
    assert "parameters" in model.model_fields
    assert "body" in model.model_fields
    param_props = json_schema["properties"]["parameters"]["properties"]
    assert "X-Tenant" in param_props
    assert "filter" in param_props

    # _parameter_locations must resolve escaped parameter $refs to their declared 'in'
    assert tool._parameter_locations("/users", "post") == {
        "X-Tenant": "header",
        "filter": "query",
    }

    # _request_body must resolve percent-encoded + ~1 requestBody $refs
    resolved_body = tool._request_body(schema["paths"]["/users"]["post"])
    assert "application/json" in resolved_body.get("content", {})

    # End-to-end _run must route X-Tenant to headers, filter to query, and JSON body to content
    captured: dict[str, Any] = {}

    async def fake_request(
        self: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json: Any = None,
        data: Any = None,
        **kwargs: Any,
    ) -> httpx.Response:
        captured["method"] = method
        captured["url"] = url
        captured["headers"] = headers or {}
        captured["json"] = json
        captured["data"] = data
        return httpx.Response(200, text="created")

    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)
    output = await tool.run({"parameters": {"X-Tenant": "acme", "filter": "active"}, "body": {"name": "Ada"}})
    assert output.status == 200
    assert captured["headers"].get("X-Tenant") == "acme"
    assert parse_qs(httpx.URL(captured["url"]).query.decode()) == {"filter": ["active"]}
    assert captured["json"] == {"name": "Ada"}
    assert captured["data"] is None
