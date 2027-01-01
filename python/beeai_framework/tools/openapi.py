# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Self, Union
from urllib.parse import parse_qs, quote, unquote, urlencode, urljoin, urlparse, urlunparse

import httpx
from pydantic import BaseModel, Field, InstanceOf, RootModel

from beeai_framework.backend.utils import inline_schema_refs
from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter
from beeai_framework.tools import StringToolOutput, Tool, ToolError, ToolRunOptions
from beeai_framework.utils import JSONSchemaModel
from beeai_framework.utils.strings import to_safe_word

_HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


def _is_operation(method: str, method_spec: Any) -> bool:
    # A Path Item also holds fields that are not operations (parameters, summary, servers, x-* extensions).
    return method.lower() in _HTTP_METHODS and isinstance(method_spec, dict)


def _parameter_description(parameter: dict[str, Any]) -> str:
    # The model only sees this text, so prefer the spec's own words over the bare parameter name.
    schema = parameter.get("schema") or {}
    return str(parameter.get("description") or schema.get("description") or parameter["name"])


# OpenAPI ignores header parameters with these names; they come from the tool's configuration.
_IGNORED_HEADER_PARAMETERS = ("accept", "content-type", "authorization")

_COMPONENT_SCHEMAS_PREFIX = "#/components/schemas/"


def _decode_json_pointer_segment(segment: str) -> str:
    """Decode a URI-fragment JSON Pointer token per RFC 6901 Section 6."""
    return unquote(segment).replace("~1", "/").replace("~0", "~")


def _resolve_json_pointer(document: dict[str, Any], ref_path: str) -> Any:
    """Resolve an internal JSON Pointer `$ref` against `document`."""
    pointer = ref_path[1:] if ref_path.startswith("#") else ref_path
    if not pointer:
        return document
    if not pointer.startswith("/"):
        return None
    current: Any = document
    for raw_segment in pointer.split("/")[1:]:
        segment = _decode_json_pointer_segment(raw_segment)
        if isinstance(current, dict) and segment in current:
            current = current[segment]
        elif isinstance(current, list):
            try:
                index = int(segment)
            except ValueError:
                return None
            if 0 <= index < len(current):
                current = current[index]
            else:
                return None
        else:
            return None
    return current


def _component_schema_refs_to_defs(node: Any) -> Any:
    """Return a copy of `node` with `#/components/schemas/X` references rewritten to `#/$defs/X`."""
    if isinstance(node, list):
        return [_component_schema_refs_to_defs(value) for value in node]
    if not isinstance(node, dict):
        return node
    return {
        key: (
            "#/$defs/" + value.removeprefix(_COMPONENT_SCHEMAS_PREFIX)
            if key == "$ref" and isinstance(value, str) and value.startswith(_COMPONENT_SCHEMAS_PREFIX)
            else _component_schema_refs_to_defs(value)
        )
        for key, value in node.items()
    }


class OpenAPIToolOutput(StringToolOutput):
    def __init__(self, status: int, result: str = "") -> None:
        super().__init__()
        self.status = status
        self.result = result or ""


class BeforeFetchEvent(BaseModel):
    input: dict[str, Any]
    url: str


class AfterFetchEvent(BaseModel):
    data: InstanceOf[OpenAPIToolOutput]
    url: str


class OpenAPITool(Tool[BaseModel, ToolRunOptions, OpenAPIToolOutput]):
    def __init__(
        self,
        open_api_schema: dict[str, Any],
        name: str | None = None,
        description: str | None = None,
        url: str | None = None,
        headers: dict[str, str] | None = None,
        *,
        path: str | None = None,
        method: str | None = None,
    ) -> None:
        super().__init__()
        self.open_api_schema = open_api_schema
        self.headers = headers or {}
        self.path = path
        self.method = method
        if path is None and method is None:
            # With a single operation the input schema leaves out "path" and "method", so `_run` must know them.
            operations = [
                (operation_path, operation_method)
                for operation_path, path_spec in self.open_api_schema.get("paths", {}).items()
                for operation_method, method_spec in path_spec.items()
                if _is_operation(operation_method, method_spec)
            ]
            if len(operations) == 1:
                [(self.path, self.method)] = operations

        server_urls = [
            server.get("url") for server in self.open_api_schema.get("servers", []) if server.get("url") is not None
        ]
        self.url = url or (server_urls[0] if server_urls else None)

        if self.url is None:
            raise ToolError("OpenAPI schema hasn't any server with url specified. Pass it manually.")

        info = self.open_api_schema.get("info")
        info = info if isinstance(info, dict) else {}
        raw_title = info.get("title")
        name = (name or (raw_title if isinstance(raw_title, str) else "")).strip()
        if not name:
            raise ToolError("OpenAPI schema hasn't 'name' specified. Pass it manually.")
        self._name = to_safe_word(name.replace("{", "").replace("}", "").rstrip("/").rstrip("_"))

        self._description = (
            description
            or info.get("description")
            or (
                "Performs REST API requests to the servers and retrieves the response. "
                "The server API interfaces are defined in OpenAPI schema. \n"
                "Only use the OpenAPI tool if you need to communicate to external servers."
            )
        )

    @staticmethod
    def _validate_path_safe(base_url: str | None, path: str) -> str:
        """Resolve a path against the base URL and ensure the host is not overridden.

        Returns the resolved URL string.
        Raises ToolError if the path is an absolute URL or changes the target host.
        """
        if not base_url:
            raise ToolError("Base URL is required to resolve path.")

        if path.startswith(("http://", "https://", "//")):
            raise ToolError(f"Absolute URLs are not allowed as path input: {path}")

        # Additional guard: check for scheme-like patterns that urljoin would treat as absolute
        path_parsed = urlparse(path)
        if path_parsed.scheme or path_parsed.netloc:
            raise ToolError(f"Path must be a relative path, not a URL: {path}")

        # The operation path is appended to the server URL (as OpenAPI defines it), so the
        # server's own path and query survive; urljoin would drop them for an absolute path.
        base_parsed = urlparse(base_url)
        joined_path = f"{base_parsed.path.rstrip('/')}/{path_parsed.path.lstrip('/')}" if path else base_parsed.path
        query = "&".join(q for q in (base_parsed.query, path_parsed.query) if q)
        resolved = base_parsed._replace(path=joined_path, query=query, fragment="").geturl()
        resolved_parsed = urlparse(resolved)

        if resolved_parsed.netloc != base_parsed.netloc or resolved_parsed.scheme != base_parsed.scheme:
            raise ToolError(
                f"Resolved URL host {resolved_parsed.scheme}://{resolved_parsed.netloc} "
                f"does not match base URL host {base_parsed.scheme}://{base_parsed.netloc}"
            )

        return resolved

    @staticmethod
    def _serialize_value(value: Any) -> str:
        # Python's str(True) is "True"; OpenAPI (and JSON) booleans are lowercase.
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, list):
            # OpenAPI's default "simple" style for path, header and cookie arrays.
            return ",".join(OpenAPITool._serialize_value(item) for item in value)
        return str(value)

    def _parameter_locations(self, path: str, method: str) -> dict[str, str]:
        """Map each parameter name of the operation to its `in` location (path, query, header or cookie)."""
        path_spec = self.open_api_schema.get("paths", {}).get(path) or {}
        method_spec = path_spec.get(method) or path_spec.get(method.lower()) or {}

        def resolve(parameter: Any) -> dict[str, Any]:
            if isinstance(parameter, dict) and "$ref" in parameter:
                resolved = _resolve_json_pointer(self.open_api_schema, parameter["$ref"])
                return resolved if isinstance(resolved, dict) else {}
            return parameter if isinstance(parameter, dict) else {}

        locations: dict[str, str] = {}
        for parameter in [*path_spec.get("parameters", []), *method_spec.get("parameters", [])]:
            resolved_parameter = resolve(parameter)
            if "name" in resolved_parameter:
                locations[resolved_parameter["name"]] = resolved_parameter.get("in", "query")
        return locations

    def _request_body(self, method_spec: dict[str, Any]) -> dict[str, Any]:
        """The operation's Request Body Object, following a `$ref` such as `#/components/requestBodies/Pet`."""
        request_body: Any = method_spec.get("requestBody") or {}
        if isinstance(request_body, dict) and "$ref" in request_body:
            request_body = _resolve_json_pointer(self.open_api_schema, request_body["$ref"])
        return request_body if isinstance(request_body, dict) else {}

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(
            namespace=["tool", "web", "openAPI", to_safe_word(self._name)],
            creator=self,
            events={"before_fetch": BeforeFetchEvent, "after_fetch": AfterFetchEvent},
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def input_schema(self) -> type[BaseModel]:
        def get_referenced_object(json: dict[str, Any], ref_path: str) -> dict[str, Any]:
            current_object = _resolve_json_pointer(json, ref_path)
            if not isinstance(current_object, dict):
                raise ValueError(f"Reference {ref_path} not found in OpenAPI schema.")

            return current_object

        schemas: list[dict[str, Any]] = []

        def resolve_schema_refs(input: Any, defs: dict[str, Any]) -> Any:
            if not input:
                return input

            # Point the component schema references at "$defs", where `inline_schema_refs` looks for
            # self-referencing schemas (a tree, a comment thread) and keeps them instead of looping forever.
            components = self.open_api_schema.get("components", {})
            input = _component_schema_refs_to_defs(input)
            if isinstance(components.get("schemas"), dict):
                input["$defs"] = _component_schema_refs_to_defs(components["schemas"])
            input["components"] = _component_schema_refs_to_defs(
                {key: value for key, value in components.items() if key != "schemas"}
            )
            new_schema = inline_schema_refs(input, force=True)
            new_schema.pop("components", None)
            # The definitions kept for a cycle go to the top of the operation's schema (`defs`), the only place
            # `JSONSchemaModel.create` reads them from.
            defs.update(new_schema.pop("$defs", None) or {})
            return new_schema

        def parameter_key(parameter: dict[str, Any]) -> tuple[Any, Any]:
            if "$ref" in parameter:
                parameter = get_referenced_object(self.open_api_schema, parameter["$ref"])
            return parameter.get("name"), parameter.get("in")

        operations_count = sum(
            _is_operation(method, method_spec)
            for path_spec in self.open_api_schema.get("paths", {}).values()
            for method, method_spec in path_spec.items()
        )
        skip_default_parameters = operations_count == 1
        configured_headers = {*_IGNORED_HEADER_PARAMETERS, *(name.lower() for name in self.headers)}

        def is_required_from_model(parameter: dict[str, Any]) -> bool:
            # The model does not have to fill in a header that the tool's configuration provides.
            if "$ref" in parameter:
                parameter = get_referenced_object(self.open_api_schema, parameter["$ref"])
            return bool(parameter.get("required")) and not (
                parameter.get("in") == "header" and str(parameter.get("name")).lower() in configured_headers
            )

        for path, path_spec in self.open_api_schema.get("paths", {}).items():
            for method, method_spec in path_spec.items():
                if not _is_operation(method, method_spec):
                    continue

                # Path Item parameters apply to every operation under the path; an operation parameter
                # with the same name and location overrides them.
                operation_parameters = list(
                    {
                        parameter_key(p): p
                        for p in [*(path_spec.get("parameters") or []), *(method_spec.get("parameters") or [])]
                    }.values()
                )

                defs: dict[str, Any] = {}
                properties = (
                    {}
                    if skip_default_parameters
                    else {
                        "path": {
                            "const": path,
                            "description": (
                                "Do not replace variables in path, instead of, put them to the parameters object."
                            ),
                        },
                        "method": {
                            "const": method,
                            "description": method_spec.get("summary", method_spec.get("description")),
                        },
                    }
                )

                body_content = self._request_body(method_spec).get("content", {})
                if request_body := (
                    body_content.get("application/json", {}).get("schema")
                    or body_content.get("application/x-www-form-urlencoded", {}).get("schema")
                ):
                    if request_body.get("$ref"):
                        request_body = get_referenced_object(self.open_api_schema, request_body["$ref"])
                    properties["body"] = resolve_schema_refs(request_body, defs)

                if operation_parameters:
                    parameters = {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [],
                        "properties": {},
                    }

                    for p in operation_parameters:
                        if "$ref" not in p:
                            parameters["properties"][p["name"]] = {  # type: ignore
                                **p.get("schema", {}),
                                "description": _parameter_description(p),
                            }
                            if p.get("required"):
                                parameters["required"].append(p["name"])  # type: ignore
                        else:
                            ref_obj = get_referenced_object(self.open_api_schema, p["$ref"])
                            if ref_obj and "name" in ref_obj and "schema" in ref_obj:
                                parameters["properties"][ref_obj["name"]] = {  # type: ignore
                                    **ref_obj["schema"],
                                    "description": _parameter_description(ref_obj),
                                }
                                if ref_obj.get("required"):
                                    parameters["required"].append(ref_obj["name"])  # type: ignore

                    properties["parameters"] = resolve_schema_refs(parameters, defs)

                required = []
                if not skip_default_parameters:
                    required.extend(["path", "method"])
                if properties.get("body", False):
                    required.append("body")
                if any(is_required_from_model(p) for p in operation_parameters):
                    # Without this, a call that leaves out "parameters" is valid and goes out with an unfilled path.
                    required.append("parameters")

                schemas.append(
                    {
                        "type": "object",
                        "required": required,
                        "additionalProperties": False,
                        "properties": properties,
                        **({"$defs": defs} if defs else {}),
                    }
                )

        schema_models = [
            JSONSchemaModel.create(
                f"OpenAPIToolInput{to_safe_word(self._name)}"
                if skip_default_parameters
                else f"OpenAPIToolInput{to_safe_word(schema['properties']['method']['const'])}"
                f"{to_safe_word(schema['properties']['path']['const'])}",
                schema,
            )
            for schema in schemas
        ]

        if len(schema_models) == 1:
            return schema_models[0]

        class OpenAPIToolInput(RootModel[Union[*schema_models]]):  # type: ignore
            root: Union[*schema_models] = Field(description="Union of valid input schemas")  # type: ignore

        return OpenAPIToolInput

    # pyrefly: ignore [bad-param-name-override]
    async def _run(
        self, tool_input: BaseModel, options: ToolRunOptions | None, context: RunContext
    ) -> OpenAPIToolOutput:
        input_dict = tool_input.model_dump()

        raw_path = input_dict.get("path", self.path) or ""
        method = input_dict.get("method", self.method) or ""

        locations = self._parameter_locations(raw_path, method)
        # An unset optional parameter dumps as None; leave it out instead of sending "None".
        parameters = {k: v for k, v in (input_dict.get("parameters") or {}).items() if v is not None}
        query_params: dict[str, Any] = {}
        request_headers: dict[str, str] = {}
        cookies: list[str] = []
        path = raw_path
        for name, value in parameters.items():
            # A parameter the spec does not describe goes to the path if it has a `{name}` slot, else to the query.
            location = locations.get(name) or ("path" if f"{{{name}}}" in raw_path else "query")
            if location == "path":
                serialized = self._serialize_value(value)
                # Dot segments would be normalized away and step outside the server's base path.
                if serialized in (".", ".."):
                    raise ToolError(f"Invalid value for path parameter '{name}': {serialized}")
                path = path.replace(f"{{{name}}}", quote(serialized, safe=""))
            elif location == "header":
                if name.lower() in _IGNORED_HEADER_PARAMETERS:
                    continue
                serialized = self._serialize_value(value)
                if any(ord(char) < 32 or ord(char) == 127 for char in serialized):
                    raise ToolError(f"Invalid value for header parameter '{name}'.")
                request_headers[name] = serialized
            elif location == "cookie":
                cookies.append(f"{name}={quote(self._serialize_value(value), safe='')}")
            else:
                values = value if isinstance(value, list) else [value]
                query_params[name] = [self._serialize_value(v) for v in values]

        resolved_url = self._validate_path_safe(self.url, path)

        # pyrefly: ignore [bad-specialization]
        parsed_url = urlparse(resolved_url)
        # pyrefly: ignore [bad-argument-type]
        search_params = parse_qs(parsed_url.query)
        search_params.update(query_params)
        new_params = urlencode(search_params, doseq=True)
        url = urlunparse(parsed_url._replace(query=new_params))

        # Leave out the optional body fields the model did not set. Dumped as null, they would be sent as
        # `"field": null`, which a PATCH (JSON Merge Patch) reads as "clear this field". Explicit nulls are kept.
        body = tool_input.model_dump(exclude_unset=True).get("body")
        # The input schema prefers an application/json request body, so send it as JSON, not form-encoded.
        path_spec = self.open_api_schema.get("paths", {}).get(raw_path, {})
        request_body = self._request_body(path_spec.get(method) or path_spec.get(method.lower()) or {})
        send_json = "application/json" in request_body.get("content", {})

        # Configured headers win over the model's header parameters, compared case-insensitively.
        configured = {name.lower() for name in self.headers}
        headers = {
            "Accept": "application/json",
            **{name: value for name, value in request_headers.items() if name.lower() not in configured},
            **self.headers,
        }
        if cookies:
            existing = next((k for k in headers if k.lower() == "cookie"), None)
            headers[existing or "Cookie"] = "; ".join(([headers[existing]] if existing else []) + cookies)

        await self.emitter.emit("before_fetch", BeforeFetchEvent(url=str(url), input=input_dict))
        try:
            # An operation can take far longer than httpx's default 5-second read timeout.
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=None)) as client:
                response = await client.request(
                    method=method,
                    url=str(url),
                    headers=headers,
                    json=body if send_json else None,
                    data=None if send_json else body,
                )
                output = OpenAPIToolOutput(response.status_code, response.text)
                await self.emitter.emit("after_fetch", AfterFetchEvent(url=str(url), data=output))
                if not response.is_success:
                    # The operation path, not the resolved URL, so a credential in the server URL is not echoed
                    message = f"{method.upper()} {raw_path} failed with HTTP {response.status_code}"
                    if response.text:
                        message += f": {response.text[:500]}"
                    raise ToolError(message)
                return output
        except httpx.HTTPError as err:
            raise ToolError(f"Request to {url} has failed.", cause=err)

    @classmethod
    async def from_url(cls, open_api_url: str, *, api_url: str | None = None) -> list["OpenAPITool"]:
        async with httpx.AsyncClient() as client:
            response = await client.get(open_api_url)
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "").lower()
            if "yaml" in content_type or "yml" in content_type:
                import yaml

                content = yaml.safe_load(response.text)
            else:
                try:
                    content = response.json()
                except ValueError:
                    import yaml

                    parsed = yaml.safe_load(response.text)
                    if not isinstance(parsed, dict):
                        raise
                    content = parsed

            # OpenAPI resolves a relative server URL (e.g. "/api/v3") against the location of the document.
            for server in content.get("servers") or []:
                if server.get("url") is not None:
                    server["url"] = urljoin(str(response.url), server["url"])

            return cls.from_schema(content, api_url=api_url)

    @classmethod
    def from_schema(cls, open_api_schema: dict[str, Any], api_url: str | None = None) -> list["OpenAPITool"]:
        tools: list[OpenAPITool] = []
        for path, path_spec in open_api_schema.get("paths", {}).items():
            for method, method_spec in path_spec.items():
                if _is_operation(method, method_spec):
                    new_schema = open_api_schema.copy()
                    # Keep the Path Item parameters; they apply to this operation too.
                    path_item: dict[str, Any] = {method: method_spec}
                    if "parameters" in path_spec:
                        path_item["parameters"] = path_spec["parameters"]
                    new_schema["paths"] = {path: path_item}
                    tools.append(
                        OpenAPITool(
                            open_api_schema=new_schema,
                            name=method_spec.get("operationId") or f"{method.upper()} {path}",
                            description=method_spec.get("description", method_spec.get("summary")),
                            url=api_url,
                            path=path,
                            method=method,
                        )
                    )

        return tools

    async def clone(self) -> Self:
        tool = self.__class__(
            open_api_schema=self.open_api_schema.copy(),
            name=self._name,
            description=self._description,
            url=self.url,
            headers=self.headers.copy(),
            path=self.path,
            method=self.method,
        )
        tool._cache = await self._cache.clone()
        tool.middlewares.extend(self.middlewares)
        return tool
