/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { ToolError } from "@/tools/base.js";
import { OpenAPITool } from "@/tools/openapi.js";
import { verifyDeserialization } from "@tests/e2e/utils.js";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";

const openApiSchema =
  '{\
    "openapi": "3.0.0",\
    "info": {\
      "title": "Cat Facts API",\
      "description": "A simple API for cat facts",\
      "version": "1.0.0"\
    },\
    "servers": [\
      {\
        "url": "https://catfact.ninja",\
        "description": "Production server"\
      }\
    ],\
    "paths": {\
      "/fact": {\
        "get": {\
          "summary": "Get a random cat fact",\
          "description": "Returns a random cat fact.",\
          "responses": {\
            "200": {\
              "description": "Successful response",\
              "content": {\
                "application/json": {\
                  "schema": {\
                    "$ref": "#/components/schemas/Fact"\
                  }\
                }\
              }\
            }\
          }\
        }\
      }\
    },\
    "components": {\
      "schemas": {\
        "Fact": {\
          "type": "object",\
          "properties": {\
            "fact": {\
              "type": "string",\
              "description": "The cat fact"\
            }\
          }\
        }\
      }\
    }\
  }';

describe("OpenAPI Tool", () => {
  beforeEach(() => {
    vi.clearAllTimers();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("Serializes", async () => {
    const tool = new OpenAPITool({ openApiSchema });

    const serialized = await tool.serialize();
    const deserialized = await OpenAPITool.fromSerialized(serialized, {
      allowFunctionDeserialization: true,
    });
    verifyDeserialization(tool, deserialized);
  });

  it.each([false, true])(
    "sends JSON request bodies with the correct content type (referenced: %s)",
    async (referenced) => {
      const fetchMock = vi.fn(async (_url: string, _options: RequestInit) => new Response("ok"));
      vi.stubGlobal("fetch", fetchMock);
      const requestBody = {
        content: {
          "application/json": {
            schema: { type: "object", properties: { name: { type: "string" } } },
          },
        },
      };
      const schema = JSON.stringify({
        openapi: "3.0.0",
        info: { title: "Test API", version: "1.0.0" },
        servers: [{ url: "https://example.com" }],
        components: { requestBodies: { Item: requestBody } },
        paths: {
          "/items": {
            post: {
              requestBody: referenced ? { $ref: "#/components/requestBodies/Item" } : requestBody,
            },
          },
        },
      });
      const input = { path: "/items", method: "post", body: { name: "Bee" } };

      await new OpenAPITool({ openApiSchema: schema }).run(input);
      expect(fetchMock).toHaveBeenCalledOnce();
      const options = fetchMock.mock.calls[0][1] as RequestInit;
      expect(options.body).toBe('{"name":"Bee"}');
      expect(new Headers(options.headers).get("Content-Type")).toBe("application/json");

      await new OpenAPITool({
        openApiSchema: schema,
        fetchOptions: {
          headers: new Headers({ "Content-Type": "application/vnd.api+json", "X-Test": "1" }),
        },
      }).run(input);
      const customOptions = fetchMock.mock.calls[1][1] as RequestInit;
      expect(customOptions.body).toBe('{"name":"Bee"}');
      expect(new Headers(customOptions.headers).get("Content-Type")).toBe(
        "application/vnd.api+json",
      );
      expect(new Headers(customOptions.headers).get("X-Test")).toBe("1");
    },
  );

  it("sends PATCH operations with an uppercase method a server accepts", async () => {
    const server = createServer((req, res) => {
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({ method: req.method }));
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    try {
      const { port } = server.address() as AddressInfo;
      const schema = JSON.parse(openApiSchema);
      schema.servers = [{ url: `http://127.0.0.1:${port}` }];
      schema.paths["/fact"].patch = {
        operationId: "patchFact",
        requestBody: { content: { "application/json": { schema: { type: "object" } } } },
        responses: {},
      };
      const tool = new OpenAPITool({ openApiSchema: JSON.stringify(schema) });

      const output = await tool.run({ path: "/fact", method: "patch", body: { fact: "x" } });
      expect(JSON.parse(output.result)).toEqual({ method: "PATCH" });
    } finally {
      server.close();
    }
  });

  it("includes the response body in the HTTP error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response('{"detail":"bad thing"}', { status: 400 })),
    );
    const tool = new OpenAPITool({ openApiSchema });
    await expect(tool.run({ path: "/fact", method: "get" })).rejects.toMatchObject({
      name: ToolError.name,
      message: 'GET /fact failed with HTTP 400: {"detail":"bad thing"}',
    });
  });

  it.each([302, 401, 500])("reports HTTP %i as a tool error", async (status) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status })));
    const tool = new OpenAPITool({ openApiSchema });
    const afterFetch = vi.fn();
    const success = vi.fn();
    tool.emitter.on("afterFetch", afterFetch);
    tool.emitter.on("success", success);

    try {
      await expect(tool.run({ path: "/fact", method: "get" })).rejects.toMatchObject({
        name: ToolError.name,
        message: `GET /fact failed with HTTP ${status}`,
      });
      expect(afterFetch).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({ data: expect.objectContaining({ status }) }),
        expect.anything(),
      );
      expect(success).not.toHaveBeenCalled();
    } finally {
      tool.emitter.destroy();
    }
  });

  it("accepts an empty HTTP 204 response as a successful result", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 204 })));
    const tool = new OpenAPITool({ openApiSchema });

    try {
      const output = await tool.run({ path: "/fact", method: "get" });
      expect(output.status).toBe(204);
      expect(output.isEmpty()).toBe(true);
    } finally {
      tool.emitter.destroy();
    }
  });

  it("does not automatically replay a POST after receiving an HTTP error", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(null, { status: 500 }))
      .mockResolvedValue(new Response(null, { status: 201 }));
    vi.stubGlobal("fetch", fetchMock);
    const schema = JSON.parse(openApiSchema);
    schema.paths["/fact"] = { post: schema.paths["/fact"].get };
    const tool = new OpenAPITool({
      openApiSchema: JSON.stringify(schema),
      retryOptions: { maxRetries: 1 },
    });

    try {
      await expect(tool.run({ path: "/fact", method: "post" })).rejects.toThrow(/HTTP 500/);
      expect(fetchMock).toHaveBeenCalledOnce();
    } finally {
      tool.emitter.destroy();
    }
  });

  it("resolves references with escaped names", async () => {
    const schema = {
      openapi: "3.0.0",
      info: { title: "Users", version: "1.0.0" },
      servers: [{ url: "https://example.com" }],
      components: {
        parameters: {
          "x/tenant": {
            name: "X-Tenant",
            in: "header",
            required: true,
            schema: { type: "string" },
          },
          "tilde~1key": { name: "filter", in: "query", schema: { type: "string" } },
          "100%": { name: "share", in: "query", schema: { type: "string" } },
        },
        requestBodies: {
          "User Payload/v1": {
            required: true,
            content: { "application/json": { schema: { type: "object" } } },
          },
        },
      },
      paths: {
        "/users": {
          post: {
            parameters: [
              { $ref: "#/components/parameters/x~1tenant" },
              { $ref: "#/components/parameters/tilde~01key" },
              { $ref: "#/components/parameters/100%" },
            ],
            requestBody: { $ref: "#/components/requestBodies/User%20Payload%7E1v1" },
          },
        },
      },
    };
    const fetchMock = vi.fn(async (_url: unknown, _init?: RequestInit) => new Response("{}"));
    vi.stubGlobal("fetch", fetchMock);
    onTestFinished(() => void vi.unstubAllGlobals());

    await new OpenAPITool({ openApiSchema: JSON.stringify(schema) }).run({
      path: "/users",
      method: "post",
      parameters: { "X-Tenant": "acme", "filter": "active", "share": "50" },
      body: { name: "Ada" },
    });

    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toBe("https://example.com/users?filter=active&share=50");
    expect(new Headers(init?.headers).get("X-Tenant")).toBe("acme");
    expect(init?.body).toBe(JSON.stringify({ name: "Ada" }));
  });

  describe("path parameters", () => {
    const operation = (type: string) => ({
      get: { parameters: [{ name: "id", in: "path", required: true, schema: { type } }] },
    });
    const pathParamSchema = JSON.stringify({
      openapi: "3.0.0",
      info: { title: "Test API", version: "1.0.0" },
      servers: [{ url: "https://example.com/api" }],
      paths: {
        "/users/{id}": operation("string"),
        "/items/{id}": operation("integer"),
        "/pairs/{id}/{id}": operation("string"),
        "/dots/{id}..": operation("string"),
      },
    });

    const callTool = async (path: string, id: unknown) => {
      const fetchMock = vi.fn(async (_url: string, _options: RequestInit) => new Response("ok"));
      vi.stubGlobal("fetch", fetchMock);
      const result = new OpenAPITool({ openApiSchema: pathParamSchema }).run({
        path,
        method: "get",
        parameters: { id },
      });
      return { fetchMock, result };
    };

    const fetchedUrl = async (path: string, id: unknown) => {
      const { fetchMock, result } = await callTool(path, id);
      await result;
      return new URL(fetchMock.mock.calls[0][0]);
    };

    it("substitutes a plain value under the server base path", async () => {
      expect((await fetchedUrl("/users/{id}", "42")).pathname).toBe("/api/users/42");
    });

    it("substitutes a number", async () => {
      expect((await fetchedUrl("/items/{id}", 42)).pathname).toBe("/api/items/42");
    });

    it("fills every occurrence of a placeholder", async () => {
      expect((await fetchedUrl("/pairs/{id}/{id}", "a")).pathname).toBe("/api/pairs/a/a");
    });

    it("percent-encodes values so they stay one path segment", async () => {
      const url = await fetchedUrl("/users/{id}", "../../admin?x=1#y");
      expect(url.pathname).toBe("/api/users/..%2F..%2Fadmin%3Fx%3D1%23y");
      expect(url.search).toBe("");
    });

    it.each([".", ".."])("rejects the dot segment %j", async (id) => {
      const { fetchMock, result } = await callTool("/users/{id}", id);
      await expect(result).rejects.toThrow(`Invalid value for path parameter 'id'`);
      expect(fetchMock).not.toHaveBeenCalled();
    });

    it("rejects a value that completes a dot segment with the template", async () => {
      const { fetchMock, result } = await callTool("/dots/{id}..", "");
      await expect(result).rejects.toThrow("Invalid path after substituting parameters");
      expect(fetchMock).not.toHaveBeenCalled();
    });
  });
});
