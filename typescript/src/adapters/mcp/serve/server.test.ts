/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Server as HttpServer } from "node:http";
import type { AddressInfo } from "node:net";
import { once } from "node:events";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MCPServer, MCPServerConfig } from "./server.js";
import { ThinkTool } from "@/tools/think.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";
import { OpenAPITool } from "@/tools/openapi.js";
import { z } from "zod";

const httpServers = vi.hoisted(() => [] as HttpServer[]);

vi.mock("./http_server.js", async (importOriginal) => {
  const original = await importOriginal<typeof import("./http_server.js")>();
  return {
    ...original,
    runServer: (...args: Parameters<typeof original.runServer>) => {
      const httpServer = original.runServer(...args);
      httpServers.push(httpServer);
      return httpServer;
    },
  };
});

describe("MCPServer", () => {
  const clients: Client[] = [];

  afterEach(async () => {
    await Promise.all(clients.splice(0).map((client) => client.close()));
    for (const httpServer of httpServers.splice(0)) {
      httpServer.closeAllConnections();
      httpServer.close();
    }
  });

  it("serves several streamable HTTP clients at once", async () => {
    const server = new MCPServer(new MCPServerConfig({ transport: "streamable-http", port: 0 }));
    server.register(new ThinkTool());
    await server.serve();

    const [httpServer] = httpServers;
    if (!httpServer.listening) {
      await once(httpServer, "listening");
    }
    const { port } = httpServer.address() as AddressInfo;
    const url = new URL(`http://127.0.0.1:${port}/mcp`);

    for (const name of ["first", "second"]) {
      const client = new Client({ name, version: "1.0.0" });
      clients.push(client);
      await client.connect(new StreamableHTTPClientTransport(url));
    }

    for (const client of clients) {
      const { tools } = await client.listTools();
      expect(tools.map((tool) => tool.name)).toEqual(["think"]);
    }
  });

  async function connectClient() {
    const [httpServer] = httpServers;
    if (!httpServer.listening) {
      await once(httpServer, "listening");
    }
    const { port } = httpServer.address() as AddressInfo;
    const client = new Client({ name: "test", version: "1.0.0" });
    clients.push(client);
    await client.connect(
      new StreamableHTTPClientTransport(new URL(`http://127.0.0.1:${port}/mcp`)),
    );
    return client;
  }

  it("serves tools with a JSON Schema input", async () => {
    const jsonTool = new DynamicTool({
      name: "sum",
      description: "Adds two numbers",
      inputSchema: {
        type: "object",
        properties: {
          a: { type: "number" },
          b: { type: "number" },
        },
        required: ["a", "b"],
      },
      async handler(input) {
        const { a, b } = input as { a: number; b: number };
        return new StringToolOutput(String(a + b));
      },
    });
    const openApiTool = new OpenAPITool({
      openApiSchema: JSON.stringify({
        openapi: "3.0.0",
        info: { title: "test-api", description: "Test API", version: "1.0.0" },
        servers: [{ url: "https://example.com" }],
        paths: {},
      }),
    });

    const server = new MCPServer(new MCPServerConfig({ transport: "streamable-http", port: 0 }));
    server.register(jsonTool);
    server.register(openApiTool);
    await server.serve();

    const client = await connectClient();
    const { tools } = await client.listTools();
    expect(tools).toEqual([
      {
        name: "sum",
        description: "Adds two numbers",
        inputSchema: {
          type: "object",
          properties: {
            a: { type: "number" },
            b: { type: "number" },
          },
          required: ["a", "b"],
        },
      },
      {
        name: "test-api",
        description: "Test API",
        inputSchema: await openApiTool.getInputJsonSchema(),
      },
    ]);

    const result = await client.callTool({ name: "sum", arguments: { a: 2, b: 3 } });
    expect(result.content).toEqual([{ type: "text", text: "5" }]);

    const invalid = await client.callTool({ name: "sum", arguments: { a: "two", b: 3 } });
    expect(invalid.isError).toBe(true);
  });

  it("lists the tool's own JSON Schema so Zod object settings are preserved", async () => {
    const tool = new DynamicTool({
      name: "passthrough",
      description: "Keeps extra input properties",
      inputSchema: z.object({ a: z.number() }).passthrough(),
      async handler(input) {
        return new StringToolOutput(JSON.stringify(input));
      },
    });

    const server = new MCPServer(new MCPServerConfig({ transport: "streamable-http", port: 0 }));
    server.register(tool);
    await server.serve();

    const client = await connectClient();
    const { tools } = await client.listTools();
    expect(tools[0].inputSchema).toEqual(await tool.getInputJsonSchema());
    expect(tools[0].inputSchema).toMatchObject({ additionalProperties: true });

    const result = await client.callTool({
      name: "passthrough",
      arguments: { a: 1, extra: "kept" },
    });
    const [content] = result.content as [{ type: "text"; text: string }];
    expect(JSON.parse(content.text)).toEqual({ a: 1, extra: "kept" });
  });

  it("rejects arguments that the tool rejects", async () => {
    const tool = new DynamicTool({
      name: "strict",
      description: "Accepts only a number",
      inputSchema: z.object({ a: z.number() }),
      async handler(input) {
        return new StringToolOutput(JSON.stringify(input));
      },
    });

    const server = new MCPServer(new MCPServerConfig({ transport: "streamable-http", port: 0 }));
    server.register(tool);
    await server.serve();

    const client = await connectClient();
    const valid = await client.callTool({ name: "strict", arguments: { a: 1 } });
    expect(valid.content).toEqual([{ type: "text", text: '{"a":1}' }]);

    const invalid = await client.callTool({
      name: "strict",
      arguments: { a: 1, extra: "rejected" },
    });
    expect(invalid.isError).toBe(true);
  });

  it("refuses to serve a tool whose input schema is not an object", async () => {
    const tool = new DynamicTool({
      name: "either",
      description: "Accepts a string or a number",
      inputSchema: { anyOf: [{ type: "string" }, { type: "number" }] },
      async handler(input) {
        return new StringToolOutput(JSON.stringify(input));
      },
    });

    const server = new MCPServer(new MCPServerConfig({ transport: "streamable-http", port: 0 }));
    server.register(tool);
    await expect(server.serve()).rejects.toThrow("must have an object input schema");
  });
});
