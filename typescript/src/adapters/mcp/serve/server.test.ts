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
import { z } from "zod";
import { MCPServer, MCPServerConfig } from "./server.js";
import { DynamicTool, ToolError } from "@/tools/base.js";
import { ThinkTool } from "@/tools/think.js";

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

  async function serve(server: MCPServer) {
    await server.serve();

    const [httpServer] = httpServers;
    if (!httpServer.listening) {
      await once(httpServer, "listening");
    }
    const { port } = httpServer.address() as AddressInfo;
    return new URL(`http://127.0.0.1:${port}/mcp`);
  }

  async function connect(url: URL, name = "client") {
    const client = new Client({ name, version: "1.0.0" });
    clients.push(client);
    await client.connect(new StreamableHTTPClientTransport(url));
    return client;
  }

  it("serves several streamable HTTP clients at once", async () => {
    const server = new MCPServer(new MCPServerConfig({ transport: "streamable-http", port: 0 }));
    server.register(new ThinkTool());
    const url = await serve(server);

    for (const name of ["first", "second"]) {
      await connect(url, name);
    }

    for (const client of clients) {
      const { tools } = await client.listTools();
      expect(tools.map((tool) => tool.name)).toEqual(["think"]);
    }
  });

  it.each([
    {
      name: "an exception",
      error: new Error("order 404 not found"),
      text: "order 404 not found",
    },
    {
      name: "an exception without a message",
      error: new TypeError(),
      text: 'Tool "lookup" has occurred an error!',
    },
    {
      // The cause of an error the tool threw itself is not sent to the client.
      name: "a ToolError with a cause",
      error: new ToolError("lookup failed", [new Error("password=secret")]),
      text: "lookup failed",
    },
  ])("tells the client why a tool failed with $name", async ({ error, text }) => {
    const server = new MCPServer(new MCPServerConfig({ transport: "streamable-http", port: 0 }));
    server.register(
      new DynamicTool({
        name: "lookup",
        description: "Looks up an order.",
        inputSchema: z.object({ id: z.number() }),
        handler: async () => {
          throw error;
        },
      }),
    );
    const client = await connect(await serve(server));

    const result = await client.callTool({ name: "lookup", arguments: { id: 404 } });

    expect(result).toMatchObject({ isError: true, content: [{ type: "text", text }] });
  });
});
