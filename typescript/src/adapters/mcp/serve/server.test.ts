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
});
