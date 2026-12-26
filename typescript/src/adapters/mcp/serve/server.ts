/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { ValueError } from "@/errors.js";
import { Server } from "@/serve/server.js";
import { ServerOptions } from "@modelcontextprotocol/sdk/server/index.js";
import {
  McpServer,
  PromptCallback,
  ReadResourceCallback,
  ReadResourceTemplateCallback,
  ResourceTemplate,
  ToolCallback,
} from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { AnyTool, Tool } from "@/tools/base.js";
import { runServer } from "./http_server.js";
import { z, ZodRawShape } from "zod";
import { ListToolsRequestSchema, ListToolsResult } from "@modelcontextprotocol/sdk/types.js";
import { SchemaObject } from "ajv";

type MCPServerPrompt =
  | {
      type: "prompt";
      name: string;
      description: string;
      callback: PromptCallback;
    }
  | {
      type: "prompt";
      name: string;
      description: string;
      argsSchema: ZodRawShape;
      callback: PromptCallback<ZodRawShape>;
    };

type MCPServerResource =
  | {
      type: "resource";
      name: string;
      uri: string;
      callback: ReadResourceCallback;
    }
  | {
      type: "resource";
      name: string;
      template: ResourceTemplate;
      callback: ReadResourceTemplateCallback;
    };

const permissiveInputSchema = z.object({}).passthrough();

interface MCPServerTool {
  type: "tool";
  name: string;
  description: string;
  inputSchema: SchemaObject;
  callback: ToolCallback<typeof permissiveInputSchema>;
}

type MCPServerEntry = MCPServerPrompt | MCPServerResource | MCPServerTool;

//  Configuration for the MCPServer.
export class MCPServerConfig {
  transport: "stdio" | "sse" | "streamable-http" = "stdio";
  hostname = "127.0.0.1";
  port = 8000;
  name = "MCP Server";
  version = "1.0.0";
  settings?: ServerOptions;

  constructor(partial?: Partial<MCPServerConfig>) {
    if (partial) {
      Object.assign(this, partial);
    }
  }
}

export class MCPServer extends Server<any, MCPServerEntry, MCPServerConfig, never> {
  protected server: McpServer;

  constructor(config?: MCPServerConfig) {
    super(config || new MCPServerConfig());
    this.server = this.createMcpServer();
  }

  protected createMcpServer() {
    return new McpServer({
      name: this.config.name,
      version: this.config.version,
      ...this.config.settings,
    });
  }

  protected registerEntries(server: McpServer, entries: MCPServerEntry[]) {
    for (const entry of entries) {
      switch (entry.type) {
        case "tool":
          // Arguments are validated by the tool itself, not by the SDK.
          server.registerTool(
            entry.name,
            {
              description: entry.description,
              inputSchema: permissiveInputSchema,
            },
            entry.callback,
          );
          break;
        case "prompt":
          if ("argsSchema" in entry) {
            server.prompt(entry.name, entry.description, entry.argsSchema, entry.callback);
          } else {
            server.prompt(entry.name, entry.description, entry.callback);
          }
          break;
        case "resource":
          if ("uri" in entry) {
            server.resource(entry.name, entry.uri, entry.callback);
          } else {
            server.resource(entry.name, entry.template, entry.callback);
          }
          break;
        default:
          throw new ValueError("Input type is not supported by this server.");
      }
    }

    const tools = entries.filter((entry): entry is MCPServerTool => entry.type === "tool");
    if (tools.length > 0) {
      // List each tool with its own JSON Schema, which may not be representable as Zod.
      server.server.setRequestHandler(ListToolsRequestSchema, () => ({
        tools: tools.map((entry) => ({
          name: entry.name,
          description: entry.description,
          inputSchema: entry.inputSchema,
        })) as ListToolsResult["tools"],
      }));
    }

    return server;
  }

  async serve() {
    const entries: MCPServerEntry[] = [];
    for (const member of this.members) {
      const factory = this.getFactory(member);
      entries.push(await factory(member));
    }
    this.registerEntries(this.server, entries);

    switch (this.config.transport) {
      case "stdio":
        await this.server.connect(new StdioServerTransport());
        break;
      case "sse":
      case "streamable-http":
        // Each HTTP session connects its own McpServer, as one can only serve one transport.
        runServer(
          () => this.registerEntries(this.createMcpServer(), entries),
          this.config.hostname,
          this.config.port,
        );
        break;
      default: {
        // The following line ensures exhaustiveness checking at compile time.
        const _exhaustiveCheck: never = this.config.transport;
        throw new Error("Unsupported transport type.");
      }
    }
  }

  getFactory(member: any) {
    const factories = (this.constructor as typeof Server).factories;
    return !factories.has(member.constructor) && member instanceof Tool && factories.has(Tool)
      ? factories.get(Tool)!
      : super.getFactory(member);
  }
}

async function toolFactory(tool: AnyTool): Promise<MCPServerEntry> {
  const inputSchema = await tool.getInputJsonSchema();
  // MCP clients reject the whole tools/list response if one tool's input schema is not an object.
  if (inputSchema.type !== "object") {
    throw new ValueError(
      `Tool '${tool.name}' must have an object input schema to be served over MCP.`,
    );
  }
  return {
    type: "tool",
    name: tool.name,
    description: tool.description,
    inputSchema: inputSchema,
    callback: async (...args: Parameters<typeof tool.run>) => {
      const result = await tool.run(...args);
      return {
        content: [
          {
            type: "text",
            text: result.getTextContent(),
          },
        ],
      };
    },
  };
}

MCPServer.registerFactory(Tool, toolFactory);
