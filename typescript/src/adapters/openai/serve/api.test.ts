/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it, vi } from "vitest";
import { EventEmitter, once } from "node:events";
import type { AddressInfo } from "node:net";
import express from "express";
import { z } from "zod";
import { ChatCompletionAPI } from "@/adapters/openai/serve/api.js";
import { ResponsesAPI } from "@/adapters/openai/serve/responses_api.js";
import { ReActAgent } from "@/agents/react/agent.js";
import { RequirementAgent } from "@/agents/requirement/agent.js";
import { ToolCallingAgent } from "@/agents/toolCalling/agent.js";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { AssistantMessage } from "@/backend/message.js";
import { GetRunContext } from "@/context.js";
import { Emitter } from "@/emitter/emitter.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";
import { HandoffTool } from "@/tools/handoff.js";
import { StringToolOutput, Tool, ToolEvents } from "@/tools/base.js";
import type { AnyAgent } from "@/agents/types.js";

class LookupTool extends Tool {
  name = "lookup";
  description = "Look something up";
  emitter = Emitter.root.child<ToolEvents>({ namespace: ["tool", "lookup"], creator: this });
  inputSchema() {
    return z.object({});
  }
  async _run() {
    return new StringToolOutput("found");
  }
}

/** Replies with the next scripted tool call on each model call. */
class ScriptedModel extends ChatModel {
  modelId = "scripted";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "scripted"], creator: this });
  calls = 0;
  constructor(private readonly script: { toolName: string; input: object }[] = []) {
    super();
  }
  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }
  async _create(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    const step = this.script[this.calls++];
    return new ChatModelOutput([
      new AssistantMessage([
        {
          type: "tool-call",
          toolName: step.toolName,
          toolCallId: `call-${this.calls}`,
          input: step.input,
        },
      ]),
    ]);
  }
  async *_createStream(input: ChatModelInput, ctx: GetRunContext<typeof this>) {
    yield await this._create(input, ctx);
  }
}

/** A lead agent that hands off to an expert, which answers before the lead does. */
function createLeadAgent(): AnyAgent {
  const expert = new ToolCallingAgent({
    llm: new ScriptedModel([
      { toolName: "lookup", input: {} },
      { toolName: "final_answer", input: { response: "expert done" } },
    ]),
    tools: [new LookupTool()],
    memory: new UnconstrainedMemory(),
    meta: { name: "Expert", description: "Looks things up." },
  });
  const handoff = new HandoffTool(expert);
  const lead = new ToolCallingAgent({
    llm: new ScriptedModel([
      { toolName: handoff.name, input: { task: "find it" } },
      { toolName: "final_answer", input: { response: "lead done" } },
    ]),
    tools: [handoff],
    memory: new UnconstrainedMemory(),
  });
  // The handler clones the agent per request; reuse the scripted instance instead.
  vi.spyOn(lead, "clone").mockResolvedValue(lead);
  return lead as unknown as AnyAgent;
}

/** Streams a ReAct-formatted reply, token by token. */
class ReActModel extends ScriptedModel {
  async *_createStream(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    for (const token of ["Thought: I know this.\n", "Final Answer: ", "react done"]) {
      yield new ChatModelOutput([new AssistantMessage(token)]);
    }
  }
}

function createReActAgent(): AnyAgent {
  const agent = new ReActAgent({
    llm: new ReActModel(),
    tools: [],
    memory: new UnconstrainedMemory(),
  });
  vi.spyOn(agent, "clone").mockResolvedValue(agent);
  return agent as unknown as AnyAgent;
}

function createRequirementAgent(): AnyAgent {
  const agent = new RequirementAgent({
    llm: new ScriptedModel([
      { toolName: "lookup", input: {} },
      { toolName: "final_answer", input: { response: "requirement done" } },
    ]),
    tools: [new LookupTool()],
    memory: new UnconstrainedMemory(),
  });
  vi.spyOn(agent, "clone").mockResolvedValue(agent);
  return agent as unknown as AnyAgent;
}

async function stream(api: ChatCompletionAPI | ResponsesAPI, body: object): Promise<string> {
  const req = Object.assign(new EventEmitter(), { body, headers: {} });
  const chunks: string[] = [];
  const res = Object.assign(new EventEmitter(), {
    writableEnded: false,
    destroyed: false,
    setHeader: () => res,
    status: () => res,
    json: () => res,
    write: (chunk: string) => chunks.push(chunk),
    end: () => {
      res.writableEnded = true;
    },
  });
  await (api as any).handler(req, res);
  return chunks.join("");
}

describe("OpenAI-compatible server streaming", () => {
  it("streams only the lead agent's answer after a handoff (chat completions)", async () => {
    const api = new ChatCompletionAPI(async () => createLeadAgent());
    const output = await stream(api, {
      model: "lead",
      stream: true,
      messages: [{ role: "user", content: "go" }],
    });
    const deltas = output
      .split("\n\n")
      .filter((line) => line.startsWith("data: {"))
      .map((line) => JSON.parse(line.slice("data: ".length)).choices[0].delta.content)
      .filter(Boolean);

    expect(deltas).toEqual(["lead done"]);
  });

  it("streams only the final answer of a ReActAgent (chat completions)", async () => {
    const api = new ChatCompletionAPI(async () => createReActAgent());
    const output = await stream(api, {
      model: "react",
      stream: true,
      messages: [{ role: "user", content: "go" }],
    });
    const deltas = output
      .split("\n\n")
      .filter((line) => line.startsWith("data: {"))
      .map((line) => JSON.parse(line.slice("data: ".length)).choices[0].delta.content)
      .filter(Boolean);

    expect(deltas).toEqual(["react done"]);
  });

  it("streams only the final answer of a ReActAgent (responses)", async () => {
    const api = new ResponsesAPI(async () => createReActAgent());
    const output = await stream(api, { model: "react", stream: true, input: "go" });
    const deltas = output
      .split("\n\n")
      .filter((event) => event.startsWith("event: response.output_text.delta\n"))
      .map((event) => JSON.parse(event.split("\ndata: ")[1]).delta);

    expect(deltas).toEqual(["react done"]);
  });

  it("streams only the lead agent's answer after a handoff (responses)", async () => {
    const api = new ResponsesAPI(async () => createLeadAgent());
    const output = await stream(api, { model: "lead", stream: true, input: "go" });
    const deltas = output
      .split("\n\n")
      .filter((event) => event.startsWith("event: response.output_text.delta\n"))
      .map((event) => JSON.parse(event.split("\ndata: ")[1]).delta);

    expect(deltas).toEqual(["lead done"]);
  });

  it("streams the final answer of a RequirementAgent (chat completions)", async () => {
    const api = new ChatCompletionAPI(async () => createRequirementAgent());
    const output = await stream(api, {
      model: "requirement",
      stream: true,
      messages: [{ role: "user", content: "go" }],
    });
    const deltas = output
      .split("\n\n")
      .filter((line) => line.startsWith("data: {"))
      .map((line) => JSON.parse(line.slice("data: ".length)).choices[0].delta.content)
      .filter(Boolean);

    expect(deltas).toEqual(["requirement done"]);
  });

  it("streams the final answer of a RequirementAgent (responses)", async () => {
    const api = new ResponsesAPI(async () => createRequirementAgent());
    const output = await stream(api, { model: "requirement", stream: true, input: "go" });
    const deltas = output
      .split("\n\n")
      .filter((event) => event.startsWith("event: response.output_text.delta\n"))
      .map((event) => JSON.parse(event.split("\ndata: ")[1]).delta);

    expect(deltas).toEqual(["requirement done"]);
  });
});

describe("OpenAI-compatible server disconnects", () => {
  /** Waits for the abort signal, and gives up after a while so that a failing test ends. */
  class SlowModel extends ScriptedModel {
    readonly progress = new EventEmitter();
    async _create(_input: ChatModelInput, ctx: GetRunContext<typeof this>) {
      this.progress.emit("started");
      await Promise.race([
        once(ctx.signal, "abort"),
        new Promise((resolve) => setTimeout(resolve, 1000)),
      ]);
      this.progress.emit("finished", ctx.signal.aborted);
      return new ChatModelOutput([new AssistantMessage("too late")]);
    }
  }

  it.each([
    { API: ChatCompletionAPI, path: "/chat/completions", stream: true },
    { API: ChatCompletionAPI, path: "/chat/completions", stream: false },
    { API: ResponsesAPI, path: "/responses", stream: true },
    { API: ResponsesAPI, path: "/responses", stream: false },
  ])("aborts the agent run ($path, stream: $stream)", async ({ API, path, stream }) => {
    const model = new SlowModel();
    const started = once(model.progress, "started");
    const finished = once(model.progress, "finished");
    const agent = new RequirementAgent({
      llm: model,
      memory: new UnconstrainedMemory(),
      tools: [],
    });
    vi.spyOn(agent, "clone").mockResolvedValue(agent);

    const server = express()
      .use(new API(async () => agent as unknown as AnyAgent).router)
      .listen(0, "127.0.0.1");
    try {
      await once(server, "listening");
      const client = new AbortController();
      const request = fetch(`http://127.0.0.1:${(server.address() as AddressInfo).port}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "agent",
          stream,
          messages: [{ role: "user", content: "hi" }],
          input: "hi",
        }),
        signal: client.signal,
      }).then((response) => response.text());

      await started;
      client.abort();
      await expect(request).rejects.toThrow();
      expect(await finished).toEqual([true]);
    } finally {
      server.close();
    }
  });
});

describe("OpenAI-compatible server input", () => {
  class RecordingModel extends ScriptedModel {
    readonly inputs: ChatModelInput[] = [];
    async _create(input: ChatModelInput, ctx: GetRunContext<typeof this>) {
      this.inputs.push(input);
      return super._create(input, ctx);
    }
  }

  async function sendInput(input: unknown) {
    const model = new RecordingModel([{ toolName: "final_answer", input: { response: "Ada" } }]);
    const agent = new RequirementAgent({
      llm: model,
      memory: new UnconstrainedMemory(),
      tools: [],
    });
    vi.spyOn(agent, "clone").mockResolvedValue(agent);
    const server = express()
      .use(new ResponsesAPI(async () => agent as unknown as AnyAgent).router)
      .listen(0, "127.0.0.1");
    try {
      await once(server, "listening");
      const { port } = server.address() as AddressInfo;
      const response = await fetch(`http://127.0.0.1:${port}/responses`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "agent", input }),
      });
      return { response, body: await response.json(), messages: model.inputs[0]?.messages ?? [] };
    } finally {
      server.close();
    }
  }

  it("passes content parts to the model as text (responses)", async () => {
    const { response, messages } = await sendInput([
      { role: "developer", content: [{ type: "input_text", text: "Be brief." }] },
      {
        role: "user",
        content: [
          { type: "input_text", text: "My name is Ada." },
          { type: "input_text", text: "Hello!" },
        ],
      },
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "Hello Ada!", annotations: [] }],
      },
      { role: "user", content: "What is my name?" },
    ]);

    expect(response.status).toBe(200);
    expect(messages.slice(-3).map(({ role, content }) => ({ role, content }))).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "My name is Ada." },
          { type: "text", text: "Hello!" },
        ],
      },
      { role: "assistant", content: [{ type: "text", text: "Hello Ada!" }] },
      { role: "user", content: [{ type: "text", text: "What is my name?" }] },
    ]);
    expect(messages.some((msg) => msg.role === "system" && msg.text.includes("Be brief."))).toBe(
      true,
    );
  });

  it("names a content part it does not support (responses)", async () => {
    const { response, body } = await sendInput([
      { role: "user", content: [{ type: "input_file", file_id: "file-1" }] },
    ]);

    expect(response.status).toBe(500);
    expect(body.error).toContain("Unsupported content type: input_file");
  });
});
