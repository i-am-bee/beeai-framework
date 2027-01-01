/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it } from "vitest";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { AssistantMessage, UserMessage } from "@/backend/message.js";
import { Emitter } from "@/emitter/emitter.js";
import { GetRunContext, RunContext } from "@/context.js";
import { AnyTool, DynamicTool, StringToolOutput } from "@/tools/base.js";
import {
  StreamToolCallMiddleware,
  StreamToolCallMiddlewareUpdateEvent,
} from "@/middleware/streamToolCall.js";

function toolCall(toolCallId: string, toolName: string, input: string) {
  return new ChatModelOutput([
    new AssistantMessage([{ type: "tool-call", toolCallId, toolName, input }]),
  ]);
}

/** Returns one scripted response per call, either whole or as stream chunks. */
class SequentialToolModel extends ChatModel {
  modelId = "test";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "test"], creator: this });
  private call = 0;

  constructor(private readonly responses: ChatModelOutput[][]) {
    super();
  }

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }

  async _create(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    return ChatModelOutput.fromChunks(this.responses[this.call++]);
  }

  async *_createStream(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    yield* this.responses[this.call++];
  }
}

/** Calls the model several times inside one run, like an agent with multiple steps. */
class MultiStepRunner {
  public readonly emitter = new Emitter();

  constructor(
    private readonly model: ChatModel,
    private readonly tools: AnyTool[],
  ) {}

  run(steps: number, stream: boolean) {
    return RunContext.enter(this, { params: [] }, async () => {
      for (let step = 0; step < steps; step++) {
        await this.model.create({ messages: [new UserMessage("go")], tools: this.tools, stream });
      }
    });
  }
}

function createTool(name: string) {
  return new DynamicTool({
    name,
    description: "A test tool.",
    inputSchema: {
      type: "object",
      properties: { query: { type: "string" } },
      required: ["query"],
    },
    handler: async () => new StringToolOutput("result"),
  });
}

describe("StreamToolCallMiddleware", () => {
  it("resets its state between non-streaming model calls of the same run", async () => {
    const tool = createTool("FakeSearchTool");
    const model = new SequentialToolModel([
      [toolCall("c1", "OtherTool", "{}")],
      [toolCall("c2", tool.name, '{"query": "final answer"}')],
    ]);
    const runner = new MultiStepRunner(model, [tool, createTool("OtherTool")]);
    const middleware = new StreamToolCallMiddleware({
      target: tool,
      key: "query",
      matchNested: true,
    });
    const deltas: string[] = [];
    middleware.emitter.on("update", (data) => {
      deltas.push(data.delta);
    });

    try {
      await runner.run(2, false).middleware(middleware);
    } finally {
      middleware.emitter.destroy();
      runner.emitter.destroy();
      model.emitter.destroy();
    }

    expect(deltas).toEqual(["final answer"]);
  });

  it("emits updates when the target tool is called in two non-streaming steps", async () => {
    const tool = createTool("FakeSearchTool");
    const model = new SequentialToolModel([
      [toolCall("c1", tool.name, '{"query": "first much longer query"}')],
      [toolCall("c2", tool.name, '{"query": "second query"}')],
    ]);
    const runner = new MultiStepRunner(model, [tool]);
    const middleware = new StreamToolCallMiddleware({
      target: tool,
      key: "query",
      matchNested: true,
    });
    const outputs: string[] = [];
    middleware.emitter.on("update", (data) => {
      outputs.push(data.output);
    });

    try {
      await runner.run(2, false).middleware(middleware);
    } finally {
      middleware.emitter.destroy();
      runner.emitter.destroy();
      model.emitter.destroy();
    }

    expect(outputs).toEqual(["first much longer query", "second query"]);
  });

  it("resets its state between streaming model calls of the same run", async () => {
    const tool = createTool("FakeSearchTool");
    const makeChunks = (toolCallId: string, query: string) => {
      const args = JSON.stringify({ query });
      const chunks: ChatModelOutput[] = [];
      for (let i = 0; i < args.length; i += 4) {
        chunks.push(toolCall(toolCallId, tool.name, args.slice(i, i + 4)));
      }
      return chunks;
    };
    const model = new SequentialToolModel([
      makeChunks("c1", "first much longer query"),
      makeChunks("c2", "second query"),
    ]);
    const runner = new MultiStepRunner(model, [tool]);
    const middleware = new StreamToolCallMiddleware({
      target: tool,
      key: "query",
      matchNested: true,
    });
    const events: StreamToolCallMiddlewareUpdateEvent[] = [];
    middleware.emitter.on("update", (data) => {
      events.push(data);
    });

    try {
      await runner.run(2, true).middleware(middleware);
    } finally {
      middleware.emitter.destroy();
      runner.emitter.destroy();
      model.emitter.destroy();
    }

    expect(events.map((event) => event.delta).join("")).toBe("first much longer querysecond query");
    expect(events.at(-1)?.output).toBe("second query");
  });

  it.each([false, true])(
    "keeps parallel calls of the target tool apart (stream: %s)",
    async (stream) => {
      const tool = createTool("FakeSearchTool");
      const queries = ["find flights to Prague", "book a hotel"];
      const chunks = queries.flatMap((query, index) => {
        const args = JSON.stringify({ query });
        const parts = stream ? (args.match(/.{1,4}/g) ?? []) : [args];
        return parts.map((part) => toolCall(`c${index}`, tool.name, part));
      });
      const model = new SequentialToolModel([chunks]);
      const middleware = new StreamToolCallMiddleware({ target: tool, key: "query" });
      const events: StreamToolCallMiddlewareUpdateEvent[] = [];
      middleware.emitter.on("update", (data) => {
        events.push(data);
      });

      try {
        await model
          .create({ messages: [new UserMessage("go")], tools: [tool], stream })
          .middleware(middleware);
      } finally {
        middleware.emitter.destroy();
        model.emitter.destroy();
      }

      expect(events.map((event) => event.delta).join("")).toBe(queries.join(""));
      expect(
        events.map((event) => event.output).filter((output) => queries.includes(output)),
      ).toEqual(queries);
    },
  );
});
