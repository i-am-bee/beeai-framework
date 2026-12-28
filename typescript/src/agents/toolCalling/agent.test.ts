/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */
import { ToolCallingAgent } from "./agent.js";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { AssistantMessage, ToolMessage } from "@/backend/message.js";
import { GetRunContext } from "@/context.js";
import { Emitter } from "@/emitter/emitter.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";
import { Tool, ToolError, ToolEvents, StringToolOutput } from "@/tools/base.js";
import { z } from "zod";

class BusinessTool extends Tool {
  name = "business";
  description = "Continue processing";
  emitter = Emitter.root.child<ToolEvents>({ namespace: ["tool", "business"], creator: this });
  inputSchema() {
    return z.object({});
  }
  async _run() {
    return new StringToolOutput("continue");
  }
}

class ScriptedModel extends ChatModel {
  modelId = "scripted";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "scriptedToolCalling"], creator: this });
  calls = 0;
  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }
  async _create(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    this.calls++;
    return new ChatModelOutput([
      new AssistantMessage([
        {
          type: "tool-call",
          toolName: this.calls < 3 ? "business" : "final_answer",
          toolCallId: `call-${this.calls}`,
          input: this.calls < 3 ? {} : { response: "done" },
        },
      ]),
    ]);
  }
  async *_createStream(input: ChatModelInput, ctx: GetRunContext<typeof this>) {
    yield await this._create(input, ctx);
  }
}

async function withAgent(
  execution: { maxIterations?: number; totalMaxRetries?: number },
  run: (agent: ToolCallingAgent, model: ScriptedModel) => Promise<void>,
) {
  const model = new ScriptedModel();
  const tool = new BusinessTool();
  const agent = new ToolCallingAgent({
    llm: model,
    tools: [tool],
    memory: new UnconstrainedMemory(),
    execution,
  });
  try {
    await run(agent, model);
  } finally {
    agent.destroy();
    model.destroy();
    tool.emitter.destroy();
  }
}

describe("ToolCallingAgent iteration limits", () => {
  it("makes no model call when maxIterations is zero", async () => {
    await withAgent({ maxIterations: 0 }, async (agent, model) => {
      await expect(agent.run({ prompt: "hello" })).rejects.toThrow(/1 iterations/);
      expect(model.calls).toBe(0);
    });
  });

  it("stops after the configured number of model calls, not totalMaxRetries", async () => {
    await withAgent({ maxIterations: 2, totalMaxRetries: 5 }, async (agent, model) => {
      await expect(agent.run({ prompt: "hello" })).rejects.toThrow(/3 iterations/);
      expect(model.calls).toBe(2);
    });
  });

  it("does not use totalMaxRetries as an iteration limit", async () => {
    await withAgent({ totalMaxRetries: 1 }, async (agent, model) => {
      const result = await agent.run({ prompt: "hello" });
      expect(result.result.text).toBe("done");
      expect(model.calls).toBe(3);
    });
  });
});

class FailingTool extends Tool {
  name = "failing";
  description = "Always fails";
  emitter = Emitter.root.child<ToolEvents>({ namespace: ["tool", "failing"], creator: this });
  inputSchema() {
    return z.object({});
  }
  async _run(): Promise<StringToolOutput> {
    throw new ToolError("failed");
  }
}

class FailingToolModel extends ChatModel {
  modelId = "scripted";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "scriptedFailingTool"], creator: this });
  calls = 0;
  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }
  async _create(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    this.calls++;
    const failed = this.calls === 1;
    return new ChatModelOutput([
      new AssistantMessage([
        {
          type: "tool-call",
          toolName: failed ? "failing" : "final_answer",
          toolCallId: `call-${this.calls}`,
          input: failed ? {} : { response: "should not run" },
        },
      ]),
    ]);
  }
  async *_createStream(input: ChatModelInput, ctx: GetRunContext<typeof this>) {
    yield await this._create(input, ctx);
  }
}

describe("ToolCallingAgent retry limits", () => {
  it("does not retry a failed tool call when totalMaxRetries is zero", async () => {
    const model = new FailingToolModel();
    const tool = new FailingTool();
    const agent = new ToolCallingAgent({
      llm: model,
      tools: [tool],
      memory: new UnconstrainedMemory(),
      execution: { totalMaxRetries: 0 },
    });
    try {
      await expect(agent.run({ prompt: "solve this" })).rejects.toThrow(
        /Maximal amount of global retries \(0\)/,
      );
      expect(model.calls).toBe(1);
    } finally {
      agent.destroy();
      model.destroy();
      tool.emitter.destroy();
    }
  });

  it("retries failed LLM calls according to execution.maxRetriesPerStep", async () => {
    class TransientErrorModel extends ChatModel {
      modelId = "scripted";
      providerId = "test";
      emitter = Emitter.root.child({
        namespace: ["model", "scriptedTransientError"],
        creator: this,
      });
      calls = 0;
      constructor(private readonly failuresBeforeSuccess: number) {
        super();
      }
      loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
        Object.assign(this, snapshot);
      }
      async _create(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
        this.calls++;
        if (this.calls <= this.failuresBeforeSuccess) {
          throw new Error(`transient failure ${this.calls}`);
        }
        return new ChatModelOutput([
          new AssistantMessage([
            {
              type: "tool-call",
              toolName: "final_answer",
              toolCallId: `call-${this.calls}`,
              input: { response: "recovered" },
            },
          ]),
        ]);
      }
      async *_createStream(input: ChatModelInput, ctx: GetRunContext<typeof this>) {
        yield await this._create(input, ctx);
      }
    }

    const model = new TransientErrorModel(2);
    const agent = new ToolCallingAgent({
      llm: model,
      tools: [],
      memory: new UnconstrainedMemory(),
      execution: { maxRetriesPerStep: 2 },
    });
    try {
      const result = await agent.run({ prompt: "hello" });
      expect(result.result.text).toBe("recovered");
      expect(model.calls).toBe(3);
    } finally {
      agent.destroy();
      model.destroy();
    }
  });

  it("respects per-run execution.maxRetriesPerStep override", async () => {
    class TransientErrorModel extends ChatModel {
      modelId = "scripted";
      providerId = "test";
      emitter = Emitter.root.child({
        namespace: ["model", "scriptedTransientErrorOverride"],
        creator: this,
      });
      calls = 0;
      loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
        Object.assign(this, snapshot);
      }
      async _create(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
        this.calls++;
        if (this.calls === 1) {
          throw new Error("transient failure 1");
        }
        return new ChatModelOutput([
          new AssistantMessage([
            {
              type: "tool-call",
              toolName: "final_answer",
              toolCallId: `call-${this.calls}`,
              input: { response: "recovered" },
            },
          ]),
        ]);
      }
      async *_createStream(input: ChatModelInput, ctx: GetRunContext<typeof this>) {
        yield await this._create(input, ctx);
      }
    }

    const model = new TransientErrorModel();
    const agent = new ToolCallingAgent({
      llm: model,
      tools: [],
      memory: new UnconstrainedMemory(),
      execution: { maxRetriesPerStep: 0 },
    });
    try {
      const result = await agent.run({ prompt: "hello" }, { execution: { maxRetriesPerStep: 1 } });
      expect(result.result.text).toBe("recovered");
      expect(model.calls).toBe(2);
    } finally {
      agent.destroy();
      model.destroy();
    }
  });
});

describe("ToolCallingAgent memory", () => {
  class ParallelModel extends ChatModel {
    modelId = "scripted";
    providerId = "test";
    emitter = Emitter.root.child({ namespace: ["model", "scriptedParallel"], creator: this });
    inputs: ChatModelInput[] = [];
    constructor(private readonly toolNames: string[]) {
      super();
    }
    loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
      Object.assign(this, snapshot);
    }
    async _create(input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
      this.inputs.push({ ...input, messages: input.messages.slice() });
      return new ChatModelOutput([
        new AssistantMessage(
          this.toolNames.map((toolName, i) => ({
            type: "tool-call" as const,
            toolName,
            toolCallId: `call-${this.inputs.length}-${i}`,
            input: toolName === "final_answer" ? { response: "done" } : {},
          })),
        ),
      ]);
    }
    async *_createStream(input: ChatModelInput, ctx: GetRunContext<typeof this>) {
      yield await this._create(input, ctx);
    }
  }

  it.each([
    { saveIntermediateSteps: true, toolNames: ["final_answer"] },
    { saveIntermediateSteps: false, toolNames: ["final_answer"] },
    { saveIntermediateSteps: true, toolNames: ["business", "final_answer"] },
    { saveIntermediateSteps: false, toolNames: ["business", "final_answer"] },
  ])(
    "keeps the question and the complete last exchange ($saveIntermediateSteps, $toolNames)",
    async ({ saveIntermediateSteps, toolNames }) => {
      const model = new ParallelModel(toolNames);
      const tool = new BusinessTool();
      const memory = new UnconstrainedMemory();
      const agent = new ToolCallingAgent({
        llm: model,
        tools: [tool],
        memory,
        saveIntermediateSteps,
      });
      try {
        await agent.run({ prompt: "My name is Nora" });

        const [question, answer, ...results] = memory.messages;
        expect(question.role).toBe("user");
        expect(question.text).toContain("My name is Nora");
        const callIds = (answer as AssistantMessage).getToolCalls().map((c) => c.toolCallId);
        expect(callIds).toHaveLength(toolNames.length);
        expect(
          results.flatMap((msg) => (msg as ToolMessage).getToolResults().map((r) => r.toolCallId)),
        ).toEqual(callIds);

        const firstTurn = memory.messages.slice();
        await agent.run({ prompt: "What is my name?" });
        // The system prompt comes first, then the whole first turn.
        expect(model.inputs[1].messages.slice(1, -1)).toEqual(firstTurn);
      } finally {
        agent.destroy();
        model.destroy();
        tool.emitter.destroy();
      }
    },
  );
});
