/**
 * Copyright 2026 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { RequirementAgent } from "@/agents/requirement/agent.js";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { EmbeddingModel, EmbeddingModelInput } from "@/backend/embedding.js";
import { AssistantMessage, UserMessage } from "@/backend/message.js";
import { RunContext, RunContextCallbacks } from "@/context.js";
import { Emitter } from "@/emitter/emitter.js";
import { InferCallbackValue } from "@/emitter/types.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";
import { Workflow } from "@/workflows/workflow.js";
import { z } from "zod";

class ScriptedModel extends ChatModel {
  modelId = "scripted";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "runInput"], creator: this });
  readonly inputs: ChatModelInput[] = [];

  constructor(private readonly responses: AssistantMessage[]) {
    super();
  }

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }

  async _create(input: ChatModelInput) {
    this.inputs.push(input);
    return new ChatModelOutput([this.responses.shift()!]);
  }

  async *_createStream(input: ChatModelInput) {
    yield await this._create(input);
  }
}

const call = (toolName: string, input: object) =>
  new AssistantMessage({ type: "tool-call", toolName, toolCallId: `call-${toolName}`, input });

const createPaymentTool = () => {
  const payments: number[] = [];
  const pay = new DynamicTool({
    name: "pay",
    description: "Pay an amount.",
    inputSchema: z.object({ amount: z.number() }),
    handler: async ({ amount }) => {
      payments.push(amount);
      return new StringToolOutput(`paid ${amount}`);
    },
  });
  return { pay, payments };
};

/** Middleware that replaces the parameters of a target's run before it starts. */
const replaceInput = (target: unknown, params: unknown[]) => (ctx: RunContext<any, any>) => {
  ctx.emitter.match<InferCallbackValue<RunContextCallbacks["start"]>>(
    (event) =>
      event.name === "start" &&
      event.creator instanceof RunContext &&
      event.creator.instance === target,
    (data) => {
      data.input = params;
    },
    { isBlocking: true, matchNested: true },
  );
};

describe("Input replaced by a middleware", () => {
  it("reaches the tool", async () => {
    const { pay, payments } = createPaymentTool();
    const output = await pay
      .run({ amount: 500 })
      .middleware(replaceInput(pay, [{ amount: 50 }, {}]));
    expect(payments).toEqual([50]);
    expect(output.getTextContent()).toBe("paid 50");
  });

  it("is validated by the tool", async () => {
    const { pay, payments } = createPaymentTool();
    await expect(
      pay.run({ amount: 500 }).middleware(replaceInput(pay, [{ amount: "all" }, {}])),
    ).rejects.toThrow();
    expect(payments).toEqual([]);
  });

  it("reaches a tool called by an agent", async () => {
    const { pay, payments } = createPaymentTool();
    const llm = new ScriptedModel([
      call("pay", { amount: 500 }),
      call("final_answer", { response: "done" }),
    ]);
    await new RequirementAgent({ llm, tools: [pay], memory: new UnconstrainedMemory() })
      .run({ prompt: "Pay the bill" })
      .middleware(replaceInput(pay, [{ amount: 50 }, {}]));
    expect(payments).toEqual([50]);
  });

  it("reaches the agent", async () => {
    const llm = new ScriptedModel([call("final_answer", { response: "done" })]);
    const agent = new RequirementAgent({ llm, tools: [], memory: new UnconstrainedMemory() });
    await agent
      .run({ prompt: "My card is 1234" })
      .middleware(replaceInput(agent, [{ prompt: "My card is ****" }, {}]));
    const text = llm.inputs[0].messages.map((message) => message.text).join("\n");
    expect(text).toContain("My card is ****");
    expect(text).not.toContain("1234");
  });

  it("reaches the chat model", async () => {
    const llm = new ScriptedModel([new AssistantMessage("Hi")]);
    const messages = [new UserMessage("Hello")];
    await llm
      .create({ messages, temperature: 1 })
      .middleware(replaceInput(llm, [{ messages, temperature: 0.5 }]));
    expect(llm.inputs[0].temperature).toBe(0.5);
  });

  it("reaches the embedding model", async () => {
    const received: string[][] = [];
    class ScriptedEmbeddingModel extends EmbeddingModel {
      modelId = "scripted";
      providerId = "test";
      emitter = Emitter.root.child({ namespace: ["embedding", "runInput"], creator: this });

      protected async _create({ values }: EmbeddingModelInput) {
        received.push(values);
        return { values, embeddings: [[0]], usage: {} };
      }

      loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
        Object.assign(this, snapshot);
      }
    }
    const model = new ScriptedEmbeddingModel();
    await model
      .create({ values: ["My card is 1234"] })
      .middleware(replaceInput(model, [{ values: ["My card is ****"] }]));
    expect(received).toEqual([["My card is ****"]]);
  });

  it("reaches the workflow", async () => {
    const workflow = new Workflow({ schema: z.object({ value: z.number() }) })
      .addStep("first", async (state) => {
        state.value += 10;
      })
      .addStep("second", async (state) => {
        state.value += 1;
      });
    const { state } = await workflow
      .run({ value: 1 })
      .middleware(replaceInput(workflow, [{ value: 2 }, { start: "second" }]));
    expect(state).toEqual({ value: 3 });
  });
});
