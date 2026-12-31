/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { RequirementAgent } from "./agent.js";
import { ConditionalRequirement } from "./requirements/conditional.js";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { ChatModelToolCallError } from "@/backend/errors.js";
import { AssistantMessage } from "@/backend/message.js";
import { Emitter } from "@/emitter/emitter.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";

/** Gives the same reply to every request. */
class RepeatingModel extends ChatModel {
  modelId = "repeating";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "rejectedToolCall"], creator: this });
  public calls = 0;

  constructor(private readonly reply: (index: number) => AssistantMessage) {
    super();
  }

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }

  async _create(_input: ChatModelInput) {
    return new ChatModelOutput([this.reply(this.calls++)]);
  }

  async *_createStream(input: ChatModelInput) {
    yield await this._create(input);
  }
}

const createTool = (name: string) =>
  new DynamicTool({
    name,
    description: "A test tool.",
    inputSchema: { type: "object", properties: {} },
    handler: async () => new StringToolOutput("ok"),
  });

const callTool = (toolName: string) => (index: number) =>
  new AssistantMessage({ type: "tool-call", toolName, toolCallId: `call_${index}`, input: {} });

describe("RequirementAgent rejected tool calls", () => {
  const hello = createTool("hello");
  const secret = createTool("secret");

  const run = async (reply: (index: number) => AssistantMessage) => {
    const llm = new RepeatingModel(reply);
    const agent = new RequirementAgent({
      llm,
      tools: [hello, secret],
      requirements: [new ConditionalRequirement(secret, { maxInvocations: 0 })],
    });
    try {
      return await agent.run({ prompt: "go" });
    } finally {
      agent.destroy();
      llm.destroy();
    }
  };

  it.each(["missing", "secret"])("does not return a call to '%s' as the answer", async (name) => {
    await expect(run(callTool(name))).rejects.toMatchObject({
      errors: [expect.any(ChatModelToolCallError)],
    });
  });

  it("still accepts a plain-text reply", async () => {
    const { result } = await run(() => new AssistantMessage("The answer is 4."));
    expect(result.text).toBe("The answer is 4.");
  });
});
