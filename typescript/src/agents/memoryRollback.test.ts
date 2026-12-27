/**
 * Copyright 2026 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { RequirementAgent } from "@/agents/requirement/agent.js";
import { ToolCallingAgent } from "@/agents/toolCalling/agent.js";
import { ChatModel, ChatModelOutput } from "@/backend/chat.js";
import { AssistantMessage, Message, UserMessage } from "@/backend/message.js";
import { Emitter } from "@/emitter/emitter.js";
import { SummarizeMemory } from "@/memory/summarizeMemory.js";
import { TokenMemory } from "@/memory/tokenMemory.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";
import { z } from "zod";

class ScriptedModel extends ChatModel {
  modelId = "scripted";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "memoryRollback"], creator: this });

  constructor(private readonly responses: AssistantMessage[]) {
    super();
  }

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }

  async _create() {
    const response = this.responses.shift();
    if (!response) {
      throw new Error("Unexpected model request");
    }
    return new ChatModelOutput([response]);
  }

  async *_createStream() {
    yield await this._create();
  }
}

const call = (toolName: string, input: object) =>
  new AssistantMessage({ type: "tool-call", toolName, toolCallId: `call-${toolName}`, input });

const fetchTool = new DynamicTool({
  name: "fetch",
  description: "Fetch a page.",
  inputSchema: z.object({}),
  handler: async () => new StringToolOutput("x".repeat(5000)),
});

const history = [new UserMessage("my name is Ann"), new AssistantMessage("Hello Ann")];

describe.each([
  ["RequirementAgent", RequirementAgent] as const,
  ["ToolCallingAgent", ToolCallingAgent] as const,
])("%s when a turn cannot be saved", (_, Agent) => {
  it("keeps the earlier history if a tool result does not fit", async () => {
    const memory = new TokenMemory({ maxTokens: 200 });
    await memory.addMany(history);
    const llm = new ScriptedModel([call("fetch", {}), call("final_answer", { response: "done" })]);

    const error = await new Agent({ llm, tools: [fetchTool], memory })
      .run({ prompt: "summarize the page" })
      .catch((e) => e);

    expect(memory.messages).toEqual(history);
    expect(error.explain()).toMatch(/cannot fit/);
  });

  it("keeps the earlier history if the tokenizer fails", async () => {
    let available = true;
    const memory = new TokenMemory({
      syncThreshold: 0,
      handlers: {
        tokenize: async (messages: Message[]) => {
          if (!available) {
            throw new Error("tokenizer unavailable");
          }
          return messages.length;
        },
      },
    });
    await memory.addMany(history);
    available = false;
    const llm = new ScriptedModel([call("final_answer", { response: "done" })]);

    const error = await new Agent({ llm, tools: [], memory })
      .run({ prompt: "hello" })
      .catch((e) => e);

    expect(memory.messages).toEqual(history);
    expect(memory.tokensUsed).toBe(2);
    expect(error.explain()).toMatch(/tokenizer unavailable/);
  });

  it("keeps the earlier summary if the summary request fails", async () => {
    // the second summary request finds no response and fails
    const memory = new SummarizeMemory({
      llm: new ScriptedModel([new AssistantMessage("The user is Ann.")]),
    });
    await memory.add(history[0]);
    const llm = new ScriptedModel([call("final_answer", { response: "done" })]);

    await expect(new Agent({ llm, tools: [], memory }).run({ prompt: "hello" })).rejects.toThrow();

    expect(memory.messages.map((msg) => msg.text)).toEqual(["The user is Ann."]);
  });
});
