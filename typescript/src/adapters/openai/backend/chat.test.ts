/**
 * Copyright 2026 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { OpenAIChatModel } from "@/adapters/openai/backend/chat.js";
import { UserMessage } from "@/backend/message.js";
import { ChatModelInput } from "@/backend/chat.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";

const tool = new DynamicTool({
  name: "weather",
  description: "Get the weather.",
  inputSchema: { type: "object", properties: { city: { type: "string" } } },
  handler: async () => new StringToolOutput("sunny"),
});

async function transform(modelId: string, input: Partial<ChatModelInput> = {}) {
  const model = new OpenAIChatModel(modelId as any, {}, { apiKey: "test" });
  return await (model as any).transformInput({ messages: [new UserMessage("Hi")], ...input });
}

describe("OpenAIChatModel", () => {
  it.each(["gpt-6-luna", "gpt-5.6-luna", "gpt-5.4"])(
    "turns reasoning off for function tools on %s",
    async (modelId) => {
      const request = await transform(modelId, { tools: [tool] });
      expect(request.providerOptions?.openai?.reasoningEffort).toBe("none");
    },
  );

  it("keeps a reasoning effort set by the caller", async () => {
    const request = await transform("gpt-6-luna", {
      tools: [tool],
      providerOptions: { openai: { reasoningEffort: "low" } },
    } as any);
    expect(request.providerOptions?.openai?.reasoningEffort).toBe("low");
  });

  it.each(["gpt-4o", "gpt-5.2", "gpt-5-chat-latest"])("leaves %s unchanged", async (modelId) => {
    const request = await transform(modelId, { tools: [tool] });
    expect(request.providerOptions?.openai?.reasoningEffort).toBeUndefined();
  });

  it("leaves requests without tools unchanged", async () => {
    const request = await transform("gpt-6-luna");
    expect(request.providerOptions?.openai?.reasoningEffort).toBeUndefined();
  });
});
