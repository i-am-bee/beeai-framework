/**
 * Copyright 2026 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { OpenAIChatModel } from "@/adapters/openai/backend/chat.js";
import { ChatModelInput, ChatModelParameters } from "@/backend/chat.js";
import { UserMessage } from "@/backend/message.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";
import { z } from "zod";

const weather = new DynamicTool({
  name: "get_weather",
  description: "Get the weather in a city.",
  inputSchema: z.object({ city: z.string() }),
  handler: async () => new StringToolOutput("sunny"),
});

interface OpenAIOptions {
  providerOptions?: { openai?: { reasoningEffort?: string } };
}

async function sentBody(
  modelId?: string,
  parameters: ChatModelParameters & OpenAIOptions = {},
  input: Partial<ChatModelInput> & OpenAIOptions = {},
) {
  let body: Record<string, any> = {};
  const model = new OpenAIChatModel(modelId, parameters, {
    apiKey: "test",
    fetch: async (_url, init) => {
      body = JSON.parse(String(init?.body));
      return Response.json({
        id: "chatcmpl-test",
        object: "chat.completion",
        created: 1,
        model: body.model,
        choices: [
          { index: 0, message: { role: "assistant", content: "Hello" }, finish_reason: "stop" },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      });
    },
  });
  await model.create({ messages: [new UserMessage("Hello")], ...input });
  return body;
}

describe("OpenAIChatModel", () => {
  afterEach(() => vi.unstubAllEnvs());

  it("defaults to gpt-6-luna", () => {
    vi.stubEnv("OPENAI_CHAT_MODEL", undefined);

    expect(new OpenAIChatModel(undefined, {}, { apiKey: "test" }).modelId).toBe("gpt-6-luna");
  });

  it("prefers OPENAI_CHAT_MODEL over the default", () => {
    vi.stubEnv("OPENAI_CHAT_MODEL", "custom-model");

    expect(new OpenAIChatModel(undefined, {}, { apiKey: "test" }).modelId).toBe("custom-model");
  });

  it("turns reasoning off for tools on gpt-6-luna", async () => {
    const body = await sentBody("gpt-6-luna", { maxTokens: 64 }, { tools: [weather] });

    expect(body.reasoning_effort).toBe("none");
    expect(body.tools).toHaveLength(1);
    expect(body.max_completion_tokens).toBe(64);
  });

  it("does not set reasoning effort without tools", async () => {
    expect(await sentBody("gpt-6-luna")).not.toHaveProperty("reasoning_effort");
  });

  it("preserves an explicit reasoning effort from parameters", async () => {
    const body = await sentBody(
      "gpt-6-luna",
      { providerOptions: { openai: { reasoningEffort: "high" } } },
      { tools: [weather] },
    );

    expect(body.reasoning_effort).toBe("high");
  });

  it("preserves an explicit reasoning effort from run input", async () => {
    const body = await sentBody(
      "gpt-6-luna",
      {},
      {
        tools: [weather],
        providerOptions: { openai: { reasoningEffort: "low" } },
      },
    );

    expect(body.reasoning_effort).toBe("low");
  });

  it.each([
    ["without tools", {}],
    ["with tools", { tools: [weather] }],
  ])("records the AI SDK treatment of default temperature 0 %s", async (_name, input) => {
    const body = await sentBody("gpt-6-luna", {}, input);

    expect(body).not.toHaveProperty("temperature");
  });

  it.each([
    ["without tools", {}],
    ["with tools", { tools: [weather] }],
  ])("leaves stop sequences to the AI SDK %s", async (_name, input) => {
    const body = await sentBody(
      "gpt-6-luna",
      { stopSequences: ["parameter stop"] },
      { ...input, stopSequences: ["input stop"] },
    );

    expect(body.stop).toEqual(["input stop"]);
  });
});

const weatherTool = new DynamicTool({
  name: "weather",
  description: "Get the weather.",
  inputSchema: { type: "object", properties: { city: { type: "string" } } },
  handler: async () => new StringToolOutput("sunny"),
});

async function transform(modelId: string, input: Partial<ChatModelInput> = {}) {
  const model = new OpenAIChatModel(modelId as any, {}, { apiKey: "test" });
  return await (model as any).transformInput({ messages: [new UserMessage("Hi")], ...input });
}

describe("OpenAIChatModel reasoning with tools", () => {
  it.each(["gpt-6-luna", "gpt-5.6-luna", "gpt-5.4"])(
    "turns reasoning off for function tools on %s",
    async (modelId) => {
      const request = await transform(modelId, { tools: [weatherTool] });
      expect(request.providerOptions?.openai?.reasoningEffort).toBe("none");
    },
  );

  it("keeps a reasoning effort set by the caller", async () => {
    const request = await transform("gpt-6-luna", {
      tools: [weatherTool],
      providerOptions: { openai: { reasoningEffort: "low" } },
    } as any);
    expect(request.providerOptions?.openai?.reasoningEffort).toBe("low");
  });

  it.each(["gpt-4o", "gpt-5.2", "gpt-5-chat-latest"])("leaves %s unchanged", async (modelId) => {
    const request = await transform(modelId, { tools: [weatherTool] });
    expect(request.providerOptions?.openai?.reasoningEffort).toBeUndefined();
  });

  it("leaves requests without tools unchanged", async () => {
    const request = await transform("gpt-6-luna");
    expect(request.providerOptions?.openai?.reasoningEffort).toBeUndefined();
  });
});
