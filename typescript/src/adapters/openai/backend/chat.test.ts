/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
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

interface ModelWithLogger {
  logger: { warn: (message: string) => void };
}

async function sentBody(
  modelId?: string,
  parameters: ChatModelParameters & OpenAIOptions = {},
  input: Partial<ChatModelInput> & OpenAIOptions = {},
  onModel?: (model: OpenAIChatModel) => void,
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
  onModel?.(model);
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

  it("disables reasoning for gpt-6-luna requests with tools", async () => {
    const body = await sentBody("gpt-6-luna", { maxTokens: 64 }, { tools: [weather] });

    expect(body.reasoning_effort).toBe("none");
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

  it("does not set reasoning effort for another model with tools", async () => {
    expect(await sentBody("custom-model", {}, { tools: [weather] })).not.toHaveProperty(
      "reasoning_effort",
    );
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
  ])("omits stop sequences from the body %s", async (_name, input) => {
    let warning: ReturnType<typeof vi.spyOn> | undefined;
    const body = await sentBody(
      "gpt-6-luna",
      { stopSequences: ["parameter stop"] },
      { ...input, stopSequences: ["input stop"] },
      (model) => {
        warning = vi.spyOn((model as unknown as ModelWithLogger).logger, "warn");
      },
    );

    expect(body).not.toHaveProperty("stop");
    expect(warning).toHaveBeenCalledOnce();
  });

  it("does not warn when stop sequences were not set", async () => {
    let warning: ReturnType<typeof vi.spyOn> | undefined;
    await sentBody("gpt-6-luna", {}, {}, (model) => {
      warning = vi.spyOn((model as unknown as ModelWithLogger).logger, "warn");
    });

    expect(warning).not.toHaveBeenCalled();
  });
});
