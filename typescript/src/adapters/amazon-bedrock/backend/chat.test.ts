/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { AmazonBedrockChatModel } from "@/adapters/amazon-bedrock/backend/chat.js";
import { ChatModelInput, ChatModelParameters } from "@/backend/chat.js";
import { UserMessage } from "@/backend/message.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";
import { z } from "zod";

async function sentInferenceConfig(modelId: string, parameters: ChatModelParameters = {}) {
  let body: Record<string, any> = {};
  const llm = new AmazonBedrockChatModel(modelId, parameters, {
    region: "us-east-1",
    apiKey: "test",
    fetch: async (_url, init) => {
      body = JSON.parse(String(init?.body));
      return new Response(
        JSON.stringify({
          output: { message: { role: "assistant", content: [{ text: "pong" }] } },
          stopReason: "end_turn",
          usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
        }),
        { headers: { "content-type": "application/json" } },
      );
    },
  });
  await llm.create({ messages: [new UserMessage("ping")] });
  return body.inferenceConfig ?? {};
}

describe("AmazonBedrockChatModel", () => {
  it.each([
    "us.openai.gpt-6-sol",
    "global.openai.gpt-6-luna",
    "us.openai.gpt-6-astra",
    "us.openai.gpt-5.6-sol",
  ])("does not send the default temperature to %s", async (modelId) => {
    expect(await sentInferenceConfig(modelId)).not.toHaveProperty("temperature");
  });

  it.each(["openai.gpt-oss-120b-1:0", "meta.llama3-70b-instruct-v1:0"])(
    "keeps the default temperature for %s",
    async (modelId) => {
      expect(await sentInferenceConfig(modelId)).toEqual({ temperature: 0 });
    },
  );

  it.each([
    "anthropic.claude-opus-4-7",
    "us.anthropic.claude-opus-4-8",
    "us.anthropic.claude-sonnet-5-v1:0",
    "global.anthropic.claude-opus-5-5",
    "us.anthropic.claude-haiku-5-5",
    "us.anthropic.claude-fable-5-1",
  ])("does not send the default temperature to %s", async (modelId) => {
    expect(await sentInferenceConfig(modelId)).not.toHaveProperty("temperature");
  });

  it.each([
    "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "us.anthropic.claude-opus-4-6-v1",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
  ])("keeps the default temperature for %s", async (modelId) => {
    expect(await sentInferenceConfig(modelId)).toEqual({ temperature: 0 });
  });

  it.each(["us.openai.gpt-6-sol", "us.anthropic.claude-sonnet-5-v1:0"])(
    "still sends a temperature set by the user to %s",
    async (modelId) => {
      expect(await sentInferenceConfig(modelId, { temperature: 0.5 })).toEqual({
        temperature: 0.5,
      });
    },
  );
});

describe("AmazonBedrockChatModel forced tool choice", () => {
  const weather = new DynamicTool({
    name: "get_weather",
    description: "Get the weather of a city.",
    inputSchema: z.object({ city: z.string() }),
    handler: async () => new StringToolOutput("sunny"),
  });
  const time = new DynamicTool({
    name: "get_time",
    description: "Get the current time in a timezone.",
    inputSchema: z.object({ timezone: z.string() }),
    handler: async () => new StringToolOutput("12:00"),
  });

  async function run(modelId: string, toolChoice: ChatModelInput["toolChoice"]) {
    let body: Record<string, any> = {};
    const llm = new AmazonBedrockChatModel(
      modelId,
      {},
      {
        region: "us-east-1",
        apiKey: "test",
        fetch: async (_url, init) => {
          body = JSON.parse(String(init?.body));
          const content = body.toolConfig?.tools?.length
            ? [{ toolUse: { toolUseId: "t1", name: "get_weather", input: { city: "Prague" } } }]
            : [{ text: '{"name":"get_weather","parameters":{"city":"Prague"}}' }];
          return Response.json({
            output: { message: { role: "assistant", content } },
            stopReason: body.toolConfig?.tools?.length ? "tool_use" : "end_turn",
            usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
          });
        },
      },
    );
    const output = await llm.create({
      messages: [new UserMessage("What's the weather in Prague?")],
      tools: [weather, time],
      toolChoice,
    });
    return { body, toolCalls: output.getToolCalls().map((call) => call.toolName) };
  }

  it.each([
    "us.anthropic.claude-sonnet-5-5",
    "global.anthropic.claude-opus-5-5-20261101-v1:0",
    "anthropic.claude-fable-5-1",
    "eu.anthropic.claude-mythos-5-1",
  ])(
    "asks %s for the tool call through the response format instead of a forced tool choice",
    async (modelId) => {
      for (const toolChoice of ["required", weather] as const) {
        const { body, toolCalls } = await run(modelId, toolChoice);
        expect(body).not.toHaveProperty("toolConfig");
        expect(toolCalls).toEqual(["get_weather"]);
      }
    },
  );

  it.each(["us.anthropic.claude-opus-5-v1:0", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"])(
    "keeps the forced tool choice on %s",
    async (modelId) => {
      const { body, toolCalls } = await run(modelId, "required");
      expect(body.toolConfig.toolChoice).toEqual({ any: {} });
      expect(body.toolConfig.tools).toHaveLength(2);
      expect(toolCalls).toEqual(["get_weather"]);
    },
  );
});
