/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { AmazonBedrockChatModel } from "@/adapters/amazon-bedrock/backend/chat.js";
import { ChatModelInput, ChatModelParameters } from "@/backend/chat.js";
import { ToolMessage, UserMessage } from "@/backend/message.js";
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

  async function run(
    modelId: string,
    toolChoice: ChatModelInput["toolChoice"],
    secondTurn = false,
  ) {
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
    const request = {
      messages: [new UserMessage("What's the weather in Prague?")],
      tools: [weather, time],
      toolChoice,
    };
    const output = await llm.create(request);
    const calls = output.getToolCalls();
    if (secondTurn) {
      const { toolName, toolCallId } = calls[0];
      await llm.create({
        ...request,
        messages: [
          ...request.messages,
          ...output.messages,
          new ToolMessage({
            type: "tool-result",
            toolName,
            toolCallId,
            output: { type: "text", value: "sunny" },
          }),
        ],
      });
    }
    return { body, calls };
  }

  it.each([
    "us.anthropic.claude-sonnet-5-5",
    "global.anthropic.claude-opus-5-5-20261101-v1:0",
    "anthropic.claude-fable-5-1",
    "eu.anthropic.claude-mythos-5-1",
    "global.anthropic.claude-opus-5-6",
    "us.anthropic.claude-sonnet-5-6",
    "global.anthropic.claude-fable-5-2",
    "us.anthropic.claude-mythos-5-2",
  ])(
    "asks %s for the tool call through the response format instead of a forced tool choice",
    async (modelId) => {
      for (const toolChoice of ["required", weather] as const) {
        const { body, calls } = await run(modelId, toolChoice);
        expect(body).not.toHaveProperty("toolConfig");
        expect(calls.map((call) => call.toolName)).toEqual(["get_weather"]);
      }
    },
  );

  it.each([
    "global.anthropic.claude-opus-5-6",
    "us.anthropic.claude-sonnet-5-6",
    "global.anthropic.claude-fable-5-2",
    "us.anthropic.claude-mythos-5-2",
  ])("requests the native structured output from %s", async (modelId) => {
    const { body } = await run(modelId, "required");
    expect(body.additionalModelRequestFields.output_config.format.type).toBe("json_schema");
  });

  it("preserves tool calls and results in the second Converse request", async () => {
    const { body, calls } = await run("us.anthropic.claude-sonnet-5-5", "required", true);
    const { toolCallId } = calls[0];
    expect(body).not.toHaveProperty("toolConfig");
    const [user, assistant, result] = body.messages;
    expect(user.role).toBe("user");
    expect(assistant.role).toBe("assistant");
    expect(result.role).toBe("user");
    expect(JSON.parse(assistant.content[0].text)).toEqual({
      type: "tool-call",
      toolCallId,
      toolName: "get_weather",
      input: { city: "Prague" },
    });
    expect(JSON.parse(result.content[0].text)).toEqual({
      type: "tool-result",
      toolCallId,
      toolName: "get_weather",
      output: { type: "text", value: "sunny" },
    });
  });

  it("matches forced tool choice restrictions case-insensitively", () => {
    const llm = new AmazonBedrockChatModel(
      "US.Anthropic.Claude-Sonnet-5-5",
      {},
      {
        region: "us-east-1",
        apiKey: "test",
      },
    );
    expect(llm.toolChoiceSupport).toEqual(["none", "auto"]);
  });

  it.each([
    "us.anthropic.claude-opus-5-v1:0",
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "anthropic.claude-fable-5-20261101-v1:0",
  ])("keeps the forced tool choice on %s", async (modelId) => {
    const { body, calls } = await run(modelId, "required");
    expect(body.toolConfig.toolChoice).toEqual({ any: {} });
    expect(body.toolConfig.tools).toHaveLength(2);
    expect(calls.map((call) => call.toolName)).toEqual(["get_weather"]);
  });
});
