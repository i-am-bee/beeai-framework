/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { ChatModelInput, ChatModelParameters } from "@/backend/chat.js";
import { Message, ToolMessage, UserMessage } from "@/backend/message.js";
import { z } from "zod";
import { AnthropicChatModel } from "@/adapters/anthropic/backend/chat.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";
import { RequirementAgent } from "@/agents/requirement/agent.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";

describe("AnthropicChatModel", () => {
  const original = process.env.ANTHROPIC_CHAT_MODEL;

  afterEach(() => {
    vi.unstubAllEnvs();
    if (original === undefined) {
      delete process.env.ANTHROPIC_CHAT_MODEL;
    } else {
      process.env.ANTHROPIC_CHAT_MODEL = original;
    }
  });

  it("defaults to a model that has not been retired", () => {
    delete process.env.ANTHROPIC_CHAT_MODEL;
    const llm = new AnthropicChatModel(undefined, {}, { apiKey: "test" });
    expect(llm.modelId).toBe("claude-haiku-4-5");
  });

  it("prefers ANTHROPIC_CHAT_MODEL over the default", () => {
    vi.stubEnv("ANTHROPIC_CHAT_MODEL", "claude-sonnet-4-5");
    const llm = new AnthropicChatModel(undefined, {}, { apiKey: "test" });
    expect(llm.modelId).toBe("claude-sonnet-4-5");
  });
});

describe("AnthropicChatModel sampling parameters", () => {
  async function sentBody(
    parameters: ChatModelParameters = {},
    input: Partial<ChatModelInput> = {},
    mode: "text" | "stream" | "structure" = "text",
  ) {
    let body: Record<string, any> = {};
    const llm = new AnthropicChatModel("claude-sonnet-4-5", parameters, {
      apiKey: "test",
      fetch: async (_url, init) => {
        body = JSON.parse(String(init?.body));
        const message = {
          id: "msg_test",
          type: "message",
          role: "assistant",
          model: "claude-sonnet-4-5",
          content: [{ type: "text", text: '{"answer":"ok"}' }],
          stop_reason: "end_turn",
          stop_sequence: null,
          usage: { input_tokens: 1, output_tokens: 1 },
        };
        if (body.stream) {
          const events = [
            { type: "message_start", message: { ...message, content: [], stop_reason: null } },
            { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
            {
              type: "content_block_delta",
              index: 0,
              delta: { type: "text_delta", text: "ok" },
            },
            { type: "content_block_stop", index: 0 },
            {
              type: "message_delta",
              delta: { stop_reason: "end_turn", stop_sequence: null },
              usage: { output_tokens: 1 },
            },
            { type: "message_stop" },
          ];
          return new Response(
            events
              .map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`)
              .join(""),
            { headers: { "content-type": "text/event-stream" } },
          );
        }
        return Response.json(message);
      },
    });
    const request = { messages: [new UserMessage("hi")], ...input };
    if (mode === "structure") {
      await llm.createStructure({ ...request, schema: z.object({ answer: z.string() }) });
    } else {
      await llm.create({ ...request, stream: mode === "stream" });
    }
    return body;
  }

  it.each(["text", "stream", "structure"] as const)(
    "sends top_p without the implicit temperature for %s requests",
    async (mode) => {
      const body = await sentBody({}, { topP: 0.8 }, mode);
      expect(body.top_p).toBe(0.8);
      expect(body).not.toHaveProperty("temperature");
    },
  );

  it("uses a model-level topP", async () => {
    const body = await sentBody({ topP: 0.7 });
    expect(body.top_p).toBe(0.7);
    expect(body).not.toHaveProperty("temperature");
  });

  it("prefers per-call topP over model-level topP", async () => {
    expect((await sentBody({ topP: 0.7 }, { topP: 0.9 })).top_p).toBe(0.9);
  });

  it.each([0, 0.4])("keeps an explicit model-level temperature of %s", async (temperature) => {
    expect((await sentBody({ temperature }, { topP: 0.8 })).temperature).toBe(temperature);
  });

  it.each([0, 0.4])("keeps an explicit per-call temperature of %s", async (temperature) => {
    expect((await sentBody({ topP: 0.8 }, { temperature })).temperature).toBe(temperature);
  });

  it("retains the default temperature without topP", async () => {
    expect((await sentBody()).temperature).toBe(0);
  });
});

describe("AnthropicChatModel forced tool choice", () => {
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
    const llm = new AnthropicChatModel(
      modelId,
      {},
      {
        apiKey: "test",
        fetch: async (_url, init) => {
          body = JSON.parse(String(init?.body));
          const content = body.tools?.length
            ? [{ type: "tool_use", id: "t1", name: "get_weather", input: { city: "Prague" } }]
            : [{ type: "text", text: '{"name":"get_weather","parameters":{"city":"Prague"}}' }];
          return Response.json({
            id: "msg_test",
            type: "message",
            role: "assistant",
            model: modelId,
            content,
            stop_reason: body.tools?.length ? "tool_use" : "end_turn",
            stop_sequence: null,
            usage: { input_tokens: 1, output_tokens: 1 },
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
    "claude-sonnet-5-5",
    "claude-opus-5-5-20261101",
    "claude-fable-5-1",
    "claude-mythos-5-1",
    "claude-opus-5-6",
    "claude-sonnet-5-6",
    "claude-fable-5-2",
    "claude-mythos-5-2",
  ])(
    "asks %s for the tool call through structured output instead of a forced tool choice",
    async (modelId) => {
      for (const toolChoice of ["required", weather] as const) {
        const { body, toolCalls } = await run(modelId, toolChoice);
        expect(body).not.toHaveProperty("tool_choice");
        expect(body).not.toHaveProperty("tools");
        expect(body.output_config?.format ?? body.output_format).toMatchObject({
          type: "json_schema",
        });
        expect(toolCalls).toEqual(["get_weather"]);
      }
    },
  );

  it.each(["claude-opus-5", "claude-sonnet-4-5", "claude-haiku-5-5", "claude-fable-5-20261101"])(
    "keeps the forced tool choice on %s",
    async (modelId) => {
      const { body, toolCalls } = await run(modelId, "required");
      expect(body.tool_choice).toMatchObject({ type: "any" });
      expect(body.tools).toHaveLength(2);
      expect(toolCalls).toEqual(["get_weather"]);
    },
  );
});

describe("AnthropicChatModel thinking blocks", () => {
  type Block = { type: string } & Record<string, any>;
  const thinking: Block = { type: "thinking", thinking: "Look it up.", signature: "sig-1" };
  const progress: Block = { type: "thinking", thinking: "", signature: "sig-2" };
  const redacted: Block = { type: "redacted_thinking", data: "encrypted" };
  const toolUse: Block = {
    type: "tool_use",
    id: "toolu_1",
    name: "get_weather",
    input: { city: "Paris" },
  };

  const toEvents = (block: Block, index: number) => {
    const [start, deltas]: [Block, Block[]] =
      block.type === "thinking"
        ? [
            { type: "thinking", thinking: "", signature: "" },
            [
              ...(block.thinking ? [{ type: "thinking_delta", thinking: block.thinking }] : []),
              { type: "signature_delta", signature: block.signature },
            ],
          ]
        : block.type === "tool_use"
          ? [
              { ...block, input: {} },
              [{ type: "input_json_delta", partial_json: JSON.stringify(block.input) }],
            ]
          : block.type === "text"
            ? [{ type: "text", text: "" }, [{ type: "text_delta", text: block.text }]]
            : [block, []];
    return [
      { type: "content_block_start", index, content_block: start },
      ...deltas.map((delta) => ({ type: "content_block_delta", index, delta })),
      { type: "content_block_stop", index },
    ];
  };

  function createModel(replies: Block[][]) {
    const bodies: Record<string, any>[] = [];
    const llm = new AnthropicChatModel(
      "claude-sonnet-4-5",
      {},
      {
        apiKey: "test",
        fetch: async (_url, init) => {
          const body = JSON.parse(String(init?.body));
          bodies.push(body);
          const content = replies.shift()!;
          const stop_reason = content.includes(toolUse) ? "tool_use" : "end_turn";
          const usage = { input_tokens: 1, output_tokens: 1 };
          const message = {
            id: "msg",
            type: "message",
            role: "assistant",
            model: body.model,
            usage,
          };
          if (!body.stream) {
            return Response.json({ ...message, content, stop_reason });
          }
          const events = [
            { type: "message_start", message: { ...message, content: [], stop_reason: null } },
            ...content.flatMap(toEvents),
            { type: "message_delta", delta: { stop_reason }, usage: { output_tokens: 1 } },
            { type: "message_stop" },
          ];
          return new Response(
            events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join(""),
            { headers: { "content-type": "text/event-stream" } },
          );
        },
      },
    );
    return { llm, bodies };
  }

  const weather = new DynamicTool({
    name: "get_weather",
    description: "Get the weather for a city.",
    inputSchema: z.object({ city: z.string() }),
    handler: async () => new StringToolOutput("sunny"),
  });

  it.each([true, false])("sends them back with the tool result (stream: %s)", async (stream) => {
    const { llm, bodies } = createModel([
      [thinking, redacted, progress, toolUse],
      [{ type: "text", text: "It is sunny." }],
    ]);
    const messages: Message[] = [new UserMessage("What is the weather in Paris?")];

    const response = await llm.create({ messages, tools: [weather], stream });
    expect(response.getTextContent()).toBe("");
    messages.push(...response.messages);
    for (const { toolCallId, toolName } of response.getToolCalls()) {
      const output = { type: "text" as const, value: "sunny" };
      messages.push(new ToolMessage({ type: "tool-result", toolCallId, toolName, output }));
    }
    const answer = await llm.create({ messages, tools: [weather], stream });

    expect(answer.getTextContent()).toBe("It is sunny.");
    expect(bodies.map((body) => Boolean(body.stream))).toEqual([stream, stream]);
    const [, assistant] = bodies[1].messages;
    expect(assistant.role).toBe("assistant");
    expect(assistant.content.slice(0, 3)).toEqual([thinking, redacted, progress]);
    expect(assistant.content[3]).toMatchObject(toolUse);
  });

  it("sends them back when the agent streams", async () => {
    const { llm, bodies } = createModel([
      [thinking, redacted, progress, toolUse],
      [{ type: "tool_use", id: "toolu_2", name: "final_answer", input: { response: "Sunny." } }],
    ]);
    llm.parameters.stream = true;
    const agent = new RequirementAgent({
      llm,
      tools: [weather],
      memory: new UnconstrainedMemory(),
    });

    const { result } = await agent.run({ prompt: "What is the weather in Paris?" });

    expect(result.text).toBe("Sunny.");
    expect(bodies.every((body) => body.stream)).toBe(true);
    const assistant = bodies[1].messages.find((msg: any) => msg.role === "assistant");
    expect(assistant.content.slice(0, 3)).toEqual([thinking, redacted, progress]);
  });
});
