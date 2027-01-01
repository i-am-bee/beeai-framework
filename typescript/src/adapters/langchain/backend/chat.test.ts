/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { LangChainChatModel } from "@/adapters/langchain/backend/chat.js";
import { ChatModelOutput } from "@/backend/chat.js";
import { UserMessage } from "@/backend/message.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";
import { FakeListChatModel } from "@langchain/core/utils/testing";
import { AIMessageChunk } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { describe, expect, it, onTestFinished, vi } from "vitest";
import { z } from "zod";

const finishReasonFor = (response_metadata: Record<string, unknown>) => {
  const model = new LangChainChatModel(new FakeListChatModel({ responses: ["hi"] }));
  const prepare = (
    model as unknown as {
      prepareOutput: (o: AIMessageChunk) => { finishReason?: string };
    }
  ).prepareOutput.bind(model);
  return prepare(new AIMessageChunk({ content: "hi", response_metadata })).finishReason;
};

describe("LangChain chat adapter finish reason", () => {
  it.each([
    [{ finish_reason: "stop" }, "stop"],
    [{ finish_reason: "length" }, "length"],
    [{ finish_reason: "tool_calls" }, "tool-calls"],
    [{ finish_reason: "content_filter" }, "content-filter"],
    [{ stop_reason: "end_turn" }, "stop"],
    [{ stop_reason: "max_tokens" }, "length"],
    [{ stop_reason: "tool_use" }, "tool-calls"],
    [{ stop_reason: "refusal" }, "content-filter"],
    [{ done_reason: "length" }, "length"],
    [{ stopReason: "tool_use" }, "tool-calls"],
    [{ messageStop: { stopReason: "max_tokens" } }, "length"],
    [{ finishReason: "MAX_TOKENS" }, "length"],
    [{ finish_reason: "something_new" }, "other"],
    [{}, undefined],
  ])("maps %j to %s", (meta, expected) => {
    expect(finishReasonFor(meta)).toBe(expected);
  });

  it("creates a model output", async () => {
    const model = new LangChainChatModel(new FakeListChatModel({ responses: ["hi"] }));
    const out = await model.create({ messages: [new UserMessage("x")] });
    expect(out.getTextContent()).toBe("hi");
  });

  it("keeps the last finish reason when a trailing chunk has none", () => {
    const model = new LangChainChatModel(new FakeListChatModel({ responses: ["hi"] }));
    const prepare = (
      model as unknown as { prepareOutput: (o: AIMessageChunk) => ChatModelOutput }
    ).prepareOutput.bind(model);
    const chunks = [
      prepare(new AIMessageChunk({ content: "a", response_metadata: {} })),
      prepare(new AIMessageChunk({ content: "b", response_metadata: { finish_reason: "length" } })),
      prepare(new AIMessageChunk({ content: "", response_metadata: {} })),
    ];
    expect(ChatModelOutput.fromChunks(chunks).finishReason).toBe("length");
  });
});

describe("LangChain chat adapter response metadata", () => {
  it("keeps the metadata of every streamed chunk", async () => {
    class FakeModel extends FakeListChatModel {
      async *_streamResponseChunks() {
        for (const [text, response_metadata] of [
          ["Hello ", { model_name: "test" }],
          ["world", { finish_reason: "stop" }],
        ] as const) {
          const message = new AIMessageChunk({ content: text, response_metadata });
          yield new ChatGenerationChunk({ text, message });
        }
      }
    }
    const model = new LangChainChatModel(new FakeModel({ responses: [] }));

    const out = await model.create({ messages: [new UserMessage("x")], stream: true });

    expect(out.getTextContent()).toBe("Hello world");
    expect(out.messages).toHaveLength(1);
    expect(out.messages[0].meta).toMatchObject({ model_name: "test", finish_reason: "stop" });
  });
});

describe("LangChain chat adapter stop sequences", () => {
  const stopFor = async (parameters: string[] | undefined, input: string[] | undefined) => {
    const llm = new FakeListChatModel({ responses: ["hi"] });
    const generate = vi.spyOn(FakeListChatModel.prototype, "_generate");
    onTestFinished(() => generate.mockRestore());
    const model = new LangChainChatModel(llm, { stopSequences: parameters });
    await model.create({ messages: [new UserMessage("x")], stopSequences: input });
    return generate.mock.calls[0][1]?.stop;
  };

  it.each([
    [["model"], undefined, ["model"]],
    [["model"], ["call"], ["call"]],
    [undefined, ["call"], ["call"]],
  ])("with model %j and call %j sends %j", async (parameters, input, expected) => {
    expect(await stopFor(parameters, input)).toEqual(expected);
  });
});

describe("LangChain chat adapter sampling parameters", () => {
  class FakeModel extends FakeListChatModel {
    temperature?: number;
    maxTokens?: number;
    constructor(
      fields: ConstructorParameters<typeof FakeListChatModel>[0] & Record<string, unknown>,
    ) {
      super(fields);
      this.temperature = fields.temperature as number | undefined;
      this.maxTokens = fields.maxTokens as number | undefined;
    }
  }

  const seen = async (
    lcFields: Record<string, unknown>,
    parameters: Record<string, unknown>,
    input: Record<string, unknown> = {},
  ) => {
    const llm = new FakeModel({ responses: ["hi"], ...lcFields });
    const generate = vi.spyOn(FakeListChatModel.prototype, "_generate");
    onTestFinished(() => generate.mockRestore());
    const model = new LangChainChatModel(llm, parameters);
    await model.create({ messages: [new UserMessage("x")], ...input });
    const used = generate.mock.contexts[0] as FakeModel;
    return { used, llm };
  };

  it("applies model-level parameters to a copy and leaves the original untouched", async () => {
    const { used, llm } = await seen({ temperature: 0.9 }, { temperature: 0.1, maxTokens: 5 });
    expect(used.temperature).toBe(0.1);
    expect(used.maxTokens).toBe(5);
    expect(used).not.toBe(llm);
    expect(llm.temperature).toBe(0.9);
    expect(llm.maxTokens).toBeUndefined();
  });

  it("lets per-call values win over model-level ones", async () => {
    const { used } = await seen({}, { temperature: 0.1 }, { temperature: 0.7 });
    expect(used.temperature).toBe(0.7);
  });

  it("ignores parameters the LangChain model has no field for", async () => {
    const { used, llm } = await seen({}, { topK: 3 });
    expect(used).toBe(llm);
    expect(used).not.toHaveProperty("topK");
  });

  it("keeps the LangChain model's own settings when nothing is overridden", async () => {
    const { used, llm } = await seen({ temperature: 0.9 }, {});
    expect(used).toBe(llm);
    expect(used.temperature).toBe(0.9);
  });
});

describe("LangChain chat adapter tools", () => {
  const weather = new DynamicTool({
    name: "weather",
    description: "Current weather",
    inputSchema: z.object({ city: z.string() }),
    handler: async () => new StringToolOutput("sunny"),
  });

  it.each([
    [weather, "weather", '{"city":"Paris"}'],
    ["auto", "auto", "hi"],
  ] as const)("sends tools and tool choice %#", async (toolChoice, expected, response) => {
    const llm = new FakeListChatModel({ responses: [response] });
    const bindTools = vi.fn((_tools: unknown[]) => llm);
    Object.assign(llm, { bindTools });
    const generate = vi.spyOn(FakeListChatModel.prototype, "_generate");
    onTestFinished(() => generate.mockRestore());

    await new LangChainChatModel(llm).create({
      messages: [new UserMessage("x")],
      tools: [weather],
      toolChoice,
    });

    expect(bindTools.mock.calls[0][0]).toEqual([
      {
        type: "function",
        function: {
          name: "weather",
          description: "Current weather",
          parameters: await weather.getInputJsonSchema(),
        },
      },
    ]);
    expect(generate.mock.calls[0][1]).toHaveProperty("tool_choice", expected);
  });

  it.each([{ tools: undefined }, { tools: [] }])(
    "skips bindTools when tools is $tools in create and stream",
    async ({ tools }) => {
      const llm = new FakeListChatModel({ responses: ["hi", "hi"] });
      const bindTools = vi.fn((_tools: unknown[]) => llm);
      Object.assign(llm, { bindTools });
      const model = new LangChainChatModel(llm);

      const out = await model.create({
        messages: [new UserMessage("x")],
        tools,
      });
      expect(out.getTextContent()).toBe("hi");

      const streamed = await model.create({
        messages: [new UserMessage("x")],
        tools,
        stream: true,
      });
      expect(streamed.getTextContent()).toBe("hi");

      expect(bindTools).not.toHaveBeenCalled();
    },
  );
});
