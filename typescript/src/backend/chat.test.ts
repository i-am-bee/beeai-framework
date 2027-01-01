/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { ChatModel, ChatModelInput, ChatModelOutput, ChatModelUsage } from "@/backend/chat.js";
import { AssistantMessage, UserMessage } from "@/backend/message.js";
import { DynamicTool, StringToolOutput } from "@/tools/base.js";
import { ChatModelError } from "@/backend/errors.js";
import { Emitter } from "@/emitter/emitter.js";
import { GetRunContext } from "@/context.js";
import { Serializer } from "@/serializer/serializer.js";
import { UnconstrainedCache } from "@/cache/unconstrainedCache.js";
import { NullCache } from "@/cache/nullCache.js";
import { describe, expect, it, vi } from "vitest";
import { z } from "zod";

class TestChatModel extends ChatModel {
  modelId = "test";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "test"], creator: this });

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }

  async _create(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    return new ChatModelOutput([new AssistantMessage("test response")]);
  }

  async *_createStream(input: ChatModelInput, ctx: GetRunContext<typeof this>) {
    yield await this._create(input, ctx);
  }
}

describe("ChatModel caching", () => {
  it("bypasses serialization when cache is disabled (NullCache default)", async () => {
    const model = new TestChatModel();
    expect(model.cache).toBeInstanceOf(NullCache);
    expect(model.cache.enabled).toBe(false);

    const serializeSpy = vi.spyOn(Serializer, "serialize");
    try {
      const response = await model.create({
        messages: [new UserMessage("Hello")],
      });
      expect(response.getTextContent()).toBe("test response");
      expect(serializeSpy).not.toHaveBeenCalled();
    } finally {
      serializeSpy.mockRestore();
    }
  });

  it("serializes when cache is enabled", async () => {
    const model = new TestChatModel();
    model.cache = new UnconstrainedCache();
    expect(model.cache.enabled).toBe(true);

    const serializeSpy = vi.spyOn(Serializer, "serialize");
    try {
      const response = await model.create({
        messages: [new UserMessage("Hello")],
      });
      expect(response.getTextContent()).toBe("test response");
      expect(serializeSpy).toHaveBeenCalled();
    } finally {
      serializeSpy.mockRestore();
    }
  });

  it("does not share cache entries between different response formats", async () => {
    const model = new TestChatModel();
    model.cache = new UnconstrainedCache();
    const createSpy = vi.spyOn(model, "_create");
    const messages = [new UserMessage("Hello")];

    await model.create({ messages, responseFormat: z.object({ answer: z.string() }) });
    await model.create({ messages, responseFormat: z.object({ count: z.number() }) });
    expect(createSpy).toHaveBeenCalledTimes(2);

    await model.create({ messages, responseFormat: z.object({ answer: z.string() }) });
    expect(createSpy).toHaveBeenCalledTimes(2);
  });

  it("caches a response format with refinements", async () => {
    const model = new TestChatModel();
    model.cache = new UnconstrainedCache();
    const createSpy = vi.spyOn(model, "_create");
    const responseFormat = () => z.object({ answer: z.string() }).refine((value) => value.answer);

    await model.create({ messages: [new UserMessage("Hello")], responseFormat: responseFormat() });
    await model.create({ messages: [new UserMessage("Hello")], responseFormat: responseFormat() });
    expect(createSpy).toHaveBeenCalledTimes(1);
  });
});

class StreamingChatModel extends TestChatModel {
  async *_createStream(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    yield new ChatModelOutput([new AssistantMessage("one")]);
    yield new ChatModelOutput([new AssistantMessage(" two")]);
  }
}

describe("ChatModel stream caching", () => {
  it("does not cache a stream stopped by a newToken listener", async () => {
    const model = new StreamingChatModel();
    model.cache = new UnconstrainedCache();
    const streamSpy = vi.spyOn(model, "_createStream");
    const messages = [new UserMessage("Count")];

    const aborted = await model
      .create({ messages, stream: true })
      .observe((emitter) => emitter.on("newToken", ({ callbacks }) => callbacks.abort()));
    expect(aborted.getTextContent()).toBe("one");
    expect(await model.cache.size()).toBe(0);

    const full = await model.create({ messages, stream: true });
    expect(full.getTextContent()).toBe("one two");
    expect(streamSpy).toHaveBeenCalledTimes(2);

    const cached = await model.create({ messages, stream: true });
    expect(cached.getTextContent()).toBe("one two");
    expect(streamSpy).toHaveBeenCalledTimes(2);
  });
});

describe("ChatModelOutput usage merging", () => {
  const chunk = (usage?: ChatModelUsage) =>
    new ChatModelOutput([new AssistantMessage("chunk")], usage, "stop");

  it("does not report -Infinity for optional fields the provider never set", () => {
    const usage: ChatModelUsage = {
      promptTokens: 10,
      completionTokens: 5,
      totalTokens: 15,
      reasoningTokens: undefined,
      cachedPromptTokens: undefined,
    };

    const merged = ChatModelOutput.fromChunks([chunk(usage), chunk({ ...usage })]);

    expect(merged.usage).toEqual({
      promptTokens: 10,
      completionTokens: 5,
      totalTokens: 15,
      reasoningTokens: 0,
      cachedPromptTokens: 0,
    });
    expect(Object.values(merged.usage!).every(Number.isFinite)).toBe(true);
    expect(JSON.parse(JSON.stringify(merged.usage))).toEqual({
      promptTokens: 10,
      completionTokens: 5,
      totalTokens: 15,
      reasoningTokens: 0,
      cachedPromptTokens: 0,
    });
  });

  it("keeps optional fields absent when no chunk carries them", () => {
    const usage: ChatModelUsage = { promptTokens: 10, completionTokens: 5, totalTokens: 15 };

    const merged = ChatModelOutput.fromChunks([chunk(usage), chunk({ ...usage })]);

    expect(merged.usage).toEqual(usage);
    expect(merged.usage).not.toHaveProperty("reasoningTokens");
    expect(merged.usage).not.toHaveProperty("cachedPromptTokens");
  });

  it("takes the biggest value of every field across chunks", () => {
    const merged = ChatModelOutput.fromChunks([
      chunk({
        promptTokens: 10,
        completionTokens: 2,
        totalTokens: 12,
        reasoningTokens: 1,
        cachedPromptTokens: undefined,
      }),
      chunk({
        promptTokens: 10,
        completionTokens: 5,
        totalTokens: 15,
        reasoningTokens: 3,
        cachedPromptTokens: 8,
      }),
    ]);

    expect(merged.usage).toEqual({
      promptTokens: 10,
      completionTokens: 5,
      totalTokens: 15,
      reasoningTokens: 3,
      cachedPromptTokens: 8,
    });
  });
});

describe("ChatModelOutput message merging", () => {
  it("keeps the metadata of every chunk in the message metadata", () => {
    const chunks = [
      new AssistantMessage("Hello ", { model: "test" }, "msg_1"),
      new AssistantMessage("world", { role: "user", finishReason: "stop" }, "msg_1"),
    ];

    const { messages } = ChatModelOutput.fromChunks(
      chunks.map((msg) => new ChatModelOutput([msg])),
    );

    expect(messages).toHaveLength(1);
    expect(messages[0].text).toBe("Hello world");
    expect(messages[0].meta).toMatchObject({ model: "test", role: "user", finishReason: "stop" });
    // the metadata used to be written over the fields of the message
    expect(messages[0].role).toBe("assistant");
    expect(messages[0]).not.toHaveProperty("finishReason");
    // the chunks themselves stay as they were
    expect(chunks[0].meta).not.toHaveProperty("finishReason");
  });
});

describe("ChatModelOutput tool call merging", () => {
  // used to push to the message it was iterating over and never finish
  it.each(["call_1", ""])("joins chunks of one message, next id is '%s'", (nextId) => {
    const call = (toolCallId: string, toolName: string, input: string) =>
      ({ type: "tool-call", toolCallId, toolName, input }) as const;

    const result = new ChatModelOutput([
      new AssistantMessage("Let me check."),
      new AssistantMessage([call("call_1", "weather", '{"city":'), call(nextId, "", '"Prague"}')]),
    ]);

    expect(result.getTextContent()).toBe("Let me check.");
    expect(result.getToolCalls()).toMatchObject([
      { toolCallId: "call_1", toolName: "weather", input: '{"city":"Prague"}' },
    ]);
  });
});

describe("ChatModel createStructure retries", () => {
  it.each([
    [undefined, 2],
    [0, 1],
    [2, 3],
  ])("honours maxRetries=%s", async (maxRetries, expectedCalls) => {
    const model = new TestChatModel();
    const spy = vi.spyOn(model, "_create");

    await expect(
      model.createStructure({
        schema: z.object({ answer: z.string() }),
        messages: [new UserMessage("hi")],
        maxRetries,
      }),
    ).rejects.toThrow();
    expect(spy).toHaveBeenCalledTimes(expectedCalls);
  });
});

/** Returns a fixed reply that the provider stopped at the output token limit. */
class CutOffChatModel extends TestChatModel {
  constructor(protected readonly reply: () => ChatModelOutput) {
    super();
  }

  async _create(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    return this.reply();
  }
}

describe("ChatModel output cut off by the token limit", () => {
  const writeFile = new DynamicTool({
    name: "write_file",
    description: "Write content to a file.",
    inputSchema: {
      type: "object",
      properties: { path: { type: "string" }, content: { type: "string" } },
      required: ["path", "content"],
    },
    handler: async () => new StringToolOutput("done"),
  });
  const toolCall = (input: string) =>
    new ChatModelOutput(
      [
        new AssistantMessage([
          { type: "tool-call", toolCallId: "call_1", toolName: "write_file", input },
        ]),
      ],
      undefined,
      "length",
    );

  it("rejects a tool call written as text that was cut off", async () => {
    const model = new CutOffChatModel(
      () =>
        new ChatModelOutput(
          [
            new AssistantMessage(
              '{"name": "write_file", "parameters": {"path": "a.md", "content": "Rev',
            ),
          ],
          undefined,
          "length",
        ),
    );
    const createSpy = vi.spyOn(model, "_create");

    await expect(
      model.create({
        messages: [new UserMessage("Save the report")],
        tools: [writeFile],
        toolChoice: "required",
        maxRetries: 3,
      }),
    ).rejects.toThrow(/output token limit/);
    expect(createSpy).toHaveBeenCalledTimes(1);
  });

  it.each([false, true])(
    "rejects a native tool call that was cut off (stream: %s)",
    async (stream) => {
      const model = new CutOffChatModel(() => toolCall('{"path": "a.md", "content": "Rev'));
      const createSpy = vi.spyOn(model, "_create");

      const error = await model
        .create({
          messages: [new UserMessage("Save the report")],
          tools: [writeFile],
          toolChoice: "required",
          stream,
          maxRetries: 3,
        })
        .catch((e) => e);
      expect(error).toBeInstanceOf(ChatModelError);
      expect(error.message).toMatch(/output token limit/);
      // The same request would be cut off again.
      expect(createSpy).toHaveBeenCalledTimes(1);
    },
  );

  it("keeps a complete tool call even when the reply hit the token limit", async () => {
    const model = new CutOffChatModel(() => toolCall('{"path": "a.md", "content": "done"}'));

    const result = await model.create({
      messages: [new UserMessage("Save the report")],
      tools: [writeFile],
      toolChoice: "required",
    });
    expect(result.getToolCalls().map((call) => call.input)).toEqual([
      { path: "a.md", content: "done" },
    ]);
  });

  it("rejects structured output that was cut off", async () => {
    const model = new CutOffChatModel(
      () =>
        new ChatModelOutput(
          [new AssistantMessage('{"title": "Q3", "summary": "Revenue grew by')],
          undefined,
          "length",
        ),
    );
    const createSpy = vi.spyOn(model, "_create");

    await expect(
      model.createStructure({
        messages: [new UserMessage("Summarize")],
        schema: z.object({ title: z.string(), summary: z.string() }),
        maxRetries: 3,
      }),
    ).rejects.toThrow(/output token limit/);
    expect(createSpy).toHaveBeenCalledTimes(1);
  });
});

describe("ChatModel tool calls without arguments", () => {
  const listFiles = new DynamicTool({
    name: "list_files",
    description: "List the files in the workspace.",
    inputSchema: { type: "object", properties: {} },
    handler: async () => new StringToolOutput("a.txt"),
  });

  class EmptyArgsChatModel extends TestChatModel {
    constructor(
      private readonly args: string,
      private readonly finishReason?: ChatModelOutput["finishReason"],
    ) {
      super();
    }

    async _create(_input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
      return new ChatModelOutput(
        [
          new AssistantMessage([
            { type: "tool-call", toolCallId: "call_1", toolName: "list_files", input: this.args },
          ]),
        ],
        undefined,
        this.finishReason,
      );
    }
  }

  it.each([false, true])(
    "treats empty arguments as an empty object (stream: %s)",
    async (stream) => {
      const model = new EmptyArgsChatModel("");
      const result = await model.create({
        messages: [new UserMessage("What is here?")],
        tools: [listFiles],
        stream,
      });
      expect(result.getToolCalls().map((call) => call.input)).toEqual([{}]);
    },
  );

  it("does not fill in empty arguments when the reply was cut off", async () => {
    const model = new EmptyArgsChatModel("", "length");
    const createSpy = vi.spyOn(model, "_create");

    await expect(
      model.create({
        messages: [new UserMessage("What is here?")],
        tools: [listFiles],
        maxRetries: 3,
      }),
    ).rejects.toThrow(/output token limit/);
    expect(createSpy).toHaveBeenCalledTimes(1);
  });
});
