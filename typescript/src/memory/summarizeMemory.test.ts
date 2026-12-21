/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { SummarizeMemory } from "@/memory/summarizeMemory.js";
import { AssistantMessage, Message, ToolMessage, UserMessage } from "@/backend/message.js";
import { ChatModel } from "@/backend/chat.js";
import { Task } from "promise-based-task";

function createSummarizer() {
  const prompts: string[] = [];
  const llm = {
    create: vi.fn(async ({ messages }: { messages: Message[] }) => {
      prompts.push(messages.map((msg) => msg.text).join("\n"));
      return { getTextContent: () => "SUMMARY" };
    }),
  } as unknown as ChatModel;
  return { llm, prompts };
}

describe("Summarize Memory", () => {
  it("keeps both messages when add calls overlap", async () => {
    const started = new Task<void>();
    const release = new Task<void>();
    const prompts: string[] = [];
    const llm = {
      create: vi.fn(async ({ messages }: { messages: Message[] }) => {
        const prompt = messages.map((msg) => msg.text).join("\n");
        prompts.push(prompt);
        if (prompt.includes("user: slow") && !prompt.includes("user: fast")) {
          started.resolve();
          await release;
        }
        return { getTextContent: () => prompt };
      }),
    } as unknown as ChatModel;
    const memory = new SummarizeMemory({ llm });

    const slow = memory.add(new UserMessage("slow"));
    const fast = memory.add(new UserMessage("fast"));
    await started;
    await fast;
    release.resolve();
    await Promise.all([slow, fast]);

    expect(memory.messages[0].text).toContain("user: slow");
    expect(memory.messages[0].text).toContain("user: fast");
    expect(prompts).toHaveLength(3);
  });

  it("discards a pending write even when reset leaves the summary unchanged", async () => {
    const { llm, prompts } = createSummarizer();
    const memory = new SummarizeMemory({ llm });

    const pending = memory.add(new UserMessage("old"));
    memory.reset();
    await pending;

    expect(memory.messages).toEqual([]);
    await memory.add(new UserMessage("new"));
    expect(prompts[1]).not.toContain("SUMMARY");
  });

  it.each(["reset", "loadSnapshot"])("stops an in-flight batch on %s", async (operation) => {
    const started = new Task<void>();
    const release = new Task<void>();
    const create = vi.fn(async () => ({ getTextContent: (): string => "current" }));
    create.mockImplementationOnce(async () => {
      started.resolve();
      await release;
      return { getTextContent: () => "stale" };
    });
    const llm = { create } as unknown as ChatModel;
    const memory = new SummarizeMemory({ llm });
    const next = vi.fn(() => new UserMessage("second"));
    function* messages() {
      yield new UserMessage("first");
      yield next();
    }
    const batch = memory.addMany(messages());
    await started;

    if (operation === "reset") {
      memory.reset();
      await memory.add(new UserMessage("new"));
    } else {
      const other = new SummarizeMemory({ llm });
      await other.add(new UserMessage("new"));
      memory.loadSnapshot(other.createSnapshot());
    }
    release.resolve();
    await batch;

    expect(memory.messages[0].text).toBe("current");
    expect(next).not.toHaveBeenCalled();
    expect(create).toHaveBeenCalledTimes(2);
  });

  it("ignores a message yielded after a reset during iteration", async () => {
    const { llm, prompts } = createSummarizer();
    const memory = new SummarizeMemory({ llm });
    async function* messages() {
      yield new UserMessage("first");
      memory.reset();
      yield new UserMessage("stale");
    }

    await memory.addMany(messages());

    expect(prompts).toHaveLength(1);
    expect(memory.messages).toEqual([]);
  });

  it("uses each summary for the next message in an uninterrupted batch", async () => {
    const { llm, prompts } = createSummarizer();
    const memory = new SummarizeMemory({ llm });

    await memory.addMany([new UserMessage("first"), new UserMessage("second")]);

    expect(prompts).toHaveLength(2);
    expect(prompts[1]).toContain("SUMMARY");
    expect(prompts[1]).toContain("user: second");
  });

  it("Includes tool calls and tool results in the summary prompt", async () => {
    const { llm, prompts } = createSummarizer();
    const memory = new SummarizeMemory({ llm });

    await memory.add(new UserMessage("What's the weather in Prague?"));
    await memory.add(
      new AssistantMessage({
        type: "tool-call",
        toolCallId: "c1",
        toolName: "weather",
        input: { city: "Prague" },
      }),
    );
    await memory.add(
      new ToolMessage({
        type: "tool-result",
        toolCallId: "c1",
        toolName: "weather",
        output: { type: "text", value: "18C and raining" },
      }),
    );

    expect(prompts[1]).toContain('weather({"city":"Prague"})');
    expect(prompts[2]).toContain("18C and raining");
    expect(memory.messages[0].text).toBe("SUMMARY");
  });

  it("Keeps plain text messages unchanged", async () => {
    const { llm, prompts } = createSummarizer();
    const memory = new SummarizeMemory({ llm });

    await memory.add(new UserMessage("hello"));

    expect(prompts[0]).toContain("user: hello\n");
  });

  it("Keeps the summary when cloned", async () => {
    const { llm } = createSummarizer();
    const memory = new SummarizeMemory({ llm });
    await memory.add(new UserMessage("hello"));

    const cloned = await memory.clone();
    expect(cloned.messages[0].text).toBe("SUMMARY");
  });
});
