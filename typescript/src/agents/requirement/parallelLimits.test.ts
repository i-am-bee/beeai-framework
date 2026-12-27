/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { RequirementAgent } from "./agent.js";
import { ConditionalRequirement } from "./requirements/conditional.js";
import { Requirement } from "./requirements/requirement.js";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { AssistantMessage, ToolMessage } from "@/backend/message.js";
import { Emitter } from "@/emitter/emitter.js";
import { AnyTool, DynamicTool, StringToolOutput, Tool, ToolError } from "@/tools/base.js";

class ScriptedModel extends ChatModel {
  modelId = "scripted";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "parallelLimits"], creator: this });
  protected index = 0;

  constructor(private readonly responses: AssistantMessage[]) {
    super();
  }

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }

  async _create(_input: ChatModelInput) {
    const response = this.responses[this.index++];
    if (!response) {
      throw new Error("Unexpected model request");
    }
    return new ChatModelOutput([response]);
  }

  async *_createStream(input: ChatModelInput) {
    yield await this._create(input);
  }
}

const call = (toolName: string, toolCallId: string, input: object = {}) => ({
  type: "tool-call" as const,
  toolName,
  toolCallId,
  input,
});

const notes = (...names: string[]) =>
  new AssistantMessage(names.map((name) => call("write_note", `call_${name}`, { name })));

const answer = () =>
  new AssistantMessage(call("final_answer", "call_answer", { response: "Done." }));

describe("RequirementAgent tool calls from the same message", () => {
  const events: string[] = [];
  const written = () =>
    events.filter((event) => event.startsWith("end:")).map((event) => event.slice(4));

  const writeNote = new DynamicTool({
    name: "write_note",
    description: "Write a note.",
    inputSchema: {
      type: "object",
      properties: { name: { type: "string" } },
      required: ["name"],
    },
    handler: async ({ name }: { name: string }) => {
      events.push(`start:${name}`);
      await new Promise((resolve) => setTimeout(resolve, 5));
      if (name.startsWith("bad")) {
        throw new ToolError(`Cannot write ${name}.`);
      }
      events.push(`end:${name}`);
      return new StringToolOutput("ok");
    },
  });

  const think = new DynamicTool({
    name: "think",
    description: "Think before acting.",
    inputSchema: { type: "object", properties: {} },
    handler: async () => new StringToolOutput("ok"),
  });

  const run = async (
    responses: AssistantMessage[],
    requirements: Requirement[],
    tools: AnyTool[] = [writeNote],
  ) => {
    const llm = new ScriptedModel(responses);
    const agent = new RequirementAgent({ llm, tools, requirements });
    try {
      const { result, memory } = await agent.run({ prompt: "Write the notes." });
      expect(result.text).toBe("Done.");
      return memory.messages
        .filter((msg): msg is ToolMessage => msg instanceof ToolMessage)
        .flatMap((msg) => msg.getToolResults())
        .filter((entry) => entry.toolName === writeNote.name);
    } finally {
      agent.destroy();
      llm.destroy();
    }
  };

  beforeEach(() => {
    events.length = 0;
  });

  it("counts them against maxInvocations", async () => {
    const results = await run(
      [notes("a1", "a2", "a3"), answer()],
      [new ConditionalRequirement(writeNote, { maxInvocations: 1 })],
    );

    expect(written()).toEqual(["a1"]);
    // Refused calls still get a result, so the exchange stays valid for the model.
    expect(results.map((entry) => entry.toolCallId)).toEqual(["call_a1", "call_a2", "call_a3"]);
    expect(results[0].output).toEqual({ type: "text", value: "ok" });
    for (const refused of results.slice(1)) {
      expect(refused.output).toEqual({
        type: "text",
        value: expect.stringContaining("Tool 'write_note' does not exist!"),
      });
    }
  });

  it("runs them up to the limit", async () => {
    await run(
      [notes("a1", "a2", "a3"), answer()],
      [new ConditionalRequirement(writeNote, { maxInvocations: 2 })],
    );

    expect(written()).toEqual(["a1", "a2"]);
  });

  it("does not count a failed call", async () => {
    await run(
      [notes("bad1", "a2", "a3"), answer()],
      [new ConditionalRequirement(writeNote, { maxInvocations: 1 })],
    );

    expect(written()).toEqual(["a2"]);
  });

  it("does not refuse the rest of the message when a call forces another tool", async () => {
    await run(
      [
        new AssistantMessage(call("think", "call_think_1")),
        notes("a1", "a2"),
        new AssistantMessage(call("think", "call_think_2")),
        answer(),
      ],
      [
        new ConditionalRequirement(think, {
          forceAtStep: 1,
          forceAfter: Tool,
          consecutiveAllowed: false,
        }),
      ],
      [think, writeNote],
    );

    expect(written()).toEqual(["a1", "a2"]);
  });

  it("keeps running them concurrently without requirements", async () => {
    await run([notes("a1", "a2"), answer()], []);

    expect(events.slice(0, 2)).toEqual(["start:a1", "start:a2"]);
    expect(written()).toEqual(["a1", "a2"]);
  });
});
