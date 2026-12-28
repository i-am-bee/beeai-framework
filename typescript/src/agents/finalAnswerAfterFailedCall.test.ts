/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { RequirementAgent } from "@/agents/requirement/agent.js";
import { ConditionalRequirement } from "@/agents/requirement/requirements/conditional.js";
import { ToolCallingAgent } from "@/agents/toolCalling/agent.js";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { AssistantMessage, ToolMessage } from "@/backend/message.js";
import { Emitter } from "@/emitter/emitter.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";
import { DynamicTool, StringToolOutput, ToolError } from "@/tools/base.js";
import { z } from "zod";

class ScriptedModel extends ChatModel {
  modelId = "scripted";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "failedCall"], creator: this });
  requests: ChatModelInput[] = [];

  constructor(private readonly responses: AssistantMessage[]) {
    super();
  }

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }

  async _create(input: ChatModelInput) {
    this.requests.push({ ...input, messages: input.messages.slice() });
    return new ChatModelOutput([this.responses[this.requests.length - 1]]);
  }

  async *_createStream(input: ChatModelInput) {
    yield await this._create(input);
  }
}

type Call = [toolName: string, input: object];
const EMAIL: Call = ["send_email", { to: "ann" }];
const BROKEN_EMAIL: Call = ["send_email", { to: "broken" }];
const ANSWER: Call = ["final_answer", { response: "The email was sent." }];

const message = (calls: Call[], prefix: string) =>
  new AssistantMessage(
    calls.map(([toolName, input], index) => ({
      type: "tool-call" as const,
      toolCallId: `${prefix}-${index}`,
      toolName,
      input,
    })),
  );

async function run(name: string, calls: Call[]) {
  const sent: string[] = [];
  const tool = new DynamicTool({
    name: "send_email",
    description: "Send an email.",
    inputSchema: z.object({ to: z.string() }),
    handler: async ({ to }) => {
      if (to === "broken") {
        throw new ToolError("The mail server is down.");
      }
      sent.push(to);
      return new StringToolOutput("ok");
    },
  });
  const llm = new ScriptedModel([
    message(calls, "first"),
    message([["final_answer", { response: "The email could not be sent." }]], "second"),
  ]);
  const input = { llm, tools: [tool], memory: new UnconstrainedMemory() };
  const agent =
    name === "ToolCallingAgent"
      ? new ToolCallingAgent(input)
      : new RequirementAgent({
          ...input,
          // With a requirement the calls run one by one, without one they run together.
          requirements: name.includes("with a requirement")
            ? [new ConditionalRequirement(tool, { maxInvocations: 5 })]
            : [],
        });
  try {
    const { result } = await agent.run({ prompt: "Send Ann an email." });
    const results = (llm.requests[1]?.messages ?? [])
      .filter((msg): msg is ToolMessage => msg instanceof ToolMessage)
      .flatMap((msg) => msg.getToolResults());
    return { answer: result.text, sent, results };
  } finally {
    agent.destroy();
    llm.destroy();
  }
}

describe.each(["ToolCallingAgent", "RequirementAgent", "RequirementAgent with a requirement"])(
  "Final answer next to other calls: %s",
  (name) => {
    it.each([
      { title: "failed first", calls: [BROKEN_EMAIL, ANSWER] },
      { title: "failed last", calls: [ANSWER, BROKEN_EMAIL] },
      { title: "one of two failed", calls: [EMAIL, BROKEN_EMAIL, ANSWER] },
    ])("refuses the answer when a call failed ($title)", async ({ calls }) => {
      const { answer, results } = await run(name, calls);

      expect(answer).toBe("The email could not be sent.");
      // Every call has a result, because chat APIs reject a call without one.
      expect(results.map((result) => result.toolCallId)).toEqual(
        calls.map((_, index) => `first-${index}`),
      );
      expect(results.find((result) => result.toolName === "final_answer")?.output).toMatchObject({
        value: expect.stringContaining("answer again"),
      });
    });

    it.each([
      { title: "answer last", calls: [EMAIL, ANSWER] },
      { title: "answer first", calls: [ANSWER, EMAIL] },
    ])("keeps the answer when the calls succeeded ($title)", async ({ calls }) => {
      const { answer, sent } = await run(name, calls);

      expect(sent).toEqual(["ann"]);
      expect(answer).toBe("The email was sent.");
    });
  },
);
