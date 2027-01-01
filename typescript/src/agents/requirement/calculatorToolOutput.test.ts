/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { RequirementAgent } from "./agent.js";
import { ReActAgent } from "@/agents/react/agent.js";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { AssistantMessage, Message, ToolMessage } from "@/backend/message.js";
import { GetRunContext } from "@/context.js";
import { Emitter } from "@/emitter/emitter.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";
import { CalculatorTool } from "@/tools/calculator.js";

class RecordingModel extends ChatModel {
  modelId = "scripted";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "scripted"], creator: this });
  requests: ChatModelInput[] = [];

  constructor(
    private readonly react: boolean,
    private readonly expression: string,
  ) {
    super();
  }

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }

  async _create(input: ChatModelInput, _ctx: GetRunContext<typeof this>) {
    this.requests.push({ ...input, messages: input.messages.slice() });
    const first = this.requests.length === 1;
    return new ChatModelOutput([
      new AssistantMessage(
        this.react
          ? first
            ? `Thought: Calculate.\nFunction Name: Calculator\nFunction Input: ${JSON.stringify({ expression: this.expression })}`
            : "Thought: Finished.\nFinal Answer: done"
          : [
              {
                type: "tool-call",
                toolName: first ? "Calculator" : "final_answer",
                toolCallId: first ? "calc" : "answer",
                input: first ? { expression: this.expression } : { response: "done" },
              },
            ],
      ),
    ]);
  }

  async *_createStream(input: ChatModelInput, ctx: GetRunContext<typeof this>) {
    yield await this._create(input, ctx);
  }
}

function requirementResult(messages: readonly Message[]) {
  return messages
    .filter((message): message is ToolMessage => message instanceof ToolMessage)
    .flatMap((message) => message.getToolResults())
    .find((result) => result.toolName === "Calculator")?.output;
}

describe.each([false, true])("Calculator results (ReAct: %s)", (react) => {
  test.each([
    { expression: "5 - 5", text: "0" },
    { expression: "2 > 3", text: "false" },
    { expression: "2 + 3", text: "5" },
    { expression: "2 < 3", text: "true" },
  ])(
    "passes $expression as $text to the next model request and history",
    async ({ expression, text }) => {
      const model = new RecordingModel(react, expression);
      const tool = new CalculatorTool();
      const agent = react
        ? new ReActAgent({
            llm: model,
            tools: [tool],
            memory: new UnconstrainedMemory(),
            stream: false,
          })
        : new RequirementAgent({
            llm: model,
            tools: [tool],
            saveIntermediateSteps: true,
            finalAnswerAsTool: false,
          });
      try {
        const output = await agent.run({ prompt: "Calculate." });
        expect(output.result.text).toBe("done");
        expect(model.requests).toHaveLength(2);
        if (react) {
          expect(
            model.requests[1].messages.some((msg) => msg.text.includes(`Function Output: ${text}`)),
          ).toBe(true);
          expect(
            model.requests[1].messages.some((msg) =>
              msg.text.includes("Function Output: No results were found"),
            ),
          ).toBe(false);
          expect("iterations" in output && output.iterations[0].state.tool_output).toBe(text);
          expect(
            output.memory.messages.some((msg) => msg.text.includes(`Function Output: ${text}`)),
          ).toBe(true);
        } else {
          const expected = { type: "text", value: text };
          expect(requirementResult(model.requests[1].messages)).toEqual(expected);
          expect(requirementResult(agent.memory.messages)).toEqual(expected);
        }
      } finally {
        agent.destroy();
        model.destroy();
        tool.emitter.destroy();
      }
    },
  );
});
