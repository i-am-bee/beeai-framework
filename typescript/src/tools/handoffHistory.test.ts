/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { RequirementAgent } from "@/agents/requirement/agent.js";
import { ToolCallingAgent } from "@/agents/toolCalling/agent.js";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { AssistantMessage, Message, ToolMessage } from "@/backend/message.js";
import { Emitter } from "@/emitter/emitter.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";
import { AnyTool, DynamicTool, StringToolOutput } from "@/tools/base.js";
import { HandoffTool } from "@/tools/handoff.js";
import { LLMTool } from "@/tools/llm.js";
import { z } from "zod";

class ScriptedModel extends ChatModel {
  modelId = "scripted";
  providerId = "test";
  emitter = Emitter.root.child({ namespace: ["model", "handoffHistory"], creator: this });
  requests: Message[][] = [];

  constructor(private readonly responses: AssistantMessage[]) {
    super();
  }

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, snapshot);
  }

  // The expert is cloned for every handoff; sharing the model keeps its script and its requests.
  async clone(): Promise<any> {
    return this;
  }

  async _create(input: ChatModelInput) {
    this.requests.push(input.messages.slice());
    return new ChatModelOutput([this.responses[this.requests.length - 1]]);
  }

  async *_createStream(input: ChatModelInput) {
    yield await this._create(input);
  }
}

let nextId = 0;
const reply = (...calls: [toolName: string, input: object][]) =>
  new AssistantMessage(
    calls.map(([toolName, input]) => ({
      type: "tool-call" as const,
      toolCallId: `call-${nextId++}`,
      toolName,
      input,
    })),
  );
const answer = (response: string) => reply(["final_answer", { response }]);
const lookup = ["lookup", {}] as [string, object];
const handoff = ["expert", { task: "Explain the result." }] as [string, object];

const agents = { RequirementAgent, ToolCallingAgent };
type AgentName = keyof typeof agents;

function createLead(name: AgentName, responses: AssistantMessage[], expert: AnyTool) {
  const lookupTool = new DynamicTool({
    name: "lookup",
    description: "Look up an order.",
    inputSchema: z.object({}),
    handler: async () => new StringToolOutput("Order 42 is late."),
  });
  return new agents[name]({
    llm: new ScriptedModel(responses),
    tools: [lookupTool, expert],
    memory: new UnconstrainedMemory(),
  });
}

function createExpert(replies: number) {
  const llm = new ScriptedModel(Array.from({ length: replies }, () => answer("Expert answer")));
  const agent = new RequirementAgent({ llm, tools: [], memory: new UnconstrainedMemory() });
  return { llm, tool: new HandoffTool(agent, { name: "expert", description: "An expert." }) };
}

const texts = (messages: Message[]) =>
  messages.flatMap((msg) =>
    msg instanceof ToolMessage
      ? msg.getToolResults().map((result) => JSON.stringify(result.output))
      : [msg.text],
  );

function expectEveryCallToHaveAResult(messages: Message[]) {
  const calls = messages.flatMap((msg) =>
    msg instanceof AssistantMessage ? msg.getToolCalls().map((call) => call.toolCallId) : [],
  );
  const results = messages.flatMap((msg) =>
    msg instanceof ToolMessage ? msg.getToolResults().map((result) => result.toolCallId) : [],
  );
  expect(results).toEqual(calls);
}

describe.each(["RequirementAgent", "ToolCallingAgent"] as const)(
  "Conversation passed on by a tool of %s",
  (name) => {
    it("includes the question and the tool results so far", async () => {
      const expert = createExpert(1);
      const lead = createLead(name, [reply(lookup), reply(handoff), answer("Done")], expert.tool);

      await lead.run({ prompt: "Why is my order late?" });

      const [request] = expert.llm.requests;
      expect(texts(request).join("\n")).toContain("Why is my order late?");
      expect(texts(request).join("\n")).toContain("Order 42 is late.");
      expectEveryCallToHaveAResult(request);
    });

    it("includes the previous answer and the new question on the next turn", async () => {
      const expert = createExpert(1);
      const lead = createLead(
        name,
        [answer("Hello Ann"), reply(handoff), answer("Done")],
        expert.tool,
      );

      await lead.run({ prompt: "My name is Ann." });
      await lead.run({ prompt: "Why is my order late?" });

      const [request] = expert.llm.requests;
      expect(texts(request).join("\n")).toContain("Why is my order late?");
      expect(request.some((msg) => msg instanceof AssistantMessage)).toBe(true);
      expectEveryCallToHaveAResult(request);
    });

    it("leaves out the calls of the same message that have no result yet", async () => {
      const expert = createExpert(1);
      const lead = createLead(name, [reply(lookup, handoff), answer("Done")], expert.tool);

      await lead.run({ prompt: "Why is my order late?" });

      expectEveryCallToHaveAResult(expert.llm.requests[0]);
    });

    it("is complete for LLMTool as well", async () => {
      const llm = new ScriptedModel([new AssistantMessage("Expert answer")]);
      const tool = new LLMTool({ llm, name: "expert" });
      const lead = createLead(name, [reply(lookup), reply(handoff), answer("Done")], tool);

      await lead.run({ prompt: "Why is my order late?" });

      expect(texts(llm.requests[0]).join("\n")).toContain("Why is my order late?");
      expect(texts(llm.requests[0]).join("\n")).toContain("Order 42 is late.");
      expectEveryCallToHaveAResult(llm.requests[0]);
    });
  },
);
