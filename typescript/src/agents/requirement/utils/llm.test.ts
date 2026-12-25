/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */
import { RequirementsReasoner } from "./llm.js";
import { FinalAnswerTool } from "./tool.js";
import { Requirement, Rule } from "../requirements/requirement.js";
import { RequirementAgentRunState } from "../types.js";
import { Emitter } from "@/emitter/emitter.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";
import { StringToolOutput, Tool, ToolEvents } from "@/tools/base.js";
import { z } from "zod";

class DummyTool extends Tool {
  description = "Dummy tool used for tests.";
  emitter: Emitter<ToolEvents>;
  constructor(public name: string) {
    super();
    this.emitter = Emitter.root.child<ToolEvents>({ namespace: ["tool", name], creator: this });
  }
  inputSchema() {
    return z.object({});
  }
  async _run() {
    return new StringToolOutput(this.name);
  }
}

class StaticRequirement extends Requirement {
  constructor(
    name: string,
    priority: number,
    private rule: Rule,
  ) {
    super(name);
    this.priority = priority;
  }
  async _run(): Promise<Rule[]> {
    return [this.rule];
  }
}

function rule(target: string, overrides: Partial<Rule> = {}): Rule {
  return { target, allowed: true, preventStop: false, forced: false, hidden: false, ...overrides };
}

async function forcedToolChoice(requirements: Requirement[]) {
  const alpha = new DummyTool("alpha_tool");
  const beta = new DummyTool("beta_tool");
  const state: RequirementAgentRunState = {
    answer: null,
    result: null,
    memory: new UnconstrainedMemory(),
    iteration: 0,
    steps: [],
    usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 },
  };
  const context = {
    emitter: Emitter.root.child({ namespace: ["test", "forcedPriority"], creator: {} }),
  } as any;
  const reasoner = new RequirementsReasoner(
    [alpha, beta],
    new FinalAnswerTool(null, state),
    context,
  );

  await reasoner.update(requirements);
  const request = await reasoner.createRequest(state, false);
  return { alpha, beta, toolChoice: request.toolChoice };
}

describe("RequirementsReasoner forced priority", () => {
  it("ignores non-forced rules when comparing forced tools", async () => {
    const { beta, toolChoice } = await forcedToolChoice([
      new StaticRequirement("allowAlphaHigh", 100, rule("alpha_tool")),
      new StaticRequirement("forceAlphaLow", 10, rule("alpha_tool", { forced: true })),
      new StaticRequirement("forceBeta", 50, rule("beta_tool", { forced: true })),
    ]);

    expect(toolChoice).toBe(beta);
  });

  it("compares all-negative forced priorities without a 0 floor", async () => {
    // The priority setter rejects values <= 0, so set the backing field
    // directly to exercise the reasoner's comparison in isolation.
    const alphaRequirement = new StaticRequirement(
      "forceAlphaNegative",
      10,
      rule("alpha_tool", { forced: true }),
    );
    (alphaRequirement as unknown as { _priority: number })._priority = -10;
    const betaRequirement = new StaticRequirement(
      "forceBetaNegative",
      5,
      rule("beta_tool", { forced: true }),
    );
    (betaRequirement as unknown as { _priority: number })._priority = -5;

    const { beta, toolChoice } = await forcedToolChoice([alphaRequirement, betaRequirement]);

    expect(toolChoice).toBe(beta);
  });
});
