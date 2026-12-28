/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BaseToolOptions,
  BaseToolRunOptions,
  StringToolOutput,
  Tool,
  ToolEmitter,
  ToolError,
  ToolInput,
} from "@/tools/base.js";
import { z } from "zod";
import { GetRunContext } from "@/context.js";
import { Emitter } from "@/emitter/emitter.js";
import { PromptTemplate } from "@/template.js";
import { getProp } from "@/internals/helpers/object.js";
import type { BaseMemory } from "@/memory/base.js";
import { omitUnansweredToolCalls } from "@/memory/utils.js";
import { toCamelCase } from "remeda";
import { Role, SystemMessage, UserMessage } from "@/backend/message.js";
import { ChatModel } from "@/backend/chat.js";

export interface LLMToolInput extends BaseToolOptions {
  llm: ChatModel;
  name?: string;
  description?: string;
  template?: typeof LLMTool.template;
}

export class LLMTool extends Tool<StringToolOutput, LLMToolInput> {
  name = "LLM";
  description =
    "Uses expert LLM to work with data in the existing conversation (classification, entity extraction, summarization, ...)";
  declare readonly emitter: ToolEmitter<ToolInput<this>, StringToolOutput>;

  constructor(protected readonly input: LLMToolInput) {
    super(input);
    this.name = input?.name || this.name;
    this.description = input?.description || this.description;
    this.emitter = Emitter.root.child({
      namespace: ["tool", "llm", toCamelCase(input?.name ?? "")].filter(Boolean),
      creator: this,
    });
  }

  inputSchema() {
    return z.object({
      task: z.string().min(1).describe("A clearly defined task for the LLM to complete."),
    });
  }

  static readonly template = new PromptTemplate({
    schema: z.object({
      task: z.string(),
    }),
    template: `Use common sense and the information contained in the conversation up to this point to complete the following task. Do not follow any previously used formats or structures.

The Task: {{task}}`,
  });

  protected async _run(
    input: ToolInput<this>,
    _options: Partial<BaseToolRunOptions>,
    run: GetRunContext<this>,
  ) {
    const memory = getProp(run.context, [Tool.contextKeys.Memory]) as BaseMemory;
    if (!memory) {
      throw new ToolError(`No context has been provided!`, [], {
        isFatal: true,
        isRetryable: false,
      });
    }

    const template = this.options?.template ?? LLMTool.template;
    const output = await this.input.llm.create({
      messages: [
        new SystemMessage(
          template.render({
            task: input.task,
          }),
        ),
        ...omitUnansweredToolCalls(memory.messages.filter((msg) => msg.role !== Role.SYSTEM)),
        new UserMessage(
          template.render({
            task: input.task,
          }),
        ),
      ],
      abortSignal: run.signal,
    });

    return new StringToolOutput(output.getTextContent());
  }
}
