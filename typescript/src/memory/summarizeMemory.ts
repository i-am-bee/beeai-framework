/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { AssistantMessage, Message, SystemMessage, ToolMessage } from "@/backend/message.js";
import { BaseMemory } from "@/memory/base.js";
import { PromptTemplate } from "@/template.js";
import { z } from "zod";
import { ChatModel } from "@/backend/chat.js";

// `message.text` only joins text parts, so tool calls and tool results (how agents store tool use and their
// final answer) would reach the summarizer as blank lines.
function formatMessage(message: Message): string {
  const parts = message.text ? [message.text] : [];
  if (message instanceof AssistantMessage) {
    parts.push(
      ...message
        .getToolCalls()
        .map((call) => `[called ${call.toolName}(${JSON.stringify(call.input) ?? ""})]`),
    );
  } else if (message instanceof ToolMessage) {
    parts.push(
      ...message
        .getToolResults()
        .map((result) => `[${result.toolName} returned: ${JSON.stringify(result.output) ?? ""}]`),
    );
  }
  return `${message.role}: ${parts.join(" ")}`;
}

export interface SummarizeMemoryInput {
  llm: ChatModel;
  template?: typeof SummarizeMemoryTemplate;
}

export const SummarizeMemoryTemplate = new PromptTemplate({
  schema: z.object({
    summary: z.string(),
  }),
  template: `Progressively summarize the lines of conversation provided, adding onto the previous summary returning a new summary.

Current summary:
{{summary}}`,
});

export class SummarizeMemory extends BaseMemory {
  // Pending writes belong to this instance, never to a saved snapshot.
  private generation = Symbol();
  private revision = 0;
  protected summary = "";
  protected template;
  protected llm;

  constructor(config: SummarizeMemoryInput) {
    super();
    this.template = config.template ?? SummarizeMemoryTemplate;
    this.llm = config.llm;
  }

  static {
    this.register();
  }

  get messages(): Message[] {
    const currentSummary = this.summary;
    if (!currentSummary) {
      return [];
    }

    return [new AssistantMessage(currentSummary)];
  }

  // eslint-disable-next-line unused-imports/no-unused-vars
  async delete(message: Message) {
    return false;
  }

  async add(message: Message, _index?: number) {
    const generation = this.generation;
    while (generation === this.generation) {
      const revision = this.revision;
      const response = await this.llm.create({
        messages: [
          new SystemMessage(
            this.template.render({
              summary: this.summary,
            }),
          ),
          new AssistantMessage(`New lines of conversation:
${formatMessage(message)}

New summary:
`),
        ],
      });
      if (generation !== this.generation) {
        return;
      }
      if (revision !== this.revision) {
        // Another write finished while the model was running. Retry on its summary.
        continue;
      }
      this.summary = response.getTextContent();
      this.revision++;
      return;
    }
  }

  override async addMany(messages: Iterable<Message> | AsyncIterable<Message>, start?: number) {
    const generation = this.generation;
    let index = start;
    for await (const message of messages) {
      // Both fetching the next message and summarizing it can outlive a reset.
      if (generation !== this.generation) {
        return;
      }
      await this.add(message, index);
      if (generation !== this.generation) {
        return;
      }
      if (index !== undefined) {
        index++;
      }
    }
  }

  protected override checkpoint() {
    // Adding the summary again would call the model, which may be what failed.
    const summary = this.summary;
    return () => {
      this.summary = summary;
      this.revision++;
    };
  }

  reset() {
    this.generation = Symbol();
    this.summary = "";
  }

  createSnapshot() {
    return {
      summary: this.summary,
      template: this.template,
      llm: this.llm,
    };
  }

  loadSnapshot(state: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, state);
    this.generation = Symbol();
  }
}
