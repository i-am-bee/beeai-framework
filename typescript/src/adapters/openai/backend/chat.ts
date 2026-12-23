/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { OpenAIProvider } from "@ai-sdk/openai";
import { OpenAIClient, OpenAIClientSettings } from "@/adapters/openai/backend/client.js";
import { VercelChatModel } from "@/adapters/vercel/backend/chat.js";
import { getEnv } from "@/internals/env.js";
import { ChatModelInput, ChatModelParameters } from "@/backend/chat.js";
import type { generateText } from "ai";

type OpenAIParameters = Parameters<OpenAIProvider["chat"]>;
export type OpenAIChatModelId = NonNullable<OpenAIParameters[0]>;

// On these reasoning models Chat Completions rejects function tools unless reasoning is off
// (the same models LiteLLM moves to the Responses API in Python).
function rejectsToolsWithReasoning(modelId: string): boolean {
  const match = /^gpt-(\d+)(?:\.(\d+))?(?:-(.+))?$/.exec(modelId);
  if (!match || match[3]?.startsWith("chat")) {
    return false;
  }
  const major = Number(match[1]);
  const minor = Number(match[2] ?? 0);
  return major > 5 || (major === 5 && minor >= 4);
}

export class OpenAIChatModel extends VercelChatModel {
  constructor(
    modelId: OpenAIChatModelId = getEnv("OPENAI_CHAT_MODEL", "gpt-6-luna"),
    parameters: ChatModelParameters = {},
    client?: OpenAIClient | OpenAIClientSettings,
  ) {
    const model = OpenAIClient.ensure(client).instance.chat(modelId);
    super(model);
    Object.assign(this.parameters, parameters ?? {});
  }

  protected async transformInput(
    input: ChatModelInput,
  ): Promise<Parameters<typeof generateText<Record<string, any>>>[0]> {
    const transformed = await super.transformInput(input);
    const openaiOptions = transformed.providerOptions?.openai ?? {};
    // Keep tools working by default; set reasoningEffort explicitly to reason with tools.
    if (
      Object.keys(transformed.tools ?? {}).length > 0 &&
      openaiOptions.reasoningEffort === undefined &&
      rejectsToolsWithReasoning(this.modelId)
    ) {
      return {
        ...transformed,
        providerOptions: {
          ...transformed.providerOptions,
          openai: { ...openaiOptions, reasoningEffort: "none" },
        },
      };
    }
    return transformed;
  }

  static {
    this.register();
  }
}
