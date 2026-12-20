/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { OpenAIProvider } from "@ai-sdk/openai";
import { OpenAIClient, OpenAIClientSettings } from "@/adapters/openai/backend/client.js";
import { VercelChatModel } from "@/adapters/vercel/backend/chat.js";
import { getEnv } from "@/internals/env.js";
import { ChatModelInput, ChatModelParameters } from "@/backend/chat.js";
import { generateText } from "ai";

type OpenAIParameters = Parameters<OpenAIProvider["chat"]>;
export type OpenAIChatModelId = NonNullable<OpenAIParameters[0]>;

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
    const openai = transformed.providerOptions?.openai;
    if (this.modelId === "gpt-6-luna" && transformed.stopSequences !== undefined) {
      this.logger.warn("gpt-6-luna does not support stop sequences; ignoring them.");
      delete transformed.stopSequences;
    }
    if (
      this.modelId === "gpt-6-luna" &&
      transformed.tools &&
      Object.keys(transformed.tools).length > 0 &&
      openai?.reasoningEffort === undefined
    ) {
      // Chat Completions supports tools for gpt-6-luna only with reasoning disabled.
      return {
        ...transformed,
        providerOptions: {
          ...transformed.providerOptions,
          openai: { ...openai, reasoningEffort: "none" },
        },
      };
    }
    return transformed;
  }

  static {
    this.register();
  }
}
