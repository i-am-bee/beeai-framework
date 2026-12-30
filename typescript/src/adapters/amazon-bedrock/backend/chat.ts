/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  AmazonBedrockClient,
  AmazonBedrockClientSettings,
} from "@/adapters/amazon-bedrock/backend/client.js";
import { VercelChatModel } from "@/adapters/vercel/backend/chat.js";
import { getEnv } from "@/internals/env.js";
import { AmazonBedrockProvider } from "@ai-sdk/amazon-bedrock";
import { generateText, ModelMessage } from "ai";
import { ChatModelInput, ChatModelParameters, ChatModelToolChoiceSupport } from "@/backend/chat.js";

type AmazonBedrockParameters = Parameters<AmazonBedrockProvider["languageModel"]>;
export type AmazonBedrockChatModelId = NonNullable<AmazonBedrockParameters[0]>;

// Same split as @ai-sdk/amazon-bedrock: OpenAI models on Bedrock other than gpt-oss (GPT-5.x, GPT-6)
// reject the `temperature` field on Converse.
const OPENAI_WITHOUT_TEMPERATURE = /^(?:[^.]+\.)?openai\.(?!gpt-oss-)/;
// Claude Opus 4.7+, Sonnet 5+, Haiku 5+, Fable and Mythos reject any `temperature` other than 1.
// Same set as `_CLAUDE_WITHOUT_SAMPLING_PARAMS` in the Python package.
const CLAUDE_WITHOUT_TEMPERATURE =
  /claude-(?:fable|mythos|opus-4-[7-9]|(?:opus|sonnet|haiku)-(?:[5-9]|\d\d))/;
// Claude models that answer a forced tool choice (`any` / `tool`) with a 400. Unlike the Anthropic provider,
// @ai-sdk/amazon-bedrock still sends it to them, so ask for the tool call through the response format instead.
// Same set as `_CLAUDE_WITHOUT_FORCED_TOOL_CHOICE` in the Python package; matched anywhere in the ID because
// Bedrock IDs carry a region / vendor prefix (`us.anthropic.claude-sonnet-5-5-...`). The lookahead keeps the date
// of a snapshot such as `claude-fable-5-20261101` from being read as a minor version.
const CLAUDE_WITHOUT_FORCED_TOOL_CHOICE =
  /claude-(?:(?:opus|sonnet)-5-[56]|(?:fable|mythos)-5-[12])(?!\d)/;
// The ones that older releases of @ai-sdk/amazon-bedrock take for their predecessor (`claude-opus-5`, ...). By default
// those releases send the response format as a forced `json` tool, so the native structured output is requested.
const CLAUDE_WITH_EXPLICIT_OUTPUT_FORMAT =
  /claude-(?:(?:opus|sonnet)-5-6|(?:fable|mythos)-5-2)(?!\d)/;

export class AmazonBedrockChatModel extends VercelChatModel {
  public readonly toolChoiceSupport: ChatModelToolChoiceSupport[] = this.rejectsForcedToolChoice
    ? ["none", "auto"]
    : ["required", "none", "single", "auto"];

  constructor(
    modelId: AmazonBedrockChatModelId = getEnv("AWS_CHAT_MODEL", "meta.llama3-70b-instruct-v1:0"),
    parameters: ChatModelParameters = {},
    client?: AmazonBedrockClient | AmazonBedrockClientSettings,
  ) {
    const model = AmazonBedrockClient.ensure(client).instance.languageModel(modelId);
    super(model);
    Object.assign(this.parameters, parameters ?? {});
  }

  protected get rejectsForcedToolChoice(): boolean {
    return CLAUDE_WITHOUT_FORCED_TOOL_CHOICE.test(this.modelId.toLowerCase());
  }

  protected async transformInput(
    input: ChatModelInput,
  ): Promise<Parameters<typeof generateText<Record<string, any>>>[0]> {
    let transformed = await super.transformInput(input);
    // Drop the framework's default `temperature: 0`; a temperature set by the user is still sent.
    const rejectsTemperature =
      OPENAI_WITHOUT_TEMPERATURE.test(this.modelId) ||
      CLAUDE_WITHOUT_TEMPERATURE.test(this.modelId);
    if (rejectsTemperature) {
      transformed = { temperature: undefined, ...transformed };
    }
    // The tool call is requested through the response format, so don't offer the tools as well:
    // the model could call one directly, and the structured output would then be empty.
    if (this.rejectsForcedToolChoice && input.responseFormat) {
      // The Bedrock SDK drops native tool history when no tools are configured.
      // Replay it as text so the structured response can still use earlier results.
      if (transformed.messages) {
        transformed.messages = transformed.messages.map((message): ModelMessage => {
          if (message.role === "assistant" && Array.isArray(message.content)) {
            return {
              ...message,
              content: message.content.map((part) =>
                part.type === "tool-call" ? { type: "text", text: JSON.stringify(part) } : part,
              ),
            };
          }
          if (message.role === "tool") {
            return {
              ...message,
              role: "user",
              content: message.content
                .filter((part) => part.type === "tool-result")
                .map((part) => ({ type: "text", text: JSON.stringify(part) })),
            };
          }
          return message;
        });
      }
      transformed = { ...transformed, tools: undefined, toolChoice: undefined };
      if (CLAUDE_WITH_EXPLICIT_OUTPUT_FORMAT.test(this.modelId.toLowerCase())) {
        transformed.providerOptions = {
          ...transformed.providerOptions,
          bedrock: {
            ...transformed.providerOptions?.bedrock,
            structuredOutputMode: "outputFormat",
          },
        };
      }
    }
    return transformed;
  }

  static {
    this.register();
  }
}

// `ChatModel.fromName()` looks up `BedrockChatModel`, like it finds `BedrockEmbeddingModel`.
export { AmazonBedrockChatModel as BedrockChatModel };
