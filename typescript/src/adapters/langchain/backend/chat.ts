/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  ChatModel,
  ChatModelEmitter,
  ChatModelFinishReason,
  ChatModelInput,
  ChatModelObjectInput,
  ChatModelObjectOutput,
  ChatModelOutput,
  ChatModelParameters,
} from "@/backend/chat.js";
import { Tool } from "@/tools/base.js";
import { RunContext } from "@/context.js";
import { Emitter } from "@/emitter/emitter.js";
import {
  BaseChatModel,
  BaseChatModelCallOptions,
} from "@langchain/core/language_models/chat_models";
import { AIMessageChunk } from "@langchain/core/messages";
import { toBeeAIMessages, toLCMessages } from "./utils.js";

const FINISH_REASONS: Record<string, ChatModelFinishReason> = {
  stop: "stop",
  end_turn: "stop",
  stop_sequence: "stop",
  length: "length",
  max_tokens: "length",
  model_context_window_exceeded: "length",
  tool_calls: "tool-calls",
  function_call: "tool-calls",
  tool_use: "tool-calls",
  content_filter: "content-filter",
  content_filtered: "content-filter",
  guardrail_intervened: "content-filter",
  refusal: "content-filter",
  safety: "content-filter",
  error: "error",
};

function toFinishReason(metadata?: Record<string, unknown>): ChatModelFinishReason | undefined {
  // Ollama reports "done_reason", OpenAI "finish_reason", Anthropic "stop_reason",
  // Bedrock "stopReason" and Google "finishReason".
  const raw =
    metadata?.done_reason ??
    metadata?.finish_reason ??
    metadata?.stop_reason ??
    metadata?.stopReason ??
    // @langchain/aws streams the Converse event as is: { messageStop: { stopReason } }
    (metadata?.messageStop as { stopReason?: unknown } | undefined)?.stopReason ??
    metadata?.finishReason;
  if (typeof raw !== "string" || !raw) {
    return undefined;
  }
  return FINISH_REASONS[raw.toLowerCase()] ?? "other";
}

const SAMPLING_PARAMETERS = [
  "temperature",
  "maxTokens",
  "topP",
  "topK",
  "frequencyPenalty",
  "presencePenalty",
  "seed",
  "n",
] as const;

export class LangChainChatModel extends ChatModel {
  public readonly emitter: ChatModelEmitter;

  constructor(
    protected readonly lcLLM: BaseChatModel,
    public readonly parameters: ChatModelParameters = {},
  ) {
    super();
    this.emitter = Emitter.root.child({
      namespace: ["backend", "langchain", "chat"],
      creator: this,
    });
  }

  get modelId(): string {
    return this.lcLLM._modelType();
  }

  get providerId() {
    return "langchain";
  }

  protected async _create(input: ChatModelInput, run: RunContext<this>): Promise<ChatModelOutput> {
    const preparedInput = this.prepareInput(input, run);
    const llm = preparedInput.llm;
    const response =
      input.tools?.length && llm.bindTools
        ? await llm
            .bindTools(await this.prepareTools(input))
            .invoke(preparedInput.messages, preparedInput.options)
        : await llm.invoke(preparedInput.messages, preparedInput.options);

    return this.prepareOutput(response);
  }

  protected async *_createStream(
    input: ChatModelInput,
    run: RunContext<this>,
  ): AsyncGenerator<ChatModelOutput> {
    const preparedInput = this.prepareInput(input, run);

    const llm = preparedInput.llm;
    const stream =
      input.tools?.length && llm.bindTools
        ? await llm
            .bindTools(await this.prepareTools(input))
            .stream(preparedInput.messages, preparedInput.options)
        : await llm.stream(preparedInput.messages, preparedInput.options);

    for await (const response of stream) {
      const chunk = this.prepareOutput(response);
      yield chunk;
    }
  }

  protected async prepareTools(input: ChatModelInput) {
    return await Promise.all(
      (input.tools ?? []).map(async (tool) => ({
        type: "function" as const,
        function: {
          name: tool.name,
          description: tool.description,
          parameters: await tool.getInputJsonSchema(),
        },
      })),
    );
  }

  protected prepareInput(input: ChatModelInput, run: RunContext<this>) {
    const messages = toLCMessages(input.messages);

    const options: BaseChatModelCallOptions = {
      runId: run.runId,
      stop: input.stopSequences ?? this.parameters.stopSequences,
      signal: run.signal,
      tool_choice: input.toolChoice instanceof Tool ? input.toolChoice.name : input.toolChoice,
    };

    return { messages, options, llm: this.withParameters(input) };
  }

  protected withParameters(input: ChatModelInput): BaseChatModel {
    const overrides: Record<string, unknown> = {};
    for (const name of SAMPLING_PARAMETERS) {
      const value = input[name] ?? this.parameters[name];
      if (value !== undefined && name in this.lcLLM) {
        overrides[name] = value;
      }
    }
    if (Object.keys(overrides).length === 0) {
      return this.lcLLM;
    }

    // LangChain JS has no model_copy; chat models keep their constructor arguments in lc_kwargs.
    const lcKwargs = (this.lcLLM as unknown as { lc_kwargs?: Record<string, unknown> }).lc_kwargs;
    return new (this.lcLLM.constructor as new (fields: Record<string, unknown>) => BaseChatModel)({
      ...lcKwargs,
      ...overrides,
    });
  }

  protected prepareOutput(output: AIMessageChunk) {
    const messages = toBeeAIMessages([output]);

    const stop = toFinishReason(output.response_metadata);
    return new ChatModelOutput(
      messages,
      {
        totalTokens: output.usage_metadata?.total_tokens ?? 0,
        promptTokens: output.usage_metadata?.input_tokens ?? 0,
        completionTokens: output.usage_metadata?.output_tokens ?? 0,
        reasoningTokens: output.usage_metadata?.output_token_details?.reasoning,
        cachedPromptTokens: output.usage_metadata?.input_token_details?.cache_read,
      },
      stop,
    );
  }

  protected async _createStructure<T>(
    input: ChatModelObjectInput<T>,
    run: RunContext<this>,
  ): Promise<ChatModelObjectOutput<T>> {
    const { messages, options, llm } = this.prepareInput(input, run);
    const { raw, parsed } = await llm
      .withStructuredOutput<any>(input.schema, {
        method: "jsonSchema",
        strict: false,
        includeRaw: true,
      })
      .invoke(messages, options);

    return { object: parsed as T, output: this.prepareOutput(raw as AIMessageChunk) };
  }

  createSnapshot() {
    return { ...super.createSnapshot(), emitter: this.emitter, lcLLM: this.lcLLM };
  }

  loadSnapshot(snapshot: ReturnType<typeof this.createSnapshot>): void {
    Object.assign(this, snapshot);
  }

  static {
    this.register();
  }
}
