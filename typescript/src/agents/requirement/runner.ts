/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { randomUUID } from "node:crypto";
import { AgentError } from "@/agents/base.js";
import { FINAL_ANSWER_REFUSED } from "@/agents/utils.js";
import { ChatModel, ChatModelInput, ChatModelOutput } from "@/backend/chat.js";
import { AssistantMessage, Message, ToolMessage } from "@/backend/message.js";
import { ToolCallPart } from "ai";
import { AnyTool } from "@/tools/base.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";
import { RetryCounter } from "@/internals/helpers/counter.js";
import { RunContext } from "@/context.js";
import {
  RequirementAgentExecutionConfig,
  RequirementAgentRequest,
  RequirementAgentRunState,
  RequirementAgentTemplates,
} from "./types.js";
import { Requirement, Rule } from "./requirements/requirement.js";
import { RequirementsReasoner, createSystemMessage } from "./utils/llm.js";
import { FinalAnswerTool, runTool } from "./utils/tool.js";
import { ToolCallChecker } from "./utils/toolCallChecker.js";
import { z } from "zod";
import { parseBrokenJson } from "@/internals/helpers/schema.js";
import { isEmpty, isPlainObject, partition } from "remeda";
import { RequirementAgent } from "@/agents/requirement/agent.js";
import { mergeTokenUsage } from "@/adapters/vercel/backend/utils.js";
import { StreamToolCallMiddleware } from "@/middleware/streamToolCall.js";
import { ChatModelToolCallError } from "@/backend/errors.js";

const TEMP_MESSAGE_KEY = "tempMessage";

/**
 * Runner for RequirementAgent execution
 */
export class RequirementAgentRunner {
  protected readonly state: RequirementAgentRunState;
  protected readonly reasoner: RequirementsReasoner;
  protected readonly iterationErrorCounter: RetryCounter;
  protected readonly globalErrorCounter: RetryCounter;

  constructor(
    protected readonly llm: ChatModel,
    protected readonly runConfig: RequirementAgentExecutionConfig,
    tools: AnyTool[],
    protected readonly requirements: Requirement[],
    expectedOutput: string | z.ZodSchema | null,
    protected readonly toolCallCycleChecker: ToolCallChecker,
    protected readonly ctx: RunContext<RequirementAgent>,
    protected forceFinalAnswerAsTool: boolean,
    protected readonly templates: RequirementAgentTemplates,
  ) {
    this.state = {
      answer: null,
      result: null,
      memory: new UnconstrainedMemory(),
      steps: [],
      iteration: 0,
      usage: {
        totalTokens: 0,
        promptTokens: 0,
        completionTokens: 0,
        reasoningTokens: 0,
        cachedPromptTokens: undefined,
      },
    };

    this.requirements = requirements;
    const finalAnswer = new FinalAnswerTool(expectedOutput, this.state);
    this.reasoner = new RequirementsReasoner(tools, finalAnswer, ctx);

    const maxRetriesPerIteration = runConfig.maxRetriesPerStep ?? 0;
    this.iterationErrorCounter = new RetryCounter(maxRetriesPerIteration, AgentError);

    const maxRetries = Math.max(maxRetriesPerIteration, runConfig.totalMaxRetries ?? 0);
    this.globalErrorCounter = new RetryCounter(maxRetries, AgentError);
  }

  protected incrementIteration(): void {
    this.state.iteration++;

    if (
      this.runConfig.maxIterations != null &&
      this.state.iteration > this.runConfig.maxIterations
    ) {
      throw new AgentError(
        `Agent was not able to resolve the task in ${this.state.iteration} iterations.`,
      );
    }
  }

  protected async runLLM(request: RequirementAgentRequest): Promise<ChatModelOutput> {
    const streamMiddleware = this.createFinalAnswerStream(request.finalAnswer);
    try {
      const input = await this.prepareLLMRequest(request);
      const response = await this.llm
        .create(input)
        .middleware(streamMiddleware)
        .catch((err) => {
          if (err instanceof ChatModelToolCallError && request.canStop) {
            const { generatedContent, response: errorResponse } = err.data;
            // A rejected tool call is not an answer, only a text reply that never became a call is.
            if (generatedContent && !errorResponse?.getToolCalls().length) {
              return new ChatModelOutput(
                [new AssistantMessage(generatedContent)],
                errorResponse?.usage,
                errorResponse?.finishReason,
              );
            }
          }
          throw err;
        });

      if (response.usage) {
        mergeTokenUsage(this.state.usage, response.usage);
      }

      return response;
    } finally {
      streamMiddleware.unbind();
      streamMiddleware.emitter.destroy();
    }
  }

  protected async prepareLLMRequest(request: RequirementAgentRequest): Promise<ChatModelInput> {
    const messages: Message[] = [
      await createSystemMessage(this.templates.system, request),
      ...this.state.memory.messages,
    ];

    return {
      messages,
      tools: request.allowedTools,
      toolChoice: request.toolChoice,
      streamPartialToolCalls: true,
      maxRetries: this.runConfig.maxRetriesPerStep ?? 0,
    };
  }

  protected async createFinalAnswerToolCall(fullText: string): Promise<AssistantMessage | null> {
    const { finalAnswer } = this.reasoner;
    const schema = finalAnswer.inputSchema();

    // Use JSON found in the text only if it is a non-empty object. The repaired text can also be a
    // string, number or array (for example "Hello world" becomes "Hello world"), which is not tool input.
    const parsed = parseBrokenJson(fullText, { pair: ["{", "}"] });
    const isObject = isPlainObject(parsed) && !isEmpty(parsed);

    let input: unknown;
    if (!finalAnswer.customSchema) {
      // With the default schema, keep the whole reply unless the object is a valid final answer, so that
      // answers which only contain braces (code, JSON examples, templates) are not cut down to a fragment.
      input =
        isObject && schema.safeParse(parsed).success
          ? parsed
          : schema.parse({ response: fullText });
    } else if (isObject) {
      // A custom schema still receives the object, so the tool can report validation errors to the model.
      input = parsed;
    } else {
      return null;
    }

    return new AssistantMessage([
      {
        type: "tool-call",
        toolCallId: `call_${randomUUID().substring(0, 8)}`,
        toolName: finalAnswer.name,
        input,
      },
    ]);
  }

  protected async createRequest(extraRules: Rule[] = []): Promise<RequirementAgentRequest> {
    return await this.reasoner.createRequest(this.state, this.forceFinalAnswerAsTool, extraRules);
  }

  protected async invokeToolCalls(
    tools: AnyTool[],
    toolCalls: ToolCallPart[],
  ): Promise<ToolMessage[]> {
    const toolResults: ToolMessage[] = [];

    const results = await Promise.all(
      toolCalls.map((msg) => runTool(tools, msg, { state: this.state })),
    );

    for (const toolCall of results) {
      this.state.steps.push({
        id: randomUUID(),
        iteration: this.state.iteration,
        input: toolCall.input,
        output: toolCall.output,
        tool: toolCall.tool,
        error: toolCall.error,
      });

      let result: string;
      if (toolCall.error) {
        result = this.templates.toolError.render({
          reason: toolCall.error.explain(),
        });
      } else {
        result = !toolCall.output.isEmpty()
          ? toolCall.output.getTextContent()
          : this.templates.toolNoResult.render({
              toolCall: { tool: toolCall.tool, input: toolCall.input },
            });
      }
      toolResults.push(
        new ToolMessage({
          type: "tool-result",
          toolName: toolCall.tool?.name || toolCall.msg.toolName,
          toolCallId: toolCall.msg.toolCallId,
          output: { type: "text", value: result },
        }),
      );

      if (toolCall.error) {
        this.iterationErrorCounter.use(toolCall.error);
        this.globalErrorCounter.use(toolCall.error);
      }
    }

    return toolResults;
  }

  /**
   * Runs the calls of one message one by one, so each call sees the steps of the calls before it.
   *
   * Requirements such as `maxInvocations` count finished steps, so calls that ran together would all
   * pass a limit meant for one of them. A later call may only use a tool that is still allowed after
   * the earlier calls and was allowed for this step.
   *
   * The model wrote a final answer in the same message before it saw what the other calls did. The
   * answer goes last, and it is refused if one of them failed, since it may report that call as done.
   */
  protected async invokeToolCallsInOrder(
    request: RequirementAgentRequest,
    toolCalls: ToolCallPart[],
  ): Promise<ToolMessage[]> {
    if (toolCalls.length <= 1) {
      return await this.invokeToolCalls(request.allowedTools, toolCalls);
    }

    const isFinalAnswer = (toolCall: ToolCallPart) =>
      toolCall.toolName === request.finalAnswer.name;
    const [finalAnswers, otherCalls] = partition(toolCalls, isFinalAnswer);
    // Without requirements the allowed tools cannot change between the calls, so they can run together.
    const batches =
      this.requirements.length === 0
        ? [otherCalls, ...finalAnswers.map((toolCall) => [toolCall])]
        : [...otherCalls, ...finalAnswers].map((toolCall) => [toolCall]);

    const toolResults = new Map<ToolCallPart, ToolMessage>();
    const firstStep = this.state.steps.length;
    let allowedTools = request.allowedTools;
    for (const batch of batches.filter((batch) => batch.length > 0)) {
      if (
        batch.every(isFinalAnswer) &&
        this.state.steps.slice(firstStep).some((step) => step.error)
      ) {
        batch.forEach((toolCall) =>
          toolResults.set(
            toolCall,
            new ToolMessage({
              type: "tool-result",
              toolName: toolCall.toolName,
              toolCallId: toolCall.toolCallId,
              output: { type: "text", value: FINAL_ANSWER_REFUSED },
            }),
          ),
        );
        continue;
      }

      if (toolResults.size > 0 && this.requirements.length > 0) {
        // A tool forced by the calls so far (e.g. `forceAfter`) applies to the next step, not here.
        const { allowedTools: stillAllowed } = await this.reasoner.createRequest(
          this.state,
          false,
          [],
          false,
        );
        allowedTools = request.allowedTools.filter((tool) => stillAllowed.includes(tool));
      }
      const messages = await this.invokeToolCalls(allowedTools, batch);
      batch.forEach((toolCall, index) => toolResults.set(toolCall, messages[index]));
    }
    return toolCalls.map((toolCall) => toolResults.get(toolCall)!);
  }

  destroy(): void {
    this.reasoner.finalAnswer.emitter.destroy();
  }

  async addMessages(messages: Message[]): Promise<void> {
    await this.state.memory.addMany(messages);
  }

  async run(): Promise<RequirementAgentRunState> {
    if (this.state.answer) {
      return this.state;
    }

    // Initialize requirements
    await this.reasoner.update(this.requirements);

    while (!this.state.answer) {
      this.incrementIteration();

      const request = await this.createRequest();
      await this.ctx.emitter.emit("start", { state: this.state, request });
      this.iterationErrorCounter.reset();
      const response = await this.runIteration(request);
      await this.ctx.emitter.emit("success", { state: this.state, response });
    }

    return this.state;
  }

  protected async runIteration(request: RequirementAgentRequest): Promise<ChatModelOutput> {
    const response = await this.runLLM(request);

    // Try to cast text message to final answer tool call if allowed
    if (response.getToolCalls().length === 0) {
      const textMessages = response.getTextMessages();
      const text = textMessages.map((m) => m.text).join("\n");

      const finalAnswerToolCall =
        text && request.canStop ? await this.createFinalAnswerToolCall(text) : null;
      if (finalAnswerToolCall) {
        const stream = this.createFinalAnswerStream(request.finalAnswer);
        try {
          await stream.add(new ChatModelOutput([finalAnswerToolCall]));
        } finally {
          stream.unbind();
          stream.emitter.destroy();
        }
      } else {
        const err = new AgentError("Model produced an invalid final answer tool call.");
        this.iterationErrorCounter.use(err);
        this.globalErrorCounter.use(err);

        if (!request.canStop) {
          return await this.runIteration(request);
        }

        // Keep the requirements: they already let the agent stop, and they still apply to the next steps.
        const updatedRequest = await this.createRequest([
          {
            target: this.reasoner.finalAnswer.name,
            allowed: true,
            hidden: false,
            forced: false,
            preventStop: false,
          },
        ]);
        this.forceFinalAnswerAsTool = true;
        return await this.runIteration(updatedRequest);
      }

      response.messages.length = 0;
      response.messages.push(finalAnswerToolCall);
    }

    // Check for cycles
    const toolCalls = response.getToolCalls();
    for (const toolCallMsg of toolCalls) {
      this.toolCallCycleChecker.register(toolCallMsg);
      if (this.toolCallCycleChecker.cycleFound) {
        this.toolCallCycleChecker.reset();
        const updatedRequest = await this.createRequest([
          {
            target: toolCallMsg.toolName,
            allowed: false,
            hidden: false,
            forced: true,
            preventStop: false,
          },
        ]);
        return await this.runIteration(updatedRequest);
      }
    }

    const toolResults = await this.invokeToolCallsInOrder(request, toolCalls);
    await this.state.memory.addMany([...response.messages, ...toolResults]);

    // Delete temporary messages
    const tempMessages = this.state.memory.messages.filter((msg) => msg.meta[TEMP_MESSAGE_KEY]);
    await this.state.memory.deleteMany(tempMessages);

    return response;
  }

  private createFinalAnswerStream(finalAnswer: FinalAnswerTool) {
    const middleware = new StreamToolCallMiddleware({
      target: finalAnswer,
      forceStreaming: false,
      key: "response",
      matchNested: false,
    });
    middleware.emitter.on("update", async (data, _) => {
      await this.ctx.emitter.emit("finalAnswer", {
        state: this.state,
        output: data.output,
        delta: data.delta,
        outputStructured: undefined,
      });
    });
    return middleware;
  }
}
