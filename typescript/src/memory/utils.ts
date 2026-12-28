/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { AssistantMessage, Message, ToolMessage } from "@/backend/message.js";

/**
 * Returns the messages without the tool calls that have no result yet.
 *
 * A tool that reads the conversation runs before its own call has a result, and the calls next to it may
 * be unfinished too. Chat APIs (OpenAI, Anthropic) reject a tool call without its result.
 */
export function omitUnansweredToolCalls(messages: readonly Message[]): Message[] {
  const answered = new Set(
    messages
      .filter((msg) => msg instanceof ToolMessage)
      .flatMap((msg) => msg.getToolResults().map((result) => result.toolCallId)),
  );

  return messages.flatMap((msg) => {
    if (!(msg instanceof AssistantMessage)) {
      return [msg];
    }
    const pending = msg.getToolCalls().filter((call) => !answered.has(call.toolCallId));
    if (pending.length === 0) {
      return [msg];
    }
    if (pending.length === msg.getToolCalls().length) {
      return [];
    }
    return [
      new AssistantMessage(
        msg.content.filter((part) => part.type !== "tool-call" || answered.has(part.toolCallId)),
        msg.meta,
      ),
    ];
  });
}
