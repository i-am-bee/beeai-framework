/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type { TextPart } from "ai";
import { ResponsesRequestInputMessage } from "./responses_types.js";
import { Message, UserMessage, AssistantMessage, SystemMessage } from "@/backend/message.js";

function convertContent(content: ResponsesRequestInputMessage["content"]): string | TextPart[] {
  if (!Array.isArray(content)) {
    return content ?? "";
  }

  return content.map((part) => {
    if (part.type !== "input_text" && part.type !== "output_text") {
      throw new Error(`Unsupported content type: ${(part as { type?: string }).type}`);
    }
    return { type: "text", text: part.text };
  });
}

export function openaiInputToBeeAIMessage(message: ResponsesRequestInputMessage): Message {
  const content = convertContent(message.content);

  switch (message.role) {
    case "user":
      return new UserMessage(content);
    case "system":
    case "developer":
      return new SystemMessage(content);
    case "assistant":
      return new AssistantMessage(content);
    default:
      throw new Error(`Invalid role: ${message.role}`);
  }
}
