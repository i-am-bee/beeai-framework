/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type { FilePart, ImagePart, TextPart } from "ai";
import type { RequestHandler } from "express";
import { isApiKeyValid } from "@/internals/helpers/auth.js";
import { ChatMessage, ChatMessageContentPart } from "./types.js";
import {
  Message,
  UserMessage,
  AssistantMessage,
  SystemMessage,
  ToolMessage,
} from "@/backend/message.js";

/** OpenAI clients inline pictures and whole conversations, which do not fit in the 100 KB that Express allows. */
export const REQUEST_BODY_LIMIT = "50mb";

/** Has to run before the body is parsed, so that a client without a valid key cannot send a large one. */
export function requireApiKey(apiKey?: string): RequestHandler {
  return (req, res, next) => {
    if (isApiKeyValid(apiKey, req.headers.authorization, { stripBearerPrefix: true })) {
      next();
    } else {
      res.status(401).json({ detail: "Missing or invalid API key" });
    }
  };
}

function convertTextPart(part: ChatMessageContentPart): TextPart {
  if (part.type === "text") {
    return { type: "text", text: part.text };
  } else if (part.type === "refusal") {
    return { type: "text", text: part.refusal };
  }
  throw new Error(`Unsupported content type: ${part.type}`);
}

function convertUserPart(part: ChatMessageContentPart): TextPart | ImagePart | FilePart {
  if (part.type === "image_url") {
    const { url, detail } = part.image_url;
    return {
      type: "image",
      image: url,
      ...(detail && { providerOptions: { openai: { imageDetail: detail } } }),
    };
  } else if (part.type === "input_audio") {
    const { data, format } = part.input_audio;
    return { type: "file", data, mediaType: format === "mp3" ? "audio/mpeg" : `audio/${format}` };
  } else if (part.type === "file") {
    const { file_data: data, filename } = part.file;
    const mediaType = data?.match(/^data:([^;,]+)/)?.[1];
    if (!data || !mediaType) {
      throw new Error(
        "Unsupported file: only files sent as a data URL in 'file_data' are accepted",
      );
    }
    return { type: "file", data, mediaType, ...(filename && { filename }) };
  }
  return convertTextPart(part);
}

function convertContent<T>(
  content: ChatMessage["content"],
  convertPart: (part: ChatMessageContentPart) => T,
): string | T[] {
  return Array.isArray(content) ? content.map(convertPart) : (content ?? "");
}

export function openaiMessageToBeeAIMessage(msg: ChatMessage): Message {
  if (msg.role === "system" || msg.role === "developer") {
    return new SystemMessage(convertContent(msg.content, convertTextPart));
  } else if (msg.role === "user") {
    return new UserMessage(convertContent(msg.content, convertUserPart));
  } else if (msg.role === "tool") {
    const content = Array.isArray(msg.content)
      ? msg.content.map((part) => convertTextPart(part).text).join("")
      : msg.content;
    // any cast to workaround ToolResultPart typings from different ai packages or BeeAI wrapper
    return new ToolMessage({
      type: "tool-result",
      toolCallId: msg.tool_call_id!,
      toolName: msg.name || "",
      result: content,
      output: { type: "text", value: content },
    } as any);
  } else if (msg.role === "assistant") {
    const assistantMsg = new AssistantMessage(convertContent(msg.content, convertTextPart));
    if (msg.tool_calls) {
      for (const call of msg.tool_calls) {
        let args = {};
        try {
          args = JSON.parse(call.function.arguments || "{}");
        } catch {
          // Model generated invalid JSON for arguments, fallback to empty object
          // to allow execution to proceed gracefully
        }

        assistantMsg.content.push({
          type: "tool-call",
          toolCallId: call.id, // Vercel AI SDK style
          toolName: call.function.name,
          args: args,
          input: args, // BeeAI style
        } as any);
      }
    }
    return assistantMsg;
  }
  throw new Error(`Unsupported role: ${msg.role}`);
}

export function transformRequestMessages(inputs: ChatMessage[]): Message[] {
  const messages: Message[] = [];
  const converted = inputs.map(openaiMessageToBeeAIMessage);

  for (let i = 0; i < converted.length; i++) {
    const msg = converted[i];
    const nextMsg = converted[i + 1];
    const nextNextMsg = converted[i + 2];

    // Pass system messages through so the agent memory respects them.

    // Ported from Python: Remove a handoff tool call if it's the last pair
    if (
      nextNextMsg === undefined &&
      msg instanceof AssistantMessage &&
      msg.getToolCalls().length > 0 &&
      nextMsg instanceof ToolMessage &&
      nextMsg.getToolResults().length > 0 &&
      // Vercel AI SDK uses toolCallId for both tool-call and tool-result
      (msg.getToolCalls()[0] as any).toolCallId === nextMsg.getToolResults()[0].toolCallId &&
      msg.getToolCalls()[0].toolName.toLowerCase().startsWith("transfer_to_")
    ) {
      break;
    }

    messages.push(msg);
  }

  return messages;
}
