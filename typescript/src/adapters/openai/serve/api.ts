/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import express, { Request, Response, Router } from "express";
import { randomUUID } from "node:crypto";
import { AnyAgent } from "@/agents/types.js";
import { REQUEST_BODY_LIMIT, transformRequestMessages } from "./utils.js";
import { ChatCompletionRequestBody, ChatCompletionResponse } from "./types.js";
import { Logger } from "@/logger/logger.js";
import { isApiKeyValid } from "@/internals/helpers/auth.js";

const logger = Logger.root.child({
  name: "OpenAI API",
});

export class ChatCompletionAPI {
  public readonly router: Router;

  constructor(
    private readonly modelFactory: (modelId: string) => Promise<AnyAgent>,
    private readonly apiKey?: string,
  ) {
    this.router = express.Router();
    this.router.use(express.json({ limit: REQUEST_BODY_LIMIT }));

    this.router.post("/chat/completions", this.handler.bind(this));
  }

  private async handler(req: Request, res: Response) {
    const requestBody = req.body as ChatCompletionRequestBody;
    logger.debug(`Received request: ${JSON.stringify(requestBody)}`);

    const authHeader = req.headers.authorization;
    const token = Array.isArray(authHeader) ? authHeader[0] : authHeader;
    if (!isApiKeyValid(this.apiKey, token, { stripBearerPrefix: true })) {
      res.status(401).json({ detail: "Missing or invalid API key" });
      return;
    }

    // Abort the agent run if the client disconnects early. The request emits "close" as soon as its body
    // is read, so only the response tells that the connection is gone.
    const controller = new AbortController();
    res.on("close", () => {
      if (!res.writableFinished) {
        controller.abort();
      }
    });

    try {
      const messages = transformRequestMessages(requestBody.messages || []);
      const agent = await this.modelFactory(requestBody.model);

      // We clone the agent to avoid mutating the registered instance
      const clonedAgent = await agent.clone();
      clonedAgent.memory = await clonedAgent.memory.clone();
      clonedAgent.memory.reset();
      await clonedAgent.memory.addMany(messages);

      if (requestBody.stream) {
        const id = `chatcmpl-${randomUUID()}`;
        res.setHeader("Content-Type", "text/event-stream");
        res.setHeader("Cache-Control", "no-cache");
        res.setHeader("Connection", "keep-alive");

        try {
          await clonedAgent
            .run({ prompt: null }, { signal: controller.signal })
            .observe((emitter) => {
              // Match all events — required because the emitter is typed as
              // Emitter<unknown> at the AnyAgent abstraction. We emit text deltas
              // from "update" (ReActAgent's final answer, not its thoughts or tool steps) and from "success"
              // (ToolCallingAgent stores the final answer in state.result, RequirementAgent in state.answer).
              // Only this run's events: a sub-agent's answer (e.g. after a handoff) is not the reply.
              emitter.match(
                "*.*",
                async (eventData: any, event) => {
                  let delta: string | undefined;
                  if (event.name === "update" && eventData?.update?.key === "final_answer") {
                    delta = eventData?.update?.value;
                  } else if (event.name === "success") {
                    delta =
                      eventData?.state?.result?.text ??
                      (eventData?.response ? eventData?.state?.answer?.text : undefined);
                  }
                  if (!delta || res.writableEnded || res.destroyed) {
                    return;
                  }
                  const data = {
                    id,
                    object: "chat.completion.chunk",
                    model: requestBody.model,
                    created: Math.floor(Date.now() / 1000),
                    choices: [
                      {
                        index: 0,
                        delta: {
                          role: "assistant",
                          content: delta,
                        },
                        finish_reason: null,
                      },
                    ],
                  };
                  res.write(`data: ${JSON.stringify(data)}\n\n`);
                },
                { matchNested: false },
              );
            });

          if (!res.writableEnded && !res.destroyed) {
            const finalData = {
              id,
              object: "chat.completion.chunk",
              model: requestBody.model,
              created: Math.floor(Date.now() / 1000),
              choices: [
                {
                  index: 0,
                  delta: {},
                  finish_reason: "stop",
                },
              ],
            };
            res.write(`data: ${JSON.stringify(finalData)}\n\n`);
            res.write(`data: [DONE]\n\n`);
          }
        } catch (error) {
          if (controller.signal.aborted) {
            throw error; // nobody is left to receive an error chunk
          }
          logger.error(error, "Error during streaming agent run");
          if (!res.writableEnded && !res.destroyed) {
            // Send an error chunk so the client can detect failure
            const errData = {
              id,
              object: "chat.completion.chunk",
              model: requestBody.model,
              created: Math.floor(Date.now() / 1000),
              choices: [{ index: 0, delta: {}, finish_reason: "error" }],
              error: { message: String(error) },
            };
            try {
              res.write(`data: ${JSON.stringify(errData)}\n\n`);
              res.write(`data: [DONE]\n\n`);
            } catch (writeError) {
              logger.error(writeError, "Failed to write error response chunk");
            }
          }
        } finally {
          if (!res.writableEnded && !res.destroyed) {
            res.end();
          }
        }
      } else {
        const result = await clonedAgent.run({ prompt: null }, { signal: controller.signal });

        const response: ChatCompletionResponse = {
          id: `chatcmpl-${randomUUID()}`,
          object: "chat.completion",
          created: Math.floor(Date.now() / 1000),
          model: requestBody.model,
          choices: [
            {
              index: 0,
              message: {
                role: "assistant",
                content: result.result?.text ?? "",
              },
              finish_reason: "stop",
            },
          ],
          usage: {
            prompt_tokens: 0, // Mock usage since agents might not bubble it up uniformly yet
            completion_tokens: 0,
            total_tokens: 0,
          },
        };

        res.json(response);
      }
    } catch (error) {
      if (controller.signal.aborted) {
        logger.debug("The client disconnected, the agent run was aborted");
        return;
      }
      logger.error(error, "Error handling /chat/completions request");
      if (!res.headersSent) {
        res.status(500).json({ error: String(error) });
      }
    }
  }
}
