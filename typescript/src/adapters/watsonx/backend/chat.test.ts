/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { WatsonxChatModel } from "@/adapters/watsonx/backend/chat.js";

describe("WatsonxChatModel", () => {
  const original = process.env.WATSONX_CHAT_MODEL;

  afterEach(() => {
    vi.unstubAllEnvs();
    if (original === undefined) {
      delete process.env.WATSONX_CHAT_MODEL;
    } else {
      process.env.WATSONX_CHAT_MODEL = original;
    }
  });

  it("defaults to a model that has not been withdrawn", () => {
    delete process.env.WATSONX_CHAT_MODEL;
    const llm = new WatsonxChatModel(undefined, { projectId: "test-project", apiKey: "test" });
    expect(llm.modelId).toBe("ibm/granite-4-h-small");
  });

  it("prefers WATSONX_CHAT_MODEL over the default", () => {
    vi.stubEnv("WATSONX_CHAT_MODEL", "ibm/granite-3-2b-instruct");
    const llm = new WatsonxChatModel(undefined, { projectId: "test-project", apiKey: "test" });
    expect(llm.modelId).toBe("ibm/granite-3-2b-instruct");
  });
});
