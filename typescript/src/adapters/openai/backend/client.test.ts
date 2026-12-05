/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { createOpenAI } from "@ai-sdk/openai";
import { OpenAIClient } from "@/adapters/openai/backend/client.js";

vi.mock("@ai-sdk/openai", async (importOriginal) => {
  const mod = await importOriginal<typeof import("@ai-sdk/openai")>();
  return { ...mod, createOpenAI: vi.fn(mod.createOpenAI) };
});

describe("OpenAIClient", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.mocked(createOpenAI).mockClear();
  });

  it("reads baseURL from OPENAI_API_BASE when OPENAI_API_ENDPOINT is unset", () => {
    vi.stubEnv("OPENAI_API_ENDPOINT", "");
    vi.stubEnv("OPENAI_API_BASE", "https://custom.openai.example/v1");
    new OpenAIClient({ apiKey: "test" });
    expect(vi.mocked(createOpenAI).mock.calls[0][0]?.baseURL).toBe(
      "https://custom.openai.example/v1",
    );
  });

  it("prefers OPENAI_API_ENDPOINT over OPENAI_API_BASE", () => {
    vi.stubEnv("OPENAI_API_ENDPOINT", "https://endpoint.openai.example/v1");
    vi.stubEnv("OPENAI_API_BASE", "https://base.openai.example/v1");
    new OpenAIClient({ apiKey: "test" });
    expect(vi.mocked(createOpenAI).mock.calls[0][0]?.baseURL).toBe(
      "https://endpoint.openai.example/v1",
    );
  });

  it("reads organization from OPENAI_ORGANIZATION", () => {
    vi.stubEnv("OPENAI_ORGANIZATION", "org-from-env");
    new OpenAIClient({ apiKey: "test" });
    expect(vi.mocked(createOpenAI).mock.calls[0][0]?.organization).toBe("org-from-env");
  });

  it("prefers explicit organization setting over OPENAI_ORGANIZATION", () => {
    vi.stubEnv("OPENAI_ORGANIZATION", "org-from-env");
    new OpenAIClient({ apiKey: "test", organization: "org-from-settings" });
    expect(vi.mocked(createOpenAI).mock.calls[0][0]?.organization).toBe("org-from-settings");
  });
});
