/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { createAzure } from "@ai-sdk/azure";
import { AzureOpenAIClient } from "@/adapters/azure-openai/backend/client.js";

vi.mock("@ai-sdk/azure", async (importOriginal) => {
  const mod = await importOriginal<typeof import("@ai-sdk/azure")>();
  return { ...mod, createAzure: vi.fn(mod.createAzure) };
});

describe("AzureOpenAIClient", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.mocked(createAzure).mockClear();
  });

  it("reads extra headers from AZURE_OPENAI_API_HEADERS", () => {
    vi.stubEnv("AZURE_OPENAI_API_HEADERS", "X-Env=env,X-Shared=env");
    new AzureOpenAIClient({
      resourceName: "test",
      apiKey: "test",
      headers: { "X-Shared": "settings" },
    });
    expect(vi.mocked(createAzure).mock.calls[0][0]?.headers).toEqual({
      "X-Env": "env",
      "X-Shared": "settings",
    });
  });
  it("falls back to AZURE_API_HEADERS", () => {
    vi.stubEnv("AZURE_OPENAI_API_HEADERS", "");
    vi.stubEnv("AZURE_API_HEADERS", "X-Env=fallback");
    new AzureOpenAIClient({ resourceName: "test", apiKey: "test" });
    expect(vi.mocked(createAzure).mock.calls[0][0]?.headers).toEqual({ "X-Env": "fallback" });
  });

  it("reads baseURL from AZURE_OPENAI_API_BASE when AZURE_OPENAI_API_ENDPOINT is unset", () => {
    vi.stubEnv("AZURE_OPENAI_API_ENDPOINT", "");
    vi.stubEnv("AZURE_OPENAI_API_BASE", "https://custom.azure.example/openai");
    new AzureOpenAIClient({ apiKey: "test" });
    expect(vi.mocked(createAzure).mock.calls[0][0]?.baseURL).toBe(
      "https://custom.azure.example/openai",
    );
  });

  it("falls back to AZURE_API_BASE for baseURL", () => {
    vi.stubEnv("AZURE_OPENAI_API_ENDPOINT", "");
    vi.stubEnv("AZURE_OPENAI_API_BASE", "");
    vi.stubEnv("AZURE_API_BASE", "https://fallback.azure.example/openai");
    new AzureOpenAIClient({ apiKey: "test" });
    expect(vi.mocked(createAzure).mock.calls[0][0]?.baseURL).toBe(
      "https://fallback.azure.example/openai",
    );
  });

  it("appends /openai to a resource endpoint set in AZURE_OPENAI_API_BASE", async () => {
    vi.stubEnv("AZURE_OPENAI_API_ENDPOINT", "");
    vi.stubEnv("AZURE_OPENAI_API_BASE", "https://my-resource.openai.azure.com/");
    const fetch = vi.fn(async (_input: RequestInfo | URL) => new Response("{}", { status: 500 }));
    const client = new AzureOpenAIClient({ apiKey: "test", fetch });
    expect(vi.mocked(createAzure).mock.calls[0][0]?.baseURL).toBe(
      "https://my-resource.openai.azure.com/openai",
    );
    await expect(
      client.instance
        .chat("gpt-4o")
        .doGenerate({ prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }] }),
    ).rejects.toThrow();
    expect(String(fetch.mock.calls[0]?.[0])).toMatch(
      /^https:\/\/my-resource\.openai\.azure\.com\/openai\/v1\/chat\/completions\?/,
    );
  });
});
