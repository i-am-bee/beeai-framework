/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { createOllama } from "ollama-ai-provider-v2";
import { OllamaClient } from "@/adapters/ollama/backend/client.js";
import { OllamaChatModel } from "@/adapters/ollama/backend/chat.js";
import { OllamaEmbeddingModel } from "@/adapters/ollama/backend/embedding.js";
import { UserMessage } from "@/backend/message.js";

vi.mock("ollama-ai-provider-v2", async (importOriginal) => {
  const mod = await importOriginal<typeof import("ollama-ai-provider-v2")>();
  return { ...mod, createOllama: vi.fn(mod.createOllama) };
});

describe("OllamaClient", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.mocked(createOllama).mockClear();
  });

  it.each([
    ["http://localhost:11434", "http://localhost:11434/api"],
    ["http://0.0.0.0:11434/", "http://0.0.0.0:11434/api"],
    ["http://localhost:11434/v1", "http://localhost:11434/api"],
    ["http://localhost:11434/v1/", "http://localhost:11434/api"],
    ["http://localhost:11434/api", "http://localhost:11434/api"],
    ["http://localhost:11434/api/", "http://localhost:11434/api"],
    ["https://ollama.example.com/proxy", "https://ollama.example.com/proxy/api"],
    ["https://ollama.example.com/proxy/v1", "https://ollama.example.com/proxy/api"],
    ["https://ollama.example.com/my-api", "https://ollama.example.com/my-api/api"],
  ])("normalizes OLLAMA_BASE_URL %s to %s", (input, expected) => {
    vi.stubEnv("OLLAMA_BASE_URL", input);
    new OllamaClient({});
    expect(vi.mocked(createOllama).mock.calls[0][0]?.baseURL).toBe(expected);
  });

  it("normalizes explicit baseURL and gives it precedence over OLLAMA_BASE_URL", () => {
    vi.stubEnv("OLLAMA_BASE_URL", "http://env-host:11434");
    new OllamaClient({ baseURL: "http://custom-host:11434/v1/" });
    expect(vi.mocked(createOllama).mock.calls[0][0]?.baseURL).toBe("http://custom-host:11434/api");
  });

  it("passes undefined baseURL when neither settings nor OLLAMA_BASE_URL is set", () => {
    vi.stubEnv("OLLAMA_BASE_URL", "");
    new OllamaClient({});
    expect(vi.mocked(createOllama).mock.calls[0][0]?.baseURL).toBeUndefined();
  });

  it("routes OllamaChatModel requests to /api/chat when OLLAMA_BASE_URL omits /api", async () => {
    vi.stubEnv("OLLAMA_BASE_URL", "http://localhost:11434");
    const requestedUrls: string[] = [];
    const mockFetch: typeof fetch = vi.fn(async (input) => {
      requestedUrls.push(String(input));
      return new Response(
        JSON.stringify({
          model: "granite4:micro",
          created_at: "2025-01-01T00:00:00Z",
          done: true,
          message: { role: "assistant", content: "ok" },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    });

    const model = new OllamaChatModel("granite4:micro", {}, { fetch: mockFetch });
    await model.create({ messages: [new UserMessage("hello")] });
    expect(requestedUrls).toEqual(["http://localhost:11434/api/chat"]);
  });

  it("routes OllamaEmbeddingModel requests to /api/embed when OLLAMA_BASE_URL ends in /v1", async () => {
    vi.stubEnv("OLLAMA_BASE_URL", "http://localhost:11434/v1");
    const requestedUrls: string[] = [];
    const mockFetch: typeof fetch = vi.fn(async (input) => {
      requestedUrls.push(String(input));
      return new Response(
        JSON.stringify({
          model: "nomic-embed-text",
          embeddings: [[0.1, 0.2]],
          total_duration: 1,
          load_duration: 1,
          prompt_eval_count: 1,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    });

    const model = new OllamaEmbeddingModel("nomic-embed-text", {}, { fetch: mockFetch });
    await model.create({ values: ["hello"] });
    expect(requestedUrls).toEqual(["http://localhost:11434/api/embed"]);
  });
});
