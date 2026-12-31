/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { webSearch } from "../examples/workflows/competitive-analysis/search.js";

describe("Competitive analysis web search", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.stubGlobal("fetch", fetchMock);
    fetchMock.mockReset();
    vi.stubEnv("KEENABLE_API_KEY", "");
    vi.stubEnv("TAVILY_API_KEY", "");
    vi.stubEnv("WEB_SEARCH_PROVIDER", "");
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  function respond(body: unknown, status = 200) {
    fetchMock.mockResolvedValueOnce(
      new Response(status === 200 ? JSON.stringify(body) : "unavailable", { status }),
    );
  }

  it("uses Keenable first and maps every result", async () => {
    vi.stubEnv("KEENABLE_API_KEY", "keenable-test");
    vi.stubEnv("TAVILY_API_KEY", "tavily-test");
    respond({
      results: [
        { title: "First", url: "https://example.com/one", snippet: "One" },
        { title: "Second", url: "https://example.com/two", snippet: "Two" },
      ],
    });

    await expect(webSearch("electric vehicles")).resolves.toEqual([
      { title: "First", url: "https://example.com/one", content: "One" },
      { title: "Second", url: "https://example.com/two", content: "Two" },
    ]);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("https://api.keenable.ai/v1/search");
    expect(init?.method).toBe("POST");
    expect(init?.headers).toMatchObject({ "X-API-Key": "keenable-test" });
    expect(init?.signal).toBeInstanceOf(AbortSignal);
    expect(JSON.parse(String(init?.body))).toEqual({
      query: "electric vehicles",
      max_results: 3,
      mode: "realtime",
      snippet_max_length: 4000,
      disable_cards: true,
    });
  });

  it.each([
    ["", ""],
    ["keenable-test", "tavily"],
  ])(
    "uses Tavily when it is the fallback or explicitly selected (%s, %s)",
    async (key, provider) => {
      vi.stubEnv("KEENABLE_API_KEY", key);
      vi.stubEnv("TAVILY_API_KEY", "tavily-test");
      vi.stubEnv("WEB_SEARCH_PROVIDER", provider);
      const results = [{ title: "Tavily result", url: "https://example.com", content: "Content" }];
      respond({ results });

      await expect(webSearch("query")).resolves.toEqual(results);
      expect(fetchMock.mock.calls[0][0]).toBe("https://api.tavily.com/search");
    },
  );

  it.each([{}, { results: null }, null])(
    "rejects a Keenable response without results: %j",
    async (body) => {
      vi.stubEnv("KEENABLE_API_KEY", "keenable-test");
      respond(body);
      await expect(webSearch("query")).rejects.toThrow("without a results array");
    },
  );

  it("reports Keenable HTTP errors", async () => {
    vi.stubEnv("KEENABLE_API_KEY", "keenable-test");
    respond({}, 429);
    await expect(webSearch("query")).rejects.toThrow("Keenable search failed with status 429");
  });

  it.each([
    ["", "KEENABLE_API_KEY or TAVILY_API_KEY"],
    ["keenable", "KEENABLE_API_KEY not found"],
    ["tavily", "TAVILY_API_KEY not found"],
    ["unknown", "WEB_SEARCH_PROVIDER must be"],
  ])("rejects missing credentials or an invalid provider (%s)", async (provider, message) => {
    vi.stubEnv("WEB_SEARCH_PROVIDER", provider);
    await expect(webSearch("query")).rejects.toThrow(message);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
