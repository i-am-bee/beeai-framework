/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { getEnv } from "beeai-framework/internals/env";

export interface SearchResult {
  url: string;
  title: string;
  content: string;
  raw_content?: string | null;
}

export async function tavilySearch(query: string, maxResults = 3): Promise<SearchResult[]> {
  const apiKey = getEnv("TAVILY_API_KEY");
  if (!apiKey) {
    throw new Error("TAVILY_API_KEY not found in environment");
  }

  const response = await fetch("https://api.tavily.com/search", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${apiKey}`,
    },
    body: JSON.stringify({ query, max_results: maxResults }),
  });
  if (!response.ok) {
    throw new Error(
      `Tavily search failed with status ${response.status}: ${await response.text()}`,
    );
  }
  const parsed: { results: SearchResult[] } = await response.json();
  return parsed.results;
}

async function keenableSearch(
  query: string,
  maxResults: number,
  apiKey: string,
): Promise<SearchResult[]> {
  const count = Math.min(50, Math.max(1, Math.trunc(maxResults)));
  const response = await fetch("https://api.keenable.ai/v1/search", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": apiKey,
    },
    body: JSON.stringify({
      query,
      max_results: count,
      mode: "realtime",
      snippet_max_length: Math.min(10000, Math.max(180, Math.floor(12000 / count))),
      disable_cards: true,
    }),
    signal: AbortSignal.timeout(30_000),
  });
  if (!response.ok) {
    throw new Error(
      "Keenable search failed with status " + response.status + ": " + (await response.text()),
    );
  }
  const parsed: unknown = await response.json();
  if (
    !parsed ||
    typeof parsed !== "object" ||
    !Array.isArray((parsed as { results?: unknown }).results)
  ) {
    throw new Error("Keenable search returned a response without a results array");
  }
  return (parsed as { results: Array<Record<string, unknown>> }).results.map((result) => ({
    title: typeof result?.title === "string" ? result.title : "",
    url: typeof result?.url === "string" ? result.url : "",
    content: typeof result?.snippet === "string" ? result.snippet : "",
  }));
}

export async function webSearch(query: string, maxResults = 3): Promise<SearchResult[]> {
  const requested = (getEnv("WEB_SEARCH_PROVIDER") ?? "").trim().toLowerCase();
  if (requested && requested !== "auto" && requested !== "keenable" && requested !== "tavily") {
    throw new Error("WEB_SEARCH_PROVIDER must be keenable, tavily, or auto");
  }

  const keenableKey = getEnv("KEENABLE_API_KEY")?.trim();
  if (requested === "tavily") {
    return tavilySearch(query, maxResults);
  }
  if (requested === "keenable" && !keenableKey) {
    throw new Error("KEENABLE_API_KEY not found in environment");
  }
  if (keenableKey) {
    return keenableSearch(query, maxResults, keenableKey);
  }
  if (!getEnv("TAVILY_API_KEY")) {
    throw new Error("KEENABLE_API_KEY or TAVILY_API_KEY not found in environment");
  }
  return tavilySearch(query, maxResults);
}
