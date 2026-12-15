/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { afterEach, describe, expect, it, vi } from "vitest";
import { SearXNGTool } from "@/tools/search/searXNGSearch.js";

describe("SearXNGTool", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.each(["C++ tutorial", "AT&T earnings", "C# async", "100% cotton", "a=b"])(
    "sends the query %j unchanged",
    async (query) => {
      const fetchMock = vi
        .spyOn(globalThis, "fetch")
        .mockResolvedValue(new Response(JSON.stringify({ results: [] }), { status: 200 }));

      const tool = new SearXNGTool({ baseUrl: "http://searxng.local/search", maxResults: 10 });
      await tool.run({ query });

      const url = new URL(String(fetchMock.mock.calls[0][0]));
      expect(url.searchParams.get("q")).toBe(query);
      expect(url.searchParams.get("format")).toBe("json");
    },
  );
});
