/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { parseHeadersFromEnv, vercelFetcher } from "./utils.js";

describe("parseHeadersFromEnv", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it.each([
    ["Authorization=Bearer abc==", { Authorization: "Bearer abc==" }],
    ["X-Token=key=value=tail", { "X-Token": "key=value=tail" }],
    [" X-Token = abc== , X-Other = value ", { "X-Token": "abc==", "X-Other": "value" }],
    ["X-Empty=,invalid,X-Other=value", { "X-Empty": "", "X-Other": "value" }],
    ["", {}],
    [undefined, {}],
  ])("parses %s", (value, expected) => {
    vi.stubEnv("OPENAI_API_HEADERS", value);
    expect(parseHeadersFromEnv("OPENAI_API_HEADERS")).toEqual(expected);
  });
});

describe("vercelFetcher", () => {
  const encodedBody = () =>
    JSON.stringify({
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "#custom_role#developer#" },
            { type: "text", text: "Follow instructions" },
          ],
        },
      ],
    });

  it.each<[string, HeadersInit]>([
    ["plain object with exact application/json", { "content-type": "application/json" }],
    ["plain object with charset parameter", { "Content-Type": "application/json; charset=utf-8" }],
    [
      "plain object with uppercase header name and value",
      { "CONTENT-TYPE": "Application/JSON; charset=UTF-8" },
    ],
    ["Headers instance", new Headers({ "Content-Type": "application/json; charset=utf-8" })],
    ["header tuple array", [["Content-Type", "application/json; charset=utf-8"]]],
  ])("unmasks custom messages for %s", async (_label, headers) => {
    const mockFetch = vi.fn<typeof fetch>().mockResolvedValue(new Response("ok"));
    const fetcher = vercelFetcher(mockFetch);

    await fetcher("https://example.com/v1/chat/completions", {
      method: "POST",
      headers,
      body: encodedBody(),
    });

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [, passedOptions] = mockFetch.mock.calls[0];
    expect(JSON.parse(passedOptions?.body as string)).toEqual({
      messages: [{ role: "developer", content: "Follow instructions" }],
    });
  });

  it("leaves non-JSON requests untouched", async () => {
    const mockFetch = vi.fn<typeof fetch>().mockResolvedValue(new Response("ok"));
    const fetcher = vercelFetcher(mockFetch);
    const rawBody = "not json";

    await fetcher("https://example.com/upload", {
      method: "POST",
      headers: { "Content-Type": "text/plain; charset=utf-8" },
      body: rawBody,
    });

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [, passedOptions] = mockFetch.mock.calls[0];
    expect(passedOptions?.body).toBe(rawBody);
  });
});
