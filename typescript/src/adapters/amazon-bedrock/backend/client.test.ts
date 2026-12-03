/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { createAmazonBedrock } from "@ai-sdk/amazon-bedrock";
import { AmazonBedrockClient } from "@/adapters/amazon-bedrock/backend/client.js";

vi.mock("@ai-sdk/amazon-bedrock", async (importOriginal) => {
  const mod = await importOriginal<typeof import("@ai-sdk/amazon-bedrock")>();
  return { ...mod, createAmazonBedrock: vi.fn(mod.createAmazonBedrock) };
});

describe("AmazonBedrockClient", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.mocked(createAmazonBedrock).mockClear();
  });

  it("reads extra headers from AWS_API_HEADERS", () => {
    vi.stubEnv("AWS_API_HEADERS", "X-Env=env,X-Shared=env");
    new AmazonBedrockClient({ region: "us-east-1", headers: { "X-Shared": "settings" } });
    expect(vi.mocked(createAmazonBedrock).mock.calls[0][0]?.headers).toEqual({
      "X-Env": "env",
      "X-Shared": "settings",
    });
  });
});
