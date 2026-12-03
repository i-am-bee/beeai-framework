/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { createVertex } from "@ai-sdk/google-vertex";
import { GoogleVertexClient } from "@/adapters/google-vertex/backend/client.js";

vi.mock("@ai-sdk/google-vertex", async (importOriginal) => {
  const mod = await importOriginal<typeof import("@ai-sdk/google-vertex")>();
  return { ...mod, createVertex: vi.fn(mod.createVertex) };
});

describe("GoogleVertexClient", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.mocked(createVertex).mockClear();
  });

  it("reads extra headers from GOOGLE_VERTEX_API_HEADERS", () => {
    vi.stubEnv("GOOGLE_VERTEX_API_HEADERS", "X-Env=env,X-Shared=env");
    new GoogleVertexClient({
      project: "test",
      location: "us-central1",
      headers: { "X-Shared": "settings" },
    });
    expect(vi.mocked(createVertex).mock.calls[0][0]?.headers).toEqual({
      "X-Env": "env",
      "X-Shared": "settings",
    });
  });
});
