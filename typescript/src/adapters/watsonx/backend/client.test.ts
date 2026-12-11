/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { WatsonxClient } from "@/adapters/watsonx/backend/client.js";

describe("WatsonxClient", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("reads the documented WATSONX_URL environment variable", () => {
    vi.stubEnv("WATSONX_BASE_URL", "");
    vi.stubEnv("WATSONX_URL", "https://custom.example.com");
    const client = new WatsonxClient({ apiKey: "key" });
    expect(client.instance.serviceUrl).toBe("https://custom.example.com");
  });

  it("gives WATSONX_BASE_URL precedence over WATSONX_URL", () => {
    vi.stubEnv("WATSONX_BASE_URL", "https://base.example.com");
    vi.stubEnv("WATSONX_URL", "https://custom.example.com");
    const client = new WatsonxClient({ apiKey: "key" });
    expect(client.instance.serviceUrl).toBe("https://base.example.com");
  });

  it("falls back to the us-south region", () => {
    vi.stubEnv("WATSONX_BASE_URL", "");
    vi.stubEnv("WATSONX_URL", "");
    vi.stubEnv("WATSONX_REGION", "");
    const client = new WatsonxClient({ apiKey: "key" });
    expect(client["settings"].baseUrl).toBe("https://us-south.ml.cloud.ibm.com");
  });

  it("builds the URL from WATSONX_REGION", () => {
    vi.stubEnv("WATSONX_BASE_URL", "");
    vi.stubEnv("WATSONX_URL", "");
    vi.stubEnv("WATSONX_REGION", "eu-de");
    const client = new WatsonxClient({ apiKey: "key" });
    expect(client["settings"].baseUrl).toBe("https://eu-de.ml.cloud.ibm.com");
  });
});
