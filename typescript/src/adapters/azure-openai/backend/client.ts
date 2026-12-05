/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { AzureOpenAIProvider, AzureOpenAIProviderSettings, createAzure } from "@ai-sdk/azure";
import { getEnv } from "@/internals/env.js";
import { BackendClient } from "@/backend/client.js";
import { parseHeadersFromEnv, vercelFetcher } from "@/adapters/vercel/backend/utils.js";

export type AzureOpenAIClientSettings = AzureOpenAIProviderSettings;

// The Python adapter takes these as the resource endpoint (https://<resource>.openai.azure.com/),
// while the AI SDK expects the URL to include the /openai path.
function getBaseURLFromPythonEnv(): string | undefined {
  const endpoint = (getEnv("AZURE_OPENAI_API_BASE") || getEnv("AZURE_API_BASE"))?.replace(
    /\/+$/,
    "",
  );
  if (!endpoint) {
    return undefined;
  }
  return /\/openai(\/v1)?$/i.test(endpoint) ? endpoint : `${endpoint}/openai`;
}

export class AzureOpenAIClient extends BackendClient<
  AzureOpenAIClientSettings,
  AzureOpenAIProvider
> {
  protected create(): AzureOpenAIProvider {
    return createAzure({
      ...this.settings,
      apiKey: this.settings.apiKey || getEnv("AZURE_OPENAI_API_KEY"),
      baseURL:
        this.settings.baseURL || getEnv("AZURE_OPENAI_API_ENDPOINT") || getBaseURLFromPythonEnv(),
      resourceName: this.settings.resourceName || getEnv("AZURE_OPENAI_API_RESOURCE"),
      apiVersion: this.settings.apiVersion || getEnv("AZURE_OPENAI_API_VERSION"),
      headers: {
        ...parseHeadersFromEnv(
          getEnv("AZURE_OPENAI_API_HEADERS") ? "AZURE_OPENAI_API_HEADERS" : "AZURE_API_HEADERS",
        ),
        ...this.settings?.headers,
      },
      fetch: vercelFetcher(this.settings?.fetch),
    });
  }
}
