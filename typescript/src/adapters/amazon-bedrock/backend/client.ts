/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  createAmazonBedrock,
  AmazonBedrockProviderSettings,
  AmazonBedrockProvider,
} from "@ai-sdk/amazon-bedrock";
import { BackendClient } from "@/backend/client.js";
import { parseHeadersFromEnv, vercelFetcher } from "@/adapters/vercel/backend/utils.js";

export type AmazonBedrockClientSettings = AmazonBedrockProviderSettings;

export class AmazonBedrockClient extends BackendClient<
  AmazonBedrockClientSettings,
  AmazonBedrockProvider
> {
  protected create(): AmazonBedrockProvider {
    return createAmazonBedrock({
      ...this.settings,
      headers: {
        ...parseHeadersFromEnv("AWS_API_HEADERS"),
        ...this.settings?.headers,
      },
      fetch: vercelFetcher(this.settings?.fetch),
    });
  }
}
