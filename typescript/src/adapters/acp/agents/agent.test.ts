/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { createServer } from "node:http";
import { AddressInfo } from "node:net";
import { ACPAgent } from "@/adapters/acp/agents/agent.js";
import { UnconstrainedMemory } from "@/memory/unconstrainedMemory.js";

describe("ACPAgent", () => {
  it("can run after being cloned", async () => {
    const server = createServer((_req, res) => {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      const event = {
        type: "run.completed",
        run: { output: [{ parts: [{ content: "done" }] }] },
      };
      res.end(`data: ${JSON.stringify(event)}\n\n`);
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    try {
      const agent = new ACPAgent({
        url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
        agentName: "chat",
        memory: new UnconstrainedMemory(),
      });
      const cloned = await agent.clone();

      const response = await cloned.run({ input: "hello" });
      expect(response.result.text).toBe("done");
    } finally {
      server.closeAllConnections();
      await new Promise((resolve) => server.close(resolve));
    }
  });
});
