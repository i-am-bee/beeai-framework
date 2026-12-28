/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { beforeEach, expect, vi } from "vitest";
import { SQLTool } from "@/tools/database/sql.js";
import { getMetadata } from "@/tools/database/metadata.js";
import { Sequelize } from "sequelize";

vi.mock("@/tools/database/metadata.js", () => ({
  getMetadata: vi.fn(),
}));

describe("SQLTool", () => {
  const mockSequelize = {
    query: vi.fn(),
    close: vi.fn(),
  };

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("Is a valid tool", () => {
    const tool = new SQLTool({
      provider: "sqlite",
      connection: {
        dialect: "sqlite",
        storage: "chinook.sqlite",
        logging: false,
      },
    });
    expect(tool).toBeInstanceOf(SQLTool);
    expect(SQLTool.isTool(tool)).toBe(true);
    expect(tool.name).toBeDefined();
    expect(tool.description).toBeDefined();
  });

  it("Executes a valid SELECT query", async () => {
    vi.mocked(getMetadata).mockResolvedValue("Table schema");

    mockSequelize.query.mockResolvedValueOnce([[{ id: 1, name: "John Doe" }]]);

    const tool = new SQLTool({
      provider: "sqlite",
      connection: {
        dialect: "sqlite",
        storage: "chinook.sqlite",
        logging: false,
      },
    });

    vi.spyOn(tool as any, "connection").mockResolvedValue(mockSequelize as unknown as Sequelize);

    const result = await tool.run({
      action: "QUERY",
      query: "SELECT * FROM users;",
    });

    expect(result.result.success).toBe(true);
    expect(result.result.results).toEqual([{ id: 1, name: "John Doe" }]);
    expect(mockSequelize.query).toHaveBeenCalledWith("SELECT * FROM users;");
  });

  it("Handles non-SELECT queries", async () => {
    const tool = new SQLTool({
      provider: "sqlite",
      connection: {
        dialect: "sqlite",
        storage: "chinook.sqlite",
        logging: false,
      },
    });

    const result = await tool.run({
      action: "QUERY",
      query: "DELETE FROM users;",
    });

    expect(result.result.success).toBe(false);
    expect(result.result.error).toBe("Invalid query. Only SELECT queries are allowed.");
  });

  it("Returns top-n query results", async () => {
    mockSequelize.query.mockResolvedValueOnce([
      [
        { id: 1, name: "John Doe" },
        { id: 2, name: "Jane Doe" },
      ],
    ]);

    const tool = new SQLTool({
      provider: "sqlite",
      connection: {
        dialect: "sqlite",
        storage: "chinook.sqlite",
        logging: false,
      },
    });

    vi.spyOn(tool as any, "connection").mockResolvedValue(mockSequelize as unknown as Sequelize);

    const result = await tool.run({
      action: "QUERY",
      query: "SELECT * FROM users;",
    });

    expect(result.result.results.length).toBe(2);
    expect(result.result.results).toEqual([
      { id: 1, name: "John Doe" },
      { id: 2, name: "Jane Doe" },
    ]);
  });

  describe("Single statement", () => {
    const run = async (dialect: "postgres" | "mssql", query: string) => {
      mockSequelize.query.mockResolvedValueOnce([[{ id: 1 }]]);
      const tool = new SQLTool({ provider: dialect, connection: { dialect, logging: false } });
      vi.spyOn(tool as any, "connection").mockResolvedValue(mockSequelize as unknown as Sequelize);
      const { result } = await tool.run({ action: "QUERY", query });
      mockSequelize.query.mockReset();
      return result;
    };

    it.each([
      "SELECT 1; DELETE FROM users",
      "select 1;delete from users;",
      "SHOW search_path; DROP TABLE users",
      "SELECT 'a'; DELETE FROM users WHERE name = 'b'",
      "SELECT ''';'; DELETE FROM users",
      "SELECT E'\\''; DELETE FROM users; --'",
      "SELECT $$'$$; DELETE FROM users; SELECT $$'$$",
      "SELECT 1 /* ' */; DELETE FROM users /* ' */",
      "SELECT 1 -- '\n; DELETE FROM users -- '",
      `SELECT 1 AS "'"; DELETE FROM users WHERE name = "'"`,
      "SELECT * INTO copy FROM users",
    ])("Rejects %j", async (query) => {
      expect(await run("postgres", query)).toMatchObject({
        success: false,
        error: expect.stringContaining("Only a single SELECT statement is allowed"),
      });
    });

    it.each([
      "SELECT 1; DELETE FROM users",
      "SELECT 1 DELETE FROM users",
      "SELECT 1DELETE FROM users",
      "SELECT 1e5DELETE FROM users",
      "SELECT $1DELETE FROM users",
      "SELECT 'a'DELETE FROM users",
      "SELECT [a]DELETE FROM users",
      "SELECT [a]]'] DELETE FROM users WHERE name = [b]]']",
      "SELECT 1; [sp_configure]",
      "SELECT 1\nEXEC sp_configure",
      "SELECT 1 /* /* */ ' */ DELETE FROM users --'",
      "SELECT 1 MERGE users USING other ON 1 = 1 WHEN MATCHED THEN DELETE",
      "SELECT * INTO copy FROM users",
    ])("Rejects %j in SQL Server", async (query) => {
      expect(await run("mssql", query)).toMatchObject({
        success: false,
        error: expect.stringContaining("Only a single SELECT statement is allowed"),
      });
    });

    it("Checks long queries quickly", async () => {
      const start = performance.now();
      await run("postgres", `SELECT 1${";".repeat(100_000)}${"\t".repeat(100_000)}x`);
      await run("mssql", `SELECT 1${"[".repeat(100_000)}`);
      expect(performance.now() - start).toBeLessThan(1000);
    });

    it.each([
      ["postgres", "SELECT * FROM users;"],
      ["postgres", "  SELECT * FROM users ; \n;"],
      ["postgres", "SELECT * FROM users WHERE note = 'first; it''s \"second\"; into'"],
      ["postgres", `SELECT "a;b" FROM users`],
      ["postgres", "SELECT id -- the key\nFROM users"],
      ["postgres", "SELECT name FROM users WHERE name ~ '^a$' AND id = 1"],
      ["postgres", "SELECT created, deleted FROM audit_update ORDER BY id DESC"],
      ["mssql", "SELECT TOP 5 [update], [set] FROM [dbo].[users];"],
      ["mssql", "SELECT [a]];update] FROM users"],
      ["mssql", "SELECT last_update, delete1 FROM users WHERE action = 'DELETE; DROP'"],
      ["mssql", "SELECT a.id FROM a INNER MERGE JOIN b ON a.id = b.id"],
    ] as const)("Accepts a single statement (%s): %j", async (dialect, query) => {
      expect(await run(dialect, query)).toMatchObject({ success: true, results: [{ id: 1 }] });
    });
  });
});
