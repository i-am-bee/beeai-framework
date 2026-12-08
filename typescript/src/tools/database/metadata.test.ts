/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it, vi } from "vitest";
import { Sequelize } from "sequelize";
import { getMetadata, Provider } from "@/tools/database/metadata.js";

describe("getMetadata", () => {
  // The catalog views list every schema, so a table name that exists in two schemas
  // (public.users and auth.users) must not pull in the other table's columns.
  it.each([
    ["postgres", /t\.table_schema\s*=\s*c\.table_schema/],
    ["mysql", /t\.table_schema\s*=\s*c\.table_schema/],
    ["mariadb", /t\.table_schema\s*=\s*c\.table_schema/],
    ["db2", /t\.tabschema\s*=\s*c\.tabschema/],
    ["oracle", /t\.owner\s*=\s*c\.owner/],
  ] as [Provider, RegExp][])(
    "joins %s columns on the table schema",
    async (provider, condition) => {
      const query = vi.fn().mockResolvedValue([[]]);
      await getMetadata({ query } as unknown as Sequelize, provider, "public");

      const sql: string = query.mock.calls[0][0];
      const join = sql.slice(sql.indexOf("JOIN"), sql.indexOf("WHERE"));
      expect(join).toMatch(condition);
    },
  );

  it("lists the columns of each table once", async () => {
    const query = vi.fn().mockResolvedValue([
      [
        { tableName: "users", columnName: "id", dataType: "integer" },
        { tableName: "users", columnName: "email", dataType: "text" },
      ],
    ]);
    const metadata = await getMetadata({ query } as unknown as Sequelize, "postgres", "public");
    expect(metadata).toBe("Table 'users' with columns: id (integer), email (text)");
  });
});
