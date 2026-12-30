/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { PromptTemplateError, PromptTemplate, ValidationPromptTemplateError } from "@/template.js";
import { z, ZodType } from "zod";

describe("Prompt Template", () => {
  describe("Rendering", () => {
    it.each([1, "1", true, false, "Hey!"])("Handles primitives (%s)", (value) => {
      const template = new PromptTemplate({
        schema: z.object({
          value: z.union([z.number(), z.string(), z.boolean()]),
        }),
        template: `Input: {{value}}!`,
      });

      expect(template.render({ value })).toStrictEqual(`Input: ${value}!`);
    });

    it.each([[[]], [[1, 2, 3]], [["a", "b", "c"]]])("Handles arrays (%s)", (values) => {
      const template = new PromptTemplate({
        schema: z.object({
          values: z.array(z.any()),
        }),
        template: `Input: {{#values}}{{.}}{{/values}}`,
      });

      expect(template.render({ values })).toStrictEqual(`Input: ${values.join("")}`);
    });

    it.each([[[{ name: "Tomas" }, { name: "Lukas" }, { name: "Alex" }]], [[]], [[{}]]])(
      "Handles plain objects (%s)",
      (values) => {
        const template = new PromptTemplate({
          schema: z.object({
            values: z.array(z.record(z.string())),
          }),
          template: `{{#values}}Name: {{name}}\n{{/values}}`,
        });

        expect(template.render({ values })).toMatch(
          values.map((value: any) => `Name: ${value?.name ?? ""}\n`).join(""),
        );
      },
    );

    it("Handles multiple occurrences of same variable", () => {
      const template = new PromptTemplate({
        schema: z.object({
          firstName: z.string(),
          lastName: z.string(),
        }),
        template: `First Name: {{firstName}}. Last Name {{lastName}}. Full Name: {{firstName}} {{lastName}}.`,
      });
      expect(template.render({ firstName: "A", lastName: "B" })).toMatchInlineSnapshot(
        `"First Name: A. Last Name B. Full Name: A B."`,
      );
    });

    it("Uses the value from defaults", () => {
      const template = new PromptTemplate({
        schema: z.object({
          name: z.string().default("Alex"),
        }),
        template: `{{name}}`,
      });
      expect(template.render({ name: undefined })).toStrictEqual("Alex");
    });
  });

  describe("Validation", () => {
    it.each([null, undefined])("Validates required variables (%s)", (value) => {
      const template = new PromptTemplate({
        schema: z.object({
          value: z.string(),
        }),
        template: `Input: {{value}}!`,
      });

      expect(() => template.render({ value: value as any })).toThrowError(PromptTemplateError);
    });

    it.each([null, undefined])("Validates only required variables (%s)", (value) => {
      const template = new PromptTemplate({
        schema: z.object({
          value: z.string().nullish(),
        }),
        template: `Input: {{value}}!`,
      });

      expect(template.render({ value })).toBeTruthy();
    });

    it.each([
      [
        {
          template: `{{#value}}{{.}}{{/value}}`,
          values: [true, false, {}, new Map(), new Set(), "", 1, false],
        },
      ],
      [
        {
          template: `{{value}}`,
          values: [{}, [], new Map(), new Set()],
        },
      ],
      [
        {
          template: `{{value}}`,
          values: [() => ({})],
        },
      ],
    ])("Throws wrong data-type is passed (%s)", ({ template: templateRaw, values }) => {
      const template = new PromptTemplate({
        schema: z.object({ value: z.string().min(1) }),
        template: templateRaw,
      });

      for (const value of values) {
        expect(() => template.render({ value: value as any })).toThrowError(
          ValidationPromptTemplateError,
        );
      }
    });
  });

  describe("Serialization", () => {
    const schema = z.object({ value: z.any() });

    it.each(["{{value}}", "{{{value}}}", "{{&value}}"])("Throws on an object in %s", (template) => {
      for (const value of [{ a: 1 }, [{ a: 1 }], ["a", { a: 1 }], new Map()]) {
        for (const escape of [true, false]) {
          expect(() => new PromptTemplate({ schema, template, escape }).render({ value })).toThrow(
            ValidationPromptTemplateError,
          );
        }
      }
    });

    it.each(["{{value}}", "{{{value}}}", "{{#value}}{{.}}{{/value}}"])(
      "Keeps a text that looks like a serialized object in %s",
      (template) => {
        for (const value of [
          "Why does my page show [object Object]?",
          "Summarize the [object storage](https://example.com/storage) docs",
          ["[object Object]"],
        ]) {
          expect(new PromptTemplate({ schema, template }).render({ value })).toBe(String(value));
        }
      },
    );

    it("Keeps a template that contains such a text", () => {
      const template = new PromptTemplate({
        schema,
        template: "Never print [object Object]. {{value}}",
      });
      expect(template.render({ value: "Hi" })).toBe("Never print [object Object]. Hi");
    });

    describe("Section functions", () => {
      const render = (fn: () => any, template = "{{#fn}}text{{/fn}}", value: unknown = null) =>
        new PromptTemplate({ schema, template, functions: { fn } }).render({ value });

      it.each([
        ["an object", { a: 1 }],
        ["a nested object", { a: { b: 1 } }],
        ["an array of objects", [{ a: 1 }]],
        ["a nested array of objects", ["a", [{ a: 1 }]]],
        ["a map", new Map()],
        ["a promise", Promise.resolve("a")],
      ])("Throws on %s", (_, result) => {
        for (const template of [
          "{{#fn}}{{/fn}}",
          "{{#value}}{{#fn}}text{{/fn}}{{/value}}",
          "{{^missing}}{{#fn}}text{{/fn}}{{/missing}}",
        ]) {
          expect(() => render(() => () => result, template, [true])).toThrow(
            ValidationPromptTemplateError,
          );
        }
      });

      it("Throws on an object in a section rendered by another function", () => {
        const template = new PromptTemplate({
          schema: z.object({}),
          template: "{{#trim}}{{#fn}}{{/fn}}{{/trim}}",
          functions: { trim: PromptTemplate.functions.trim, fn: () => () => ({ a: 1 }) },
        });
        expect(() => template.render({})).toThrow(ValidationPromptTemplateError);
      });

      it.each([
        ["[object Object]", "[object Object]"],
        [["[object Object]", "b"], "[object Object],b"],
        [undefined, ""],
        [null, ""],
        [false, "false"],
        [0, "0"],
        [42, "42"],
        [["a", ["b", 1]], "a,b,1"],
      ])("Keeps %j", (result, expected) => {
        expect(render(() => () => result)).toBe(expected);
      });

      it("Preserves the context and calls the function once", () => {
        const fn = vi.fn(function (this: any) {
          const outer = this.value;
          return function (this: any, text: string, render: (value: string) => string) {
            return `${outer}|${this.value}|${text}|${render(text)}`;
          };
        });
        expect(render(fn, "{{#fn}}<{{value}}>{{/fn}}", "[object Object]")).toBe(
          "[object Object]|[object Object]|<{{value}}>|<[object Object]>",
        );
        expect(fn).toHaveBeenCalledTimes(1);
      });
    });
  });

  describe("Functions", () => {
    it("Trims", () => {
      const template = new PromptTemplate({
        template: `{{#trim}}{{names}},{{/trim}}`,
        schema: z.object({
          names: z.array(z.string()),
        }),
      });
      expect(template.render({ names: ["Tomas", "Alex"] })).toMatchInlineSnapshot(`"Tomas,Alex"`);
    });

    it("Custom function", () => {
      const template = new PromptTemplate({
        template: [`Name: {{name}}`, `User Name: {{userName}}`].join("\n"),
        schema: z.object({ name: z.string() }),
        functions: {
          userName: function () {
            return this.name.replaceAll(" ", "-").toLowerCase().trim();
          },
        },
      });
      expect(
        template.render({
          name: "John Doe",
        }),
      ).toMatchInlineSnapshot(`
        "Name: John Doe
        User Name: john-doe"
      `);
    });
  });

  describe("Customization", () => {
    const createTemplate = () => {
      return new PromptTemplate({
        template: `Hello <<name>>!`,
        schema: z.object({
          name: z.string(),
        }),
        customTags: ["<<", ">>"],
        escape: false,
      });
    };

    it("Clones", async () => {
      const template = createTemplate();
      const cloned = await template.clone();
      expect(cloned).toEqual(template);
    });

    it.each([
      <T extends ZodType>(template: PromptTemplate<T>) =>
        template.fork((config) => ({
          ...config,
          template: "Hi {{name}}!",
          customTags: ["{{", "}}"],
          functions: { formatDate: () => "Today" },
        })),
      <T extends ZodType>(template: PromptTemplate<T>) =>
        template.fork((config) => {
          config.template = "Hi {{name}}!";
          config.customTags = ["{{", "}}"];
        }),
    ])("Forks", (forkFn) => {
      const template = new PromptTemplate({
        template: `Hello <<name>>!`,
        schema: z.object({
          name: z.string(),
        }),
        customTags: ["<<", ">>"],
        escape: false,
      });
      const forked = forkFn(template);
      expect(template.render({ name: "Tomas" })).toEqual("Hello Tomas!");
      expect(forked.render({ name: "Tomas" })).toEqual("Hi Tomas!");
    });
  });
  test("Custom function", () => {
    const template = new PromptTemplate({
      schema: z.object({
        input: z.string(),
        meta: z
          .object({
            createdAt: z.string().datetime(),
          })
          .optional(),
      }),
      functions: {
        formatMeta: function () {
          return [`Created At: ${this.meta?.createdAt ?? "unknown"}`].filter(Boolean).join("\n");
        },
      },
      template: `Message: {{input}}\n\n{{formatMeta}}`,
    });

    expect(
      template.render({
        input: "Who are you?",
        meta: {
          createdAt: new Date("2024-09-10T17:55:44.947Z").toISOString(),
        },
      }),
    ).toMatchInlineSnapshot(`
      "Message: Who are you?

      Created At: 2024-09-10T17:55:44.947Z"
    `);
  });
});
