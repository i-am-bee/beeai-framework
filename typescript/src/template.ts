/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { FrameworkError, ValueError } from "@/errors.js";
import { ObjectLike, PlainObject } from "@/internals/types.js";
import { clone, isPlainObject, pickBy } from "remeda";
import Mustache from "mustache";
import { Serializable } from "@/internals/serializable.js";
import { z, ZodType } from "zod";
import { createSchemaValidator, toJsonSchema } from "@/internals/helpers/schema.js";
import type { SchemaObject, ValidateFunction } from "ajv";
import { getProp } from "@/internals/helpers/object.js";

type PostInfer<T> = T extends PlainObject
  ? {
      [K in keyof T]: T[K] extends Date ? string : T[K];
    }
  : T;
type InferValue<T> = T extends ZodType<infer A> ? PostInfer<A> : never;
export type PromptTemplateRenderFn<K extends ZodType> = (this: InferValue<K>) => any;

export type PromptTemplateRenderInput<T extends ZodType, T2 extends z.input<T> = z.input<T>> = {
  [K in Extract<keyof T2, string>]: T2[K] | PromptTemplateRenderFn<T> | undefined;
};

export interface PromptTemplateInput<T extends ZodType> {
  template: string;
  customTags?: [string, string];
  escape?: boolean;
  schema: SchemaObject;
  defaults?: Partial<InferValue<T>>;
  functions?: Record<string, PromptTemplateRenderFn<T>>;
}

type PromptTemplateConstructor<T extends ZodType, N> = N extends ZodType
  ? Omit<PromptTemplateInput<N>, "schema" | "functions" | "defaults"> & {
      schema: N;
      functions?: Record<string, PromptTemplateRenderFn<N | T>>;
      defaults?: Partial<InferValue<N | T>>;
    }
  : Omit<PromptTemplateInput<T>, "schema"> & { schema: T | SchemaObject };

type Customizer<T extends ZodType, N> =
  | ((config: Required<PromptTemplateInput<T>>) => PromptTemplateConstructor<T, N>)
  | ((config: Required<PromptTemplateInput<T>>) => void);

export class PromptTemplateError<T extends ZodType> extends FrameworkError {
  template: PromptTemplate<T>;

  constructor(message: string, template: PromptTemplate<T>, context?: ObjectLike) {
    super(message, [], {
      context,
    });
    this.template = template;
  }
}

export class ValidationPromptTemplateError<T extends ZodType> extends PromptTemplateError<T> {}

const isIncorrectlySerialized = (value: unknown): boolean =>
  Array.isArray(value)
    ? value.some(isIncorrectlySerialized)
    : typeof value !== "string" && /^\[object .+]$/.test(String(value));

export class PromptTemplate<T extends ZodType> extends Serializable {
  protected config: Required<PromptTemplateInput<T>>;

  public static functions = {
    trim: () => (text: string, render: (value: string) => string) => {
      return render(text).replace(/(,\s*$)/g, "");
    },
  };

  constructor(config: Omit<PromptTemplateInput<T>, "schema"> & { schema: T | SchemaObject }) {
    super();
    this.config = {
      ...config,
      defaults: (config.defaults ?? {}) as Partial<InferValue<T>>,
      schema: toJsonSchema(config.schema),
      escape: Boolean(config.escape),
      customTags: config.customTags ?? ["{{", "}}"],
      functions: {
        ...PromptTemplate.functions,
        ...config.functions,
      },
    };
  }

  static {
    this.register();
  }

  validateInput(input: unknown): asserts input is T {
    const validator = createSchemaValidator(this.config.schema, {
      coerceTypes: false,
    }) as ValidateFunction<T>;

    const success = validator(input);
    if (!success) {
      throw new ValidationPromptTemplateError(
        `Template cannot be rendered because input does not adhere to the template schema.`,
        this,
        {
          errors: validator.errors,
        },
      );
    }
  }

  fork(customizer: Customizer<T, SchemaObject>): PromptTemplate<T>;
  fork<R extends ZodType>(customizer: Customizer<T, R>): PromptTemplate<R>;
  fork<R extends ZodType>(
    customizer: Customizer<T, SchemaObject> | Customizer<T, R>,
  ): PromptTemplate<T | R> {
    const config = clone(this.config);
    const newConfig = customizer?.(config) ?? config;
    if (!isPlainObject(newConfig)) {
      throw new ValueError("Return type from customizer must be a config or nothing.");
    }
    return new PromptTemplate(newConfig);
  }

  update(input: Partial<PromptTemplateInput<T>>) {
    if (input.schema) {
      this.config.schema = input.schema;
    }
    if (input.template !== undefined) {
      this.config.template = input.template;
    }
    if (input.functions) {
      Object.assign(this.config.functions, input.functions);
    }
    if (input.defaults) {
      Object.assign(this.config.defaults, input.defaults);
    }
    if (input.escape !== undefined) {
      this.config.escape = input.escape;
    }
    if (input.customTags) {
      this.config.customTags = input.customTags;
    }
  }

  render(input: PromptTemplateRenderInput<T>): string {
    const updatedInput: typeof input = { ...input };
    Object.assign(
      updatedInput,
      pickBy(this.config.defaults, (_, k) => getProp(updatedInput, [k]) === undefined),
    );

    this.validateInput(updatedInput);
    const view: Record<string, any> = {
      ...this.config.functions,
      ...updatedInput,
    };

    // Check the inserted values, not the output: a text may legitimately contain "[object ...]".
    const assertSerialized = (value: unknown) => {
      if (isIncorrectlySerialized(value)) {
        throw new ValidationPromptTemplateError(
          "Rendered template contains incorrectly serialized value!",
          this,
          { value },
        );
      }
    };

    const writer = new Mustache.Writer();
    const unescapedValue = writer.unescapedValue.bind(writer);
    writer.unescapedValue = (token, context) => {
      const value = unescapedValue(token, context);
      assertSerialized(value);
      return value;
    };

    // Mustache stringifies the result of a section function itself, so check it before that.
    const renderSection = writer.renderSection.bind(writer);
    writer.renderSection = (token, context, ...rest) => {
      const lookup = context.lookup;
      // Applies only to the lookup of the section itself, not to the tags inside of it.
      context.lookup = (name) => {
        context.lookup = lookup;
        const value = context.lookup(name);
        if (typeof value !== "function") {
          return value;
        }
        return (...args: unknown[]) => {
          const result = value.apply(context.view, args);
          assertSerialized(result);
          return result;
        };
      };
      return renderSection(token, context, ...rest);
    };

    const output = writer.render(
      this.config.template,
      view,
      {},
      {
        tags: this.config.customTags,
        escape: (value) => {
          assertSerialized(value);
          return this.config.escape ? Mustache.escape(value) : value;
        },
      },
    );

    return output;
  }

  loadSnapshot(data: ReturnType<typeof this.createSnapshot>) {
    this.config = data.config;
  }

  createSnapshot() {
    return {
      config: this.config,
    };
  }
}

// eslint-disable-next-line @typescript-eslint/no-namespace
export namespace PromptTemplate {
  export type infer<T> = PromptTemplate<ZodType<T>>;
}
