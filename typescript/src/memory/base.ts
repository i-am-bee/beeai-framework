/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { Message } from "@/backend/message.js";
import { FrameworkError, FrameworkErrorOptions } from "@/errors.js";
import { Serializable } from "@/internals/serializable.js";

export class MemoryError extends FrameworkError {}
export class MemoryFatalError extends MemoryError {
  constructor(message: string, errors?: Error[], options?: FrameworkErrorOptions) {
    super(message, errors, {
      isFatal: true,
      isRetryable: false,
      ...options,
    });
  }
}

export abstract class BaseMemory<TState = unknown> extends Serializable<TState> {
  abstract get messages(): readonly Message[];

  abstract add(message: Message, index?: number): Promise<void>;

  abstract delete(message: Message): Promise<boolean>;
  abstract reset(): void;

  async addMany(messages: Iterable<Message> | AsyncIterable<Message>, start?: number) {
    let counter = 0;
    for await (const msg of messages) {
      await this.add(msg, start === undefined ? undefined : start + counter);
      counter += 1;
    }
  }

  /** Replaces the stored history. If the new messages cannot be stored, puts the current ones back and rethrows. */
  async replace(messages: Iterable<Message> | AsyncIterable<Message>) {
    // The source can be a live view of this memory, so read it before the reset.
    const next: Message[] = [];
    for await (const msg of messages) {
      next.push(msg);
    }

    const restore = this.checkpoint();
    this.reset();
    try {
      await this.addMany(next);
    } catch (error) {
      await restore();
      throw error;
    }
  }

  /** Returns a function that puts the current history back. Override it if adding the messages again can fail. */
  protected checkpoint(): () => void | Promise<void> {
    const previous = [...this.messages];
    return async () => {
      this.reset();
      await this.addMany(previous);
    };
  }

  async deleteMany(messages: Iterable<Message> | AsyncIterable<Message>) {
    // A live history iterator must finish selecting before deletions change its source.
    const selected: Message[] = [];
    for await (const msg of messages) {
      selected.push(msg);
    }
    for (const msg of selected) {
      await this.delete(msg);
    }
  }

  async splice(start: number, deleteCount: number, ...items: Message[]) {
    const total = this.messages.length;

    start = start < 0 ? Math.max(total + start, 0) : start;
    deleteCount = Math.max(0, Math.min(deleteCount, total - start));

    const deletedItems = this.messages.slice(start, start + deleteCount);
    await this.deleteMany(deletedItems);
    await this.addMany(items, start);

    return deletedItems;
  }

  isEmpty() {
    return this.messages.length === 0;
  }

  asReadOnly() {
    return new ReadOnlyMemory(this);
  }

  [Symbol.iterator]() {
    return this.messages[Symbol.iterator]();
  }

  abstract loadSnapshot(state: TState): void;
  abstract createSnapshot(): TState;
}

export class ReadOnlyMemory<T extends BaseMemory = BaseMemory> extends BaseMemory<{ source: T }> {
  constructor(public readonly source: T) {
    super();
  }

  static {
    this.register();
  }

  // eslint-disable-next-line unused-imports/no-unused-vars
  async add(message: Message, index?: number) {}

  // eslint-disable-next-line unused-imports/no-unused-vars
  async delete(message: Message) {
    return false;
  }

  get messages(): readonly Message[] {
    return this.source.messages;
  }

  reset(): void {}

  createSnapshot() {
    return { source: this.source };
  }

  loadSnapshot(state: { source: T }) {
    Object.assign(this, state);
  }
}
