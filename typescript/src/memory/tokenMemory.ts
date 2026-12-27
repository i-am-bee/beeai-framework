/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { BaseMemory, MemoryFatalError } from "@/memory/base.js";
import { shallowCopy } from "@/serializer/utils.js";
import { removeFromArray } from "@/internals/helpers/array.js";
import { map, omitBy, sum } from "remeda";
import { ensureRange } from "@/internals/helpers/number.js";
import { AssistantMessage, Message, ToolMessage } from "@/backend/message.js";

export interface Handlers {
  estimate: (messages: Message) => number;
  tokenize: (messages: Message[]) => Promise<number>;
  removalSelector: (messages: Message[]) => Message;
}

// The text a message puts into the prompt. `msg.text` leaves out tool calls and tool results.
function promptText(msg: Message): string {
  if (msg instanceof AssistantMessage) {
    return (
      msg.text +
      msg
        .getToolCalls()
        .map((call) => `${call.toolName}${JSON.stringify(call.input) ?? ""}`)
        .join("")
    );
  }
  if (msg instanceof ToolMessage) {
    return (
      msg.text +
      msg
        .getToolResults()
        .map((result) => JSON.stringify(result.output) ?? "")
        .join("")
    );
  }
  return msg.text;
}

const hasToolCalls = (msg: Message | undefined) =>
  msg instanceof AssistantMessage && msg.getToolCalls().length > 0;

// The span of the tool exchange the message at `index` belongs to (the message alone if none): a run of consecutive
// assistant messages with tool calls and the tool messages that answer them. Chat APIs (OpenAI, Anthropic) reject a
// tool result without its call, so the memory evicts an exchange as a whole.
function toolExchange(messages: Message[], index: number): [number, number] {
  let start = index;
  while (start > 0 && messages[start] instanceof ToolMessage) {
    start--;
  }
  while (start > 0 && hasToolCalls(messages[start]) && hasToolCalls(messages[start - 1])) {
    start--;
  }
  if (!hasToolCalls(messages[start])) {
    return [index, index + 1];
  }
  let end = start;
  while (end < messages.length && hasToolCalls(messages[end])) {
    end++;
  }
  while (end < messages.length && messages[end] instanceof ToolMessage) {
    end++;
  }
  return index < end ? [start, end] : [index, index + 1];
}

// The tool exchange that a tool message inserted at `position` joins (empty if none). These messages must not be
// evicted to make room for it, or the result would be stored without its call.
function joinedExchange(messages: Message[], position: number, message: Message): Message[] {
  if (!(message instanceof ToolMessage) || position === 0) {
    return [];
  }
  const [start, end] = toolExchange(messages, position - 1);
  return hasToolCalls(messages[start]) ? messages.slice(start, end) : [];
}

const simpleEstimate: Handlers["estimate"] = (msg: Message) =>
  Math.ceil(promptText(msg).length / 4);
const simpleTokenize: Handlers["tokenize"] = async (msgs: Message[]) =>
  sum(map(msgs, simpleEstimate)); // TODO

// Left out of snapshots: a deserialized function is rebuilt from its source without this
// module's scope, so it would fail with "promptText is not defined".
const defaultHandlers: Handlers = {
  estimate: (msg) => Math.ceil((msg.role.length + promptText(msg).length) / 4),
  tokenize: simpleTokenize,
  removalSelector: (messages) => messages[0],
};

export interface TokenMemoryInput {
  maxTokens?: number;
  syncThreshold?: number;
  capacityThreshold?: number;
  handlers?: Partial<Handlers>;
}

interface TokenByMessage {
  tokensCount: number;
  dirty: boolean;
}

interface TokenMemoryState {
  messages: Message[];
  metas: [Message, TokenByMessage | undefined][];
}

export class TokenMemory extends BaseMemory {
  public readonly messages: Message[] = [];

  protected threshold;
  protected syncThreshold;
  protected maxTokens: number | null = null;
  protected tokensByMessage = new WeakMap<Message, TokenByMessage>();
  public readonly handlers: Handlers;

  constructor(config: TokenMemoryInput = {}) {
    super();
    this.maxTokens = config.maxTokens ?? null;
    this.threshold = config.capacityThreshold ?? 0.75;
    this.syncThreshold = config.syncThreshold ?? 0.25;
    this.handlers = {
      ...config?.handlers,
      estimate: config?.handlers?.estimate || defaultHandlers.estimate,
      tokenize: config?.handlers?.tokenize || defaultHandlers.tokenize,
      removalSelector: config.handlers?.removalSelector || defaultHandlers.removalSelector,
    };
    if (!(this.threshold > 0 && this.threshold <= 1)) {
      throw new TypeError('"capacityThreshold" must be a number in range (0, 1>');
    }
  }

  static {
    this.register();
  }

  get tokensUsed(): number {
    return sum(this.messages.map((msg) => this.tokensByMessage.get(msg)!.tokensCount!));
  }

  get isDirty(): boolean {
    return this.messages.some((msg) => this.tokensByMessage.get(msg)?.dirty !== false);
  }

  async add(message: Message, index?: number) {
    if (this.maxTokens === null) {
      // TODO: improve
      this.maxTokens = 128_000;
    }

    const meta = this.tokensByMessage.has(message)
      ? this.tokensByMessage.get(message)!
      : { tokensCount: this.handlers.estimate(message), dirty: true };

    if (meta.tokensCount > this.maxTokens) {
      throw new MemoryFatalError(
        `Retrieved message (${meta.tokensCount} tokens) cannot fit inside current memory (${this.maxTokens} tokens)`,
      );
    }

    // add() either succeeds or leaves the memory unchanged. A failure after eviction has started (an invalid or
    // failing removalSelector, or the automatic sync rejecting the new message) restores the evicted messages and
    // does not keep the rejected one, which would otherwise make every later add() fail.
    const state = this.captureState(message);
    try {
      // Evict existing messages until the incoming one fits within the configured capacity
      // budget (the absolute limit scaled by capacityThreshold).
      const capacity = this.maxTokens * this.threshold;
      const position = ensureRange(index ?? this.messages.length, {
        min: 0,
        max: this.messages.length,
      });
      const joined = joinedExchange(this.messages, position, message);
      while (this.messages.length > 0 && this.tokensUsed > capacity - meta.tokensCount) {
        const messageToDelete = this.handlers.removalSelector(this.messages);
        if (joined.includes(messageToDelete)) {
          break; // over budget until the exchange is complete, rather than strand the result
        }
        const exists = messageToDelete ? await this.evict(messageToDelete) : false;

        if (!messageToDelete || !exists) {
          throw new MemoryFatalError('The "removalSelector" handler must return a valid message!');
        }
      }

      this.tokensByMessage.set(message, meta);

      index = ensureRange(index ?? this.messages.length, { min: 0, max: this.messages.length });
      this.messages.splice(index, 0, message);

      if (this.isDirty && this.tokensUsed / this.maxTokens >= this.syncThreshold) {
        await this.sync();
      }
    } catch (error) {
      this.restoreState(state);
      throw error;
    }
  }

  // Deletes a message chosen by the removalSelector together with the rest of its tool exchange.
  protected async evict(message: Message): Promise<boolean> {
    const index = this.messages.indexOf(message);
    if (index === -1) {
      return false;
    }
    const [start, end] = toolExchange(this.messages, index);
    for (const msg of this.messages.slice(start, end)) {
      await this.delete(msg);
    }
    return true;
  }

  async delete(message: Message) {
    return removeFromArray(this.messages, message);
  }

  async sync() {
    const state = this.captureState();

    try {
      const messages = [...this.messages];
      const synchronized = await Promise.all(
        messages.map(async (msg) => {
          const cache = this.tokensByMessage.get(msg);
          if (cache?.dirty !== false) {
            const tokensCount = await this.handlers.tokenize([msg]);
            return { tokensCount, dirty: false };
          }
          return cache;
        }),
      );

      messages.forEach((msg, index) => this.tokensByMessage.set(msg, synchronized[index]!));
      this.messages.length = 0;
      await this.addMany(messages);
    } catch (error) {
      this.restoreState(state);
      throw error;
    }
  }

  protected override checkpoint() {
    // Adding the messages again would call the tokenizer, which may be what failed.
    const state = this.captureState();
    return () => this.restoreState(state);
  }

  private captureState(...pending: Message[]): TokenMemoryState {
    const messages = [...this.messages];
    return {
      messages,
      metas: [...messages, ...pending].map((msg) => [msg, this.tokensByMessage.get(msg)]),
    };
  }

  private restoreState({ messages, metas }: TokenMemoryState) {
    this.messages.length = 0;
    // Push one by one: spreading a long history into push() can exceed the argument limit.
    for (const msg of messages) {
      this.messages.push(msg);
    }
    for (const [msg, meta] of metas) {
      if (meta) {
        this.tokensByMessage.set(msg, meta);
      } else {
        this.tokensByMessage.delete(msg);
      }
    }
  }

  reset() {
    for (const msg of this.messages) {
      this.tokensByMessage.delete(msg);
    }
    this.messages.length = 0;
  }

  stats() {
    return {
      tokensUsed: this.tokensUsed,
      maxTokens: this.maxTokens,
      messagesCount: this.messages.length,
      isDirty: this.isDirty,
    };
  }

  createSnapshot() {
    return {
      threshold: this.threshold,
      syncThreshold: this.syncThreshold,
      messages: shallowCopy(this.messages),
      handlers: omitBy(this.handlers, (handler, key) => handler === defaultHandlers[key]),
      maxTokens: this.maxTokens,
      tokensByMessage: this.messages
        .map((message) => [message, this.tokensByMessage.get(message)])
        .filter(([_, value]) => value !== undefined) as [Message, number][],
    };
  }

  loadSnapshot({ tokensByMessage, handlers, ...state }: ReturnType<typeof this.createSnapshot>) {
    Object.assign(this, state, {
      handlers: { ...defaultHandlers, ...handlers },
      tokensByMessage: new WeakMap(tokensByMessage),
    });
  }
}
