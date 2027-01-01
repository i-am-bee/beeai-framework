/**
 * Copyright 2025 © BeeAI a Series of LF Projects, LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { verifyDeserialization } from "@tests/e2e/utils.js";
import { SlidingCache } from "@/cache/slidingCache.js";
import { Task } from "promise-based-task";
import { beforeEach } from "vitest";

describe("SlidingCache", () => {
  beforeEach(() => {
    vitest.useFakeTimers();
  });

  it("Handles basic operations", async () => {
    const instance = new SlidingCache({
      ttl: 5000,
      size: 10,
    });
    await instance.set("1", 1);
    await instance.set("2", 2);
    await expect(instance.has("1")).resolves.toBe(true);
    await expect(instance.get("1")).resolves.toBe(1);
    await expect(instance.size()).resolves.toBe(2);
    await instance.delete("1");
    await expect(instance.size()).resolves.toBe(1);
    await instance.clear();
    await expect(instance.size()).resolves.toBe(0);
  });

  it("Removes old entries", async () => {
    const instance = new SlidingCache({
      ttl: 2500,
      size: 10,
    });

    await instance.set("1", 1);
    await vitest.advanceTimersByTimeAsync(1500);
    await expect(instance.size()).resolves.toBe(1);
    await expect(instance.has("1")).resolves.toBe(true);
    await expect(instance.get("1")).resolves.toBe(1);

    await vitest.advanceTimersByTimeAsync(2000);
    await expect(instance.has("1")).resolves.toBe(false);
    await expect(instance.get("1")).resolves.toBe(undefined);

    await instance.clear();
  });

  it("Serializes", async () => {
    const instance = new SlidingCache({
      ttl: 5000,
      size: 10,
    });
    await instance.set("1", 1);
    await instance.set("2", 2);
    await instance.set("3", 3);
    const serialized = await instance.serialize();
    const deserialized = await SlidingCache.fromSerialized(serialized);
    verifyDeserialization(instance, deserialized);
  });

  it("Keeps the entries of a clone separate", async () => {
    const original = new SlidingCache<number>({ size: 2, ttl: 5000 });
    await original.set("1", 1);
    await original.set("2", 2);

    const clone = await original.clone();
    await expect(clone.get("1")).resolves.toBe(1);

    // The clone keeps the size limit and drops only its own oldest entry.
    await clone.set("3", 3);
    await expect(clone.has("1")).resolves.toBe(false);
    await expect(original.has("1")).resolves.toBe(true);
    await expect(original.has("3")).resolves.toBe(false);

    await original.clear();
    await expect(clone.size()).resolves.toBe(2);

    // The clone keeps the ttl too.
    await vitest.advanceTimersByTimeAsync(5001);
    await expect(clone.size()).resolves.toBe(0);
  });

  it("Does not reject a pending task of the original when a clone is cleared", async () => {
    const original = new SlidingCache<Task<number>>({ size: 10 });
    const task = new Task<number>();
    await original.set("done", Task.resolve(1));
    await original.set("pending", task);

    const clone = await original.clone();
    await expect(clone.has("done")).resolves.toBe(true);
    await expect(clone.has("pending")).resolves.toBe(false);

    await clone.clear();
    task.resolve(2);
    await expect(original.get("pending")).resolves.toBe(2);
  });
});
