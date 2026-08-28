import { describe, it, expect } from "vitest";
import { CachedRunner } from "../src/runner.js";
import { task, tool, trajectory, type Task, type Tool } from "../src/model.js";

describe("CachedRunner", () => {
  it("memoizes by (task, tool-set, seed) and does not recall the adapter", () => {
    let calls = 0;
    const adapter = () => {
      calls += 1;
      return trajectory({ steps: calls });
    };
    const runner = new CachedRunner(adapter);
    const t = task({ id: "t1", prompt: "p" });
    const tools = [tool("a")];

    const first = runner.run(t, tools, 0);
    const second = runner.run(t, tools, 0);
    expect(first).toBe(second);
    expect(calls).toBe(1);
    expect(runner.callCount).toBe(1);
  });

  it("treats tool-set order as irrelevant to the cache key", () => {
    let calls = 0;
    const adapter = () => {
      calls += 1;
      return trajectory();
    };
    const runner = new CachedRunner(adapter);
    const t = task({ id: "t1", prompt: "p" });
    runner.run(t, [tool("a"), tool("b")], 0);
    runner.run(t, [tool("b"), tool("a")], 0);
    expect(calls).toBe(1);
  });

  it("distinguishes different seeds", () => {
    let calls = 0;
    const adapter = () => {
      calls += 1;
      return trajectory();
    };
    const runner = new CachedRunner(adapter);
    const t = task({ id: "t1", prompt: "p" });
    runner.run(t, [tool("a")], 0);
    runner.run(t, [tool("a")], 1);
    expect(calls).toBe(2);
    expect(runner.callCount).toBe(2);
  });

  it("catches adapter throws, returns null, and increments failures", () => {
    const adapter = (_t: Task, _tools: Tool[]) => {
      throw new Error("boom");
    };
    const runner = new CachedRunner(adapter);
    const t = task({ id: "t1", prompt: "p" });
    const result = runner.run(t, [tool("a")], 0);
    expect(result).toBeNull();
    expect(runner.failures).toBe(1);
    expect(runner.callCount).toBe(1);
  });

  it("caches a failed (null) result too", () => {
    let calls = 0;
    const adapter = () => {
      calls += 1;
      throw new Error("boom");
    };
    const runner = new CachedRunner(adapter);
    const t = task({ id: "t1", prompt: "p" });
    runner.run(t, [tool("a")], 0);
    runner.run(t, [tool("a")], 0);
    expect(calls).toBe(1);
    expect(runner.failures).toBe(1);
  });
});
