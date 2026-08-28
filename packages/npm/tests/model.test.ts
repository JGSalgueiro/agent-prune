import { describe, it, expect } from "vitest";
import { task, tool, trajectory, toolCall } from "../src/model.js";

describe("model factories", () => {
  it("toolCall defaults args to empty object", () => {
    const c = toolCall("search");
    expect(c.name).toBe("search");
    expect(c.args).toEqual({});
  });

  it("trajectory applies pydantic-equivalent defaults", () => {
    const tj = trajectory();
    expect(tj.toolCalls).toEqual([]);
    expect(tj.steps).toBe(0);
    expect(tj.tokens).toBe(0);
    expect(tj.output).toBe("");
  });

  it("trajectory honors provided fields", () => {
    const tj = trajectory({
      toolCalls: [toolCall("x")],
      steps: 4,
      tokens: 99,
      output: "ok",
    });
    expect(tj.toolCalls).toHaveLength(1);
    expect(tj.steps).toBe(4);
    expect(tj.tokens).toBe(99);
    expect(tj.output).toBe("ok");
  });

  it("task defaults successCheck to null", () => {
    const t = task({ id: "t1", prompt: "p" });
    expect(t.successCheck).toBeNull();
  });

  it("task keeps a provided successCheck callable", () => {
    const t = task({ id: "t1", prompt: "p", successCheck: (tj) => tj.output === "ok" });
    expect(typeof t.successCheck).toBe("function");
    expect(t.successCheck!(trajectory({ output: "ok" }))).toBe(true);
  });

  it("tool carries an optional payload", () => {
    expect(tool("a").payload).toBeUndefined();
    expect(tool("a", 42).payload).toBe(42);
  });
});
