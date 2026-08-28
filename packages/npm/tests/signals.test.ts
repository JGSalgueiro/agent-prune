import { describe, it, expect } from "vitest";
import {
  stepInflation,
  tokenInflation,
  invocationRate,
  trajectoryDrift,
} from "../src/signals.js";
import { trajectory, toolCall } from "../src/model.js";

describe("signals", () => {
  it("stepInflation is mean(full.steps) - mean(reduced.steps)", () => {
    const full = [trajectory({ steps: 6 }), trajectory({ steps: 8 })]; // mean 7
    const reduced = [trajectory({ steps: 3 }), trajectory({ steps: 3 })]; // mean 3
    expect(stepInflation(full, reduced)).toBe(4);
  });

  it("tokenInflation is mean(full.tokens) - mean(reduced.tokens)", () => {
    const full = [trajectory({ tokens: 300 })];
    const reduced = [trajectory({ tokens: 100 })];
    expect(tokenInflation(full, reduced)).toBe(200);
  });

  it("empty inputs yield zero inflation", () => {
    expect(stepInflation([], [])).toBe(0);
    expect(tokenInflation([], [])).toBe(0);
  });

  it("invocationRate is fraction of runs that used the named tool", () => {
    const tjs = [
      trajectory({ toolCalls: [toolCall("x")] }),
      trajectory({ toolCalls: [toolCall("y")] }),
      trajectory({ toolCalls: [toolCall("x"), toolCall("z")] }),
      trajectory({ toolCalls: [] }),
    ];
    expect(invocationRate(tjs, "x")).toBe(0.5);
    expect(invocationRate([], "x")).toBe(0);
  });

  it("trajectoryDrift is the fraction of paired runs whose call sequence differs", () => {
    const full = [
      trajectory({ toolCalls: [toolCall("a"), toolCall("b")] }),
      trajectory({ toolCalls: [toolCall("a")] }),
    ];
    const reduced = [
      trajectory({ toolCalls: [toolCall("a"), toolCall("b")] }), // same
      trajectory({ toolCalls: [toolCall("b")] }), // different
    ];
    expect(trajectoryDrift(full, reduced)).toBe(0.5);
  });

  it("trajectoryDrift pairs index-wise up to the shorter length", () => {
    const full = [
      trajectory({ toolCalls: [toolCall("a")] }),
      trajectory({ toolCalls: [toolCall("a")] }),
    ];
    const reduced = [trajectory({ toolCalls: [toolCall("b")] })]; // only 1
    expect(trajectoryDrift(full, reduced)).toBe(1); // 1 of 1 differs
    expect(trajectoryDrift([], [])).toBe(0);
  });
});
