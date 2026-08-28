import { describe, it, expect } from "vitest";
import { successRate, successDelta } from "../src/harm.js";
import { task, trajectory } from "../src/model.js";

const correct = (tj: { output: string }) => tj.output === "correct";

describe("harm layer", () => {
  it("successRate is null without a success check", () => {
    const t = task({ id: "t1", prompt: "p" });
    expect(successRate(t, [trajectory({ output: "x" })])).toBeNull();
  });

  it("successRate is the fraction passing the check", () => {
    const t = task({ id: "t1", prompt: "p", successCheck: correct });
    const tjs = [
      trajectory({ output: "correct" }),
      trajectory({ output: "wrong" }),
      trajectory({ output: "correct" }),
      trajectory({ output: "correct" }),
    ];
    expect(successRate(t, tjs)).toBe(0.75);
  });

  it("successRate of empty list is zero", () => {
    const t = task({ id: "t1", prompt: "p", successCheck: correct });
    expect(successRate(t, [])).toBe(0);
  });

  it("successDelta is full-rate minus reduced-rate", () => {
    const t = task({ id: "t1", prompt: "p", successCheck: correct });
    const full = [trajectory({ output: "correct" }), trajectory({ output: "correct" })]; // 1.0
    const reduced = [trajectory({ output: "correct" }), trajectory({ output: "wrong" })]; // 0.5
    expect(successDelta(t, full, reduced)).toBe(0.5);
  });

  it("successDelta is null when there is no success check", () => {
    const t = task({ id: "t1", prompt: "p" });
    expect(successDelta(t, [trajectory()], [trajectory()])).toBeNull();
  });
});
