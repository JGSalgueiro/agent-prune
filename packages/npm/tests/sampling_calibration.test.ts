import { describe, it, expect } from "vitest";
import { sprtUpdate } from "../src/sampling.js";

// Deterministic seedable PRNG (mulberry32) — we only need reproducibility, not
// parity with Python's Mersenne Twister.
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function runSprtStream(
  trueP: number,
  p0: number,
  p1: number,
  maxN = 500,
  seed = 0,
): { decision: string; n: number } {
  const rng = mulberry32(seed + 1);
  let successes = 0;
  for (let n = 1; n <= maxN; n++) {
    successes += rng() < trueP ? 1 : 0;
    const r = sprtUpdate(successes, n, p0, p1);
    if (r.decision !== "continue") return { decision: r.decision, n };
  }
  return { decision: "continue", n: maxN };
}

describe("SPRT calibration", () => {
  it("keeps type-1 error within bound when true rate == p0", () => {
    let wrong = 0;
    const trials = 200;
    for (let s = 0; s < trials; s++) {
      const { decision } = runSprtStream(0.5, 0.5, 0.8, 500, s);
      if (decision === "accept_h1") wrong += 1;
    }
    expect(wrong / trials).toBeLessThan(0.15);
  });

  it("has power to detect a true effect when true rate == p1", () => {
    let correct = 0;
    const trials = 200;
    for (let s = 0; s < trials; s++) {
      const { decision } = runSprtStream(0.8, 0.5, 0.8, 500, s);
      if (decision === "accept_h1") correct += 1;
    }
    expect(correct / trials).toBeGreaterThan(0.85);
  });
});
