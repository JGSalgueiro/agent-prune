import { describe, it, expect } from "vitest";
import { sprtUpdate } from "../src/sampling.js";

describe("sprtUpdate", () => {
  it("returns continue with zero samples", () => {
    const r = sprtUpdate(0, 0, 0.5, 0.75);
    expect(r.decision).toBe("continue");
    expect(r.logLikelihoodRatio).toBe(0.0);
    expect(r.n).toBe(0);
  });

  it("accepts H1 on a strong stream of successes", () => {
    // 8/8 successes with p0=0.5, p1=0.75 crosses the upper Wald boundary.
    const r = sprtUpdate(8, 8, 0.5, 0.75);
    expect(r.decision).toBe("accept_h1");
    expect(r.n).toBe(8);
  });

  it("accepts H0 on a long stream of failures", () => {
    const r = sprtUpdate(0, 20, 0.5, 0.75);
    expect(r.decision).toBe("accept_h0");
  });

  it("stays in continue for an ambiguous middle stream", () => {
    // ~60% success is genuinely between p0 and p1.
    const r = sprtUpdate(3, 5, 0.5, 0.75);
    expect(r.decision).toBe("continue");
  });

  it("cannot reach accept_h1 before 8 consecutive successes", () => {
    for (let n = 1; n <= 7; n++) {
      expect(sprtUpdate(n, n, 0.5, 0.75).decision).not.toBe("accept_h1");
    }
    expect(sprtUpdate(8, 8, 0.5, 0.75).decision).toBe("accept_h1");
  });
});
