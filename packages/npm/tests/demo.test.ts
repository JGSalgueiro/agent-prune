// SMOKE TEST ONLY — this proves the plumbing connects, NOT that agent-prune
// detects real distraction. The demo agent is deterministic and rigged so
// slow_search always yields a wrong answer; ANY ablation framework would pass
// this. Real detection capability is established by Phase 0, never this test.
import { describe, it, expect } from "vitest";
import { TASKS, TOOLS, run } from "../examples/demo_agent.js";
import { CachedRunner } from "../src/runner.js";
import { audit } from "../src/audit.js";

describe("demo agent smoke test", () => {
  it("flags the planted distracting tool", () => {
    const report = audit(TASKS, TOOLS, new CachedRunner(run), 30);
    expect(report.changeOnly).toBe(false); // demo has success checks
    const bad = report.verdicts.find((v) => v.tool === "slow_search")!;
    expect(bad.verdict).toBe("cut"); // planted signal must be caught
  });
});
