import { describe, it, expect } from "vitest";
import { renderJson, renderText } from "../src/report.js";
import type { AuditReport } from "../src/audit.js";

const changeOnlyReport: AuditReport = {
  nTasks: 1,
  nTools: 1,
  changeOnly: true,
  verdicts: [
    {
      tool: "slow_search",
      verdict: "watch",
      confidence: "high",
      hasOutcomeSignal: false,
      stepInflation: 2,
      tokenInflation: 100,
      trajectoryDrift: 1,
      successDelta: null,
      evidence: "drift=1.00, step_inflation=2.00, token_inflation=100.0 (change-only)",
    },
  ],
};

const harmReport: AuditReport = {
  nTasks: 2,
  nTools: 1,
  changeOnly: false,
  verdicts: [
    {
      tool: "bad",
      verdict: "cut",
      confidence: "high",
      hasOutcomeSignal: true,
      stepInflation: 3,
      tokenInflation: 100,
      trajectoryDrift: 1,
      successDelta: 0.5,
      evidence: "success_delta=0.50, per-task sprt=accept_h1 (helped 30/30)",
    },
  ],
};

describe("report rendering", () => {
  it("renderJson round-trips the report", () => {
    const parsed = JSON.parse(renderJson(harmReport));
    expect(parsed).toEqual(harmReport);
  });

  it("renderText includes the change-only disclaimer when applicable", () => {
    const text = renderText(changeOnlyReport);
    expect(text).toContain("[CHANGE-ONLY: no outcome signal");
    expect(text).toContain("slow_search");
    expect(text).toContain("watch");
  });

  it("renderText omits the disclaimer for harm reports", () => {
    const text = renderText(harmReport);
    expect(text).not.toContain("CHANGE-ONLY");
    expect(text).toContain("Tool audit — 2 tasks, 1 tools");
    expect(text).toContain("cut");
  });
});
