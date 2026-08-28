import { describe, it, expect } from "vitest";
import { CachedRunner } from "../src/runner.js";
import { audit } from "../src/audit.js";
import { task, tool, trajectory, toolCall, type Task, type Tool } from "../src/model.js";

// Deterministic fake agent: tool "bad" causes wrong output when present.
function fakeAdapter(_task: Task, tools: Tool[]) {
  const names = new Set(tools.map((t) => t.name));
  if (names.has("bad")) {
    return trajectory({ toolCalls: [toolCall("bad")], steps: 6, tokens: 200, output: "wrong" });
  }
  return trajectory({ toolCalls: [toolCall("good")], steps: 3, tokens: 100, output: "correct" });
}

const correct = (tj: { output: string }) => tj.output === "correct";

describe("audit", () => {
  it("marks change-only and watches every tool when no success checks exist", () => {
    const tasks = [task({ id: "t1", prompt: "p" })]; // no successCheck
    const tools = [tool("good"), tool("bad")];
    const report = audit(tasks, tools, new CachedRunner(fakeAdapter), 5);
    expect(report.changeOnly).toBe(true);
    expect(report.verdicts.every((v) => v.verdict === "watch")).toBe(true);
    expect(report.verdicts.every((v) => v.hasOutcomeSignal === false)).toBe(true);
  });

  it("cuts a harmful tool when a success check is present", () => {
    const tasks = [task({ id: "t1", prompt: "p", successCheck: correct })];
    const tools = [tool("good"), tool("bad")];
    const report = audit(tasks, tools, new CachedRunner(fakeAdapter), 30);
    expect(report.changeOnly).toBe(false);
    const bad = report.verdicts.find((v) => v.tool === "bad")!;
    // removing "bad" makes output "correct" every run → SPRT accepts H1 → cut
    expect(bad.verdict).toBe("cut");
    expect(bad.confidence).toBe("high");
  });

  it("stays watch/inconclusive on an ambiguous ~60% effect", () => {
    // Removing the tool helps on ~60% of runs — between p0=0.5 and p1=0.75, so
    // SPRT stays in "continue". Seeds where (seed % 5) < 2 fail even without it.
    let calls = 0;
    const ambiguousAdapter = (_task: Task, tools: Tool[]) => {
      const names = new Set(tools.map((t) => t.name));
      const seed = calls;
      calls += 1;
      const withTool = names.has("wobbly");
      let output: string;
      if (withTool) {
        output = "wrong";
      } else {
        output = seed % 5 < 2 ? "wrong" : "correct";
      }
      return trajectory({ steps: 2, tokens: 50, output });
    };
    const tasks = [task({ id: "t1", prompt: "p", successCheck: correct })];
    const tools = [tool("wobbly")];
    const report = audit(tasks, tools, new CachedRunner(ambiguousAdapter), 30);
    const v = report.verdicts[0]!;
    expect(v.verdict).toBe("watch");
    expect(["medium", "inconclusive"]).toContain(v.confidence);
  });

  it("keeps a tool that never hurts any task", () => {
    // "good" is always present-benign; removing it doesn't help, SPRT → accept_h0.
    const tasks = [task({ id: "t1", prompt: "p", successCheck: correct })];
    const tools = [tool("good"), tool("bad")];
    const report = audit(tasks, tools, new CachedRunner(fakeAdapter), 30);
    const good = report.verdicts.find((v) => v.tool === "good")!;
    expect(good.verdict).toBe("keep");
    expect(good.confidence).toBe("high");
  });

  it("does not pool SPRT across tasks (per-task aggregation)", () => {
    // Tool wrecks lookup but is irrelevant to math. Pooled SPRT would dilute to
    // ~50% and wrongly keep; per-task aggregation must still cut.
    const adapter = (t: Task, tools: Tool[]) => {
      const names = new Set(tools.map((x) => x.name));
      if (t.id === "lookup") {
        return names.has("distractor")
          ? trajectory({ toolCalls: [toolCall("distractor")], output: "wrong" })
          : trajectory({ toolCalls: [toolCall("search")], output: "correct" });
      }
      return trajectory({ toolCalls: [toolCall("calc")], output: "correct" });
    };
    const tasks = [
      task({ id: "lookup", prompt: "p", successCheck: correct }),
      task({ id: "math", prompt: "p", successCheck: correct }),
    ];
    const tools = [tool("distractor")];
    const report = audit(tasks, tools, new CachedRunner(adapter), 30);
    expect(report.verdicts[0]!.verdict).toBe("cut");
  });
});
