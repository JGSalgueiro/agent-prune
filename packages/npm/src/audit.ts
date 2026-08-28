/**
 * Audit orchestration (TypeScript port of agent_prune.audit).
 *
 * Runs leave-one-out ablation over every tool, computes judge-free change
 * signals, and — when success checks exist — a per-task SPRT harm verdict.
 */
import type { Task, Tool, Trajectory } from "./model.js";
import { leaveOneOutSubsets, FULL } from "./ablation.js";
import type { CachedRunner } from "./runner.js";
import { sprtUpdate } from "./sampling.js";
import { stepInflation, tokenInflation, trajectoryDrift } from "./signals.js";
import { successDelta } from "./harm.js";

export type Verdict = "keep" | "watch" | "cut";
export type Confidence = "high" | "medium" | "inconclusive";

export interface ToolVerdict {
  tool: string;
  verdict: Verdict;
  confidence: Confidence;
  hasOutcomeSignal: boolean;
  stepInflation: number;
  tokenInflation: number;
  trajectoryDrift: number;
  successDelta: number | null;
  evidence: string;
}

export interface AuditReport {
  nTasks: number;
  nTools: number;
  changeOnly: boolean;
  verdicts: ToolVerdict[];
}

function runs(
  runner: CachedRunner,
  task: Task,
  tools: Tool[],
  samples: number,
): Trajectory[] {
  const out: Trajectory[] = [];
  for (let seed = 0; seed < samples; seed++) {
    const tj = runner.run(task, tools, seed);
    if (tj !== null) out.push(tj);
  }
  return out;
}

function fmt(n: number, digits: number): string {
  return n.toFixed(digits);
}

export function audit(
  tasks: Task[],
  tools: Tool[],
  runner: CachedRunner,
  samples = 30,
): AuditReport {
  const subsets = leaveOneOutSubsets(tools);
  const changeOnly = tasks.every((t) => t.successCheck == null);

  const verdicts: ToolVerdict[] = [];
  for (const tool of tools) {
    // Collect ONCE per task; reuse for both change and harm layers. The
    // CachedRunner dedups repeated (task, subset, seed) tuples anyway.
    const fullByTask = new Map<string, Trajectory[]>();
    const redByTask = new Map<string, Trajectory[]>();
    for (const t of tasks) {
      fullByTask.set(t.id, runs(runner, t, subsets.get(FULL)!, samples));
      redByTask.set(t.id, runs(runner, t, subsets.get(tool.name)!, samples));
    }
    const fullAll = tasks.flatMap((t) => fullByTask.get(t.id)!);
    const redAll = tasks.flatMap((t) => redByTask.get(t.id)!);

    const stepInf = stepInflation(fullAll, redAll);
    const tokInf = tokenInflation(fullAll, redAll);
    const drift = trajectoryDrift(fullAll, redAll);

    const deltas: number[] = [];
    for (const t of tasks) {
      const d = successDelta(t, fullByTask.get(t.id)!, redByTask.get(t.id)!);
      if (d !== null) deltas.push(d);
    }
    const sdelta =
      deltas.length > 0
        ? deltas.reduce((a, b) => a + b, 0) / deltas.length
        : null;

    let verdict: Verdict;
    let confidence: Confidence;
    let hasSignal: boolean;
    let evidence: string;

    if (changeOnly) {
      verdict = "watch";
      hasSignal = false;
      if (drift >= 0.3) {
        confidence = "high";
      } else if (drift > 0) {
        confidence = "medium";
      } else {
        confidence = "inconclusive";
      }
      evidence =
        `drift=${fmt(drift, 2)}, step_inflation=${fmt(stepInf, 2)}, ` +
        `token_inflation=${fmt(tokInf, 1)} (change-only)`;
    } else {
      hasSignal = true;
      // SPRT is applied PER TASK, not pooled across tasks. Pooling would
      // dilute a strong per-task effect: a tool that wrecks one task type but
      // is irrelevant to another averages toward the null and hides.
      // Aggregate the per-task decisions: cut if it hurts ANY task, keep only
      // if benign on ALL, else watch.
      const decisions: string[] = [];
      let helpedTotal = 0;
      let nTotal = 0;
      for (const t of tasks) {
        const check = t.successCheck;
        if (check == null) continue;
        let helped = 0;
        let n = 0;
        const full = fullByTask.get(t.id)!;
        const red = redByTask.get(t.id)!;
        const paired = Math.min(full.length, red.length);
        for (let i = 0; i < paired; i++) {
          n += 1;
          if (check(red[i]!) && !check(full[i]!)) {
            helped += 1;
          }
        }
        helpedTotal += helped;
        nTotal += n;
        decisions.push(sprtUpdate(helped, n, 0.5, 0.75).decision);
      }
      if (decisions.includes("accept_h1")) {
        verdict = "cut";
        confidence = "high";
      } else if (decisions.length > 0 && decisions.every((d) => d === "accept_h0")) {
        verdict = "keep";
        confidence = "high";
      } else {
        verdict = "watch";
        confidence =
          sdelta !== null && Math.abs(sdelta) >= 0.05 ? "medium" : "inconclusive";
      }
      const summary = decisions.length ? decisions.join("/") : "none";
      evidence =
        sdelta !== null
          ? `success_delta=${fmt(sdelta, 2)}, per-task sprt=${summary} ` +
            `(helped ${helpedTotal}/${nTotal})`
          : "no outcome data";
    }

    verdicts.push({
      tool: tool.name,
      verdict,
      confidence,
      hasOutcomeSignal: hasSignal,
      stepInflation: stepInf,
      tokenInflation: tokInf,
      trajectoryDrift: drift,
      successDelta: sdelta,
      evidence,
    });
  }

  return {
    nTasks: tasks.length,
    nTools: tools.length,
    changeOnly,
    verdicts,
  };
}
