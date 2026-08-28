/**
 * Judge-free change signals (TypeScript port of agent_prune.signals).
 */
import type { Trajectory } from "./model.js";

function mean(xs: number[]): number {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0.0;
}

/** Mean step count of full runs minus mean of reduced runs. */
export function stepInflation(full: Trajectory[], reduced: Trajectory[]): number {
  return mean(full.map((t) => t.steps)) - mean(reduced.map((t) => t.steps));
}

/** Mean token count of full runs minus mean of reduced runs. */
export function tokenInflation(full: Trajectory[], reduced: Trajectory[]): number {
  return mean(full.map((t) => t.tokens)) - mean(reduced.map((t) => t.tokens));
}

/** Fraction of trajectories in which the named tool was invoked at least once. */
export function invocationRate(trajectories: Trajectory[], toolName: string): number {
  if (trajectories.length === 0) return 0.0;
  const hits = trajectories.filter((tj) =>
    tj.toolCalls.some((c) => c.name === toolName),
  ).length;
  return hits / trajectories.length;
}

/**
 * Fraction of paired runs whose tool-call name sequence differs between full
 * and reduced. Pairs are taken index-wise up to the shorter length.
 */
export function trajectoryDrift(full: Trajectory[], reduced: Trajectory[]): number {
  const n = Math.min(full.length, reduced.length);
  if (n === 0) return 0.0;
  let diffs = 0;
  for (let i = 0; i < n; i++) {
    const seqF = full[i]!.toolCalls.map((c) => c.name);
    const seqR = reduced[i]!.toolCalls.map((c) => c.name);
    if (seqF.length !== seqR.length || seqF.some((v, j) => v !== seqR[j])) {
      diffs += 1;
    }
  }
  return diffs / n;
}
