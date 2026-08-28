/**
 * Outcome (harm) layer (TypeScript port of agent_prune.harm).
 */
import type { Task, Trajectory } from "./model.js";

/**
 * Fraction of trajectories that pass the task's success check. Returns null if
 * the task has no success check (change-only). Empty trajectory list → 0.0.
 */
export function successRate(task: Task, trajectories: Trajectory[]): number | null {
  const check = task.successCheck;
  if (check == null) return null;
  if (trajectories.length === 0) return 0.0;
  const hits = trajectories.filter((tj) => check(tj)).length;
  return hits / trajectories.length;
}

/**
 * success_rate(full) - success_rate(reduced). Null if either side is null
 * (no success check).
 */
export function successDelta(
  task: Task,
  full: Trajectory[],
  reduced: Trajectory[],
): number | null {
  const sf = successRate(task, full);
  const sr = successRate(task, reduced);
  if (sf == null || sr == null) return null;
  return sf - sr;
}
