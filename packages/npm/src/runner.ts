/**
 * Cached adapter runner (TypeScript port of agent_prune.runner).
 */
import type { Task, Tool, Trajectory } from "./model.js";

/**
 * An adapter drives your agent for one task with a given tool subset and
 * returns the resulting trajectory. It may throw; the runner treats a throw as
 * a failed run (returns null and increments `failures`).
 */
export type Adapter = (task: Task, tools: Tool[]) => Trajectory;

export class CachedRunner {
  callCount = 0;
  failures = 0;
  private readonly adapter: Adapter;
  private readonly cache = new Map<string, Trajectory | null>();

  constructor(adapter: Adapter) {
    this.adapter = adapter;
  }

  private keyFor(task: Task, tools: Tool[], seed: number): string {
    // frozenset(name for tool) + seed — order-independent, so sort the names.
    const names = tools.map((t) => t.name).sort();
    return JSON.stringify([task.id, names, seed]);
  }

  run(task: Task, tools: Tool[], seed: number): Trajectory | null {
    const key = this.keyFor(task, tools, seed);
    if (this.cache.has(key)) {
      return this.cache.get(key) ?? null;
    }
    let tj: Trajectory | null;
    try {
      tj = this.adapter(task, tools);
    } catch {
      this.failures += 1;
      this.callCount += 1;
      this.cache.set(key, null);
      return null;
    }
    this.callCount += 1;
    this.cache.set(key, tj);
    return tj;
  }
}
