/**
 * Leave-one-out ablation subsets (TypeScript port of agent_prune.ablation).
 */
import type { Tool } from "./model.js";

export const FULL = "__full__";
export const BASELINE = "__baseline__";

/**
 * Build the leave-one-out subsets:
 *  - FULL      → all tools
 *  - BASELINE  → no tools
 *  - <toolName>→ all tools except that one
 */
export function leaveOneOutSubsets(tools: Tool[]): Map<string, Tool[]> {
  const subsets = new Map<string, Tool[]>();
  subsets.set(FULL, [...tools]);
  subsets.set(BASELINE, []);
  for (const excluded of tools) {
    subsets.set(
      excluded.name,
      tools.filter((t) => t.name !== excluded.name),
    );
  }
  return subsets;
}
