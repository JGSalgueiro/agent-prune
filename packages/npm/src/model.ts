/**
 * Core data model for agent-prune (TypeScript port of agent_prune.model).
 *
 * These mirror the Python pydantic models 1:1. In TS we use plain interfaces
 * plus small factory helpers so callers can omit defaulted fields the same way
 * pydantic allows.
 */

export interface ToolCall {
  name: string;
  args: Record<string, unknown>;
}

export interface Trajectory {
  toolCalls: ToolCall[];
  steps: number;
  tokens: number;
  output: string;
}

export interface Tool {
  name: string;
  payload?: unknown;
}

/**
 * A single-return success predicate over a trajectory. `null` means "no outcome
 * signal available" (the change-only case).
 */
export type SuccessCheck = (tj: Trajectory) => boolean;

export interface Task {
  id: string;
  prompt: string;
  successCheck?: SuccessCheck | null;
}

/** Build a ToolCall with defaulted args. */
export function toolCall(name: string, args: Record<string, unknown> = {}): ToolCall {
  return { name, args };
}

/** Build a Trajectory with the same defaults as the pydantic model. */
export function trajectory(init: Partial<Trajectory> = {}): Trajectory {
  return {
    toolCalls: init.toolCalls ?? [],
    steps: init.steps ?? 0,
    tokens: init.tokens ?? 0,
    output: init.output ?? "",
  };
}

/** Build a Tool. */
export function tool(name: string, payload?: unknown): Tool {
  return { name, payload };
}

/** Build a Task. */
export function task(init: {
  id: string;
  prompt: string;
  successCheck?: SuccessCheck | null;
}): Task {
  return {
    id: init.id,
    prompt: init.prompt,
    successCheck: init.successCheck ?? null,
  };
}
