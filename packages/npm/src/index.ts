/**
 * agent-prune — tool-set ablation auditing for AI agents.
 *
 * Public API surface. Import from "agent-prune".
 */
export type {
  ToolCall,
  Trajectory,
  Tool,
  Task,
  SuccessCheck,
} from "./model.js";
export { toolCall, trajectory, tool, task } from "./model.js";

export type { SprtDecision, SprtResult } from "./sampling.js";
export { sprtUpdate } from "./sampling.js";

export { leaveOneOutSubsets, FULL, BASELINE } from "./ablation.js";

export type { Adapter } from "./runner.js";
export { CachedRunner } from "./runner.js";

export {
  stepInflation,
  tokenInflation,
  invocationRate,
  trajectoryDrift,
} from "./signals.js";

export { successRate, successDelta } from "./harm.js";

export type {
  Verdict,
  Confidence,
  ToolVerdict,
  AuditReport,
} from "./audit.js";
export { audit } from "./audit.js";

export { renderJson, renderText } from "./report.js";
