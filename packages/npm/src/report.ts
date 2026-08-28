/**
 * Report rendering (TypeScript port of agent_prune.report).
 */
import type { AuditReport } from "./audit.js";

/** JSON rendering — mirrors the Python model_dump_json(indent=2) shape. */
export function renderJson(report: AuditReport): string {
  return JSON.stringify(report, null, 2);
}

function padEnd(s: string, width: number): string {
  return s.length >= width ? s : s + " ".repeat(width - s.length);
}

/** Human-readable text rendering. */
export function renderText(report: AuditReport): string {
  const lines = [`Tool audit — ${report.nTasks} tasks, ${report.nTools} tools`];
  if (report.changeOnly) {
    lines.push(
      "[CHANGE-ONLY: no outcome signal — indicates behavioral change, NOT quality]",
    );
  }
  lines.push("");
  for (const v of report.verdicts) {
    lines.push(
      `  ${padEnd(v.tool, 16)} ${padEnd(v.verdict, 6)} (${v.confidence}) — ${v.evidence}`,
    );
  }
  return lines.join("\n");
}
