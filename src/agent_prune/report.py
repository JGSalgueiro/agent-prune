from agent_prune.audit import AuditReport


def render_json(report: AuditReport) -> str:
    return report.model_dump_json(indent=2)


def render_text(report: AuditReport) -> str:
    lines = [f"Tool audit — {report.n_tasks} tasks, {report.n_tools} tools"]
    if report.change_only:
        lines.append("[CHANGE-ONLY: no outcome signal — indicates "
                     "behavioral change, NOT quality]")
    lines.append("")
    for v in report.verdicts:
        lines.append(f"  {v.tool:<16} {v.verdict:<6} ({v.confidence}) — {v.evidence}")
    return "\n".join(lines)
