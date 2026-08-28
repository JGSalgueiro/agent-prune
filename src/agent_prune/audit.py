from typing import Literal

from pydantic import BaseModel

from agent_prune.model import Task, Tool, Trajectory
from agent_prune.ablation import leave_one_out_subsets
from agent_prune.runner import CachedRunner
from agent_prune.sampling import sprt_update
from agent_prune import signals, harm


class ToolVerdict(BaseModel):
    tool: str
    verdict: Literal["keep", "watch", "cut"]
    confidence: Literal["high", "medium", "inconclusive"]
    has_outcome_signal: bool
    step_inflation: float
    token_inflation: float
    trajectory_drift: float
    success_delta: float | None
    evidence: str


class AuditReport(BaseModel):
    n_tasks: int
    n_tools: int
    change_only: bool
    verdicts: list[ToolVerdict]


def _runs(runner, task, tools, samples):
    out = []
    for seed in range(samples):
        tj = runner.run(task, tools, seed)
        if tj is not None:
            out.append(tj)
    return out


def audit(tasks: list[Task], tools: list[Tool], runner: CachedRunner,
          samples: int = 30) -> AuditReport:
    subsets = leave_one_out_subsets(tools)
    change_only = all(t.success_check is None for t in tasks)

    verdicts = []
    for tool in tools:
        # Collect ONCE per task; reuse for both change and harm layers (no
        # double collection). CachedRunner dedups repeated seeds anyway.
        full_by_task = {t.id: _runs(runner, t, subsets["__full__"], samples)
                        for t in tasks}
        red_by_task = {t.id: _runs(runner, t, subsets[tool.name], samples)
                       for t in tasks}
        full_all = [tj for t in tasks for tj in full_by_task[t.id]]
        red_all = [tj for t in tasks for tj in red_by_task[t.id]]

        step_inf = signals.step_inflation(full_all, red_all)
        tok_inf = signals.token_inflation(full_all, red_all)
        drift = signals.trajectory_drift(full_all, red_all)

        deltas = [d for d in (harm.success_delta(t, full_by_task[t.id],
                                                 red_by_task[t.id])
                              for t in tasks) if d is not None]
        sdelta = sum(deltas) / len(deltas) if deltas else None

        if change_only:
            verdict = "watch"
            has_signal = False
            if drift >= 0.3:
                confidence = "high"
            elif drift > 0:
                confidence = "medium"
            else:
                confidence = "inconclusive"
            evidence = (f"drift={drift:.2f}, step_inflation={step_inf:.2f}, "
                        f"token_inflation={tok_inf:.1f} (change-only)")
        else:
            has_signal = True
            # SPRT is applied PER TASK, not pooled across tasks. Pooling would
            # dilute a strong per-task effect: a tool that wrecks one task type
            # but is irrelevant to another averages toward the null and hides.
            # Aggregate the per-task decisions: cut if it hurts ANY task,
            # keep only if it's benign on ALL, else watch.
            decisions = []
            helped_total = 0
            n_total = 0
            for t in tasks:
                if t.success_check is None:
                    continue
                helped = 0
                n = 0
                paired = zip(full_by_task[t.id], red_by_task[t.id])
                for f_tj, r_tj in paired:
                    n += 1
                    if t.success_check(r_tj) and not t.success_check(f_tj):
                        helped += 1
                helped_total += helped
                n_total += n
                decisions.append(sprt_update(successes=helped, n=n,
                                             p0=0.5, p1=0.75).decision)
            if "accept_h1" in decisions:
                verdict, confidence = "cut", "high"
            elif decisions and all(d == "accept_h0" for d in decisions):
                verdict, confidence = "keep", "high"
            else:
                verdict = "watch"
                confidence = ("medium" if sdelta is not None
                              and abs(sdelta) >= 0.05 else "inconclusive")
            summary = "/".join(decisions) if decisions else "none"
            evidence = (f"success_delta={sdelta:.2f}, per-task sprt={summary} "
                        f"(helped {helped_total}/{n_total})" if sdelta is not None
                        else "no outcome data")
        verdicts.append(ToolVerdict(
            tool=tool.name, verdict=verdict, confidence=confidence,
            has_outcome_signal=has_signal, step_inflation=step_inf,
            token_inflation=tok_inf, trajectory_drift=drift,
            success_delta=sdelta, evidence=evidence))

    return AuditReport(n_tasks=len(tasks), n_tools=len(tools),
                       change_only=change_only, verdicts=verdicts)
