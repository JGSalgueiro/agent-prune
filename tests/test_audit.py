from agent_prune.model import Task, Tool, Trajectory, ToolCall
from agent_prune.runner import CachedRunner
from agent_prune.audit import audit, AuditReport, ToolVerdict


# Deterministic fake agent: tool "bad" causes wrong output when present.
def fake_adapter(task, tools):
    names = {t.name for t in tools}
    if "bad" in names:
        return Trajectory(tool_calls=[ToolCall(name="bad")], steps=6,
                          tokens=200, output="wrong")
    return Trajectory(tool_calls=[ToolCall(name="good")], steps=3,
                      tokens=100, output="correct")


def test_audit_change_only_marks_report_and_watches():
    tasks = [Task(id="t1", prompt="p")]          # no success_check
    tools = [Tool(name="good"), Tool(name="bad")]
    report = audit(tasks, tools, CachedRunner(fake_adapter), samples=5)
    assert isinstance(report, AuditReport)
    assert report.change_only is True
    assert all(v.verdict == "watch" for v in report.verdicts)
    assert all(v.has_outcome_signal is False for v in report.verdicts)


def test_audit_cuts_harmful_tool_with_success_check():
    tasks = [Task(id="t1", prompt="p",
                  success_check=lambda tj: tj.output == "correct")]
    tools = [Tool(name="good"), Tool(name="bad")]
    report = audit(tasks, tools, CachedRunner(fake_adapter), samples=30)
    assert report.change_only is False
    bad = next(v for v in report.verdicts if v.tool == "bad")
    # removing "bad" makes output "correct" every run → SPRT accepts H1 → cut
    assert bad.verdict == "cut"
    assert bad.confidence == "high"


def test_audit_inconclusive_on_ambiguous_effect():
    # Removing the tool helps on ~60% of runs — genuinely ambiguous between
    # p0=0.5 and p1=0.75, so SPRT stays in "continue" → watch/inconclusive.
    # Seeds 0..4 (of 30) fail even without the tool; the rest succeed without it.
    def ambiguous_adapter(task, tools):
        names = {t.name for t in tools}
        seed = ambiguous_adapter.calls
        ambiguous_adapter.calls += 1
        with_tool = "wobbly" in names
        # With tool present: always wrong. Without: wrong on ~40% of runs.
        if with_tool:
            output = "wrong"
        else:
            output = "wrong" if (seed % 5) < 2 else "correct"
        return Trajectory(tool_calls=[], steps=2, tokens=50, output=output)
    ambiguous_adapter.calls = 0
    tasks = [Task(id="t1", prompt="p",
                  success_check=lambda tj: tj.output == "correct")]
    tools = [Tool(name="wobbly")]
    report = audit(tasks, tools, CachedRunner(ambiguous_adapter), samples=30)
    v = report.verdicts[0]
    assert v.verdict == "watch"
    assert v.confidence in ("medium", "inconclusive")
