from agent_prune.audit import AuditReport, ToolVerdict
from agent_prune.report import render_text, render_json


def _report(change_only):
    return AuditReport(n_tasks=2, n_tools=1, change_only=change_only, verdicts=[
        ToolVerdict(tool="bad", verdict="watch", confidence="high",
                    has_outcome_signal=not change_only, step_inflation=3.0,
                    token_inflation=100.0, trajectory_drift=0.5,
                    success_delta=None, evidence="drift=0.50")])


def test_text_report_flags_change_only():
    txt = render_text(_report(change_only=True))
    assert "CHANGE-ONLY" in txt
    assert "bad" in txt


def test_text_report_omits_change_only_flag_when_outcome_present():
    txt = render_text(_report(change_only=False))
    assert "CHANGE-ONLY" not in txt


def test_json_report_roundtrips():
    import json
    txt = render_json(_report(change_only=True))
    data = json.loads(txt)
    assert data["change_only"] is True
    assert data["verdicts"][0]["tool"] == "bad"
