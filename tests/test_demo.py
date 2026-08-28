# SMOKE TEST ONLY — this proves the plumbing connects, NOT that agent-prune detects
# real distraction. The demo agent is deterministic and rigged so slow_search
# always yields a wrong answer; ANY ablation framework would pass this. Real
# detection capability is established by Phase 0 (§3.1), never by this test.
from examples.demo_agent import TASKS, TOOLS, run
from agent_prune.runner import CachedRunner
from agent_prune.audit import audit


def test_demo_flags_the_planted_distracting_tool():
    report = audit(TASKS, TOOLS, CachedRunner(run), samples=30)
    assert report.change_only is False           # demo has success_checks
    bad = next(v for v in report.verdicts if v.tool == "slow_search")
    assert bad.verdict == "cut"                  # planted signal must be caught
