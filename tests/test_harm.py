from agent_prune.model import Task, Trajectory
from agent_prune.harm import success_rate, success_delta


def _tj(out): return Trajectory(tool_calls=[], steps=1, tokens=1, output=out)


def test_success_rate_none_without_check():
    assert success_rate(Task(id="t", prompt="p"), [_tj("x")]) is None


def test_success_rate_computes_fraction():
    task = Task(id="t", prompt="p", success_check=lambda tj: tj.output == "ok")
    assert success_rate(task, [_tj("ok"), _tj("bad"), _tj("ok")]) == 2 / 3


def test_success_delta_negative_when_full_worse():
    task = Task(id="t", prompt="p", success_check=lambda tj: tj.output == "ok")
    full = [_tj("bad"), _tj("bad")]        # 0.0
    reduced = [_tj("ok"), _tj("ok")]       # 1.0
    assert success_delta(task, full, reduced) == -1.0


def test_success_delta_none_without_check():
    assert success_delta(Task(id="t", prompt="p"), [_tj("x")], [_tj("y")]) is None
