from agent_prune.model import Trajectory, ToolCall
from agent_prune.signals import (step_inflation, token_inflation,
                             invocation_rate, trajectory_drift)


def _tj(names, steps, tokens):
    return Trajectory(tool_calls=[ToolCall(name=n) for n in names],
                      steps=steps, tokens=tokens, output="")


def test_step_inflation_positive_when_full_uses_more():
    full = [_tj(["a"], 5, 100), _tj(["a"], 7, 100)]      # mean 6
    reduced = [_tj([], 3, 50), _tj([], 3, 50)]           # mean 3
    assert step_inflation(full, reduced) == 3.0


def test_token_inflation():
    full = [_tj([], 1, 200)]
    reduced = [_tj([], 1, 50)]
    assert token_inflation(full, reduced) == 150.0


def test_invocation_rate():
    tjs = [_tj(["x"], 1, 1), _tj([], 1, 1), _tj(["x", "y"], 1, 1)]
    assert invocation_rate(tjs, "x") == 2 / 3


def test_trajectory_drift_detects_path_change():
    full = [_tj(["a", "b"], 1, 1), _tj(["a"], 1, 1)]
    reduced = [_tj(["b"], 1, 1), _tj(["a"], 1, 1)]       # first differs, second same
    assert trajectory_drift(full, reduced) == 0.5
