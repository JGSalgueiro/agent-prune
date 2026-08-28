from agent_prune.model import Trajectory


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def step_inflation(full: list[Trajectory], reduced: list[Trajectory]) -> float:
    return _mean([t.steps for t in full]) - _mean([t.steps for t in reduced])


def token_inflation(full: list[Trajectory], reduced: list[Trajectory]) -> float:
    return _mean([t.tokens for t in full]) - _mean([t.tokens for t in reduced])


def invocation_rate(trajectories: list[Trajectory], tool_name: str) -> float:
    if not trajectories:
        return 0.0
    hits = sum(1 for tj in trajectories
               if any(c.name == tool_name for c in tj.tool_calls))
    return hits / len(trajectories)


def trajectory_drift(full: list[Trajectory], reduced: list[Trajectory]) -> float:
    n = min(len(full), len(reduced))
    if n == 0:
        return 0.0
    diffs = 0
    for i in range(n):
        seq_f = [c.name for c in full[i].tool_calls]
        seq_r = [c.name for c in reduced[i].tool_calls]
        if seq_f != seq_r:
            diffs += 1
    return diffs / n
