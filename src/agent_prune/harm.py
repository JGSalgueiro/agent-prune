from agent_prune.model import Task, Trajectory


def success_rate(task: Task, trajectories: list[Trajectory]) -> float | None:
    if task.success_check is None:
        return None
    if not trajectories:
        return 0.0
    hits = sum(1 for tj in trajectories if task.success_check(tj))
    return hits / len(trajectories)


def success_delta(task: Task, full: list[Trajectory],
                  reduced: list[Trajectory]) -> float | None:
    sf = success_rate(task, full)
    sr = success_rate(task, reduced)
    if sf is None or sr is None:
        return None
    return sf - sr
