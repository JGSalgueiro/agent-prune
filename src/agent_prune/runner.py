from typing import Callable

from agent_prune.model import Task, Tool, Trajectory

Adapter = Callable[[Task, list[Tool]], Trajectory]


class CachedRunner:
    def __init__(self, adapter: Adapter):
        self._adapter = adapter
        self._cache: dict[tuple, Trajectory | None] = {}
        self.call_count = 0
        self.failures = 0

    def run(self, task: Task, tools: list[Tool], seed: int) -> Trajectory | None:
        key = (task.id, frozenset(t.name for t in tools), seed)
        if key in self._cache:
            return self._cache[key]
        try:
            tj = self._adapter(task, tools)
        except Exception:
            self.failures += 1
            self.call_count += 1
            self._cache[key] = None
            return None
        self.call_count += 1
        self._cache[key] = tj
        return tj
