from agent_prune.model import Task, Tool, Trajectory
from agent_prune.runner import CachedRunner


def _adapter(task, tools):
    return Trajectory(tool_calls=[], steps=len(tools), tokens=10, output=task.id)


def test_runner_calls_adapter_and_returns_trajectory():
    r = CachedRunner(_adapter)
    tj = r.run(Task(id="t1", prompt="p"), [Tool(name="a")], seed=0)
    assert tj.output == "t1" and tj.steps == 1
    assert r.call_count == 1


def test_runner_caches_by_task_tools_seed():
    r = CachedRunner(_adapter)
    task, tools = Task(id="t1", prompt="p"), [Tool(name="a")]
    r.run(task, tools, seed=0)
    r.run(task, tools, seed=0)          # identical → cache hit
    assert r.call_count == 1
    r.run(task, tools, seed=1)          # new seed → miss
    assert r.call_count == 2


def test_runner_isolates_adapter_failures():
    def boom(task, tools):
        raise RuntimeError("agent crashed")
    r = CachedRunner(boom)
    result = r.run(Task(id="t1", prompt="p"), [], seed=0)
    assert result is None
    assert r.failures == 1
