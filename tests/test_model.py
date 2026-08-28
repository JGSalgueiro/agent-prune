from agent_prune.model import Tool, Task, ToolCall, Trajectory


def test_trajectory_holds_calls_and_metrics():
    tj = Trajectory(
        tool_calls=[ToolCall(name="search", args={"q": "x"})],
        steps=3, tokens=1200, output="done",
    )
    assert tj.tool_calls[0].name == "search"
    assert tj.steps == 3 and tj.tokens == 1200


def test_task_success_check_optional_and_callable():
    t = Task(id="t1", prompt="do a thing",
             success_check=lambda tj: tj.output == "done")
    assert t.success_check is not None
    assert t.success_check(Trajectory(tool_calls=[], steps=1, tokens=1, output="done"))


def test_task_success_check_defaults_none():
    t = Task(id="t2", prompt="p")
    assert t.success_check is None
