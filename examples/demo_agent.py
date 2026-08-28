# examples/demo_agent.py — deterministic demo; smoke test, NOT validation.
from agent_prune.model import Task, Tool, Trajectory, ToolCall

TOOLS = [Tool(name="search"), Tool(name="calculator"), Tool(name="slow_search")]

TASKS = [
    Task(id="lookup", prompt="find the capital of France",
         success_check=lambda tj: tj.output == "correct"),
    Task(id="math", prompt="what is 2+2",
         success_check=lambda tj: tj.output == "correct"),
]


def run(task, tools):
    names = {t.name for t in tools}
    # slow_search overlaps search and, when present, distracts → wrong answer.
    if task.id == "lookup":
        if "slow_search" in names:
            return Trajectory(tool_calls=[ToolCall(name="slow_search")],
                              steps=7, tokens=300, output="wrong")
        return Trajectory(tool_calls=[ToolCall(name="search")],
                          steps=3, tokens=100, output="correct")
    # math task unaffected
    return Trajectory(tool_calls=[ToolCall(name="calculator")],
                      steps=2, tokens=50, output="correct")
