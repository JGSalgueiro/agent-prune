from typer.testing import CliRunner
from agent_prune.cli import app


def test_cli_runs_audit_on_config(tmp_path):
    cfg = tmp_path / "myagent.py"
    cfg.write_text(
        "from agent_prune.model import Task, Tool, Trajectory, ToolCall\n"
        "TOOLS = [Tool(name='good'), Tool(name='bad')]\n"
        "TASKS = [Task(id='t1', prompt='p')]\n"
        "def run(task, tools):\n"
        "    names = {t.name for t in tools}\n"
        "    if 'bad' in names:\n"
        "        return Trajectory(tool_calls=[ToolCall(name='bad')], steps=6, tokens=200, output='x')\n"
        "    return Trajectory(tool_calls=[ToolCall(name='good')], steps=3, tokens=100, output='y')\n"
    )
    result = CliRunner().invoke(app, ["run", str(cfg), "--samples", "3"])
    assert result.exit_code == 0
    assert "Tool audit" in result.stdout
    assert "CHANGE-ONLY" in result.stdout   # no success_check in config
