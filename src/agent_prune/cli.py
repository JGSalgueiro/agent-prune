import importlib.util

import typer

from agent_prune.model import Task, Tool
from agent_prune.runner import CachedRunner, Adapter
from agent_prune.audit import audit
from agent_prune.report import render_text, render_json

app = typer.Typer()


@app.callback()
def _main():
    """agent_prune — tool-set ablation auditing for AI agents."""


def load_config(path: str) -> tuple[list[Task], list[Tool], Adapter]:
    # SECURITY: this executes the config file as trusted Python (it defines the
    # adapter that drives your agent). Only point agent_prune at config files you
    # wrote or trust — never at untrusted input.
    spec = importlib.util.spec_from_file_location("agent_prune_user_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TASKS, module.TOOLS, module.run


@app.command()
def run(config: str, fmt: str = "text", samples: int = 10):
    tasks, tools, adapter = load_config(config)
    report = audit(tasks, tools, CachedRunner(adapter), samples=samples)
    output = render_json(report) if fmt == "json" else render_text(report)
    typer.echo(output)
