# agent-prune

**agent-prune ablates your agent's tool set and shows you which tools change its
behavior — and, with an outcome check, which of those changes actually hurt.
No gold-label answers required.**

It measures the behavioral change attributable to each tool via leave-one-out
(LOO) ablation, and — when you provide an outcome signal (`success_check`) —
tells you whether that change is actually harmful (the "tool distraction"
failure mode: adding tools makes an agent worse at picking the right one, wastes
steps/tokens, or degrades tasks it previously handled cleanly).

Per tool, agent-prune returns a verdict — **keep / watch / cut** — with evidence
and a confidence level (`high` / `medium` / `inconclusive`).

## Install

```bash
pip install agent-prune
# or, from a checkout:
pip install -e ".[dev]"
```

## Quickstart

Write a config module (`myagent.py`) exposing three module-level names —
`TASKS`, `TOOLS`, and a `run(task, tools) -> Trajectory` adapter that drives your
agent:

```python
from agent_prune.model import Task, Tool, Trajectory, ToolCall

TOOLS = [Tool(name="search"), Tool(name="calculator"), Tool(name="slow_search")]

TASKS = [
    Task(id="lookup", prompt="find the capital of France",
         success_check=lambda tj: tj.output == "correct"),
    Task(id="math", prompt="what is 2+2",
         success_check=lambda tj: tj.output == "correct"),
]

def run(task, tools):
    # Call your real agent here with exactly `tools` exposed, and return a
    # Trajectory describing what it did. Deterministic-per-seed is ideal.
    ...
```

Then audit it:

```bash
agent-prune run myagent.py --samples 30
# JSON output:
agent-prune run myagent.py --fmt json --samples 30
```

## Reading the report

**Harm layer** (when tasks have `success_check`):

```
Tool audit — 2 tasks, 3 tools

  search           keep   (high) — success_delta=0.00, per-task sprt=accept_h0/accept_h0 (helped 0/60)
  calculator       keep   (high) — success_delta=0.00, per-task sprt=accept_h0/accept_h0 (helped 0/60)
  slow_search      cut    (high) — success_delta=-0.50, per-task sprt=accept_h1/accept_h0 (helped 30/60)
```

**Change-only** (no `success_check` anywhere) — agent-prune can only report that
behavior *changed*, not that it got worse, so it never recommends `cut`:

```
Tool audit — 2 tasks, 3 tools
[CHANGE-ONLY: no outcome signal — indicates behavioral change, NOT quality]

  slow_search      watch  (high) — drift=0.50, step_inflation=2.00, token_inflation=100.0 (change-only)
```

## The demo is a smoke test, not validation

`examples/demo_agent.py` is a deterministic, rigged demo: `slow_search` always
yields a wrong answer, so `tests/test_demo.py` merely proves the plumbing
connects end-to-end. It does **not** demonstrate that agent-prune detects real
tool distraction — any ablation framework would pass it. Real detection
capability is established only by running agent-prune against real agents on real
tasks.

## How the verdict is decided

The harm-layer verdict is decided by a **Sequential Probability Ratio Test**
(SPRT), applied **per task** and then aggregated: a tool is `cut` if removing it
significantly helps on *any* task (`accept_h1`), `keep` if it is benign on *all*
tasks (`accept_h0`), and `watch` otherwise. Applying the SPRT per task (rather
than pooling runs across tasks) prevents a strong single-task effect from being
averaged into invisibility.

## Sampling

`--samples` is a fixed budget per (task, tool-subset). Low budgets make subtle
effects come back `inconclusive`; detecting smaller effects needs a higher
budget, which costs real model-API calls. Start low to sanity-check the wiring,
then raise `--samples` for a verdict you can act on.

## Security

The config file is **executed as trusted Python** — it defines the adapter that
drives your agent. Only point agent-prune at config files you wrote or trust;
never run it against untrusted input.

## Limitations

- LOO ablation isolates **marginal** effects; it measures *behavioral change*
  attributable to a tool, which is **not the same as harm** — the harm layer
  requires `success_check`.
- LOO misses tool-**interaction** effects (A only harms when B present).
- Structural signals are **proxies**, not ground truth; without an outcome check
  they indicate change, not quality.
- A `list[Task]` **is** a lightweight eval suite — agent-prune removes the need
  for *gold-label answers*, not the need for representative tasks.
- Assumes **static** tool sets; complementary to (not a replacement for) tool-RAG /
  dynamic tool selection, whose adoption may narrow agent-prune's audience over time.
- Verdict quality scales with suite representativeness and sampling budget.
