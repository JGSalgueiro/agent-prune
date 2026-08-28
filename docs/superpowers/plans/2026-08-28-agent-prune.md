# agent-prune Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a code-first Python tool that ablates an AI agent's tool set (leave-one-out) and reports which tools change its behavior — and, with an outcome check, which changes actually hurt.

**Architecture:** A pure-Python core (data model → ablation engine → adaptive sampler → signals → attribution → report) sits behind a thin user-supplied `run(task, tools) -> Trajectory` adapter and a CLI. The adaptive sampler (SPRT-based) is built and validated on synthetic data FIRST, since all confidence claims depend on it. No SaaS, no UI, no LLM judge required.

**Tech Stack:** Python 3.11+, `pytest` (tests), `scipy`/`numpy` (SPRT stats), `click` or `typer` (CLI), `pydantic` (data model), standard `json` for serialization. Package manager: `uv`.

**Spec:** `docs/superpowers/specs/2026-08-28-agent-prune-design.md`

## Global Constraints

- Python **3.11+** (uses `typing` features and `tomllib`).
- Package/PyPI name: **`agent-prune`** (verified available 2026-08-28).
- **No LLM judge in core.** `success_check` is a user-supplied callable, never an LLM call inside agent_prune.
- **Honest framing rules (copied verbatim from spec):** never say "no eval suite required" — say "no gold-label answers required." Reports run without `success_check` MUST be labeled **"CHANGE-ONLY: no outcome signal — indicates behavioral change, NOT quality."**
- **`inconclusive` is a first-class verdict** — never present a statistically indistinguishable gap as a `keep`/`cut` verdict.
- Structural signals measure **change**; the harm layer (success delta) requires `success_check`.
- Src layout: `src/agent-prune/`, tests in `tests/`. Frequent commits, TDD, DRY, YAGNI.
- **Config files are executed as trusted Python** (`agent-prune run <config>` imports and runs the file). This is intentional for a code-first tool, but the README MUST warn users never to run untrusted config files.
- **Sampling guidance:** default `samples=30`. Binary-outcome verdicts need adequate power — with `samples=10` only large effects (~30%+) are detectable, so most real agents would return `inconclusive`. README MUST state that low sample counts yield `inconclusive` and that subtler effects need higher `samples` (at real API cost).

---

## Phase 0 — Empirical Validation (BLOCKING GATE, no production code)

### Task 0: Manual validation experiment — go/no-go

**Files:**
- Create: `experiments/phase0_validation.md` (findings write-up)
- Create: `experiments/phase0_probe.py` (throwaway script — explicitly NOT production code, not tested)

**Interfaces:**
- Consumes: nothing.
- Produces: a go/no-go decision recorded in `experiments/phase0_validation.md`. No code the later phases import.

This task is NOT TDD — it is a research spike whose deliverable is a documented decision. Do not proceed to Phase 1 unless the recorded decision is **GO**.

- [ ] **Step 1: Pick 2 real agents on a current model**

Use two simple but real agents (e.g. a ReAct-style agent via the Anthropic or OpenAI SDK) running a current model (Claude 3.7+/Opus 4.x or GPT-4o/5-class). Each must expose a small tool set (4–6 tools) and be runnable from a Python script.

- [ ] **Step 2: Assemble ~10 representative tasks per agent**

Write ~10 natural-language task prompts each agent should handle. For at least half, you (a human) know the correct tool path. Include tasks where a specific tool is clearly irrelevant.

- [ ] **Step 3: Add one plausibly-distracting tool (design for GENUINE ambiguity)**

Add one extra tool that creates **real** decision ambiguity — NOT a softball. A tool named `slow_search_v2_deprecated` will be ignored by any decent model and gives a false GO. The distractor MUST be **semantically close and plausibly described**, competing with an existing tool on the same intent (e.g. `search_docs("q")` vs `lookup_knowledge_base("q")` — same job, no clear tiebreaker; or a general `run_python(code)` that tempts the agent to route everything through it). Validity check per Anthropic: "if a human can't definitively say which tool to use, the agent can't either." If you can instantly say which tool wins, it's too easy and the GO is not trustworthy.

- [ ] **Step 4: Ablate by hand in `phase0_probe.py`**

Run each task N=10 times with the full tool set and again with the suspect removed. Record per run: ordered tool calls, step count, token usage, final output. Where you know the right answer, mark pass/fail.

- [ ] **Step 5: Measure whether a signal exists**

Compute, per task: change in tool-call frequency, step/token inflation, trajectory difference, and (where labeled) success delta between full vs. reduced tool sets.

- [ ] **Step 6: Record the go/no-go decision**

Write `experiments/phase0_validation.md` answering: *Did structural signals — and success delta where available — meaningfully distinguish the harmful/distracting tool from benign ones, on tasks a human wouldn't have flagged by eye, within ~2 hours of effort?*
- **GO:** clear, repeatable signal → proceed to Phase 1.
- **NO-GO:** absent/tiny/pure-context-bloat/hopelessly model-dependent → STOP; pivot toward "is my tool-retriever surfacing the right tools?" or kill. Do not write Phase 1+ code.

- [ ] **Step 7: Commit**

```bash
git add experiments/phase0_validation.md experiments/phase0_probe.py
git commit -m "chore: phase 0 validation experiment and go/no-go decision"
```

---

## Phase 1 — Adaptive Sampling Foundation (SPRT)

Built and validated on SYNTHETIC data before any agent code. This is the statistical foundation; confidence levels are meaningless without it.

### Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `src/agent-prune/__init__.py`
- Create: `tests/__init__.py`

**Interfaces:**
- Consumes: nothing.
- Produces: an installable `agent-prune` package importable in tests.

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "agent-prune"
version = "0.0.1"
requires-python = ">=3.11"
dependencies = ["numpy>=1.26", "scipy>=1.11", "pydantic>=2.5", "typer>=0.9"]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/agent-prune"]

[project.scripts]
agent-prune = "agent_prune.cli:app"
```

- [ ] **Step 2: Create empty package files**

Create `src/agent-prune/__init__.py` with `__version__ = "0.0.1"` and empty `tests/__init__.py`.

- [ ] **Step 3: Verify install**

Run: `uv pip install -e ".[dev]"` then `python -c "import agent-prune; print(agent_prune.__version__)"`
Expected: prints `0.0.1`

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml src/agent-prune/__init__.py tests/__init__.py
git commit -m "chore: scaffold agent-prune package"
```

### Task 2: SPRT sequential test

**Files:**
- Create: `src/agent-prune/sampling.py`
- Test: `tests/test_sampling.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `class SprtResult` — a `pydantic.BaseModel` with fields `decision: Literal["accept_h0", "accept_h1", "continue"]`, `log_likelihood_ratio: float`, `n: int`.
  - `def sprt_update(successes: int, n: int, p0: float, p1: float, alpha: float = 0.05, beta: float = 0.05) -> SprtResult` — one-shot SPRT decision for a Bernoulli stream. `p0` = null rate, `p1` = alternative rate. Returns `accept_h0`/`accept_h1`/`continue`.

The SPRT compares H0 (rate = p0) vs H1 (rate = p1). Boundaries: `A = log((1-beta)/alpha)`, `B = log(beta/(1-alpha))`. Accumulated log-likelihood ratio for `successes` out of `n`: `llr = successes*log(p1/p0) + (n-successes)*log((1-p1)/(1-p0))`. If `llr >= A` → `accept_h1`; if `llr <= B` → `accept_h0`; else `continue`.

- [ ] **Step 1: Write the failing test**

```python
import math
from agent_prune.sampling import sprt_update

def test_sprt_continues_with_no_data():
    r = sprt_update(successes=0, n=0, p0=0.5, p1=0.8)
    assert r.decision == "continue"

def test_sprt_accepts_h1_on_strong_positive_evidence():
    # 20/20 successes strongly favors the higher rate p1=0.8 over p0=0.5
    r = sprt_update(successes=20, n=20, p0=0.5, p1=0.8)
    assert r.decision == "accept_h1"

def test_sprt_accepts_h0_on_strong_negative_evidence():
    # 0/20 successes strongly favors the lower rate p0=0.5 over p1=0.8
    r = sprt_update(successes=0, n=20, p0=0.5, p1=0.8)
    assert r.decision == "accept_h0"

def test_sprt_boundaries_symmetric():
    r = sprt_update(successes=5, n=10, p0=0.5, p1=0.8, alpha=0.05, beta=0.05)
    assert r.decision in ("accept_h0", "accept_h1", "continue")
    assert isinstance(r.log_likelihood_ratio, float)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sampling.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_prune.sampling'`

- [ ] **Step 3: Write minimal implementation**

```python
import math
from typing import Literal
from pydantic import BaseModel

class SprtResult(BaseModel):
    decision: Literal["accept_h0", "accept_h1", "continue"]
    log_likelihood_ratio: float
    n: int

def sprt_update(successes: int, n: int, p0: float, p1: float,
                alpha: float = 0.05, beta: float = 0.05) -> SprtResult:
    if n == 0:
        return SprtResult(decision="continue", log_likelihood_ratio=0.0, n=0)
    upper = math.log((1 - beta) / alpha)      # accept H1 boundary
    lower = math.log(beta / (1 - alpha))      # accept H0 boundary
    failures = n - successes
    llr = (successes * math.log(p1 / p0)
           + failures * math.log((1 - p1) / (1 - p0)))
    if llr >= upper:
        decision = "accept_h1"
    elif llr <= lower:
        decision = "accept_h0"
    else:
        decision = "continue"
    return SprtResult(decision=decision, log_likelihood_ratio=llr, n=n)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sampling.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent-prune/sampling.py tests/test_sampling.py
git commit -m "feat: SPRT sequential test for adaptive sampling"
```

### Task 3: Synthetic-data validation of SPRT error rates

**Files:**
- Test: `tests/test_sampling_calibration.py`

**Interfaces:**
- Consumes: `agent_prune.sampling.sprt_update`.
- Produces: nothing (validation-only). Confirms the stopping rule holds its error rates on data with known effect sizes — the spec's Phase-1 requirement.

- [ ] **Step 1: Write the failing test**

```python
import random
from agent_prune.sampling import sprt_update

def _run_sprt_stream(true_p, p0, p1, max_n=500, seed=0):
    rng = random.Random(seed)
    successes = 0
    for n in range(1, max_n + 1):
        successes += 1 if rng.random() < true_p else 0
        r = sprt_update(successes, n, p0, p1)
        if r.decision != "continue":
            return r.decision, n
    return "continue", max_n

def test_sprt_type1_error_within_bound():
    # true rate = p0; should rarely wrongly accept H1. alpha=0.05 → allow margin.
    wrong = 0
    trials = 200
    for s in range(trials):
        decision, _ = _run_sprt_stream(true_p=0.5, p0=0.5, p1=0.8, seed=s)
        if decision == "accept_h1":
            wrong += 1
    assert wrong / trials < 0.15

def test_sprt_power_detects_true_effect():
    # true rate = p1; should usually accept H1.
    correct = 0
    trials = 200
    for s in range(trials):
        decision, _ = _run_sprt_stream(true_p=0.8, p0=0.5, p1=0.8, seed=s)
        if decision == "accept_h1":
            correct += 1
    assert correct / trials > 0.85
```

- [ ] **Step 2: Run test to verify it fails or passes**

Run: `pytest tests/test_sampling_calibration.py -v`
Expected: PASS if Task 2's SPRT is correct. If it FAILS, the boundary math in `sampling.py` is wrong — fix `sprt_update`, do not weaken the test thresholds.

- [ ] **Step 3: Commit**

```bash
git add tests/test_sampling_calibration.py
git commit -m "test: validate SPRT error rates on synthetic data"
```

---

## Phase 2 — Data Model, Adapter, Ablation Engine

### Task 4: Core data model

**Files:**
- Create: `src/agent-prune/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `class Tool(BaseModel)` — `name: str`, `payload: Any = None` (opaque; what the user's agent needs to expose the tool).
  - `class Task(BaseModel)` — `id: str`, `prompt: str`, `success_check: Callable[[Trajectory], bool] | None = None`. `success_check` excluded from serialization.
  - `class ToolCall(BaseModel)` — `name: str`, `args: dict`.
  - `class Trajectory(BaseModel)` — `tool_calls: list[ToolCall]`, `steps: int`, `tokens: int`, `output: str`.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_prune.model'`

- [ ] **Step 3: Write minimal implementation**

```python
from typing import Any, Callable
from pydantic import BaseModel, ConfigDict, Field

class ToolCall(BaseModel):
    name: str
    args: dict = Field(default_factory=dict)

class Trajectory(BaseModel):
    tool_calls: list[ToolCall] = Field(default_factory=list)
    steps: int = 0
    tokens: int = 0
    output: str = ""

class Tool(BaseModel):
    name: str
    payload: Any = None

class Task(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    id: str
    prompt: str
    success_check: Callable[[Trajectory], bool] | None = Field(default=None, exclude=True)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_model.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent-prune/model.py tests/test_model.py
git commit -m "feat: core data model (Tool, Task, ToolCall, Trajectory)"
```

### Task 5: Ablation subset generation (leave-one-out)

**Files:**
- Create: `src/agent-prune/ablation.py`
- Test: `tests/test_ablation.py`

**Interfaces:**
- Consumes: `agent_prune.model.Tool`.
- Produces:
  - `def leave_one_out_subsets(tools: list[Tool]) -> dict[str | None, list[Tool]]` — returns a mapping. Key `"__full__"` → all tools; key `"__baseline__"` → empty list; key `<tool.name>` → all tools except that one. Deterministic ordering preserved.

- [ ] **Step 1: Write the failing test**

```python
from agent_prune.model import Tool
from agent_prune.ablation import leave_one_out_subsets

def test_loo_generates_full_baseline_and_minus_each():
    tools = [Tool(name="a"), Tool(name="b"), Tool(name="c")]
    subsets = leave_one_out_subsets(tools)
    assert [t.name for t in subsets["__full__"]] == ["a", "b", "c"]
    assert subsets["__baseline__"] == []
    assert [t.name for t in subsets["a"]] == ["b", "c"]
    assert [t.name for t in subsets["b"]] == ["a", "c"]
    assert [t.name for t in subsets["c"]] == ["a", "b"]

def test_loo_single_tool():
    subsets = leave_one_out_subsets([Tool(name="only")])
    assert [t.name for t in subsets["__full__"]] == ["only"]
    assert subsets["only"] == []
    assert subsets["__baseline__"] == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ablation.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_prune.ablation'`

- [ ] **Step 3: Write minimal implementation**

```python
from agent_prune.model import Tool

def leave_one_out_subsets(tools: list[Tool]) -> dict[str | None, list[Tool]]:
    subsets: dict[str | None, list[Tool]] = {
        "__full__": list(tools),
        "__baseline__": [],
    }
    for excluded in tools:
        subsets[excluded.name] = [t for t in tools if t.name != excluded.name]
    return subsets
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ablation.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent-prune/ablation.py tests/test_ablation.py
git commit -m "feat: leave-one-out ablation subset generation"
```

### Task 6: Cached runner (adapter invocation + memoization)

**Files:**
- Create: `src/agent-prune/runner.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: `agent_prune.model.Task`, `agent_prune.model.Tool`, `agent_prune.model.Trajectory`.
- Produces:
  - `Adapter = Callable[[Task, list[Tool]], Trajectory]` (type alias).
  - `class CachedRunner` — constructed with `CachedRunner(adapter: Adapter)`.
    - `def run(self, task: Task, tools: list[Tool], seed: int) -> Trajectory` — calls the adapter, memoizing by `(task.id, frozenset(tool.name for tool in tools), seed)`. Repeated identical calls return the cached Trajectory without re-invoking the adapter.
    - `self.call_count: int` — number of actual adapter invocations (for tests).
    - Adapter exceptions are caught; a failed run returns `None` and increments `self.failures: int`. `run` returns `Trajectory | None`.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_prune.runner'`

- [ ] **Step 3: Write minimal implementation**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_runner.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent-prune/runner.py tests/test_runner.py
git commit -m "feat: cached runner with adapter-failure isolation"
```

---

## Phase 3 — Signals, Attribution, Report

### Task 7: Structural signals (change layer)

**Files:**
- Create: `src/agent-prune/signals.py`
- Test: `tests/test_signals.py`

**Interfaces:**
- Consumes: `agent_prune.model.Trajectory`, `agent_prune.model.ToolCall`.
- Produces:
  - `def step_inflation(full: list[Trajectory], reduced: list[Trajectory]) -> float` — mean steps(full) − mean steps(reduced). Positive = adding the tool inflates steps.
  - `def token_inflation(full: list[Trajectory], reduced: list[Trajectory]) -> float` — same for tokens.
  - `def invocation_rate(trajectories: list[Trajectory], tool_name: str) -> float` — fraction of trajectories that called `tool_name` at least once.
  - `def trajectory_drift(full: list[Trajectory], reduced: list[Trajectory]) -> float` — fraction of paired runs whose tool-call name-sequence differs. Pairs by index up to the shorter length.
  - All functions ignore `None` entries defensively? No — inputs are pre-filtered by the caller (Task 9); assume non-empty lists of `Trajectory`.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_signals.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_prune.signals'`

- [ ] **Step 3: Write minimal implementation**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_signals.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent-prune/signals.py tests/test_signals.py
git commit -m "feat: structural change-layer signals"
```

### Task 8: Success delta (harm layer)

**Files:**
- Create: `src/agent-prune/harm.py`
- Test: `tests/test_harm.py`

**Interfaces:**
- Consumes: `agent_prune.model.Task`, `agent_prune.model.Trajectory`.
- Produces:
  - `def success_rate(task: Task, trajectories: list[Trajectory]) -> float | None` — if `task.success_check` is None, returns `None`. Otherwise fraction of trajectories where `success_check(tj)` is True.
  - `def success_delta(task: Task, full: list[Trajectory], reduced: list[Trajectory]) -> float | None` — `success_rate(full) - success_rate(reduced)`; `None` if no `success_check`. Negative = adding the tool hurts outcomes.

- [ ] **Step 1: Write the failing test**

```python
from agent_prune.model import Task, Trajectory
from agent_prune.harm import success_rate, success_delta

def _tj(out): return Trajectory(tool_calls=[], steps=1, tokens=1, output=out)

def test_success_rate_none_without_check():
    assert success_rate(Task(id="t", prompt="p"), [_tj("x")]) is None

def test_success_rate_computes_fraction():
    task = Task(id="t", prompt="p", success_check=lambda tj: tj.output == "ok")
    assert success_rate(task, [_tj("ok"), _tj("bad"), _tj("ok")]) == 2 / 3

def test_success_delta_negative_when_full_worse():
    task = Task(id="t", prompt="p", success_check=lambda tj: tj.output == "ok")
    full = [_tj("bad"), _tj("bad")]        # 0.0
    reduced = [_tj("ok"), _tj("ok")]       # 1.0
    assert success_delta(task, full, reduced) == -1.0

def test_success_delta_none_without_check():
    assert success_delta(Task(id="t", prompt="p"), [_tj("x")], [_tj("y")]) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_harm.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_prune.harm'`

- [ ] **Step 3: Write minimal implementation**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_harm.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent-prune/harm.py tests/test_harm.py
git commit -m "feat: success-delta harm-layer signal"
```

### Task 9: Attribution + verdict engine

**Files:**
- Create: `src/agent-prune/audit.py`
- Test: `tests/test_audit.py`

> **v1 sampling design (SPRT IS wired in — resolves the "dead foundation" risk):**
> The harm-layer confidence is decided by the SPRT from Task 2, not by ad-hoc
> magnitude thresholds. We run a **fixed budget** of `samples` per (task, subset)
> — not adaptive *early stopping* yet — but the *verdict/confidence* is the SPRT
> decision over that budget: H0 = "removing the tool doesn't help" (delta rate
> `p0=0.5`), H1 = "removing helps" (`p1=0.75`) on the per-run indicator
> `success(reduced_run) and not success(full_run)`. `accept_h1` → `cut` (high),
> `accept_h0` → `keep` (high), `continue` → `watch`/`inconclusive`. Adaptive
> *early stopping* (halt sampling once SPRT decides) is the only deferred piece and
> is additive. This keeps Phase 1 on the main path.

**Interfaces:**
- Consumes: `model.{Task,Tool,Trajectory}`, `ablation.leave_one_out_subsets`, `runner.CachedRunner`, `signals.*`, `harm.success_delta`, `sampling.sprt_update`.
- Produces:
  - `class ToolVerdict(BaseModel)` — `tool: str`, `verdict: Literal["keep","watch","cut"]`, `confidence: Literal["high","medium","inconclusive"]`, `has_outcome_signal: bool`, `step_inflation: float`, `token_inflation: float`, `trajectory_drift: float`, `success_delta: float | None`, `evidence: str`.
  - `class AuditReport(BaseModel)` — `n_tasks: int`, `n_tools: int`, `change_only: bool` (True when NO task had a `success_check`), `verdicts: list[ToolVerdict]`.
  - `def audit(tasks: list[Task], tools: list[Tool], runner: CachedRunner, samples: int = 30) -> AuditReport` — for each tool, collects that tool's full-set and reduced-set trajectories **once** (no double collection), computes change-layer signals, and — if any task has a `success_check` — decides the verdict via SPRT.
  - **Verdict rule (v1):**
    - **change-only** (no `success_check` anywhere): verdict is `watch` (we never `cut` without an outcome signal — by design). Confidence reflects *how much changed*: `high` only if `trajectory_drift >= 0.3` (a real path change), `medium` if `trajectory_drift > 0`, else `inconclusive`. **Note: step/token inflation does NOT raise confidence** — it is near-always nonzero and would make `high` trivial.
    - **harm layer** (`success_check` present): build the per-run Bernoulli indicator `helped_i = success(reduced_i) and not success(full_i)` across the paired runs, then `r = sprt_update(sum(helped), n, p0=0.5, p1=0.75)`. `accept_h1` → `verdict="cut", confidence="high"`; `accept_h0` → `verdict="keep", confidence="high"`; `continue` → `verdict="watch"`, confidence `medium` if `abs(success_delta) >= 0.05` else `inconclusive`.

- [ ] **Step 1: Write the failing test**

```python
from agent_prune.model import Task, Tool, Trajectory, ToolCall
from agent_prune.runner import CachedRunner
from agent_prune.audit import audit, AuditReport, ToolVerdict

# Deterministic fake agent: tool "bad" causes wrong output when present.
def fake_adapter(task, tools):
    names = {t.name for t in tools}
    if "bad" in names:
        return Trajectory(tool_calls=[ToolCall(name="bad")], steps=6,
                          tokens=200, output="wrong")
    return Trajectory(tool_calls=[ToolCall(name="good")], steps=3,
                      tokens=100, output="correct")

def test_audit_change_only_marks_report_and_watches():
    tasks = [Task(id="t1", prompt="p")]          # no success_check
    tools = [Tool(name="good"), Tool(name="bad")]
    report = audit(tasks, tools, CachedRunner(fake_adapter), samples=5)
    assert isinstance(report, AuditReport)
    assert report.change_only is True
    assert all(v.verdict == "watch" for v in report.verdicts)
    assert all(v.has_outcome_signal is False for v in report.verdicts)

def test_audit_cuts_harmful_tool_with_success_check():
    tasks = [Task(id="t1", prompt="p",
                  success_check=lambda tj: tj.output == "correct")]
    tools = [Tool(name="good"), Tool(name="bad")]
    report = audit(tasks, tools, CachedRunner(fake_adapter), samples=30)
    assert report.change_only is False
    bad = next(v for v in report.verdicts if v.tool == "bad")
    # removing "bad" makes output "correct" every run → SPRT accepts H1 → cut
    assert bad.verdict == "cut"
    assert bad.confidence == "high"

def test_audit_inconclusive_on_no_real_effect():
    # A tool whose presence never changes the outcome → SPRT cannot decide → watch/inconclusive.
    def neutral_adapter(task, tools):
        return Trajectory(tool_calls=[], steps=2, tokens=50, output="correct")
    tasks = [Task(id="t1", prompt="p",
                  success_check=lambda tj: tj.output == "correct")]
    tools = [Tool(name="harmless")]
    report = audit(tasks, tools, CachedRunner(neutral_adapter), samples=30)
    v = report.verdicts[0]
    assert v.verdict == "watch"
    assert v.confidence == "inconclusive"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_audit.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_prune.audit'`

- [ ] **Step 3: Write minimal implementation**

```python
from typing import Literal
from pydantic import BaseModel
from agent_prune.model import Task, Tool, Trajectory
from agent_prune.ablation import leave_one_out_subsets
from agent_prune.runner import CachedRunner
from agent_prune.sampling import sprt_update
from agent-prune import signals, harm

class ToolVerdict(BaseModel):
    tool: str
    verdict: Literal["keep", "watch", "cut"]
    confidence: Literal["high", "medium", "inconclusive"]
    has_outcome_signal: bool
    step_inflation: float
    token_inflation: float
    trajectory_drift: float
    success_delta: float | None
    evidence: str

class AuditReport(BaseModel):
    n_tasks: int
    n_tools: int
    change_only: bool
    verdicts: list[ToolVerdict]

def _runs(runner, task, tools, samples):
    out = []
    for seed in range(samples):
        tj = runner.run(task, tools, seed)
        if tj is not None:
            out.append(tj)
    return out

def audit(tasks: list[Task], tools: list[Tool], runner: CachedRunner,
          samples: int = 30) -> AuditReport:
    subsets = leave_one_out_subsets(tools)
    change_only = all(t.success_check is None for t in tasks)

    verdicts = []
    for tool in tools:
        # Collect ONCE per task; reuse for both change and harm layers (no
        # double collection). CachedRunner dedups repeated seeds anyway.
        full_by_task = {t.id: _runs(runner, t, subsets["__full__"], samples)
                        for t in tasks}
        red_by_task = {t.id: _runs(runner, t, subsets[tool.name], samples)
                       for t in tasks}
        full_all = [tj for t in tasks for tj in full_by_task[t.id]]
        red_all = [tj for t in tasks for tj in red_by_task[t.id]]

        step_inf = signals.step_inflation(full_all, red_all)
        tok_inf = signals.token_inflation(full_all, red_all)
        drift = signals.trajectory_drift(full_all, red_all)

        deltas = [d for d in (harm.success_delta(t, full_by_task[t.id],
                                                 red_by_task[t.id])
                              for t in tasks) if d is not None]
        sdelta = sum(deltas) / len(deltas) if deltas else None

        if change_only:
            verdict = "watch"
            has_signal = False
            if drift >= 0.3:
                confidence = "high"
            elif drift > 0:
                confidence = "medium"
            else:
                confidence = "inconclusive"
            evidence = (f"drift={drift:.2f}, step_inflation={step_inf:.2f}, "
                        f"token_inflation={tok_inf:.1f} (change-only)")
        else:
            has_signal = True
            # Bernoulli indicator: removing the tool helped this run.
            helped = 0
            n = 0
            for t in tasks:
                if t.success_check is None:
                    continue
                paired = zip(full_by_task[t.id], red_by_task[t.id])
                for f_tj, r_tj in paired:
                    n += 1
                    if t.success_check(r_tj) and not t.success_check(f_tj):
                        helped += 1
            r = sprt_update(successes=helped, n=n, p0=0.5, p1=0.75)
            if r.decision == "accept_h1":
                verdict, confidence = "cut", "high"
            elif r.decision == "accept_h0":
                verdict, confidence = "keep", "high"
            else:
                verdict = "watch"
                confidence = ("medium" if sdelta is not None
                              and abs(sdelta) >= 0.05 else "inconclusive")
            evidence = (f"success_delta={sdelta:.2f}, sprt={r.decision} "
                        f"(helped {helped}/{n})" if sdelta is not None
                        else "no outcome data")
        verdicts.append(ToolVerdict(
            tool=tool.name, verdict=verdict, confidence=confidence,
            has_outcome_signal=has_signal, step_inflation=step_inf,
            token_inflation=tok_inf, trajectory_drift=drift,
            success_delta=sdelta, evidence=evidence))

    return AuditReport(n_tasks=len(tasks), n_tools=len(tools),
                       change_only=change_only, verdicts=verdicts)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_audit.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent-prune/audit.py tests/test_audit.py
git commit -m "feat: attribution + verdict engine (audit)"
```

### Task 10: Report rendering (text + JSON)

**Files:**
- Create: `src/agent-prune/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `agent_prune.audit.AuditReport`.
- Produces:
  - `def render_json(report: AuditReport) -> str` — `report.model_dump_json(indent=2)`.
  - `def render_text(report: AuditReport) -> str` — human-readable table. MUST include the header line `"CHANGE-ONLY: no outcome signal — indicates behavioral change, NOT quality"` when `report.change_only` is True, and MUST NOT include it otherwise.

- [ ] **Step 1: Write the failing test**

```python
from agent_prune.audit import AuditReport, ToolVerdict
from agent_prune.report import render_text, render_json

def _report(change_only):
    return AuditReport(n_tasks=2, n_tools=1, change_only=change_only, verdicts=[
        ToolVerdict(tool="bad", verdict="watch", confidence="high",
                    has_outcome_signal=not change_only, step_inflation=3.0,
                    token_inflation=100.0, trajectory_drift=0.5,
                    success_delta=None, evidence="drift=0.50")])

def test_text_report_flags_change_only():
    txt = render_text(_report(change_only=True))
    assert "CHANGE-ONLY" in txt
    assert "bad" in txt

def test_text_report_omits_change_only_flag_when_outcome_present():
    txt = render_text(_report(change_only=False))
    assert "CHANGE-ONLY" not in txt

def test_json_report_roundtrips():
    import json
    txt = render_json(_report(change_only=True))
    data = json.loads(txt)
    assert data["change_only"] is True
    assert data["verdicts"][0]["tool"] == "bad"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_report.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_prune.report'`

- [ ] **Step 3: Write minimal implementation**

```python
from agent_prune.audit import AuditReport

def render_json(report: AuditReport) -> str:
    return report.model_dump_json(indent=2)

def render_text(report: AuditReport) -> str:
    lines = [f"Tool audit — {report.n_tasks} tasks, {report.n_tools} tools"]
    if report.change_only:
        lines.append("[CHANGE-ONLY: no outcome signal — indicates "
                     "behavioral change, NOT quality]")
    lines.append("")
    for v in report.verdicts:
        lines.append(f"  {v.tool:<16} {v.verdict:<6} ({v.confidence}) — {v.evidence}")
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_report.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent-prune/report.py tests/test_report.py
git commit -m "feat: text + JSON report rendering with change-only labeling"
```

---

## Phase 4 — CLI, Demo, Docs

### Task 11: CLI entry point

**Files:**
- Create: `src/agent-prune/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `audit.audit`, `report.{render_text,render_json}`, `runner.CachedRunner`, and a user config module path.
- Produces:
  - `app = typer.Typer()` with one command: `run(config: str, fmt: str = "text", samples: int = 10)`.
  - `def load_config(path: str) -> tuple[list[Task], list[Tool], Adapter]` — imports a Python file at `path` that defines module-level `TASKS: list[Task]`, `TOOLS: list[Tool]`, and `run(task, tools) -> Trajectory`. Returns them.
  - CLI prints `render_text` (fmt="text") or `render_json` (fmt="json") of the audit.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_prune.cli'`

- [ ] **Step 3: Write minimal implementation**

```python
import importlib.util
import typer
from agent_prune.model import Task, Tool
from agent_prune.runner import CachedRunner, Adapter
from agent_prune.audit import audit
from agent_prune.report import render_text, render_json

app = typer.Typer()

def load_config(path: str) -> tuple[list[Task], list[Tool], Adapter]:
    spec = importlib.util.spec_from_file_location("agent-prune_user_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TASKS, module.TOOLS, module.run

@app.command()
def run(config: str, fmt: str = "text", samples: int = 10):
    tasks, tools, adapter = load_config(config)
    report = audit(tasks, tools, CachedRunner(adapter), samples=samples)
    output = render_json(report) if fmt == "json" else render_text(report)
    typer.echo(output)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_cli.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent-prune/cli.py tests/test_cli.py
git commit -m "feat: CLI entry point (agent-prune run <config>)"
```

### Task 12: Bundled demo agent (smoke test)

**Files:**
- Create: `examples/demo_agent.py`
- Test: `tests/test_demo.py`

**Interfaces:**
- Consumes: `model.*`, `audit.audit`, `runner.CachedRunner`.
- Produces: `examples/demo_agent.py` defining `TASKS`, `TOOLS` (including a deliberately-distracting `slow_search` that overlaps `search` and yields wrong answers), and a deterministic `run(task, tools)`. Tasks include `success_check`s so the demo exercises the harm layer.

- [ ] **Step 1: Write the failing test**

```python
# SMOKE TEST ONLY — this proves the plumbing connects, NOT that agent-prune detects
# real distraction. The demo agent is deterministic and rigged so slow_search
# always yields a wrong answer; ANY ablation framework would pass this. Real
# detection capability is established by Phase 0 (§3.1), never by this test.
from examples.demo_agent import TASKS, TOOLS, run
from agent_prune.runner import CachedRunner
from agent_prune.audit import audit

def test_demo_flags_the_planted_distracting_tool():
    report = audit(TASKS, TOOLS, CachedRunner(run), samples=30)
    assert report.change_only is False           # demo has success_checks
    bad = next(v for v in report.verdicts if v.tool == "slow_search")
    assert bad.verdict == "cut"                  # planted signal must be caught
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_demo.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'examples.demo_agent'`

- [ ] **Step 3: Write minimal implementation**

```python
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
```

Also create an empty `examples/__init__.py` so the test can import the module.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_demo.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add examples/__init__.py examples/demo_agent.py tests/test_demo.py
git commit -m "feat: bundled demo agent as reproducible smoke test"
```

### Task 13: README + full test run

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: nothing.
- Produces: user-facing docs. No code.

- [ ] **Step 1: Write the README**

Include, in order: the one-liner ("...no gold-label answers required"); a quickstart showing a `myagent.py` config (`TASKS`, `TOOLS`, `run`) and `agent-prune run myagent.py`; both report examples (harm-layer and CHANGE-ONLY) from the spec; the **Limitations** section copied verbatim from spec §8; a **Security** note stating config files are executed as trusted Python and must never be run untrusted (Global Constraints); and a **Sampling** note stating low `samples` yields `inconclusive` and subtler effects need higher `samples` at real API cost. Do NOT claim "no eval suite required." Explicitly state the bundled demo is a smoke test, not validation.

- [ ] **Step 2: Run the full test suite**

Run: `pytest -v`
Expected: all tests from Tasks 2–12 PASS.

- [ ] **Step 3: Run the CLI against the demo end-to-end**

Run: `agent-prune run examples/demo_agent.py --samples 5`
Expected: prints a Tool audit report; `slow_search` shows verdict `cut`.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: README with honest framing, quickstart, and limitations"
```
