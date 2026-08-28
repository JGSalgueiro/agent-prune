# agent-prune — Design Document

*Date: 2026-08-28*

---

## 1. What it is

**agent-prune** is a code-first Python tool for **tool-set ablation auditing** of AI
agents. It measures the **behavioral change attributable to each tool** — via
leave-one-out ablation — and, when given an outcome signal, tells you whether that
change is actually **harmful** (the vendor-acknowledged "tool distraction" failure
mode: adding tools/skills/MCP servers makes an agent worse at picking the right
tool, wastes steps/tokens, or degrades tasks it previously handled cleanly).

**One-liner:**
> *"agent-prune ablates your agent's tool set and shows you which tools change its
> behavior — and, with an outcome check, which of those changes actually hurt.
> No gold-label answers required."*

The hero use case (v1) is a **one-shot tool-set audit** (no prior baseline needed):
point agent-prune at your agent + tools + a handful of representative tasks, and it
tells you, per tool, **keep / watch / cut**, with evidence and a confidence level.

**A note on honesty (this framing is deliberate).** Behavioral *change* is not the
same as *harm*. Adding a tool changes trajectories almost by definition — the agent
has more options. Judge-free structural signals (step/token inflation, trajectory
drift, invocation frequency) measure that *change*; they cannot, on their own,
prove the change is *bad*. Turning "change" into "regression" requires an **outcome
signal** (`success_check`). agent-prune is therefore honest about two layers:
- **Change layer (no gold labels):** what each tool does to behavior. Always available.
- **Harm layer (needs `success_check`):** whether that change degrades outcomes.
  Strongly recommended — without it, verdicts are about change, not quality.

## 2. Why it might matter (validation summary)

Grounded in research + real developer feedback (2025–2026):

- **Vendor-acknowledged:** Anthropic — *"more tools don't always lead to better
  outcomes"*; *"bloated tool sets"* are *"one of the most common failure modes"*;
  prescribed fix is manual *"curate a minimal viable set"* / prune.
- **Developers feel it, in their words:** *"agents get confused when they have too
  many tools with similar-sounding names and start hallucinating tool calls"*;
  *"it appears to choose tools randomly... keeps running custom CLI commands when it
  has instructions to use Makefile targets"*; *"context distraction (irrelevant info
  consuming attention budget)"* is a named failure mode.
- **Gap in the market:** no mainstream tool (promptfoo, DeepEval, LangSmith,
  Braintrust, Langfuse, Phoenix) does **judge-free, ablation-based** tool-distraction
  detection. Current best practice is literally *"a human decides if it's clear."*

**Known strategic risks (documented honestly, not hidden):**
1. **The core effect may be too noisy to detect reliably** (the most dangerous
   risk). Incumbents (LangSmith, Braintrust, Langfuse) already hold the primitives
   (traces, tool-call logs, token counts) and could add tool-presence correlation
   trivially. If they haven't, it may be *because the signal is weak*, not because
   nobody thought of it. This is why **Phase 0 is a blocking go/no-go gate** (§3.1).
2. The field is trending toward **dynamic tool selection** (tool-RAG / progressive
   disclosure / runtime routing). If a retriever is good, distraction is solved
   *architecturally*, not by auditing. agent-prune targets **static** tool sets, whose
   audience may be an increasingly narrow window: early-stage builders who feel the
   pain but, once sophisticated, often switch to dynamic routing. Positioned as
   complementary ("audit before you decide what to put in your retriever"), but the
   adoption window is a real risk, not a footnote.
3. The **"unrelated-task regression"** framing is the least third-party-corroborated
   claim. v1 therefore leads with the honest, defensible framing — *behavioral
   change attributable to a tool* — and treats "harm" as a separate layer gated on
   `success_check`. Newer models (Claude 3.7+, GPT-4o/5-class, Gemini 2.x) have
   improved tool routing; the failure mode may be *shrinking*, so Phase 0 must
   confirm it is still detectable on current models.
4. Judge-free structural signals measure **change, not quality**. Without
   `success_check` they produce false positives ("cut" a tool that changed
   trajectories but didn't hurt outcomes). Mitigation: reframe (§1), make
   `success_check` strongly recommended (§4.5), and treat `inconclusive` as
   first-class.

## 3. Scope

### 3.1 Phase 0 — empirical validation (BLOCKING go/no-go gate)

**No production code ships until this passes.** By hand (or with a throwaway
script), on **2–3 real agents running current models**, ablate the tool set and
measure whether structural signals (step count, trajectory shape, invocation
frequency) — and, where available, an outcome check — actually predict whether
removing a tool helps.

- **Go:** a clear, repeatable signal emerges within ~2 hours of manual work — i.e.
  structural/outcome signals meaningfully distinguish a harmful tool from a benign
  one on tasks a human wouldn't have flagged by eye.
- **No-go:** the effect is absent, tiny, purely context-bloat (already handled by
  tool-RAG), or hopelessly model-dependent. → **pivot** toward "is my
  tool-retriever surfacing the right tools?" or **kill**.

Rationale: if 2 hours of manual ablation can't surface the signal, the tool can't
either. This gate directly answers Risk #1 (§2).

### 3.2 Build order (after Phase 0 passes)

1. **Phase 1 — adaptive-sampling foundation.** Choose and implement the stopping
   rule (SPRT or Bayesian), validate it on *synthetic* data with known effect
   sizes before any agent code. Confidence levels are meaningless until this is
   proven; everything else depends on it.
2. **Phase 2 — ablation engine + adapter contract + trajectory capture.**
3. **Phase 3 — signals + attribution + report.**
4. **Phase 4 — bundled demo (smoke test) + docs.**

### 3.3 In / out of scope (v1)

**In scope (v1):**
- Python-first, code-first CLI + library (no UI, no SaaS, no dashboard).
- One-shot tool-set audit via **leave-one-out (LOO) ablation**.
- **Judge-free structural signals** as the core detection.
- **Adaptive sequential sampling** for non-determinism, with **caching**.
- Per-tool verdict (**keep / watch / cut**) + **confidence** + evidence.
- Readable text report + machine-readable JSON.
- A **bundled reference demo agent** with a deliberately-distracting tool.

**Out of scope (v1 — YAGNI):**
- No UI/dashboard; report is CLI text + JSON, reviewed like any file.
- No over-time baseline tracking (the before/after "regression guard" mode is a
  later addition; v1 is one-shot audit).
- No general-purpose eval framework — **not** competing with promptfoo/DeepEval.
- No framework-specific adapters beyond the one generic contract.
- No TypeScript (fast-follow; core is designed to be portable).
- No tool-interaction / subset-combinatorial ablation (LOO only; documented limit).

## 4. Architecture

```
Task suite + Adapter
        │
        ▼
  Ablation engine  ──► picks tool subsets (full, full-minus-each-tool, baseline)
        │
        ▼
  Adaptive scorer  ──► runs each (task, subset) N× via adapter, N chosen adaptively
        │              (caches shared runs; stops when confident/inconclusive)
        ▼
  Collected Trajectories
        │
        ▼
  Signal + attribution engine ──► computes judge-free signals, attributes to tools
        │
        ▼
  Report (text + JSON): per-tool keep/watch/cut + confidence + evidence
```

### 4.1 Adapter contract (the only thing the user writes)

```python
def run(task: Task, tools: list[Tool]) -> Trajectory:
    """User-provided. agent-prune controls WHICH tools are passed in (the ablation
    lever); the user controls HOW their agent runs. Framework-agnostic, no
    monkeypatching."""
```

### 4.2 Core data model

- **`Tool`** — an identifier + whatever the user's agent needs to expose it
  (opaque to agent-prune; agent-prune only decides inclusion/exclusion).
- **`Task`** — `{ prompt, optional success_check }`. Suite = `list[Task]`.
- **`Trajectory`** — captured per run: ordered tool calls (name + args), step
  count, token usage, final output.

### 4.3 Ablation engine

- v1 strategy: **leave-one-out** — run the full tool set, then the full set minus
  each tool in turn, plus a baseline (no/minimal tools). Isolates each tool's
  *marginal* effect without combinatorial blow-up.
- Documented limitation: misses **interaction** effects (tool A only harms when B
  present). Acceptable for v1.

### 4.4 Adaptive scorer (the trustworthy core — Phase 1, built first)

- **This is the statistical foundation; it is chosen and validated before any other
  code (§3.2, Phase 1).** Confidence levels are meaningless without it, and the
  differentiation from "just run it N times" collapses to zero. Candidate methods:
  **SPRT (sequential probability ratio test)** or a **Bayesian stopping rule**;
  the choice is made and calibrated on synthetic data with known effect sizes.
- Runs each `(task, subset)` a **fixed budget** of samples in v1; the **SPRT
  decides the verdict/confidence** over that budget (so Phase 1 is on the main
  path, not dead code). Adaptive *early stopping* — halting sampling once the SPRT
  decides — is the only deferred piece and is additive.
- **Caching** by `(task, subset, seed)` so full-set runs are computed once and
  reused across all LOO comparisons; re-audits after adding one tool only run new
  deltas. (This shared-run structure is a genuine insight LOO makes possible.)
- Directly resolves the cost-vs-statistical-power vise (small N = meaningless,
  big N = expensive) by spending compute only where signal is unclear.

### 4.5 Signals (v1 detection)

Two layers, explicitly separated (see §1). The change layer needs no gold labels;
the harm layer needs `success_check`.

**Change layer — structural, no gold labels (measures behavioral change, NOT harm):**
1. **Invocation frequency shift** — how often a tool is called across tasks
   (including on tasks where it is plausibly irrelevant). Note: without ground
   truth we cannot label a call "unnecessary" — we report *frequency and where*,
   and leave the judgment to the user or the harm layer.
2. **Step / token inflation** — cost change attributable to a tool. A signal of
   *change*, explicitly **not** proof of degradation (more steps can still succeed).
3. **Trajectory drift** — how much the solution path changes when the tool is
   present. Reported as magnitude of change, with the caveat that *some* drift is
   expected whenever options increase.

**Harm layer — requires `success_check` (STRONGLY RECOMMENDED, not optional):**
4. **Success delta** — does adding the tool change task-outcome quality? This is the
   only signal that measures *harm* rather than *change*. Without it, agent-prune can
   only report that a tool alters behavior — not that it hurts. The `keep/cut`
   verdict is only trustworthy when this layer is present; audits run without it are
   clearly labeled **"change-only (no outcome signal — verdicts indicate behavioral
   change, not quality)."**

### 4.6 Attribution + report

- Per tool: `+helps / -hurts` counts across tasks, a **keep / watch / cut**
  verdict, a **confidence level**, and the concrete evidence (which signal fired on
  which tasks). Projected suite improvement from cutting flagged tools.
- Output: human-readable text report + JSON. **Inconclusive is a first-class
  verdict** — never present noise as signal.

Example report shape:

```
Tool audit — 12 tasks, 6 tools   [harm layer: success_check present]

  search_web      +5 / -0   keep    (high confidence)
  get_weather     +2 / -0   keep    (high confidence)
  delete_record   +1 / -4   cut     (high confidence) — success dropped on 4 tasks (+40% steps)
  legacy_lookup    0 / -3   cut     (medium confidence) — only hurts outcomes
  fuzzy_search     ? / ?     watch   (inconclusive — needs more samples / bigger suite)

Recommendation: dropping delete_record + legacy_lookup
projected task success 71% -> 89%.
```

Without `success_check`, the same audit is clearly marked as change-only:

```
Tool audit — 12 tasks, 6 tools   [CHANGE-ONLY: no outcome signal — indicates
                                  behavioral change, NOT quality]

  delete_record   trajectory drift on 4 tasks, +40% steps   (high confidence)
  legacy_lookup   invoked on 3 tasks where not expected      (medium confidence)
  ...
  → review these tools manually, or add success_check for keep/cut verdicts.
```

## 5. Error handling & robustness

- **Per-run isolation:** a single crashed adapter run does not abort the audit;
  it is recorded and excluded, surfaced in the report.
- **Non-determinism:** always expressed as **confidence**, never hidden.
  `inconclusive` is a valid, first-class outcome.
- **Honesty over false precision:** a 4-point gap indistinguishable from noise is
  reported as inconclusive, not as a verdict.

## 6. Testing strategy

- **Bundled reference demo agent** with a deliberately-distracting tool. This is a
  **smoke test, not validation**: it proves agent-prune can detect a *planted* signal in
  a controlled scenario — it does **not** prove real-world validity (that is Phase 0,
  §3.1). Framed as such in docs to avoid overclaiming. It also serves as the
  guaranteed-reproducible README demo.
- Unit tests for: ablation subset generation, adaptive-sampling stop conditions
  (validated against synthetic data with known effect sizes, per Phase 1),
  each signal, attribution/verdict logic, caching correctness.

## 7. Language & portability

- **Python-first** (pytest/CLI ecosystem, largest agent-dev audience).
- Core logic (ablation, sampling, signals, attribution, report) is
  **language-agnostic**; only the adapter + CLI packaging are language-specific.
  Design the core boundary cleanly so a **TypeScript fast-follow** is mostly
  adapter + packaging.
- Naming: PyPI `agent-prune` (verified available). npm `agent-prune` is a dead/deprecated
  package — TS release will ship scoped (e.g. `@agent-prune/agents`) later.

## 8. Explicitly documented limitations (for the README)

- LOO ablation isolates **marginal** effects; it measures *behavioral change*
  attributable to a tool, which is **not the same as harm** — the harm layer
  requires `success_check`.
- LOO misses tool-**interaction** effects (A only harms when B present).
- Structural signals are **proxies**, not ground truth; without an outcome check
  they indicate change, not quality.
- A `list[Task]` **is** a lightweight eval suite — agent-prune removes the need for
  *gold-label answers*, not the need for representative tasks.
- Assumes **static** tool sets; complementary to (not a replacement for) tool-RAG /
  dynamic tool selection, whose adoption may narrow agent-prune's audience over time.
- Verdict quality scales with suite representativeness and sampling budget.

## 9. Open questions (to resolve during planning)

- **[Phase 1]** Which sequential test (SPRT vs Bayesian), and its calibration —
  now scheduled as the first build phase, not a loose end.
- Trajectory serialization format (readable, diffable).
- How to present invocation-frequency signal without implying "unnecessary"
  (optional user hint marking which tools are expected per task?).
- Minimum viable suite size guidance for trustworthy verdicts.
