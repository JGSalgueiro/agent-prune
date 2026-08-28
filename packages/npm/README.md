# agent-prune (npm)

**agent-prune ablates your agent's tool set and shows you which tools change its
behavior — and, with an outcome check, which of those changes actually hurt.
No gold-label answers required.**

This is the TypeScript/Node port of [agent-prune](https://github.com/JGSalgueiro/agent-prune).
It is a faithful 1:1 port of the Python package — same leave-one-out (LOO)
ablation, same per-task SPRT verdict, same change vs. harm layering.

Per tool, agent-prune returns a verdict — **keep / watch / cut** — with evidence
and a confidence level (`high` / `medium` / `inconclusive`).

## Install

```bash
npm install agent-prune
```

## Quickstart

Write a config module (`myagent.ts`) exporting three names — `TASKS`, `TOOLS`,
and a `run(task, tools) => Trajectory` adapter that drives your agent:

```ts
import { task, tool, trajectory, toolCall, type Task, type Tool } from "agent-prune";

export const TOOLS: Tool[] = [tool("search"), tool("calculator"), tool("slow_search")];

export const TASKS: Task[] = [
  task({ id: "lookup", prompt: "find the capital of France",
        successCheck: (tj) => tj.output === "correct" }),
  task({ id: "math", prompt: "what is 2+2",
        successCheck: (tj) => tj.output === "correct" }),
];

export function run(t: Task, tools: Tool[]) {
  // Call your real agent here with exactly `tools` exposed, and return a
  // Trajectory describing what it did. Deterministic-per-seed is ideal.
  return trajectory({ toolCalls: [toolCall("search")], steps: 3, tokens: 100, output: "correct" });
}
```

Then audit it. A `.ts` config runs under `tsx`; a compiled `.js`/`.mjs` config
runs under plain `node`:

```bash
npx tsx node_modules/agent-prune/dist/cli.js run myagent.ts --samples 30
# or, if your config is compiled JS:
agent-prune run myagent.js --fmt json --samples 30
```

Or drive it programmatically:

```ts
import { audit, CachedRunner, renderText } from "agent-prune";
import { TASKS, TOOLS, run } from "./myagent.js";

const report = audit(TASKS, TOOLS, new CachedRunner(run), 30);
console.log(renderText(report));
```

## Reading the report

**Harm layer** (when tasks have `successCheck`):

```
Tool audit — 2 tasks, 3 tools

  search           keep   (high) — success_delta=0.00, per-task sprt=accept_h0/accept_h0 (helped 0/60)
  calculator       keep   (high) — success_delta=0.00, per-task sprt=accept_h0/accept_h0 (helped 0/60)
  slow_search      cut    (high) — success_delta=-0.50, per-task sprt=accept_h1/accept_h0 (helped 30/60)
```

**Change-only** (no `successCheck` anywhere) — agent-prune can only report that
behavior *changed*, not that it got worse, so it never recommends `cut`:

```
Tool audit — 2 tasks, 3 tools
[CHANGE-ONLY: no outcome signal — indicates behavioral change, NOT quality]

  slow_search      watch  (high) — drift=0.50, step_inflation=2.00, token_inflation=100.0 (change-only)
```

## The demo is a smoke test, not validation

`examples/demo_agent.ts` is a deterministic, rigged demo: `slow_search` always
yields a wrong answer, so `tests/demo.test.ts` merely proves the plumbing
connects end-to-end. It does **not** demonstrate that agent-prune detects real
tool distraction — any ablation framework would pass it.

## How the verdict is decided

The harm-layer verdict is decided by a **Sequential Probability Ratio Test**
(SPRT), applied **per task** and then aggregated: a tool is `cut` if removing it
significantly helps on *any* task (`accept_h1`), `keep` if it is benign on *all*
tasks (`accept_h0`), and `watch` otherwise. Applying the SPRT per task (rather
than pooling runs across tasks) prevents a strong single-task effect from being
averaged into invisibility.

## Sampling

`--samples` is a fixed budget per (task, tool-subset). Low budgets make subtle
effects come back `inconclusive`. Note the SPRT needs at least 8 consecutive
"helped" runs to ever reach `accept_h1`, so any `--samples < 8` can never yield
`cut` — that is correct, honest behavior, not a bug.

## Security

The config file is **executed as trusted code** — it defines the adapter that
drives your agent. Only point agent-prune at config files you wrote or trust;
never run it against untrusted input.

## Develop

```bash
npm install
npm run typecheck
npm run build
npm test
```

## License

MIT — see [LICENSE](./LICENSE).
