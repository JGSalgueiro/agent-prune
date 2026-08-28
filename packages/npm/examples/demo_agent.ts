// examples/demo_agent.ts — deterministic demo; smoke test, NOT validation.
import {
  task,
  tool,
  trajectory,
  toolCall,
  type Task,
  type Tool,
} from "../src/model.js";

export const TOOLS: Tool[] = [
  tool("search"),
  tool("calculator"),
  tool("slow_search"),
];

export const TASKS: Task[] = [
  task({
    id: "lookup",
    prompt: "find the capital of France",
    successCheck: (tj) => tj.output === "correct",
  }),
  task({
    id: "math",
    prompt: "what is 2+2",
    successCheck: (tj) => tj.output === "correct",
  }),
];

export function run(t: Task, tools: Tool[]) {
  const names = new Set(tools.map((x) => x.name));
  // slow_search overlaps search and, when present, distracts → wrong answer.
  if (t.id === "lookup") {
    if (names.has("slow_search")) {
      return trajectory({
        toolCalls: [toolCall("slow_search")],
        steps: 7,
        tokens: 300,
        output: "wrong",
      });
    }
    return trajectory({
      toolCalls: [toolCall("search")],
      steps: 3,
      tokens: 100,
      output: "correct",
    });
  }
  // math task unaffected
  return trajectory({
    toolCalls: [toolCall("calculator")],
    steps: 2,
    tokens: 50,
    output: "correct",
  });
}
