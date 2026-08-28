import { task, tool, trajectory, toolCall, type Task, type Tool } from "../../src/model.js";

export const TOOLS: Tool[] = [tool("search"), tool("bad")];

export const TASKS: Task[] = [
  task({ id: "t1", prompt: "p", successCheck: (tj) => tj.output === "correct" }),
];

export function run(_t: Task, tools: Tool[]) {
  const names = new Set(tools.map((x) => x.name));
  if (names.has("bad")) {
    return trajectory({ toolCalls: [toolCall("bad")], steps: 6, tokens: 200, output: "wrong" });
  }
  return trajectory({ toolCalls: [toolCall("search")], steps: 3, tokens: 100, output: "correct" });
}
