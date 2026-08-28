import { describe, it, expect } from "vitest";
import { leaveOneOutSubsets, FULL, BASELINE } from "../src/ablation.js";
import { tool } from "../src/model.js";

describe("leaveOneOutSubsets", () => {
  it("produces full, baseline, and one leave-one-out per tool", () => {
    const tools = [tool("a"), tool("b"), tool("c")];
    const subsets = leaveOneOutSubsets(tools);

    expect(subsets.get(FULL)!.map((t) => t.name)).toEqual(["a", "b", "c"]);
    expect(subsets.get(BASELINE)).toEqual([]);
    expect(subsets.get("a")!.map((t) => t.name)).toEqual(["b", "c"]);
    expect(subsets.get("b")!.map((t) => t.name)).toEqual(["a", "c"]);
    expect(subsets.get("c")!.map((t) => t.name)).toEqual(["a", "b"]);
  });

  it("full subset is a copy, not the input array", () => {
    const tools = [tool("a")];
    const subsets = leaveOneOutSubsets(tools);
    expect(subsets.get(FULL)).not.toBe(tools);
    expect(subsets.get(FULL)).toEqual(tools);
  });

  it("handles empty tool list", () => {
    const subsets = leaveOneOutSubsets([]);
    expect(subsets.get(FULL)).toEqual([]);
    expect(subsets.get(BASELINE)).toEqual([]);
    expect(subsets.size).toBe(2);
  });
});
