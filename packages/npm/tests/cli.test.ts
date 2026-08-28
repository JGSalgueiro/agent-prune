import { describe, it, expect } from "vitest";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { parseArgs, runCli, loadConfig, HelpRequested } from "../src/cli.js";

const here = dirname(fileURLToPath(import.meta.url));
const okConfig = join(here, "fixtures", "config_ok.ts");

describe("parseArgs", () => {
  it("requires a subcommand and treats no args as help", () => {
    expect(() => parseArgs([])).toThrow(HelpRequested);
    expect(() => parseArgs(["--help"])).toThrow(HelpRequested);
  });

  it("rejects unknown commands", () => {
    expect(() => parseArgs(["frobnicate", "x"])).toThrow(/Unknown command/);
  });

  it("parses run with defaults", () => {
    const a = parseArgs(["run", "cfg.ts"]);
    expect(a).toEqual({ config: "cfg.ts", fmt: "text", samples: 10 });
  });

  it("parses --fmt and --samples", () => {
    const a = parseArgs(["run", "cfg.ts", "--fmt", "json", "--samples", "30"]);
    expect(a).toEqual({ config: "cfg.ts", fmt: "json", samples: 30 });
  });

  it("validates --fmt", () => {
    expect(() => parseArgs(["run", "cfg.ts", "--fmt", "yaml"])).toThrow(/--fmt/);
  });

  it("validates --samples is a positive integer", () => {
    expect(() => parseArgs(["run", "cfg.ts", "--samples", "0"])).toThrow(/positive integer/);
    expect(() => parseArgs(["run", "cfg.ts", "--samples", "x"])).toThrow(/positive integer/);
  });

  it("requires a config argument", () => {
    expect(() => parseArgs(["run"])).toThrow(/Missing required/);
  });
});

describe("loadConfig", () => {
  it("loads TASKS, TOOLS, and run from a config module", async () => {
    const cfg = await loadConfig(okConfig);
    expect(cfg.TASKS).toHaveLength(1);
    expect(cfg.TOOLS.map((t) => t.name)).toEqual(["search", "bad"]);
    expect(typeof cfg.run).toBe("function");
  });

  it("rejects a module missing exports", async () => {
    await expect(loadConfig(join(here, "cli.test.ts"))).rejects.toThrow(/must export/);
  });
});

describe("runCli end-to-end", () => {
  it("produces a text report that cuts the bad tool", async () => {
    const out = await runCli({ config: okConfig, fmt: "text", samples: 30 });
    expect(out).toContain("Tool audit");
    expect(out).toMatch(/bad\s+cut/);
  });

  it("produces valid JSON with --fmt json", async () => {
    const out = await runCli({ config: okConfig, fmt: "json", samples: 30 });
    const parsed = JSON.parse(out);
    expect(parsed.changeOnly).toBe(false);
    const bad = parsed.verdicts.find((v: { tool: string }) => v.tool === "bad");
    expect(bad.verdict).toBe("cut");
  });
});
