#!/usr/bin/env node
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import type { Task, Tool } from "./model.js";
import type { Adapter } from "./runner.js";
import { CachedRunner } from "./runner.js";
import { audit } from "./audit.js";
import { renderText, renderJson } from "./report.js";

export interface UserConfig {
  TASKS: Task[];
  TOOLS: Tool[];
  run: Adapter;
}

/**
 * Load a user config module.
 *
 * SECURITY: this imports and executes the config file as trusted code (it
 * defines the adapter that drives your agent). Only point agent-prune at config
 * files you wrote or trust — never at untrusted input.
 *
 * The config may be a .ts file (run via `tsx`) or a compiled .js/.mjs module.
 * It must export `TASKS`, `TOOLS`, and `run`.
 */
export async function loadConfig(path: string): Promise<UserConfig> {
  const abs = resolve(process.cwd(), path);
  const mod = (await import(pathToFileURL(abs).href)) as Partial<UserConfig>;
  if (!mod.TASKS || !mod.TOOLS || typeof mod.run !== "function") {
    throw new Error(
      `Config ${path} must export TASKS (Task[]), TOOLS (Tool[]), and run (Adapter).`,
    );
  }
  return { TASKS: mod.TASKS, TOOLS: mod.TOOLS, run: mod.run };
}

export interface CliArgs {
  config: string;
  fmt: "text" | "json";
  samples: number;
}

const USAGE = `agent-prune — tool-set ablation auditing for AI agents

Usage:
  agent-prune run <config> [--fmt text|json] [--samples N]

Arguments:
  <config>          Path to a config module exporting TASKS, TOOLS, run.

Options:
  --fmt <text|json> Output format (default: text)
  --samples <N>     Samples per (task, subset) (default: 10)
  -h, --help        Show this help
`;

/** Parse argv (excluding node + script) into a validated CliArgs. */
export function parseArgs(argv: string[]): CliArgs {
  if (argv.length === 0 || argv[0] === "-h" || argv[0] === "--help") {
    throw new HelpRequested();
  }
  if (argv[0] !== "run") {
    throw new Error(`Unknown command: ${argv[0]}. Try 'agent-prune run <config>'.`);
  }
  const rest = argv.slice(1);
  let config: string | undefined;
  let fmt: "text" | "json" = "text";
  let samples = 10;
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i]!;
    if (a === "--fmt") {
      const v = rest[++i];
      if (v !== "text" && v !== "json") {
        throw new Error(`--fmt must be 'text' or 'json', got '${v}'.`);
      }
      fmt = v;
    } else if (a === "--samples") {
      const v = rest[++i];
      const n = Number(v);
      if (!Number.isInteger(n) || n <= 0) {
        throw new Error(`--samples must be a positive integer, got '${v}'.`);
      }
      samples = n;
    } else if (a === "-h" || a === "--help") {
      throw new HelpRequested();
    } else if (a.startsWith("-")) {
      throw new Error(`Unknown option: ${a}`);
    } else if (config === undefined) {
      config = a;
    } else {
      throw new Error(`Unexpected extra argument: ${a}`);
    }
  }
  if (config === undefined) {
    throw new Error("Missing required <config> argument.");
  }
  return { config, fmt, samples };
}

export class HelpRequested extends Error {}

/** Run the audit described by a config file and return the rendered output. */
export async function runCli(args: CliArgs): Promise<string> {
  const { TASKS, TOOLS, run } = await loadConfig(args.config);
  const report = audit(TASKS, TOOLS, new CachedRunner(run), args.samples);
  return args.fmt === "json" ? renderJson(report) : renderText(report);
}

/** Entrypoint: parse process.argv, run, print, and set exit code. */
export async function main(argv: string[] = process.argv.slice(2)): Promise<void> {
  try {
    const args = parseArgs(argv);
    const output = await runCli(args);
    process.stdout.write(output + "\n");
  } catch (err) {
    if (err instanceof HelpRequested) {
      process.stdout.write(USAGE);
      return;
    }
    process.stderr.write(`error: ${(err as Error).message}\n`);
    process.exitCode = 1;
  }
}

// Run when invoked as the CLI binary (not when imported).
const invokedPath = process.argv[1] ? resolve(process.argv[1]) : "";
const thisPath = resolve(new URL(import.meta.url).pathname);
if (invokedPath && (invokedPath === thisPath || invokedPath.endsWith("cli.js"))) {
  void main();
}
