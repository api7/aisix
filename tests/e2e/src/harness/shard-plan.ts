import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, relative } from "node:path";

import type { Reporter, TestModule } from "vitest/node";
import { BaseSequencer, type TestSpecification } from "vitest/node";

/** Milliseconds each case file took, keyed by its path under tests/e2e. */
export type Timings = Record<string, number>;

/**
 * Splits `files` into `count` shards of about equal total duration: longest
 * first, each onto the shard with the least so far. A file `timings` does not
 * know (a new one) is charged the median of the known ones, never dropped.
 * Every shard computes the whole plan from the same inputs and keeps its own
 * part, so the plan must not depend on the order `files` arrive in.
 */
export function planShards(files: string[], timings: Timings, count: number): string[][] {
  const fallback = median(Object.values(timings));
  const cost = (file: string) => timings[file] ?? fallback;
  const ordered = [...new Set(files)].sort(
    (a, b) => cost(b) - cost(a) || (a < b ? -1 : a > b ? 1 : 0),
  );
  const shards = Array.from({ length: count }, () => ({ files: [] as string[], load: 0 }));
  for (const file of ordered) {
    const lightest = shards.reduce((min, s) => (s.load < min.load ? s : min));
    lightest.files.push(file);
    lightest.load += cost(file);
  }
  return shards.map((s) => s.files);
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

/**
 * The timings named by E2E_SHARD_TIMINGS, or null when it is unset. Set but
 * unreadable is an error rather than a fallback: the other shards may have
 * read it, and two plans would run some files twice and others never.
 */
function loadTimings(): Timings | null {
  const path = process.env.E2E_SHARD_TIMINGS;
  if (!path) return null;
  return JSON.parse(readFileSync(path, "utf8")) as Timings;
}

/** What this shard was given and what it ran, for the CI coverage check. */
interface ShardReport {
  index: number;
  count: number;
  /** Every case file the run resolved, before sharding. */
  files: string[];
  /** Case files this shard ran, with how long each took. */
  ran: Timings;
}

// The sequencer and the reporter are separate objects vitest builds from
// the config; this is how the first hands the file list to the second.
const pending = Symbol.for("aisix.e2e.shardReport");
type ReportGlobal = { [pending]?: Omit<ShardReport, "ran"> };

/**
 * Shards by recorded duration when E2E_SHARD_TIMINGS names a timings file,
 * and runs each shard's longest files first so its forks finish together.
 * Without one it is vitest's own sequencer, unchanged.
 */
export class DurationSequencer extends BaseSequencer {
  private readonly timings = loadTimings();

  override async shard(specs: TestSpecification[]): Promise<TestSpecification[]> {
    const { index, count } = this.ctx.config.shard!;
    const files = specs.map((s) => this.key(s));
    (globalThis as ReportGlobal)[pending] = { index, count, files };
    if (!this.timings) return super.shard(specs);
    const mine = new Set(planShards(files, this.timings, count)[index - 1]);
    const kept = specs.filter((s) => mine.has(this.key(s)));
    const total = (list: string[]) =>
      Math.round(list.reduce((sum, f) => sum + (this.timings![f] ?? 0), 0) / 1000);
    const unknown = [...mine].filter((f) => !(f in this.timings!)).length;
    console.log(
      `shard ${index}/${count}: ${kept.length} of ${files.length} files, ` +
        `${total([...mine])} s of ${total(files)} s recorded` +
        (unknown ? `, ${unknown} without a recorded duration` : ""),
    );
    return kept;
  }

  override async sort(specs: TestSpecification[]): Promise<TestSpecification[]> {
    if (!this.timings) return super.sort(specs);
    const timings = this.timings;
    const fallback = median(Object.values(timings));
    const cost = (s: TestSpecification) => timings[this.key(s)] ?? fallback;
    return [...specs].sort((a, b) => cost(b) - cost(a));
  }

  private key(spec: TestSpecification): string {
    return relative(this.ctx.config.root, spec.moduleId);
  }
}

/**
 * Writes this shard's report to E2E_SHARD_REPORT: the CI gate checks from
 * every shard's report that each case file ran in exactly one shard, and on
 * main merges the durations into the timings the next runs shard by.
 */
export class ShardReporter implements Reporter {
  private root = "";

  onInit(vitest: { config: { root: string } }): void {
    this.root = vitest.config.root;
  }

  onTestRunEnd(modules: ReadonlyArray<TestModule>): void {
    const path = process.env.E2E_SHARD_REPORT;
    const given = (globalThis as ReportGlobal)[pending];
    if (!path || !given) return;
    const ran: Timings = {};
    for (const module of modules) {
      const d = module.diagnostic();
      ran[relative(this.root, module.moduleId)] = Math.round(
        d.environmentSetupDuration + d.prepareDuration + d.collectDuration + d.setupDuration + d.duration,
      );
    }
    const report: ShardReport = { ...given, ran };
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, JSON.stringify(report));
  }
}
