#!/usr/bin/env node
// Checks that every e2e case file ran in exactly one shard of its serving
// mode, from the reports the shards wrote (tests/e2e/src/harness/
// shard-plan.ts, ShardReporter). The shards plan their split independently,
// so a plan that differs between them, a shard that ran nothing, or a file
// that fell between two shards would otherwise pass as a green leg.
//
//   node scripts/e2e-shard-check.mjs <report-dir> [<timings-dir>]
//
// <report-dir> holds <mode>/<shard>.json. With <timings-dir>, each mode's
// recorded durations are written to <timings-dir>/<mode>.json, the file the
// next runs shard by.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [reportDir, timingsDir] = process.argv.slice(2);
if (!reportDir) {
  console.error("usage: e2e-shard-check.mjs <report-dir> [<timings-dir>]");
  process.exit(2);
}

const errors = [];
const modes = (existsSync(reportDir) ? readdirSync(reportDir, { withFileTypes: true }) : [])
  .filter((d) => d.isDirectory())
  .map((d) => d.name)
  .sort();
if (modes.length === 0) errors.push(`no shard reports under ${reportDir}`);

for (const mode of modes) {
  const reports = readdirSync(join(reportDir, mode))
    .filter((f) => f.endsWith(".json"))
    .map((f) => JSON.parse(readFileSync(join(reportDir, mode, f), "utf8")));
  if (reports.length === 0) {
    errors.push(`${mode}: no shard reports`);
    continue;
  }
  const count = reports[0].count;
  const indices = reports.map((r) => r.index).sort((a, b) => a - b);
  const expected = Array.from({ length: count }, (_, i) => i + 1);
  if (reports.some((r) => r.count !== count) || indices.join() !== expected.join()) {
    errors.push(
      `${mode}: shard reports ${reports.map((r) => `${r.index}/${r.count}`).join(", ")}, expected one of each of 1..${count}/${count}`,
    );
    continue;
  }

  const files = [...reports[0].files].sort();
  for (const r of reports) {
    if ([...r.files].sort().join("\n") !== files.join("\n")) {
      errors.push(`${mode}: shard ${r.index} resolved a different file list from shard ${reports[0].index}`);
    }
  }

  const shardsOf = new Map(files.map((f) => [f, []]));
  const timings = {};
  for (const r of reports) {
    for (const [file, ms] of Object.entries(r.ran)) {
      if (!shardsOf.has(file)) {
        errors.push(`${mode}: shard ${r.index} ran ${file}, which is not in the resolved file list`);
        continue;
      }
      shardsOf.get(file).push(r.index);
      timings[file] = ms;
    }
  }
  for (const [file, shards] of shardsOf) {
    if (shards.length !== 1) {
      errors.push(
        `${mode}: ${file} ran in ${shards.length} shards${shards.length ? ` (${shards.join(", ")})` : ""}`,
      );
    }
  }
  console.log(`${mode}: ${files.length} files across ${count} shards`);

  if (timingsDir) {
    mkdirSync(timingsDir, { recursive: true });
    writeFileSync(join(timingsDir, `${mode}.json`), JSON.stringify(timings, null, 1));
  }
}

for (const e of errors) console.log(`::error::${e}`);
process.exit(errors.length ? 1 : 0);
