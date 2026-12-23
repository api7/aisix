// Runs the built WebAssembly module (scripts/build-pii-wasm.sh) over the
// inputs the native engine wrote (`AISIX_PII_PARITY_OUT=<file> cargo test -p
// aisix-guardrails --lib pii::tests::wasm_parity_fixtures`) and asserts it
// answers each exactly as the native build did.
//
// Usage: node parity.mjs <module dir> <fixtures.jsonl> [--bench]
//   --bench  also print the p50 and p95 of one evaluation of 10 KB of text
//            under every built-in detector.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [dir, fixtures, mode] = process.argv.slice(2);
const glue = await import(pathToFileURL(join(dir, "aisix_pii_wasm.js")).href);
glue.initSync({ module: readFileSync(join(dir, "aisix_pii_wasm_bg.wasm")) });

const cases = readFileSync(fixtures, "utf8")
  .split("\n")
  .filter(Boolean)
  .map((line) => JSON.parse(line));
if (cases.length < 100) {
  throw new Error(`only ${cases.length} fixtures in ${fixtures}`);
}

let failed = 0;
const detectorIds = new Set();
for (const { input, native } of cases) {
  const got = glue.evaluate(input);
  const { config, text } = JSON.parse(input);
  if (JSON.parse(native).errors.length === 0) {
    for (const d of config.detectors ?? []) detectorIds.add(d.type);
  }
  if (got !== native) {
    failed++;
    console.error(`differs on ${input}\n  wasm:   ${got}\n  native: ${native}`);
    continue;
  }
  // The offsets slice the JavaScript string the console holds.
  for (const { start, end, detector } of JSON.parse(got).spans) {
    const value = text.slice(start, end);
    const ok =
      0 <= start &&
      start <= end &&
      end <= text.length &&
      !/^[\uDC00-\uDFFF]|[\uD800-\uDBFF]$/.test(value) &&
      (detector !== "email" || /^[^@\s]+@[^@\s]+$/.test(value));
    if (!ok) {
      failed++;
      console.error(`span ${start}..${end} (${detector}) does not slice ${JSON.stringify(text)}`);
    }
  }
}
if (failed) {
  console.error(`${failed} of ${cases.length} fixtures failed`);
  process.exit(1);
}
console.log(`wasm matches native on ${cases.length} fixtures`);

if (mode === "--bench") {
  const config = { detectors: [...detectorIds].sort().map((type) => ({ type })) };
  const para =
    "Customer note 客户备注: please call me back about invoice 2024-118, the " +
    "shipment to our Berlin office, and the renewal; my mail is a@b.io and " +
    "my card ends 4111 1111 1111 1111. 谢谢！ The meeting moved to 15:30. ";
  const text = para.repeat(Math.ceil(10240 / para.length)).slice(0, 10240);
  const input = JSON.stringify({ config, text, side: "input" });
  const once = JSON.parse(glue.evaluate(input));
  if (once.errors.length || once.result !== "mask") {
    throw new Error(`benchmark input does not mask: ${JSON.stringify(once)}`);
  }
  for (let i = 0; i < 5; i++) glue.evaluate(input);
  const times = [];
  for (let i = 0; i < 50; i++) {
    const t0 = performance.now();
    glue.evaluate(input);
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const pct = (p) => times[Math.floor((times.length - 1) * p)].toFixed(1);
  console.log(
    `evaluate, ${text.length} chars, ${config.detectors.length} detectors: ` +
      `p50 ${pct(0.5)} ms, p95 ${pct(0.95)} ms`,
  );
}
