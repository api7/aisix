import { readFile, writeFile } from "node:fs/promises";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  droppedRows,
  fileId,
  keyHash,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  sumMetric,
  type MetricSample,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// `observability.metrics.expire_after_idle_secs`: the series of an API key without a
// request for that long leave /metrics, except the gauges that show the state
// of its limits and budget. Set to its shortest value here, a minute, which
// every test of this file shares by running at the same time.

const IDLE_SECS = 60;
/** The idle time, and long enough for the removal to have come round. */
const REMOVED_WITHIN_MS = 100_000;
const TEST_TIMEOUT_MS = 170_000;

const MODEL = "idle-series";
const FAILING_MODEL = "idle-series-failing";
const IDLE_KEY = "sk-idle-series-idle";
const BUSY_KEY = "sk-idle-series-busy";
const LIMITED_KEY = "sk-idle-series-limited";
const DELETED_KEY = "sk-idle-series-deleted";

const REQUESTS = "aisix_llm_requests_total";
const REMAINING = "aisix_ratelimit_remaining_requests";
/** A gauge that every existing key has, whether it has a budget or not. */
const BUDGET_PRESENT = "aisix_budget_details_present";

function apiKey(key: string, extra = ""): string {
  return `  - id: ${fileId(key)}
    display_name: ${key}
    key_hash: ${keyHash(key)}
    allowed_models: ["${MODEL}", "${FAILING_MODEL}"]
${extra}`;
}

const DELETED_ROW = apiKey(DELETED_KEY, "    rate_limit: { rpm: 100 }\n");

function resources(upstream: string, failing: string): string {
  const model = (name: string, base: string) => ({
    providerKey: `  - id: ${fileId(`${name}-pk`)}
    display_name: ${name}-pk
    provider: deepseek
    adapter: openai
    api_key: sk-mock
    api_base: ${base}/v1
`,
    model: `  - id: ${fileId(name)}
    display_name: ${name}
    provider: deepseek
    model_name: mock-model
    provider_key_id: ${fileId(`${name}-pk`)}
`,
  });
  const models = [model(MODEL, upstream), model(FAILING_MODEL, failing)];
  return `
_format_version: "2"
provider_keys:
${models.map((m) => m.providerKey).join("")}
models:
${models.map((m) => m.model).join("")}
api_keys:
${apiKey(IDLE_KEY)}
${apiKey(BUSY_KEY)}
${apiKey(LIMITED_KEY, "    rate_limit: { rpm: 100 }\n")}
${DELETED_ROW}`;
}

const messages = [{ role: "user", content: "hi" }];
/** Every endpoint that meters LLM traffic by key, plain and streamed. */
const TRAFFIC = [false, true].flatMap((stream) => [
  { path: "/v1/chat/completions", body: { model: MODEL, messages, stream } },
  { path: "/v1/messages", body: { model: MODEL, messages, max_tokens: 16, stream } },
  { path: "/v1/responses", body: { model: MODEL, input: "hi", stream } },
]);

describe("removal of the series of idle keys", () => {
  let app: SpawnedApp;
  let upstream: OpenAiUpstream;
  let failing: OpenAiUpstream;

  beforeAll(async () => {
    upstream = await startOpenAiUpstream();
    failing = await startOpenAiUpstream({ status: 500 });
    app = await spawnApp({
      resourcesFile: resources(upstream.baseUrl, failing.baseUrl),
      workers: 2,
      extraEnv: { AISIX_OBSERVABILITY__METRICS__EXPIRE_AFTER_IDLE_SECS: String(IDLE_SECS) },
    });
    expect(await droppedRows(app)).toEqual({ rejected: [], unknown_kinds: [] });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await failing?.close();
  });

  const post = async (key: string, path: string, body: unknown): Promise<number> => {
    const response = await fetch(`${app.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    await response.text();
    return response.status;
  };
  const chat = (key: string, model = MODEL) => post(key, "/v1/chat/completions", { model, messages });

  const of = (key: string) => ({ api_key_id: fileId(key) });
  const namesKey = (samples: MetricSample[], key: string) =>
    samples.filter((s) => s.labels.api_key_id === fileId(key)).map((s) => s.name);
  /** Lines of the raw exposition, which unlike the samples include NaN. */
  const lines = async (metric: string, key: string) =>
    (await (await fetch(`${app.metricsUrl}/metrics`)).text())
      .split("\n")
      .filter((l) => l.startsWith(`${metric}{`) && l.includes(`api_key_id="${fileId(key)}"`));

  test.concurrent(
    "a key without requests loses its counters and histograms, and counts from 0 when it is used again",
    async ({ expect }) => {
      for (const { path, body } of TRAFFIC) expect(await post(IDLE_KEY, path, body), path).toBe(200);
      let samples: MetricSample[] = [];
      await expect
        .poll(async () => {
          samples = await scrapeMetrics(app.metricsUrl);
          return sumMetric(samples, REQUESTS, of(IDLE_KEY));
        })
        .toBe(TRAFFIC.length);
      const endpoints = samples.filter((s) => s.name === REQUESTS && s.labels.api_key_id === fileId(IDLE_KEY));
      expect(new Set(endpoints.map((s) => s.labels.endpoint)).size).toBe(3);

      // Not before it has been idle for that long.
      await new Promise((r) => setTimeout(r, (IDLE_SECS - 15) * 1000));
      expect(sumMetric(await scrapeMetrics(app.metricsUrl), REQUESTS, of(IDLE_KEY))).toBe(TRAFFIC.length);

      await expect
        .poll(async () => namesKey(await scrapeMetrics(app.metricsUrl), IDLE_KEY), {
          timeout: REMOVED_WITHIN_MS,
          interval: 1_000,
        })
        .toEqual([BUDGET_PRESENT]);

      // The upkeep that frees a removed series runs every 5 seconds.
      await new Promise((r) => setTimeout(r, 11_000));
      for (let i = 0; i < 4; i++) expect(await chat(IDLE_KEY)).toBe(200);
      await expect
        .poll(async () => sumMetric(await scrapeMetrics(app.metricsUrl), REQUESTS, of(IDLE_KEY)))
        .toBe(4);
    },
    TEST_TIMEOUT_MS,
  );

  test.concurrent(
    "a key in use keeps every series, also one that has long stood still",
    async ({ expect }) => {
      const failed = { ...of(BUSY_KEY), model: FAILING_MODEL };
      expect(await chat(BUSY_KEY, FAILING_MODEL)).toBeGreaterThanOrEqual(500);
      await expect
        .poll(async () => sumMetric(await scrapeMetrics(app.metricsUrl), REQUESTS, failed))
        .toBe(1);
      const before = new Set(namesKey(await scrapeMetrics(app.metricsUrl), BUSY_KEY));

      const until = Date.now() + REMOVED_WITHIN_MS;
      let sent = 0;
      while (Date.now() < until) {
        expect(await chat(BUSY_KEY)).toBe(200);
        sent++;
        await new Promise((r) => setTimeout(r, 5_000));
      }
      const samples = await scrapeMetrics(app.metricsUrl);
      expect(sumMetric(samples, REQUESTS, failed)).toBe(1);
      expect(sumMetric(samples, REQUESTS, { ...of(BUSY_KEY), model: MODEL })).toBe(sent);
      expect([...before].filter((name) => !namesKey(samples, BUSY_KEY).includes(name))).toEqual([]);
      // A family that names no key is not touched.
      expect(sumMetric(samples, "aisix_requests_total", { model: FAILING_MODEL })).toBeGreaterThan(0);
    },
    TEST_TIMEOUT_MS,
  );

  test.concurrent(
    "the rate-limit gauge of a deleted key goes, that of an idle one stays",
    async ({ expect }) => {
      expect(await chat(LIMITED_KEY)).toBe(200);
      expect(await chat(DELETED_KEY)).toBe(200);
      for (const key of [LIMITED_KEY, DELETED_KEY]) {
        await expect.poll(() => lines(REMAINING, key), { message: key }).toHaveLength(1);
      }
      const file = await readFile(app.resourcesPath!, "utf8");
      expect(file).toContain(DELETED_ROW);
      await writeFile(app.resourcesPath!, file.replace(DELETED_ROW, ""));
      app.signal("SIGHUP");
      await expect.poll(() => chat(DELETED_KEY), { timeout: 10_000 }).toBe(401);
      // Marked at first, as without the setting.
      await expect
        .poll(async () => (await lines(REMAINING, DELETED_KEY)).map((l) => l.endsWith(" NaN")), { timeout: 15_000 })
        .toEqual([true]);

      await expect
        .poll(() => lines(REMAINING, DELETED_KEY), { timeout: REMOVED_WITHIN_MS, interval: 1_000 })
        .toEqual([]);
      // The sweep that marked it comes round every 5 seconds.
      await new Promise((r) => setTimeout(r, 11_000));
      expect(await lines(REMAINING, DELETED_KEY)).toEqual([]);

      // The other key is as idle, and its limit is still there.
      await expect
        .poll(async () => new Set(namesKey(await scrapeMetrics(app.metricsUrl), LIMITED_KEY)), {
          timeout: 30_000,
          interval: 1_000,
        })
        .toEqual(new Set([REMAINING, BUDGET_PRESENT]));
    },
    TEST_TIMEOUT_MS,
  );
});
