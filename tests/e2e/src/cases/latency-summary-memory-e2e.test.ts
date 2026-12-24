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

// A latency family without configured buckets is a summary, and its default
// labels name the API key: every key that is used leaves a series of its own
// in each family. A gateway's memory therefore grows with the number of keys
// it has served, and what one key adds has to stay small whatever its
// latencies were. In return the quantiles are estimates, within 1% of the
// request they stand for.

const MODEL = "summary-memory";
const FAMILIES = ["aisix_proxy_request_duration_seconds", "aisix_llm_request_duration_seconds"];
const KEYS = Array.from({ length: 40 }, (_, i) => `sk-summary-memory-${i}`);
const WARM_UP_KEY = "sk-summary-memory-warm-up";
const QUANTILE_KEY = "sk-summary-memory-quantiles";
/** How long the upstream takes to answer the three requests of that key. */
const QUANTILE_DELAYS_MS = [20, 60, 180];
/** How long it takes in the memory test, one round of requests each. */
const DELAYS_MS = [0, 5, 10, 25, 50, 100, 200, 400];
/** A used key measures about 15 to 40 KiB, all its series, labels and cached
 * handles together. With summaries accurate to 0.01% it was 280 to 450. */
const MAX_BYTES_PER_KEY = 150 * 1024;

function resources(base: string): string {
  const keys = [...KEYS, WARM_UP_KEY, QUANTILE_KEY];
  return `
_format_version: "2"
provider_keys:
  - id: ${fileId("summary-memory-upstream")}
    display_name: summary-memory-upstream
    provider: openai
    api_key: sk-mock
    api_base: ${base}/v1
models:
  - id: ${fileId("summary-memory-model")}
    display_name: ${MODEL}
    provider: openai
    model_name: mock-model
    provider_key_id: ${fileId("summary-memory-upstream")}
api_keys:
${keys.map((key) => `  - id: ${fileId(key)}
    display_name: ${key}
    key_hash: ${keyHash(key)}
    allowed_models: ["${MODEL}"]`).join("\n")}
`;
}

describe("latency summaries", () => {
  let app: SpawnedApp;
  let upstream: OpenAiUpstream;

  beforeAll(async () => {
    // Scripted in arrival order, so in the order of the tests below. In the
    // memory test every request of a round waits equally long, whichever key
    // sent it: once for the warm-up, once for the measured load.
    upstream = await startOpenAiUpstream({
      scriptedResponses: [
        ...QUANTILE_DELAYS_MS.map((responseDelayMs) => ({ responseDelayMs })),
        ...[...DELAYS_MS, ...DELAYS_MS].flatMap((responseDelayMs) => KEYS.map(() => ({ responseDelayMs }))),
      ],
    });
    app = await spawnApp({ resourcesFile: resources(upstream.baseUrl) });
    expect(await droppedRows(app)).toEqual({ rejected: [], unknown_kinds: [] });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  const chat = async (key: string) => {
    const response = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify({ model: MODEL, messages: [{ role: "user", content: "hi" }] }),
    });
    expect(response.status, await response.text()).toBe(200);
  };

  test("quantiles are within 1% of the request they stand for", async () => {
    for (const _ of QUANTILE_DELAYS_MS) await chat(QUANTILE_KEY);
    const labels = { model: MODEL, api_key_id: fileId(QUANTILE_KEY) };
    let samples: MetricSample[] = [];
    await expect
      .poll(async () => {
        samples = await scrapeMetrics(app.metricsUrl);
        return FAMILIES.map((family) => sumMetric(samples, `${family}_count`, labels));
      })
      .toEqual([3, 3]);
    for (const family of FAMILIES) {
      const read = (quantile: string) => sumMetric(samples, family, { ...labels, quantile });
      // The sum, the fastest and the slowest are exact, which leaves the
      // exact duration of the request in between.
      const middle = sumMetric(samples, `${family}_sum`, labels) - read("0") - read("1");
      expect(middle, family).toBeGreaterThan(read("0"));
      expect(middle, family).toBeLessThan(read("1"));
      for (const quantile of ["0.5", "0.9", "0.95", "0.99", "0.999"]) {
        const value = read(quantile);
        expect(Math.abs(value - middle), `${family} at ${quantile}: ${value}, exactly ${middle}`).toBeLessThanOrEqual(
          middle * 0.01,
        );
      }
    }
  });

  /** Heap in use once every observation has reached its series. A scrape
   * reads the allocator before it moves the queued ones there, hence two. */
  const allocated = async () => {
    await scrapeMetrics(app.metricsUrl);
    return sumMetric(await scrapeMetrics(app.metricsUrl), "aisix_allocator_bytes", { stat: "allocated" });
  };

  // Only the Linux build reports its allocator.
  test.skipIf(process.platform !== "linux")("a used key costs little memory, whatever its latencies were", async () => {
    // The same load from a single key first, so that connections, caches and
    // buffers are not counted against the keys.
    for (const _ of DELAYS_MS) await Promise.all(KEYS.map(() => chat(WARM_UP_KEY)));
    const before = await allocated();
    expect(before, "the allocator gauge").toBeGreaterThan(0);
    for (const _ of DELAYS_MS) await Promise.all(KEYS.map(chat));
    const perKey = ((await allocated()) - before) / KEYS.length;

    const samples = await scrapeMetrics(app.metricsUrl);
    for (const family of FAMILIES) {
      for (const key of KEYS) {
        const labels = { model: MODEL, api_key_id: fileId(key) };
        expect(sumMetric(samples, `${family}_count`, labels), `${family} of ${key}`).toBe(DELAYS_MS.length);
      }
    }
    expect(perKey, `a used key costs ${(perKey / 1024).toFixed(1)} KiB`).toBeLessThan(MAX_BYTES_PER_KEY);
  });
});
