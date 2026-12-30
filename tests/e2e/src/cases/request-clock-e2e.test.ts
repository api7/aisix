import { createHash } from "node:crypto";
import { request } from "node:http";
import { setTimeout as sleep } from "node:timers/promises";
import { afterAll, beforeAll, describe, expect, test, vi } from "vitest";
import {
  EtcdClient,
  metricDelta,
  ProxyClient,
  scrapeMetrics,
  SeedClient,
  signedJobId,
  spawnApp,
  startOpenAiUpstream,
  sumMetric,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: what the request metrics time and count. A request's duration runs
// from its arrival, the time its body takes to come in included, on every
// endpoint; and a request stays in `aisix_proxy_in_flight_requests` until
// its response is delivered, a stream included.

const CALLER = "sk-request-clock";
const MODEL = "request-clock";
const UPLOAD_MS = 2_000;

describe("the request clock and the in-flight gauge", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let streaming: OpenAiUpstream | undefined;
  let otlp: MockOtlp | undefined;
  let fileId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream({ nonStreamBody: { id: "obj-1", object: "batch" } });
    streaming = await startOpenAiUpstream({
      streamEvents: Array.from({ length: 30 }, () =>
        JSON.stringify({
          id: "c",
          object: "chat.completion.chunk",
          created: 1,
          model: "m",
          choices: [{ index: 0, delta: { content: "x" }, finish_reason: null }],
        }),
      ),
      eventDelayMs: 100,
    });
    otlp = await startMockOtlp();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [name, up] of [
      [MODEL, upstream],
      ["request-clock-stream", streaming],
    ] as const) {
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        api_key: "sk-upstream",
        api_base: `${up.baseUrl}/v1`,
      });
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-mock",
        provider_key_id: pk.id,
      });
    }
    await seed.createObservabilityExporter({
      name: "request-clock-otlp",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlp.url,
    });
    const caller = await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
    });
    fileId = signedJobId("file-1", MODEL, caller.id);
    const client = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await client.listModels()).status === 200);
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await streaming?.close();
    await otlp?.close();
  });

  /** POST `body` with a pause between its first bytes and the rest. */
  const uploadSlowly = (path: string, body: unknown) =>
    new Promise<string>((resolve, reject) => {
      const bytes = Buffer.from(JSON.stringify(body));
      const req = request(
        `${app!.proxyUrl}${path}`,
        {
          method: "POST",
          headers: {
            authorization: `Bearer ${CALLER}`,
            "content-type": "application/json",
            "content-length": bytes.length,
          },
        },
        (res) => {
          res.resume();
          res.on("end", () => resolve(String(res.headers["x-aisix-request-id"])));
        },
      );
      req.on("error", reject);
      req.write(bytes.subarray(0, 10));
      setTimeout(() => req.end(bytes.subarray(10)), UPLOAD_MS);
    });

  const messages = [{ role: "user", content: "hi" }];
  const batch = { input_file_id: "", endpoint: "/v1/chat/completions", completion_window: "24h" };
  test.concurrent.each([
    ["/v1/chat/completions", { messages }],
    ["/v1/messages", { messages, max_tokens: 8 }],
    ["/v1/responses", { input: "hi" }],
    ["/v1/completions", { prompt: "hi" }],
    ["/v1/embeddings", { input: "hi" }],
    ["/v1/images/generations", { prompt: "hi" }],
    ["/v1/rerank", { query: "q", documents: ["a"] }],
    ["/v1/messages/count_tokens", { messages }],
    ["/v1/responses/input_tokens", { input: "hi" }],
    ["/v1/audio/speech", { input: "hi", voice: "alloy" }],
    ["/v1/videos", { prompt: "hi" }],
    ["/v1/batches", batch],
    ["/v1/fine_tuning/jobs", { training_file: "" }],
  ] as [string, Record<string, unknown>][])("%s: the upload is part of the duration", async (path, body) => {
    if (!etcdReachable || !app || !otlp) return;
    if ("input_file_id" in body) body = { ...body, input_file_id: fileId };
    if ("training_file" in body) body = { ...body, training_file: fileId };
    const before = await scrapeMetrics(app.metricsUrl);
    const requestId = await uploadSlowly(path, { model: MODEL, ...body });
    await vi.waitFor(async () => {
      const after = await scrapeMetrics(app!.metricsUrl);
      expect(
        metricDelta(before, after, "aisix_proxy_request_duration_seconds_sum", { endpoint: path }),
      ).toBeGreaterThan(UPLOAD_MS / 1000 - 0.1);
    }, 10_000);

    // The upload is the caller's time, never the upstream's.
    const spans = () => otlp!.spans.filter((s) => s.attributes["aisix.request_id"] === requestId);
    await vi.waitFor(() => expect(spans()).not.toHaveLength(0), 10_000);
    const at = (nanos: string) => Number(BigInt(nanos) / 1_000_000n);
    const arrived = at(spans().find((s) => s.kind === 2)!.startTimeUnixNano);
    for (const span of spans().filter((s) => s.kind === 3)) {
      expect(at(span.startTimeUnixNano) - arrived, span.name).toBeGreaterThan(UPLOAD_MS - 100);
    }
  }, 30_000);

  test("a stream is in flight until it is delivered or abandoned", async () => {
    if (!etcdReachable || !app) return;
    const inFlight = async () =>
      sumMetric(await scrapeMetrics(app!.metricsUrl), "aisix_proxy_in_flight_requests", {
        endpoint: "/v1/chat/completions",
      });
    await expect.poll(inFlight).toBe(0);
    const abort = new AbortController();
    const open = (signal?: AbortSignal) =>
      fetch(`${app!.proxyUrl}/v1/chat/completions`, {
        method: "POST",
        headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
        body: JSON.stringify({ model: "request-clock-stream", stream: true, messages }),
        signal,
      });
    const kept = await Promise.all([open(), open()]);
    const left = await open(abort.signal);
    const delivered = Promise.all(kept.map((r) => r.text()));
    await sleep(300);
    expect(await inFlight()).toBe(3);
    abort.abort();
    await left.text().catch(() => undefined);
    await expect.poll(inFlight, { timeout: 2_000 }).toBe(2);
    await delivered;
    await expect.poll(inFlight).toBe(0);
  });
});
