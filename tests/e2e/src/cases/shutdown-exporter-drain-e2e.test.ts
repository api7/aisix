import { createServer, type Server, type Socket } from "node:net";
import { afterEach, describe, expect, test } from "vitest";
import {
  fileId,
  keyHash,
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: graceful shutdown delivers what the observability exporters still
// hold, and a receiver that never answers cannot hold the exit.
//
// Exporters deliver on an interval, so a request that finishes while the
// gateway drains has handed its event over only moments before the process
// would exit. That event is owed like any other: once the gateway has
// exited, the receiver must already have it — for a buffered response, and
// for a streamed one whose debug capture is delivered when the stream ends.
//
// The wait is bounded. A receiver that accepts the connection and never
// answers must not keep the gateway alive past a few seconds after the last
// request finished.

const CALLER = "sk-shutdown-exporter-drain";
const MODEL = "shutdown-exporter-drain-model";
/** Long enough that SIGTERM lands while both requests are with the upstream. */
const UPSTREAM_DELAY_MS = 1_500;
/** The drain's documented bound plus room for process teardown on a slow runner. */
const EXIT_BOUND_MS = 4_500;

/** Capture the streams of `ids` through the exporter's SSE debug session. */
function sseDebug(ids: string[]): string {
  if (ids.length === 0) return "";
  return `    sse_debug:
      expires_at: "${new Date(Date.now() + 3_600_000).toISOString()}"
      max_requests: 6
      conditions:
        - dimension: request_id
          operator: in
          value: ${JSON.stringify(ids)}
`;
}

function resources(upstreamUrl: string, exporterUrl: string, debugIds: string[] = []): string {
  return `
_format_version: "2"
provider_keys:
  - id: ${fileId("provider_keys/shutdown-exporter-drain-pk")}
    display_name: shutdown-exporter-drain-pk
    provider: openai
    api_key: sk-mock
    api_base: ${upstreamUrl}
models:
  - id: ${fileId(`models/${MODEL}`)}
    display_name: ${MODEL}
    provider: openai
    model_name: gpt-4o-mini
    provider_key_id: ${fileId("provider_keys/shutdown-exporter-drain-pk")}
observability_exporters:
  - id: ${fileId("observability_exporters/shutdown-exporter-drain")}
    name: shutdown-exporter-drain
    kind: otlp_http
    endpoint: ${exporterUrl}
${sseDebug(debugIds)}api_keys:
  - id: ${fileId("api_keys/shutdown-exporter-drain-caller")}
    display_name: shutdown-exporter-drain-caller
    key_hash: ${keyHash(CALLER)}
    allowed_models: ["${MODEL}"]
`;
}

function chat(app: SpawnedApp, requestId: string, stream: boolean): Promise<Response> {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER}`,
      "content-type": "application/json",
      "x-aisix-request-id": requestId,
    },
    body: JSON.stringify({ model: MODEL, stream, messages: [{ role: "user", content: "hi" }] }),
  });
}

async function waitUntil(probe: () => boolean, what: string, timeoutMs = 10_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!probe()) {
    if (Date.now() >= deadline) throw new Error(`timed out waiting for ${what}`);
    await new Promise((r) => setTimeout(r, 20));
  }
}

/** Accepts connections and reads them, but never answers. */
interface SilentReceiver {
  url: string;
  connections: number;
  close(): Promise<void>;
}

async function startSilentReceiver(): Promise<SilentReceiver> {
  const sockets: Socket[] = [];
  const receiver = { url: "", connections: 0, close: async () => {} };
  const server: Server = createServer((socket) => {
    receiver.connections += 1;
    sockets.push(socket);
    socket.on("error", () => {});
    socket.resume();
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const port = (server.address() as { port: number }).port;
  receiver.url = `http://127.0.0.1:${port}/v1/traces`;
  receiver.close = () =>
    new Promise<void>((r) => {
      for (const s of sockets) s.destroy();
      server.close(() => r());
    });
  return receiver;
}

describe("graceful shutdown drains the observability exporters", () => {
  const cleanup: Array<() => Promise<void>> = [];
  afterEach(async () => {
    for (const fn of cleanup.reverse()) await fn().catch(() => {});
    cleanup.length = 0;
  });

  test("events of requests that finish during the drain reach the exporter before exit", async () => {
    const upstream: OpenAiUpstream = await startOpenAiUpstream({ responseDelayMs: UPSTREAM_DELAY_MS });
    cleanup.push(() => upstream.close());
    const otlp: MockOtlp = await startMockOtlp();
    cleanup.push(() => otlp.close());

    const buffered = `shutdown-drain-buffered-${Date.now()}`;
    const streamed = `shutdown-drain-streamed-${Date.now()}`;
    const app = await spawnApp({ resourcesFile: resources(`${upstream.baseUrl}/v1`, otlp.url, [streamed]) });
    cleanup.push(() => app.exit());
    const spanOf = (id: string) => otlp.spans.find((span) => span.attributes["aisix.request_id"] === id);

    // An exporter that has already delivered once, so what the two requests
    // below hand over waits for its next interval like any steady-state event.
    const warm = `shutdown-drain-warm-${Date.now()}`;
    const warmRes = await chat(app, warm, false);
    expect(warmRes.status).toBe(200);
    await warmRes.text();
    await waitUntil(() => spanOf(warm) !== undefined, "the warm-up request's span");

    const bufferedRes = chat(app, buffered, false);
    const streamedRes = chat(app, streamed, true);
    await waitUntil(() => upstream.receivedRequests.length >= 3, "both requests to reach the upstream");
    app.signal("SIGTERM");

    const [b, s] = await Promise.all([bufferedRes, streamedRes]);
    expect(b.status).toBe(200);
    expect(s.status).toBe(200);
    await Promise.all([b.text(), s.text()]);
    await app.waitForExit(10_000);

    expect(otlp.parseFailures).toEqual([]);
    expect(spanOf(buffered), "the buffered request's span").toBeDefined();
    const streamedSpan = otlp.spans.find(
      (span) => span.attributes["aisix.request_id"] === streamed && span.attributes.sse_summary !== undefined,
    );
    expect(streamedSpan, "the streamed request's span with its stream capture").toBeDefined();
  });

  test("a receiver that never answers does not hold the exit", async () => {
    const upstream = await startOpenAiUpstream();
    cleanup.push(() => upstream.close());
    const receiver = await startSilentReceiver();
    cleanup.push(() => receiver.close());

    const app = await spawnApp({ resourcesFile: resources(`${upstream.baseUrl}/v1`, receiver.url) });
    cleanup.push(() => app.exit());

    const res = await chat(app, `shutdown-drain-silent-${Date.now()}`, false);
    expect(res.status).toBe(200);
    await res.text();

    const signalled = Date.now();
    app.signal("SIGTERM");
    await app.waitForExit(15_000);
    const took = Date.now() - signalled;

    // The gateway did try to deliver, so the bound — not an empty queue — is
    // what let it exit.
    expect(receiver.connections).toBeGreaterThan(0);
    expect(took).toBeLessThan(EXIT_BOUND_MS);
    // An operator can tell which exporter lost events at exit.
    await waitForLogLine(
      app,
      (line) => line.includes("did not finish draining") && line.includes("shutdown-exporter-drain"),
      "the warning naming the exporter that was cut off",
    );
  });
});
