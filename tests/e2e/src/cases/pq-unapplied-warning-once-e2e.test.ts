import { createHash, randomUUID } from "node:crypto";
import { createServer as createHttpServer, type Server as HttpServer } from "node:http";
import { createServer, type Server } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: two TLS clients cannot restrict key-exchange groups — Redis, and the
// AWS SDK behind native Bedrock requests — so `post_quantum_key_exchange:
// false` set for them is accepted, changes nothing, and is warned about.
// Each case pins that the warning is not repeated by the path that keeps
// running: a Redis re-dial, a Bedrock request.
//
// `redis.tls.post_quantum_key_exchange: false` cannot be applied — the
// Redis client library offers no way to restrict key-exchange groups — so the
// gateway says so. It says so ONCE: a gateway re-attaching to a Redis that is
// down dials every `timeout_secs`, and a warning per dial turned an outage
// into a log line every few seconds about configuration that never changed.
//
// The Redis here accepts each connection and closes it at once, so every
// dial fails its TLS handshake and the re-attach keeps dialling. The spec
// counts those dials, then counts the warning.

const DIALS = 4;
const PQ_WARNING = "post_quantum_key_exchange=false does not apply to Redis";

describe("redis.tls.post_quantum_key_exchange=false", () => {
  let app: SpawnedApp | undefined;
  let redis: Server | undefined;
  let dials = 0;
  let etcdReachable = false;

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;

    redis = createServer((sock) => {
      dials += 1;
      sock.on("error", () => {});
      sock.destroy();
    });
    await new Promise<void>((r) => redis!.listen(0, "127.0.0.1", r));
    const addr = redis.address();
    if (addr === null || typeof addr === "string") throw new Error("no redis port");

    app = await spawnApp({
      extra: {
        ratelimit: {
          backend: "redis",
          redis: {
            url: `rediss://127.0.0.1:${addr.port}`,
            timeout_secs: 1,
            tls: { post_quantum_key_exchange: false },
          },
        },
      },
    });
  });

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((r) => (redis ? redis.close(() => r()) : r()));
  });

  test("is warned about once, however often the gateway re-dials", async (ctx) => {
    if (!etcdReachable) {
      ctx.skip();
      return;
    }
    const deadline = Date.now() + 20_000;
    while (dials < DIALS && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 100));
    }
    expect(dials, "the gateway kept re-dialling the Redis").toBeGreaterThanOrEqual(DIALS);

    // Barrier: a request's access-log line follows everything the
    // gateway logged before it, every dial counted above included.
    const barrierId = `redis-tls-pq-barrier-${randomUUID()}`;
    const res = await fetch(`${app!.proxyUrl}/v1/models`, {
      headers: { "x-aisix-request-id": barrierId },
    });
    await res.arrayBuffer();
    await waitForLogLine(
      app!,
      (l) => l.includes("proxy request completed") && l.includes(barrierId),
      `the access-log line for the barrier request ${barrierId}`,
    );

    const warnings = app!
      .output()
      .split("\n")
      .filter((l) => l.includes(PQ_WARNING));
    expect(
      warnings.length,
      `one warning for ${dials} dials, got:\n${warnings.join("\n")}`,
    ).toBe(1);
  });
});

// A Bedrock provider key with `tls.post_quantum_key_exchange: false`: the
// warning used to be written on every request through that key.
describe("provider_key.tls.post_quantum_key_exchange=false on Bedrock", () => {
  const CALLER = "sk-bedrock-pq-warning-once";
  const MODEL = "bedrock-pq-warning-once";
  const REQUESTS = 3;
  const BEDROCK_WARNING =
    "provider_key.tls.post_quantum_key_exchange=false is not applied to native AWS Bedrock SDK requests";
  let app: SpawnedApp | undefined;
  let upstream: HttpServer | undefined;
  let etcdReachable = false;

  const chat = (requestId: string) =>
    fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "content-type": "application/json",
        "x-aisix-request-id": requestId,
      },
      body: JSON.stringify({ model: MODEL, messages: [{ role: "user", content: "hi" }] }),
    });

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createHttpServer((req, res) => {
      req.resume();
      req.on("end", () => {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            output: { message: { role: "assistant", content: [{ text: "ok" }] } },
            stopReason: "end_turn",
            usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
          }),
        );
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((r) => upstream!.listen(0, "127.0.0.1", r));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no upstream port");

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "bedrock-pq-warning-once-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-pq-warning-once",
        secret_access_key: "sk-pq-warning-once",
        region: "us-east-1",
      }),
      api_base: `http://127.0.0.1:${addr.port}`,
      tls: { post_quantum_key_exchange: false },
    });
    await seed.createModel({
      display_name: MODEL,
      provider: "bedrock",
      model_name: "us.amazon.nova-lite-v1:0",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: [MODEL],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      await res.arrayBuffer();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((r) => (upstream ? upstream.close(() => r()) : r()));
  });

  test("is warned about once, however many requests use the key", async (ctx) => {
    if (!etcdReachable) {
      ctx.skip();
      return;
    }
    let last = "";
    for (let i = 0; i < REQUESTS; i++) {
      last = `bedrock-pq-${i}-${randomUUID()}`;
      const res = await chat(last);
      await res.arrayBuffer();
      expect(res.status).toBe(200);
    }
    // The last request's own access-log line follows every warning the
    // requests before it, and itself, could have written.
    await waitForLogLine(
      app!,
      (l) => l.includes("proxy request completed") && l.includes(last),
      `the access-log line for ${last}`,
    );
    const warnings = app!
      .output()
      .split("\n")
      .filter((l) => l.includes(BEDROCK_WARNING));
    expect(
      warnings.length,
      `one warning for ${REQUESTS} requests, got:\n${warnings.join("\n")}`,
    ).toBe(1);
  });
});
