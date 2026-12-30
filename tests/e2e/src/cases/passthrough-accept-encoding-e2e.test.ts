import { createHash } from "node:crypto";
import { createServer, request, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { constants, createGzip, gunzipSync, gzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a passthrough route relays the upstream's bytes without decoding them,
// so an answer the upstream compressed cannot be metered. Most HTTP clients
// send `Accept-Encoding: gzip` on their own, and an upstream that honours it
// answered them with bytes no usage could be read from: the call recorded zero
// tokens. The gateway asks the upstream for an uncompressed answer wherever it
// can meter one, and leaves the caller's header alone everywhere else.

const CALLER = "sk-pt-encoding";
const CREDENTIAL_REF = "pt_encoding";
const LOGSTORE = "pt-encoding";
const JSON_TYPE = "application/json";

const CHAT = JSON.stringify({
  id: "c-1",
  object: "chat.completion",
  model: "gpt-enc",
  choices: [{ index: 0, message: { role: "assistant", content: "hello" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 11, completion_tokens: 5, total_tokens: 16 },
});

const EVENTS = [`data: ${CHAT}\n\n`, "data: [DONE]\n\n"];

describe("passthrough route e2e: a caller that accepts compressed answers", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let upstream: Server | undefined;
  /** The `accept-encoding` each upstream call carried, by path. */
  const accepted = new Map<string, string | undefined>();
  let finishStream = () => {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = createServer((req, res) => {
      req.resume().on("end", () => {
        const offered = req.headers["accept-encoding"];
        accepted.set(req.url!, offered as string | undefined);
        if (req.url === "/stream/v1/events") {
          // Event by event, the way a compressing proxy flushes a live stream.
          res.writeHead(200, { "content-type": "text/event-stream", "content-encoding": "gzip" });
          const gzip = createGzip();
          gzip.pipe(res);
          gzip.write(EVENTS[0]!);
          gzip.flush(constants.Z_SYNC_FLUSH);
          finishStream = () => gzip.end(EVENTS[1]!);
          return;
        }
        const gzip = /\bgzip\b/.test(String(offered)) || req.url === "/always/v1/chat/completions";
        res.writeHead(200, { "content-type": JSON_TYPE, ...(gzip && { "content-encoding": "gzip" }) });
        res.end(gzip ? gzipSync(CHAT) : CHAT);
      });
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const target = `http://127.0.0.1:${(upstream.address() as AddressInfo).port}`;

    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-pt-encoding",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    const pk = await seed.createProviderKey({
      display_name: "pt-encoding-pk",
      api_key: "sk-mock",
      api_base: target,
    });
    for (const name of ["chat", "unidentified", "form", "always", "stream"]) {
      await seed.createPassthroughRoute({
        name: `pt-enc-${name}`,
        path_prefix: `/${name}`,
        target_url: `${target}/${name}`,
        provider_key_id: pk.id,
      });
    }
    // Seeded last: its authenticating implies every route is loaded.
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
      allowed_routes: ["*"],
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
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
    await sls?.close();
  });

  /** Sent with `node:http`, which neither adds nor decodes a coding. */
  async function call(name: string, path: string, body: string, contentType = JSON_TYPE) {
    const answer = await new Promise<{ encoding?: string; body: Buffer }>((resolve, reject) => {
      const req = request(
        `${app!.proxyUrl}/${name}${path}`,
        {
          method: "POST",
          headers: {
            authorization: `Bearer ${CALLER}`,
            "content-type": contentType,
            "accept-encoding": "gzip",
          },
        },
        (res) => {
          const chunks: Buffer[] = [];
          res.on("data", (chunk: Buffer) => chunks.push(chunk));
          res.on("end", () =>
            resolve({ encoding: res.headers["content-encoding"], body: Buffer.concat(chunks) }),
          );
          res.on("error", reject);
        },
      );
      req.on("error", reject);
      req.end(body);
    });
    const row = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (log) => log.get("passthrough_route_name") === `pt-enc-${name}`,
      `a usage row for ${name}`,
    );
    return {
      ...answer,
      offered: accepted.get(`/${name}${path}`),
      tokens: [Number(row.get("prompt_tokens")), Number(row.get("completion_tokens"))],
    };
  }

  test("a recognised protocol is metered", async (ctx) => {
    if (!app) return ctx.skip();
    const body = JSON.stringify({ model: "gpt-enc", messages: [{ role: "user", content: "hi" }] });
    const res = await call("chat", "/v1/chat/completions", body);
    expect(res).toMatchObject({ offered: "identity", tokens: [11, 5] });
    expect(res.encoding).toBeUndefined();
    expect(res.body.toString()).toBe(CHAT);
  });

  test("an unrecognised JSON request is metered", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("unidentified", "/v1/judge", JSON.stringify({ statement: "hi" }));
    expect(res).toMatchObject({ offered: "identity", tokens: [11, 5] });
    expect(res.body.toString()).toBe(CHAT);
  });

  test("a request that is not JSON keeps the caller's negotiation", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("form", "/v1/lookup", "q=hi", "application/x-www-form-urlencoded");
    expect(res).toMatchObject({ offered: "gzip", encoding: "gzip", tokens: [0, 0] });
    expect(gunzipSync(res.body).toString()).toBe(CHAT);
  });

  test("a compressed event stream reaches the caller as it arrives", async (ctx) => {
    if (!app) return ctx.skip();
    const chunks: Buffer[] = [];
    await new Promise<void>((resolve, reject) => {
      const req = request(
        `${app!.proxyUrl}/stream/v1/events`,
        { headers: { authorization: `Bearer ${CALLER}`, "accept-encoding": "gzip" } },
        (res) => {
          // The upstream ends only once the caller has its first event.
          res.once("data", () => finishStream());
          res.on("data", (chunk: Buffer) => chunks.push(chunk));
          res.on("end", resolve);
          res.on("error", reject);
        },
      );
      req.on("error", reject);
      req.end();
    });
    expect(gunzipSync(Buffer.concat(chunks)).toString()).toBe(EVENTS.join(""));
  }, 10_000);

  test("an upstream that compresses anyway is relayed as is", async (ctx) => {
    if (!app) return ctx.skip();
    const body = JSON.stringify({ model: "gpt-enc", messages: [{ role: "user", content: "hi" }] });
    const res = await call("always", "/v1/chat/completions", body);
    expect(res).toMatchObject({ offered: "identity", encoding: "gzip", tokens: [0, 0] });
    expect(res.body.equals(gzipSync(CHAT))).toBe(true);
  });
});
