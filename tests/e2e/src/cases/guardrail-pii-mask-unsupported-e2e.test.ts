import { createHash } from "node:crypto";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  BLOCK_WORD,
  EtcdClient,
  MASK_KINDS,
  MASKS,
  ProxyClient,
  SeedClient,
  signedJobId,
  spawnApp,
  startMaskServices,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MaskServices,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a mask rule on a surface that has no channel to write a mask back is
// reported, neither silent nor a refusal, whether the mask is the gateway's
// own (`kind: pii`) or a guardrail service's.
//
// A passthrough route relays the caller's body and the provider's reply as
// bytes, and so do a job's body, a realtime frame and a video prompt. A mask rule that matches there cannot rewrite
// anything: the content is forwarded unmodified. Before this, the enforcing
// row left no trace at all — the event read exactly like a request with no
// PII in it — and the monitor row previewed `would_mask`, promising a
// redaction that enforcing it would never perform.
//
// Two env-scoped rows per kind with the same email rule govern every surface
// here, one enforcing and one in monitor mode, so each request answers both
// halves:
//   - enforce: `guardrail_enforced_hits` carries `mask_unsupported` with the
//     detector counts, `guardrail_blocked` stays false, and
//     `redacted_entity_counts` stays empty — nothing was redacted;
//   - monitor: `guardrail_monitor_hits` carries `would_mask_unsupported`,
//     never `would_mask`.
// Each surface's row is found by a field independent of the ones under test.

const KEY = "sk-pii-mask-unsupported-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aisix-e2e-obs";
const LOGSTORE = "pii-mask-unsupported";

const ENFORCE = "pmu-enforce";
const MONITOR = "pmu-monitor";
const ROUTE = "pmu-tunnel";
const STREAM_ROUTE = "pmu-stream-tunnel";

// Two addresses in every caller-authored body, one in every provider reply,
// so a count that merely says "something matched" cannot pass.
const IN_A = "alice@example.com";
const IN_B = "bob@example.com";
const OUT = "carol@example.com";
const PROMPT = `write to ${IN_A} and ${IN_B}`;
const REPLY = `ask ${OUT}`;

const chatReply = {
  id: "chatcmpl-pmu",
  object: "chat.completion",
  model: "gpt-4o",
  choices: [{ index: 0, message: { role: "assistant", content: REPLY }, finish_reason: "stop" }],
  usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
};
const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-pmu",
    object: "chat.completion.chunk",
    model: "gpt-4o",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });

interface Hit {
  guardrail_name: string;
  hook: string;
  action: string;
  counts?: Record<string, number>;
}

interface RealtimeUpstream {
  port: number;
  close(): Promise<void>;
}

/** Answers every client frame with a `response.done` that carries PII. */
async function startRealtimeUpstream(): Promise<RealtimeUpstream> {
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket) => {
    socket.on("message", () => {
      socket.send(
        JSON.stringify({
          type: "response.done",
          response: {
            output: [{ type: "message", content: [{ type: "text", text: REPLY }] }],
            usage: { input_tokens: 2, output_tokens: 1 },
          },
        }),
      );
    });
  });
  await new Promise<void>((resolve) => wss.on("listening", resolve));
  const addr = wss.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    port: addr.port,
    close: () =>
      new Promise<void>((resolve, reject) => wss.close((e) => (e ? reject(e) : resolve()))),
  };
}

describe("a mask rule where content cannot be rewritten is reported, not silent", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let services: MaskServices | undefined;
  let realtime: RealtimeUpstream | undefined;
  let chatUp: OpenAiUpstream | undefined;
  let streamUp: OpenAiUpstream | undefined;
  const upstreams: OpenAiUpstream[] = [];
  let etcdReachable = false;
  let callerKeyId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    chatUp = await startOpenAiUpstream({ nonStreamBody: chatReply });
    streamUp = await startOpenAiUpstream({
      streamEvents: [
        chatChunk({ role: "assistant" }),
        chatChunk({ content: REPLY }),
        chatChunk({}, "stop"),
        "[DONE]",
      ],
    });
    const videoUp = await startOpenAiUpstream({
      nonStreamBody: { output: { task_id: "task-pmu", task_status: "PENDING" }, request_id: "req-pmu" },
    });
    upstreams.push(chatUp, streamUp, videoUp);
    realtime = await startRealtimeUpstream();

    services = await startMaskServices();
    app = await spawnApp({
      extra: { bedrock_endpoint_url: services.url },
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "pmu-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });

    const pk = async (name: string, up: OpenAiUpstream, extra: Record<string, unknown> = {}) =>
      seed.createProviderKey({
        display_name: name,
        api_key: "sk-mock",
        api_base: `${up.baseUrl}/v1`,
        ...extra,
      });
    const chatPk = await pk("pmu-chat-pk", chatUp);
    const streamPk = await pk("pmu-stream-pk", streamUp);
    const videoPk = await seed.createProviderKey({
      display_name: "pmu-video-pk",
      api_key: "sk-mock",
      api_base: videoUp.baseUrl,
      provider: "alibaba",
    });
    const realtimePk = await seed.createProviderKey({
      display_name: "pmu-realtime-pk",
      api_key: "sk-mock",
      api_base: `http://127.0.0.1:${realtime.port}/v1`,
    });
    const model = (display_name: string, provider_key_id: string, provider: string, model_name: string) =>
      seed.createModel({ display_name, provider, model_name, provider_key_id });
    await model("pmu-batches", chatPk.id, "openai", "gpt-4o");
    await model("pmu-video", videoPk.id, "alibaba", "wan-mock");
    await model("pmu-realtime", realtimePk.id, "openai", "gpt-realtime-mock");
    await seed.createPassthroughRoute({
      name: ROUTE,
      path_prefix: "/passthrough/pmu",
      target_url: `${chatUp.baseUrl}/v1`,
      provider_key_id: chatPk.id,
    });
    await seed.createPassthroughRoute({
      name: STREAM_ROUTE,
      path_prefix: "/passthrough/pmu-stream",
      target_url: `${streamUp.baseUrl}/v1`,
      provider_key_id: streamPk.id,
    });
    for (const [name, mode] of [
      [ENFORCE, "block"],
      [MONITOR, "monitor"],
    ] as const) {
      await seed.createGuardrail({
        name,
        enabled: true,
        hook_point: "both",
        kind: "pii",
        enforcement_mode: mode,
        detectors: [{ type: "email", action: "mask" }],
      });
      for (const kind of MASK_KINDS) {
        await seed.createGuardrail({
          name: `${name}-${kind}`,
          enabled: true,
          hook_point: "both",
          fail_open: false,
          enforcement_mode: mode,
          ...services.row(kind),
        });
      }
    }

    // Caller key LAST: it authenticating implies every row above is live.
    callerKeyId = (await seed.createApiKey({
      key_hash: sha256(KEY),
      allowed_models: ["*"],
      allowed_routes: ["*"],
    })).id;
    const proxy = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
    await realtime?.close();
    await services?.close();
    await sls?.close();
  });

  const postJson = async (path: string, body: unknown) => {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${KEY}` },
      body: JSON.stringify(body),
    });
    return { status: res.status, text: await res.text() };
  };

  const hitsOf = (log: Map<string, string>, field: string) =>
    JSON.parse(log.get(field) ?? "[]") as Hit[];

  /**
   * The row reports both rows' matches on each hook in `hooks`, with the
   * detector counts, as unsupported masks — and nothing as redacted.
   */
  const expectReported = (
    log: Map<string, string>,
    what: string,
    hooks: Array<{ hook: string; email: number }>,
  ) => {
    expect(log.get("guardrail_blocked") ?? "false", `${what}: refused`).not.toBe("true");
    expect(log.get("redacted_entity_counts"), `${what}: reports a redaction nobody made`).toBeUndefined();
    const reported = (field: string) =>
      hitsOf(log, field)
        .map(({ guardrail_name, hook, action, counts }) => ({ guardrail_name, hook, action, counts }))
        .sort((a, b) => `${a.hook} ${a.guardrail_name}`.localeCompare(`${b.hook} ${b.guardrail_name}`));
    const expected = (row: string, action: string) =>
      hooks.flatMap(({ hook, email }) =>
        [
          { guardrail_name: row, counts: { email } as Record<string, number> },
          ...MASK_KINDS.map((kind) => ({
            guardrail_name: `${row}-${kind}`,
            // A script says that it changed the text, not how many values.
            counts: { [MASKS[kind].label]: kind === "custom" ? 1 : email },
          })),
        ]
          .map(({ guardrail_name, counts }) => ({ guardrail_name, hook, action, counts }))
          .sort((a, b) => a.guardrail_name.localeCompare(b.guardrail_name)),
      );
    expect(reported("guardrail_enforced_hits"), `${what}: enforced hits`).toEqual(
      expected(ENFORCE, "mask_unsupported"),
    );
    expect(reported("guardrail_monitor_hits"), `${what}: monitor hits`).toEqual(
      expected(MONITOR, "would_mask_unsupported"),
    );
  };

  const BOTH = [
    { hook: "input", email: 2 },
    { hook: "output", email: 1 },
  ];

  test("passthrough route: the body and the reply pass unmodified and the match is reported", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const before = chatUp!.receivedRequests.length;
    const res = await postJson("/passthrough/pmu/chat/completions", {
      model: "gpt-4o",
      messages: [{ role: "user", content: PROMPT }],
    });
    expect(res.status).toBe(200);
    expect(res.text, "the reply reached the caller as the provider sent it").toContain(OUT);
    const sent = chatUp!.receivedRequests.slice(before).map((r) => r.body).join("\n");
    expect(sent, "the body reached the provider as the caller sent it").toContain(IN_A);
    expect(sent).toContain(IN_B);
    const log = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("passthrough_route_name") === ROUTE, "passthrough");
    expectReported(log, "passthrough", BOTH);
  });

  test("passthrough route: the Prometheus outcome says what the event says", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const count = async (labels: Record<string, string>) => {
      const scrape = await (await fetch(`${app!.metricsUrl}/metrics`)).text();
      let sum = 0;
      for (const line of scrape.split("\n")) {
        if (!line.startsWith("aisix_guardrail_latency_seconds_count{")) continue;
        if (!Object.entries(labels).every(([k, v]) => line.includes(`${k}="${v}"`))) continue;
        const v = parseFloat(line.split("}").at(-1)?.trim() ?? "");
        if (!Number.isNaN(v)) sum += v;
      }
      return sum;
    };
    const monitorUnsupported = { guardrail: MONITOR, phase: "input", result: "would_mask_unsupported" };
    const enforceAllowed = { guardrail: ENFORCE, phase: "input", result: "allowed" };
    const [unsupportedBefore, allowedBefore] = [await count(monitorUnsupported), await count(enforceAllowed)];
    const res = await postJson("/passthrough/pmu/chat/completions", {
      model: "gpt-4o",
      messages: [{ role: "user", content: PROMPT }],
    });
    expect(res.status).toBe(200);
    expect(await count(monitorUnsupported), "monitor row outcome").toBe(unsupportedBefore + 1);
    expect(await count(enforceAllowed), "the enforcing row allowed the request").toBe(allowedBefore + 1);
    // Every surface in this app is one that cannot rewrite, so no execution
    // of the monitor row may ever have been labelled a plain would-mask.
    expect(await count({ guardrail: MONITOR, result: "would_mask" }), "a preview of a mask nobody applies").toBe(0);
  });

  test("streamed passthrough route: the held stream is released unmodified and the match is reported", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await postJson("/passthrough/pmu-stream/chat/completions", {
      model: "gpt-4o",
      stream: true,
      messages: [{ role: "user", content: PROMPT }],
    });
    expect(res.status).toBe(200);
    expect(res.text).toContain(OUT);
    const log = await waitForSlsLog(
      sls,
      LOGSTORE,
      (l) => l.get("passthrough_route_name") === STREAM_ROUTE,
      "streamed passthrough",
    );
    expectReported(log, "streamed passthrough", BOTH);
  });

  test("/v1/batches: the job body and its reply are reported", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await postJson("/v1/batches", {
      input_file_id: signedJobId("file-pmu-in", "pmu-batches", callerKeyId),
      endpoint: "/v1/chat/completions",
      completion_window: "24h",
      metadata: { note: PROMPT },
    });
    expect(res.status).toBe(200);
    const log = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === "pmu-batches", "batches");
    expectReported(log, "/v1/batches", BOTH);
  });

  test("/v1/videos: the prompt is reported", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await postJson("/v1/videos", { model: "pmu-video", prompt: PROMPT });
    expect(res.status).toBe(200);
    const log = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === "pmu-video", "videos");
    expectReported(log, "/v1/videos", [{ hook: "input", email: 2 }]);
  });

  test("/v1/realtime: both directions' frames are reported", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const ws = new WsClient(`${app.proxyUrl.replace("http://", "ws://")}/v1/realtime?model=pmu-realtime`, {
      headers: { authorization: `Bearer ${KEY}` },
    });
    await new Promise<void>((resolve, reject) => {
      ws.once("open", () => resolve());
      ws.once("error", reject);
    });
    const reply = new Promise<string>((resolve) => ws.once("message", (m) => resolve(m.toString())));
    ws.send(JSON.stringify({ type: "session.update", session: { instructions: PROMPT } }));
    expect(await reply).toContain(OUT);
    ws.close();
    const log = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === "pmu-realtime", "realtime");
    expectReported(log, "/v1/realtime", BOTH);
  });

  test("/v1/realtime: a session reports one entry per finding, however many frames carry it", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const ws = new WsClient(`${app.proxyUrl.replace("http://", "ws://")}/v1/realtime?model=pmu-realtime`, {
      headers: { authorization: `Bearer ${KEY}` },
    });
    let requestId = "";
    ws.on("upgrade", (res) => (requestId = String(res.headers["x-aisix-request-id"])));
    let replies = 0;
    ws.on("message", () => replies++);
    await new Promise<void>((resolve, reject) => {
      ws.once("open", () => resolve());
      ws.once("error", reject);
    });
    for (let i = 1; i <= 3; i++) {
      ws.send(JSON.stringify({ type: "session.update", session: { instructions: PROMPT } }));
      await expect.poll(() => replies).toBe(i);
    }
    ws.close();
    const log = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("request_id") === requestId, "realtime session");
    const hits = (
      JSON.parse(log.get("guardrail_monitor_hits")!) as { guardrail_name: string; hook: string; counts: object }[]
    ).filter((h) => h.guardrail_name === MONITOR);
    expect(hits.map(({ hook, counts }) => ({ hook, counts }))).toEqual([
      { hook: "input", counts: { email: 6 } },
      { hook: "output", counts: { email: 3 } },
    ]);
  });

  test("a block still refuses on every surface", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const text = `${PROMPT} ${BLOCK_WORD}`;
    const messages = [{ role: "user", content: text }];
    for (const [path, body] of [
      ["/passthrough/pmu/chat/completions", { model: "gpt-4o", messages }],
      ["/passthrough/pmu-stream/chat/completions", { model: "gpt-4o", stream: true, messages }],
      [
        "/v1/batches",
        {
          input_file_id: signedJobId("file-pmu-in", "pmu-batches", callerKeyId),
          endpoint: "/v1/chat/completions",
          completion_window: "24h",
          metadata: { note: text },
        },
      ],
      ["/v1/videos", { model: "pmu-video", prompt: text }],
    ] as const) {
      const before = upstreams.map((u) => u.receivedRequests.length);
      const res = await postJson(path, body);
      expect(res.status, path).toBe(422);
      expect(upstreams.map((u) => u.receivedRequests.length), path).toEqual(before);
    }
  });
});
