import { createHash, randomUUID } from "node:crypto";
import { createServer, request as httpRequest, type IncomingMessage, type ServerResponse } from "node:http";
import { gunzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test, vi } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

const caller = "sk-sse-capture-test-caller";
const upstreamKey = "sk-sse-capture-test-upstream";
const secret = "answer-to-be-masked";
const secondaryKey = "secondary-header-test-only";
const forwardedProviderKey = "forwarded-provider-credential-test-only";
const a2aQueryKey = "agent-query-test-only";
const a2aBearer = "agent-bearer-test-only";
const a2aApiKey = "agent-api-key-test-only";
const a2aBasic = Buffer.from("agent-user:fake+basic-password").toString("base64");
const a2aForwarded = "forwarded-agent-credential-test-only";
const chatBaseToken = "chat-base-query-test-only";
const prompt = "private-request-prompt";
const startFrame = ": provider comment café\r\n\r\n";
const done = "data: [DONE]\n\n";
const slsEnv = { SLS_CRED_SSE_AK_ID: "mock-id", SLS_CRED_SSE_AK_SECRET: "mock-key" };

function frame(data: unknown, name?: string): string {
  return (name ? `event: ${name}\n` : "") + `data: ${JSON.stringify(data)}\n\n`;
}

function chat(delta: Record<string, unknown>, reason: string | null = null): string {
  return frame({
    id: "chatcmpl-obs",
    object: "chat.completion.chunk",
    created: 1,
    model: "chat-model",
    choices: [{ index: 0, delta, finish_reason: reason }],
  });
}

function responses(text: string): string {
  return frame({ type: "response.completed", response: {
    id: "resp_capture", object: "response", status: "completed", model: "responses-model",
    output: [{ id: "msg_sse_capture", type: "message", role: "assistant", status: "completed",
      content: [{ type: "output_text", text, annotations: [] }] }],
    usage: { input_tokens: 3, output_tokens: 1, total_tokens: 4 },
  } }, "response.completed");
}

function messageFrames(): string[] {
  return [
    frame({ type: "message_start", message: { id: "msg_capture", type: "message",
      role: "assistant", content: [], model: "messages-model", usage: { input_tokens: 3, output_tokens: 0 } } }, "message_start"),
    frame({ type: "content_block_start", index: 0, content_block:
      { type: "tool_use", id: "tool_sse_capture", name: "lookup", input: {} } }, "content_block_start"),
    frame({ type: "content_block_delta", index: 0, delta:
      { type: "input_json_delta", partial_json: '{"name":"a"}' } }, "content_block_delta"),
    frame({ type: "content_block_stop", index: 0 }, "content_block_stop"),
    frame({ type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 1 } }, "message_delta"),
    frame({ type: "message_stop" }, "message_stop"),
  ];
}

async function listen(handler: (req: IncomingMessage, res: ServerResponse, body: Buffer) => void) {
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => handler(req, res, Buffer.concat(chunks)));
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("missing server address");
  return {
    host: `127.0.0.1:${address.port}`,
    url: `http://127.0.0.1:${address.port}`,
    close: () => new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections();
    }),
  };
}

async function readUntil(reader: ReadableStreamDefaultReader<Uint8Array>, expected: string) {
  const decoder = new TextDecoder();
  let text = "";
  while (!text.includes(expected)) {
    const { done, value } = await reader.read();
    if (done) throw new Error(`stream ended before ${expected}`);
    text += decoder.decode(value, { stream: true });
  }
}

type Row = Record<string, unknown>;
type Side = { frames: CapturedFrame[]; dropped_frames: number; oversized_frames: number; omission?: string };
type CapturedFrame = { seq: number; at_ms: number; bytes: string; redacted: boolean };
type Capture = { mode: "tail" | "full"; upstream: Side; downstream: Side };

const fields = (row: Map<string, string>) => ({
  summary: JSON.parse(row.get("sse_summary")!) as Row,
  capture: JSON.parse(row.get("sse_capture")!) as Capture,
});

describe("SSE exporter diagnostics", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let debug: MockOtlp | undefined;
  let plain: MockOtlp | undefined;
  let changed: MockOtlp | undefined;
  let upstream: Awaited<ReturnType<typeof listen>> | undefined;
  let store: Awaited<ReturnType<typeof listen>> | undefined;
  let datadog: Awaited<ReturnType<typeof listen>> | undefined;
  let etcdReachable = false;
  const etcd = new EtcdClient();
  let seed: SeedClient;
  let debugExporter: Awaited<ReturnType<SeedClient["createObservabilityExporter"]>>;
  let nativeModelId: string;
  const storage: Row[] = [];
  const dd: Row[] = [];
  const release = new Map<string, () => void>();
  const ends: (() => void)[] = [];

  function debugConfig(requestIds: string[], expires = Date.now() + 3_600_000) {
    return {
      expires_at: new Date(expires).toISOString(),
      conditions: [{ logic: "or", children: [
        { dimension: "request_id", operator: "in", value: requestIds },
        { logic: "and", children: [
          { dimension: "operation", operator: "==", value: "responses" },
          { dimension: "model", operator: "==", value: nativeModelId },
        ] },
      ] }],
      max_requests: 6,
    };
  }

  beforeAll(async () => {
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    [sls, debug, plain, changed] = await Promise.all([
      startMockSls(), startMockOtlp(), startMockOtlp(), startMockOtlp(),
    ]);
    upstream = await listen((req, res, body) => {
      const url = new URL(req.url!, "http://upstream.test");
      if (url.pathname.startsWith("/agent-")) {
        const credential = req.headers.authorization?.replace(/^(?:Bearer|Basic) /, "") ?? req.headers["x-api-key"];
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.end(frame({
          jsonrpc: "2.0", id: "agent-stream",
          result: { kind: "message", messageId: "agent-msg", role: "agent",
            parts: [{ kind: "text", text: `echo ${credential} / ${url.searchParams.get("token")} / ${req.headers["x-agent-secret"]}` }],
          },
        }));
        return;
      }
      if (url.pathname.startsWith("/chat-base/")) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.end(chat({ content: `chat base echo ${url.searchParams.get("token")}` }, "stop") + done);
        return;
      }
      const model = (JSON.parse(body.toString("utf8")) as { model: string }).model;
      res.writeHead(model === "retry-sse" ? 503 : 200, { "content-type": "text/event-stream" });
      if (req.url?.endsWith("/responses")) {
        if (model === "failed") {
          res.end(frame({ type: "response.failed", response: { id: "failed", status: "failed",
            error: { code: "server_error", message: "upstream-response-failure" } } }, "response.failed"));
        } else {
          res.end(startFrame + responses(model === "masked" || model === "blocked" ? secret : model === "empty" ? "" : "final snapshot text"));
        }
        return;
      }
      if (req.url?.endsWith("/messages")) {
        res.end(messageFrames().join(""));
        return;
      }
      if (model === "retry-sse") {
        res.end(frame({ error: { message: "retry-sse-separate-attempt" } }, "error"));
        return;
      }
      if (model === "slow") {
        const id = String(req.headers["x-aisix-request-id"]);
        res.write(chat({ content: "first delivered piece" }));
        const finish = () => {
          if (!res.destroyed && !res.writableEnded) {
            res.end(chat({ content: "last delivered piece" }, "stop") + done);
          }
        };
        release.set(id, finish);
        ends.push(finish);
        return;
      }
      if (model === "split") {
        res.end(chat({ content: upstreamKey.slice(0, 3) })
          + chat({ content: upstreamKey.slice(3) }, "stop") + done);
        return;
      }
      const oversized = ": " + "x".repeat(1200) + "\n\n";
      const extra = req.headers["x-provider-credential"];
      res.end(startFrame + chat({ role: "assistant" })
        + chat({ content: `visible café, key ${upstreamKey} / ${req.headers["x-api-key"] ?? "unconfigured"}${extra ? ` / ${extra}` : ""}` })
        + oversized + ": last provider comment\n\n"
        + chat({}, "stop") + done);
    });
    store = await listen((req, res, body) => {
      if (req.method === "PUT") {
        storage.push(...body.toString("utf8").trim().split("\n").map((line) => JSON.parse(line) as Row));
      }
      res.setHeader("etag", '"mock-upload"');
      res.end();
    });
    datadog = await listen((_req, res, body) => {
      dd.push(...JSON.parse(gunzipSync(body).toString("utf8")) as Row[]);
      res.statusCode = 202;
      res.end();
    });
    app = await spawnApp({
      extraEnv: {
        ...slsEnv,
        DD_CRED_SSE_API_KEY: "mock-dd-key",
        OBJSTORE_CRED_SSE_GCS_SERVICE_ACCOUNT_KEY: JSON.stringify({
          disable_oauth: true, private_key: "", private_key_id: "",
          client_email: "emulator@example.iam.gserviceaccount.com",
        }),
      },
    });
    seed = new SeedClient(etcd, app.etcdPrefix);
    const addModel = async (display_name: string, model_name: string, provider = "openai", bridge = false) => {
      const key = await seed.createProviderKey({
        display_name: `${display_name}-key`, api_key: upstreamKey, provider,
        adapter: provider === "anthropic" ? "anthropic" : "openai", api_base: `${upstream!.url}/v1`,
        ...(bridge ? { apis: {} } : {}),
        ...(display_name === "chat-direct" ? { request: {
          default_headers: { "x-api-key": secondaryKey }, forward_client_headers: ["x-provider-credential"],
        } } : {}),
      });
      return seed.createModel({ display_name, model_name, provider, provider_key_id: key.id });
    };
    nativeModelId = (await addModel("responses-native", "native")).id;
    await addModel("responses-empty", "empty");
    await addModel("responses-failed", "failed");
    const masked = await addModel("responses-masked", "masked");
    const blocked = await addModel("responses-blocked", "blocked");
    await addModel("responses-bridge", "bridged", "openai", true);
    await addModel("messages-native", "messages-model", "anthropic");
    const good = await addModel("chat-direct", "standard");
    await addModel("chat-slow", "slow");
    await addModel("chat-split-secret", "split");
    const chatBaseKey = await seed.createProviderKey({
      display_name: "chat-base-query-key", api_key: upstreamKey, provider: "openai", adapter: "openai",
      api_base: `${upstream.url}/v1`,
      apis: { chat_completions: { base: `${upstream.url}/chat-base/v1?token=${chatBaseToken}` } },
    });
    await seed.createModel({ display_name: "chat-base-query", model_name: "standard", provider: "openai",
      provider_key_id: chatBaseKey.id });
    const retry = await addModel("chat-retry", "retry-sse");
    await seed.createModel({
      display_name: "chat-failover", kind: "routing",
      routing: { targets: [{ model_id: retry.id }, { model_id: good.id }], strategy: "failover", retries: 0 },
    });
    const mask = await seed.createGuardrail({
      name: "strip-visible-text", enabled: true, kind: "custom", hook_point: "output",
      stream_processing_mode: "buffer_full", timeout_ms: 5000,
      script: `export function checkOutput(ctx) { return { action: "mask", segments: ctx.segments.map(() => "") }; }`,
    }, { attach: false });
    await seed.attachGuardrailToModel(mask.id, masked.id);
    const block = await seed.createGuardrail({
      name: "block-visible-text", enabled: true, kind: "custom", hook_point: "output",
      stream_processing_mode: "buffer_full", timeout_ms: 5000,
      script: `export function checkOutput() { return { action: "block" }; }`,
    }, { attach: false });
    await seed.attachGuardrailToModel(block.id, blocked.id);
    await seed.createPassthroughRoute({
      name: "sse-passthrough", path_prefix: "/sse-relay", target_url: `${upstream.url}/v1`,
      credential_mode: "forward_client", protocol: "openai_chat",
    });
    await seed.createPassthroughRoute({
      name: "sse-host-route", hosts: ["sse-exporter.test"], target_url: upstream.url,
      credential_mode: "forward_client", protocol: "openai_chat",
    });
    for (const [suffix, auth_type, credential] of [
      ["bearer", "bearer", a2aBearer], ["key", "api_key", a2aApiKey],
    ] as const) {
      await seed.update("a2a_agents", randomUUID(), {
        name: `sse-agent-${suffix}`, url: `${upstream.url}/agent-${suffix}?token=${a2aQueryKey}`,
        protocol_version: "0.3", auth_type, secret: credential, enabled: true,
        forward_client_headers: ["x-agent-secret"],
      });
    }
    await seed.update("a2a_agents", randomUUID(), {
      name: "sse-agent-basic", url: `http://agent-user:fake%2Bbasic-password@${upstream.host}/agent-basic?token=${a2aQueryKey}`,
      protocol_version: "0.3", auth_type: "none", enabled: true, forward_client_headers: ["x-agent-secret"],
    });
    await seed.createObservabilityExporter({
      name: "sls-tail", kind: "aliyun_sls", endpoint: sls.url, project: "aisix-e2e",
      logstore: "sse-tail", credential_ref: "sse",
      sse_tail: { max_events: 3, max_bytes: 512 },
    });
    await seed.createObservabilityExporter({
      name: "sse-store", kind: "object_store", provider: "gcs", bucket: "aisix-sse-capture",
      prefix: "sse-e2e", endpoint: store.url, compression: "none", credential_ref: "sse", sse_tail: {},
    });
    await seed.createObservabilityExporter({
      name: "sse-datadog", kind: "datadog", site: datadog.host, credential_ref: "sse",
      service: "aisix-e2e", sse_tail: { max_events: 1 }, sse_debug: {
        expires_at: new Date(Date.now() - 1_000).toISOString(),
        conditions: [{ dimension: "operation", operator: "==", value: "chat" }],
      },
    });
    debugExporter = await seed.createObservabilityExporter({
      name: "sse-debug", kind: "otlp_http", endpoint: debug.url, sample_rate: 0,
      sse_debug: {
        ...debugConfig(["sse-dual-chat", "sse-split-secret"]),
        conditions: [{ logic: "or", children: [
          { dimension: "request_id", operator: "in", value: ["sse-dual-chat", "sse-split-secret"] },
          { logic: "and", children: [
            { dimension: "operation", operator: "==", value: "responses" },
            { dimension: "model", operator: "==", value: nativeModelId },
          ] },
          { logic: "and", children: [
            { dimension: "operation", operator: "==", value: "passthrough" },
            { dimension: "request_id", operator: "==", value: "sse-host-debug" },
          ] },
        ] }],
      },
    });
    await seed.createObservabilityExporter({ name: "sse-plain", kind: "otlp_http", endpoint: plain.url });
    await readiness(caller);
  });

  async function readiness(key: string) {
    await seed.createApiKey({
      key_hash: createHash("sha256").update(key).digest("hex"),
      allow_all_models: true, allowed_routes: ["*"], allowed_agents: ["*"],
    });
    await waitConfigPropagation(async () => (await new ProxyClient(app!.proxyUrl, key).listModels()).status === 200);
  }

  async function armExpiry(exporter: typeof debugExporter, requestIds: string[]) {
    const applyBy = Date.now() + 8000;
    const expiresAt = applyBy + 8000;
    await seed.update("observability_exporters", exporter.id, {
      ...exporter.value, sse_debug: debugConfig(requestIds, expiresAt),
    });
    const revision = await etcd.modRevision(`${app!.etcdPrefix}/observability_exporters/${exporter.id}`);
    expect(revision).toBeDefined();
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.metricsUrl}/status/config`);
      const status = await res.json() as { applied?: { applied_revision: number } };
      return (status.applied?.applied_revision ?? 0) >= revision!;
    }, applyBy - Date.now());
    return expiresAt;
  }

  afterAll(async () => {
    for (const end of ends) end();
    await app?.exit();
    await Promise.all([sls?.close(), debug?.close(), plain?.close(), changed?.close(),
      upstream?.close(), store?.close(), datadog?.close()]);
  });

  function request(path: string, id: string, model: string, key = caller, headers: Record<string, string> = {}): Promise<Response> {
    return fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json", "x-aisix-request-id": id, ...headers },
      body: JSON.stringify({ model, stream: true, ...(path === "/v1/responses"
        ? { input: prompt }
        : { max_tokens: 32, messages: [{ role: "user", content: prompt }] }) }),
    });
  }

  async function slsRow(id: string, predicate: (row: Map<string, string>) => boolean = () => true) {
    return vi.waitFor(() => {
      const rows = slsLogsFor(sls!, "sse-tail").filter((row) => row.get("request_id") === id);
      const found = rows.find(predicate);
      const observed = rows.map((row) => `${row.get("attempt_index")}/${row.get("status_code")}/${row.get("is_final_attempt")}`);
      expect(found, `request ${id} attempts (index/status/final): ${observed.join(", ")}`).toBeDefined();
      return found!;
    }, { timeout: 8000 });
  }

  async function spanRow(sink: MockOtlp, id: string, exporter: string) {
    return vi.waitFor(() => {
      const found = sink.spans.find((span) => span.attributes["aisix.request_id"] === id
        && span.attributes["aisix.exporter_name"] === exporter && span.attributes.sse_summary);
      expect(found).toBeDefined();
      return found!.attributes;
    }, { timeout: 8000 });
  }

  test("publishes isolated tail/full/summary records to four exporter kinds", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const id = "sse-dual-chat";
    const res = await request("/v1/chat/completions", id, "chat-direct", caller, {
      "x-provider-credential": forwardedProviderKey,
    });
    expect(res.status).toBe(200);
    expect(res.headers.get("x-aisix-request-id")).toBe(id);
    const delivered = await res.text();
    expect(delivered).toContain(upstreamKey);
    expect(delivered).toContain(secondaryKey);
    expect(delivered).toContain(forwardedProviderKey);
    const { summary, capture } = fields(await slsRow(id));
    for (const side of ["upstream", "downstream"]) {
      expect(summary[side]).toMatchObject({ status: 200, terminal: "success", finish_reason: "stop", has_text: true });
    }
    expect(summary.upstream).toMatchObject({ comment_frames: 3 });
    expect(capture.mode).toBe("tail");
    expect(capture.upstream.frames.map((event) => event.bytes)).toEqual([
      ": last provider comment\n\n", chat({}, "stop"), done,
    ]);
    expect(capture.upstream.oversized_frames).toBe(1);
    expect(capture.upstream.dropped_frames).toBeGreaterThan(0);
    expect(capture.downstream.frames.at(-1)?.bytes).toBe(done);
    expect(capture.downstream.frames.some((event) => event.bytes.includes('"finish_reason":"stop"'))).toBe(true);
    expect(capture.downstream.frames.map((event) => event.seq)).toEqual(
      capture.downstream.frames.map((event) => event.seq).sort((a, b) => a - b),
    );
    expect((summary.downstream as Row).end).toBe("eof");

    const attrs = await spanRow(debug!, id, "sse-debug");
    const full = JSON.parse(String(attrs.sse_capture)) as Capture;
    expect(full.mode).toBe("full");
    expect(full.upstream.frames[0]).toMatchObject({ seq: 1, bytes: startFrame, at_ms: expect.any(Number) });
    expect(full.upstream.frames.some((event) => event.redacted && event.bytes.includes("***"))).toBe(true);
    expect(JSON.stringify(full)).not.toContain(upstreamKey);
    expect(JSON.stringify(full)).not.toContain(secondaryKey);
    expect(JSON.stringify(full)).not.toContain(forwardedProviderKey);
    expect(JSON.stringify(full)).not.toContain(prompt);
    const outboundText = full.downstream.frames.find((event) => event.bytes.includes("visible café"));
    expect(outboundText).toMatchObject({ redacted: true });
    expect(full.downstream.frames.at(-1)).toMatchObject({ bytes: done });
    expect(outboundText!.seq).toBeLessThan(full.downstream.frames.at(-1)!.seq);
    const metadata = await spanRow(plain!, id, "sse-plain");
    expect(metadata).not.toHaveProperty("sse_capture");
    expect(JSON.stringify(metadata)).not.toContain("visible café");

    const object = await vi.waitFor(() => {
      const found = storage.find((row) => row.request_id === id);
      expect(found).toBeDefined();
      return found!;
    }, { timeout: 8000 });
    expect(object.sse_capture).toMatchObject({ mode: "tail" });
    expect(object.sse_summary).toMatchObject({ upstream: { has_text: true }, downstream: { has_text: true } });
    expect(object).not.toHaveProperty("content");

    const logged = await vi.waitFor(() => {
      const found = dd.find((row) => row["aisix.request_id"] === id);
      expect(found).toBeDefined();
      return found!;
    }, { timeout: 8000 });
    expect(logged.sse_summary).toMatchObject({ upstream: { has_text: true }, downstream: { has_text: true } });
    expect(logged.sse_capture).toMatchObject({
      mode: "tail",
      upstream: { frames: [{ bytes: done }] },
    });
  });

  for (const [model, path, upstreamText, downstreamText, tool] of [
    ["responses-native", "/v1/responses", true, true, false],
    ["responses-empty", "/v1/responses", false, false, false],
    ["responses-bridge", "/v1/responses", true, true, false],
    ["messages-native", "/v1/messages", false, false, true],
    ["messages-bridge", "/v1/messages", true, true, false],
    ["sse-relay", "/sse-relay/chat/completions", true, true, false],
  ] as const) {
    test(`observes both HTTP sides of ${model}`, async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const id = `sse-matrix-${model}`;
      const res = await request(path, id, model === "messages-bridge" || model === "sse-relay" ? "chat-direct" : model);
      expect(res.status).toBe(200);
      await res.text();
      const { summary } = fields(await slsRow(id));
      expect(summary.upstream).toMatchObject({ status: 200, end: "eof", has_text: upstreamText, has_tool_call: tool });
      expect(summary.downstream).toMatchObject({ status: 200, end: "eof", has_text: downstreamText, has_tool_call: tool });
      if (model === "responses-native") {
        const received = await spanRow(debug!, id, "sse-debug");
        expect(JSON.parse(String(received.sse_capture))).toMatchObject({ mode: "full" });
      }
    });
  }

  test("preserves upstream signal when buffered output masks text to empty", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const id = "sse-masked-response";
    const res = await request("/v1/responses", id, "responses-masked");
    expect(res.status).toBe(200);
    expect(await res.text()).not.toContain(secret);
    const { summary, capture } = fields(await slsRow(id));
    expect(summary.upstream).toMatchObject({ status: 200, has_text: true });
    expect(summary.downstream).toMatchObject({ status: 200, has_text: false, end: "eof" });
    expect(capture.upstream).toMatchObject({ frames: [], omission: "output_guardrail" });
    const final = capture.downstream.frames.find((event) => event.bytes.includes("response.completed"));
    expect(final?.bytes).toContain('"text":""');
    expect(JSON.stringify(capture)).not.toContain(secret);

    const refusedId = "sse-blocked-response";
    const refused = await request("/v1/responses", refusedId, "responses-blocked");
    expect(refused.status).toBe(422);
    expect(await refused.text()).not.toContain(secret);
    const blocked = fields(await slsRow(refusedId));
    expect(blocked.summary.upstream).toMatchObject({ status: 200, has_text: true });
    expect(blocked.summary.downstream).toMatchObject({ end: "unavailable" });
    expect(blocked.capture.upstream).toMatchObject({ frames: [], omission: "output_guardrail" });
    expect(JSON.stringify(blocked.capture)).not.toContain(secret);
  });

  test("keeps in-band failures and retry frames on their own attempt", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const failed = await request("/v1/responses", "sse-failed-event", "responses-failed");
    await failed.text();
    const fail = fields(await slsRow("sse-failed-event"));
    expect(fail.summary.upstream).toMatchObject({ status: 200, terminal: "error" });

    const id = "sse-retry";
    const recovered = await request("/v1/chat/completions", id, "chat-failover");
    expect(recovered.status).toBe(200);
    await recovered.text();
    const rejected = fields(await slsRow(id, (r) => r.get("is_final_attempt") === "false"));
    expect(rejected.summary.upstream).toMatchObject({ status: 503, terminal: "error" });
    expect(rejected.summary.downstream).toMatchObject({ end: "unavailable" });
    expect(JSON.stringify(rejected.capture.upstream)).toContain("retry-sse-separate-attempt");
    const winner = fields(await slsRow(id, (r) => r.get("is_final_attempt") === "true"));
    expect(winner.summary.upstream).toMatchObject({ status: 200, terminal: "success" });
    expect(JSON.stringify(winner.capture)).not.toContain("retry-sse-separate-attempt");
  });

  test("records a cancel and withholds captures after a live exporter edit", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const canceledId = "sse-canceled";
    const canceled = await request("/v1/chat/completions", canceledId, "chat-slow");
    const reader = canceled.body!.getReader();
    await readUntil(reader, "first delivered piece");
    await reader.cancel();
    const cancel = await slsRow(canceledId);
    expect(cancel.get("status_code")).toBe("499");
    expect(fields(cancel).summary.downstream).toMatchObject({ end: "dropped", has_text: true });

    const id = "sse-destination-change";
    const old = {
      ...debugExporter.value, sample_rate: 1, sse_tail: {},
      sse_debug: debugConfig([id]),
    };
    const movedExporter = await seed.createObservabilityExporter({ ...old, name: "sse-destination" });
    await readiness("sk-sse-export-old-live");
    const live = await request("/v1/chat/completions", id, "chat-slow", "sk-sse-export-old-live");
    const reading = live.text();
    await vi.waitFor(() => expect(release.has(id)).toBe(true));

    await seed.update("observability_exporters", movedExporter.id, {
      ...movedExporter.value, endpoint: changed!.url,
    });
    await readiness("sk-sse-export-new-live");
    release.get(id)!();
    expect(await reading).toContain("last delivered piece");
    const moved = await spanRow(changed!, id, "sse-destination");
    expect(moved).not.toHaveProperty("sse_capture");

    const newId = "sse-new-destination";
    const fresh = await request("/v1/chat/completions", newId, "chat-direct");
    await fresh.text();
    expect(JSON.parse(String((await spanRow(changed!, newId, "sse-destination")).sse_capture))).toMatchObject({ mode: "tail" });
    await seed.delete("observability_exporters", movedExporter.id);
  });

  test("expiry while the body is idle falls back to the real tail", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const id = "sse-expiring-stream";
    const probeId = "sse-expiring-probe";
    const key = "sk-sse-expiring-live";
    const expiring = {
      ...debugExporter.value, sample_rate: 1, sse_tail: { max_events: 2 },
      sse_debug: debugConfig([id, probeId]),
    };
    const scoped = await seed.createObservabilityExporter({ ...expiring, name: "sse-expiring" });
    try {
      await readiness(key);
      const expiresAt = await armExpiry(scoped, [id, probeId]);
      const probe = await request("/v1/chat/completions", probeId, "chat-direct", key);
      expect(probe.status).toBe(200);
      await probe.text();
      const before = await spanRow(debug!, probeId, "sse-expiring");
      expect(JSON.parse(String(before.sse_capture))).toMatchObject({ mode: "full" });

      const res = await request("/v1/chat/completions", id, "chat-slow", key);
      const reader = res.body!.getReader();
      await readUntil(reader, "first delivered piece");
      expect(Date.now()).toBeLessThan(expiresAt);
      await new Promise<void>((resolve) => setTimeout(resolve, Math.max(0, expiresAt + 20 - Date.now())));
      release.get(id)!();
      while (!(await reader.read()).done) { /* drain the response */ }
      const attrs = await spanRow(debug!, id, "sse-expiring");
      expect(JSON.parse(String(attrs.sse_summary))).toMatchObject({
        upstream: { max_data_gap_ms: expect.any(Number) },
      });
      expect(JSON.parse(String(attrs.sse_summary)).upstream.max_data_gap_ms).toBeGreaterThan(0);
      const capture = JSON.parse(String(attrs.sse_capture)) as Capture;
      expect(capture.mode).toBe("tail");
      expect(capture.upstream.frames.map((event) => event.bytes)).toEqual([
        chat({ content: "last delivered piece" }, "stop"), done,
      ]);
      expect(JSON.stringify(capture)).not.toContain("first delivered piece");
    } finally {
      release.get(id)?.();
      await seed.delete("observability_exporters", scoped.id);
    }
  });

  test("matches the resolved passthrough operation on a typed-looking path", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const id = "sse-host-debug";
    const status = await new Promise<number>((resolve, reject) => {
      httpRequest(`${app!.proxyUrl}/v1/chat/completions`, {
        method: "POST",
        headers: { host: "sse-exporter.test", authorization: `Bearer ${caller}`,
          "content-type": "application/json", "x-aisix-request-id": id },
      }, (res) => {
        res.resume();
        res.on("end", () => resolve(res.statusCode!));
        res.on("error", reject);
      }).on("error", reject).end(JSON.stringify({
        model: "chat-direct", stream: true, messages: [{ role: "user", content: "hello" }],
      }));
    });
    expect(status).toBe(200);
    expect((await slsRow(id)).get("operation")).toBe("passthrough");
    expect(JSON.parse(String((await spanRow(debug!, id, "sse-debug")).sse_capture))).toMatchObject({ mode: "full" });
  });

  test("removes actual A2A credentials and split deltas from raw exports", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    for (const [suffix, credential] of [["bearer", a2aBearer], ["key", a2aApiKey], ["basic", a2aBasic]]) {
      const id = `sse-a2a-${suffix}`;
      const response = await fetch(`${app!.proxyUrl}/a2a/sse-agent-${suffix}`, {
        method: "POST",
        headers: { authorization: `Bearer ${caller}`, "content-type": "application/json", "x-aisix-request-id": id,
          "x-agent-secret": a2aForwarded },
        body: JSON.stringify({ jsonrpc: "2.0", id: "agent-stream", method: "message/stream",
          params: { message: { messageId: "client-msg", role: "user", parts: [{ kind: "text", text: "hello" }] } } }),
      });
      expect(response.status).toBe(200);
      const delivered = await response.text();
      expect(delivered).toContain(credential);
      expect(delivered).toContain(a2aQueryKey);
      expect(delivered).toContain(a2aForwarded);
      const { capture } = fields(await slsRow(id));
      for (const name of ["upstream", "downstream"] as const) {
        const side = capture[name];
        expect(side.frames.some((event) => event.redacted && event.bytes.includes("*** / *** / ***")),
          `${suffix} ${name}: ${JSON.stringify(side)}`).toBe(true);
        expect(JSON.stringify(side)).not.toContain(credential);
        expect(JSON.stringify(side)).not.toContain(a2aQueryKey);
        expect(JSON.stringify(side)).not.toContain(a2aForwarded);
      }
    }
    const splitId = "sse-split-secret";
    const split = await request("/v1/chat/completions", splitId, "chat-split-secret");
    const text = await split.text();
    expect(text).toContain(upstreamKey.slice(0, 3));
    expect(text).toContain(upstreamKey.slice(3));
    const splitCapture = JSON.parse(String((await spanRow(debug!, splitId, "sse-debug")).sse_capture)) as Capture;
    for (const side of [splitCapture.upstream, splitCapture.downstream]) {
      expect(side).toMatchObject({ omission: "credential_redaction", frames: [] });
    }
  });

  test("removes a Chat Completions base query credential from raw exports", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const id = "sse-chat-base-query";
    const response = await request("/v1/chat/completions", id, "chat-base-query");
    expect(response.status).toBe(200);
    expect(await response.text()).toContain(chatBaseToken);
    const { capture } = fields(await slsRow(id));
    for (const name of ["upstream", "downstream"] as const) {
      const side = capture[name];
      expect(side.frames.some((event) => event.redacted && event.bytes.includes("chat base echo ***")),
        `${name}: ${JSON.stringify(side)}`).toBe(true);
      expect(JSON.stringify(side)).not.toContain(chatBaseToken);
    }
  });

  test("an object storage retry after expiry re-encodes the authorized tail", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const id = "sse-object-store-retry";
    const uploads: Row[] = [];
    let failFirst: (() => void) | undefined;
    const receiver = await listen((_req, res, body) => {
      const rows = body.toString("utf8").trim().split("\n").map((line) => JSON.parse(line) as Row);
      uploads.push(...rows);
      if (!failFirst && rows.some((row) => row.request_id === id)) {
        failFirst = () => {
          res.statusCode = 503;
          res.end();
        };
      } else {
        res.setHeader("etag", '"mock-upload"');
        res.end();
      }
    });
    const exporter = await seed.createObservabilityExporter({
      name: "sse-store-retry", kind: "object_store", provider: "gcs", bucket: "aisix-sse-capture",
      prefix: "sse-retry", endpoint: receiver.url, compression: "none", credential_ref: "sse",
      sse_tail: { max_events: 2 }, sse_debug: debugConfig([id]),
    });
    try {
      await readiness("sk-sse-object-retry");
      const expiresAt = await armExpiry(exporter, [id]);
      const response = await request("/v1/chat/completions", id, "chat-direct", "sk-sse-object-retry");
      expect(response.status).toBe(200);
      await response.text();
      const records = () => uploads.filter((row) => row.request_id === id);
      await vi.waitFor(() => expect(records()[0]?.sse_capture).toMatchObject({ mode: "full" }), { timeout: 8000 });
      expect(Date.now()).toBeLessThan(expiresAt);
      await new Promise<void>((resolve) => setTimeout(resolve, Math.max(0, expiresAt + 20 - Date.now())));
      failFirst!();
      await vi.waitFor(() => expect(records()).toHaveLength(2), { timeout: 8000 });
      const retry = records()[1].sse_capture as Capture;
      expect(retry.mode).toBe("tail");
      expect(retry.upstream.frames.map((event) => event.bytes)).toEqual([chat({}, "stop"), done]);
      expect(JSON.stringify(retry)).not.toContain("visible café");
    } finally {
      await seed.delete("observability_exporters", exporter.id);
      await receiver.close();
    }
  });

});
