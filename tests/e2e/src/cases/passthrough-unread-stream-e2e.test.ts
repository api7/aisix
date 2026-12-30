import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  scrapeMetrics,
  spawnApp,
  startMockSls,
  sumMetric,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a passthrough route reads a streamed answer in the protocol of the
// request. An upstream that answers in another one is relayed, and since the
// output guardrails read nothing of it, the request is recorded as not
// checked rather than as one they allowed. A stream they can read, even one
// without text, keeps the verdict.

const LITERAL = "outputliteral";
const CLEAN = "clean answer";
const LOGSTORE = "pt-unread-stream";
const sha256 = (value: string) => createHash("sha256").update(value).digest("hex");
const sse = (events: object[]) =>
  events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("");

/** One answer in each protocol an upstream may stream. */
const STREAMS: Record<string, (text: string) => string> = {
  cohere: (text) =>
    sse([
      { type: "message-start", id: "c", delta: { message: { role: "assistant", content: [] } } },
      { type: "content-start", index: 0, delta: { message: { content: { type: "text", text: "" } } } },
      { type: "content-delta", index: 0, delta: { message: { content: { text } } } },
      { type: "content-end", index: 0 },
      { type: "message-end", delta: { finish_reason: "COMPLETE" } },
    ]),
  chat: (text) =>
    sse([
      // Azure OpenAI opens with one that has no choice in it.
      { id: "c", object: "chat.completion.chunk", choices: [], prompt_filter_results: [] },
      { id: "c", object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: text } }] },
    ]) + "data: [DONE]\n\n",
  chatEmpty: () =>
    sse([
      { type: "status", state: "queued" },
      { id: "c", object: "chat.completion.chunk", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
    ]) + "data: [DONE]\n\n",
  messages: (text) =>
    sse([
      { type: "message_start", message: { id: "m", role: "assistant", content: [] } },
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text } },
      { type: "content_block_stop", index: 0 },
      { type: "message_stop" },
    ]),
  responses: (text) =>
    sse([
      { type: "response.created", response: { id: "r", output: [] } },
      { type: "response.output_text.delta", item_id: "i", output_index: 0, content_index: 0, delta: text },
      { type: "response.completed", response: { id: "r", status: "completed", output: [] } },
    ]),
  completions: (text) =>
    sse([
      { id: "c", object: "text_completion", choices: [{ index: 0, text, finish_reason: null }] },
      { id: "c", object: "text_completion", choices: [{ index: 0, text: "", finish_reason: "stop" }] },
    ]) + "data: [DONE]\n\n",
  azureCompletions: (text) =>
    sse([
      { id: "c", object: "text_completion", choices: [], prompt_filter_results: [] },
      { id: "c", object: "text_completion", choices: [{ index: 0, text, finish_reason: null }] },
      { id: "c", object: "text_completion", choices: [], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
    ]) + "data: [DONE]\n\n",
  // Normal frames of a chat stream that carry no text.
  chatNoText: () =>
    sse([
      { id: "c", object: "chat.completion.chunk", choices: [{ index: 0, finish_reason: "stop" }] },
      { id: "c", object: "chat.completion.chunk", choices: [], usage: { prompt_tokens: 1, completion_tokens: 0, total_tokens: 1 } },
    ]) + "data: [DONE]\n\n",
  wholeMessage: (text) =>
    sse([{ id: "c", object: "chat.completion", choices: [{ index: 0, message: { role: "assistant", content: text } }] }]),
  completionsFailed: (text) =>
    sse([{ id: "c", choices: [{ index: 0, text }] }, { error: { message: "busy" } }]),
  cohereFailed: (text) =>
    sse([
      { type: "content-delta", index: 0, delta: { message: { content: { text } } } },
      { type: "error", error: { type: "server_error", message: "busy" } },
    ]),
  // Some providers send an empty `error` with every good frame.
  completionsEmptyError: (text) => sse([{ id: "c", choices: [{ index: 0, text }], error: {} }]),
  flatError: () => sse([{ type: "error", code: "server_error", message: "busy" }]),
  bareError: () => sse([{ error: { message: "busy" } }]),
  failed: () => sse([{ type: "error", error: { type: "overloaded_error", message: "busy" } }]),
};

const REQUESTS: Record<string, { path: string; body: object }> = {
  chat: { path: "/v1/chat/completions", body: { messages: [{ role: "user", content: "go" }] } },
  messages: { path: "/v1/messages", body: { max_tokens: 8, messages: [{ role: "user", content: "go" }] } },
  completions: { path: "/v1/completions", body: { prompt: "go" } },
  responses: { path: "/v1/responses", body: { input: "go" } },
};

/** `[the request's protocol, the stream it is answered with]`. */
const UNREAD = [
  ["chat", "cohere"],
  ["chat", "responses"],
  ["chat", "completions"],
  ["chat", "azureCompletions"],
  ["chat", "wholeMessage"],
  ["chat", "completionsFailed"],
  ["chat", "cohereFailed"],
  ["chat", "completionsEmptyError"],
  ["messages", "cohere"],
  ["messages", "responses"],
  ["messages", "completions"],
  ["messages", "azureCompletions"],
  ["messages", "wholeMessage"],
  ["responses", "cohere"],
  ["responses", "chat"],
  ["responses", "messages"],
  ["responses", "completions"],
  ["responses", "wholeMessage"],
  ["responses", "cohereFailed"],
] as const;
// A completions request refuses one unless its guardrails only observe.
const UNREAD_COMPLETIONS = [
  ["completions", "chat"],
  ["completions", "wholeMessage"],
  ["completions", "cohere"],
  ["completions", "messages"],
  ["completions", "responses"],
] as const;
const READ = [
  ["chat", "chat"],
  ["chat", "chatEmpty"],
  ["chat", "chatNoText"],
  ["messages", "chatNoText"],
  ["chat", "messages"],
  ["messages", "messages"],
  ["messages", "chat"],
  ["responses", "responses"],
  ["completions", "completions"],
  ["completions", "azureCompletions"],
  ["chat", "failed"],
  ["chat", "flatError"],
  ["responses", "failed"],
  ["responses", "bareError"],
] as const;

describe("a passthrough stream in another protocol than the request", () => {
  /** One output guardrail each, so each key's metrics are its own. */
  const MODES = {
    window: { stream_processing_mode: "window", window_size: 1000 },
    buffer_full: { stream_processing_mode: "buffer_full" },
    monitor: { enforcement_mode: "monitor" },
  };
  const BLOCKS_ANY = {
    kind: "custom",
    patterns: undefined,
    script: `export function checkOutput() { return { action: "block" }; }`,
    timeout_ms: 5000,
  };
  const ROWS = {
    ...MODES,
    window_any: { ...MODES.window, ...BLOCKS_ANY },
    buffer_full_any: { ...MODES.buffer_full, ...BLOCKS_ANY },
  };
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let upstream: Server | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    sls = await startMockSls();
    upstream = createServer((req, res) => {
      req.resume();
      req.on("end", () => {
        const [, stream, text] = (req.url ?? "").split("/");
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.end(STREAMS[stream](decodeURIComponent(text)));
      });
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${(upstream.address() as AddressInfo).port}`;

    app = await spawnApp({
      extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "pt-unread-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: "mock",
      content_mode: "metadata_only",
    });
    const pk = await seed.createProviderKey({ display_name: "pt-unread-pk", api_key: "sk-mock", api_base: base });
    await seed.createPassthroughRoute({
      name: "pt-unread",
      path_prefix: "/pt",
      target_url: base,
      provider_key_id: pk.id,
    });
    for (const [mode, row] of Object.entries(ROWS)) {
      const key = await seed.createApiKey({
        key_hash: sha256(`sk-pt-unread-${mode}`),
        allowed_models: ["*"],
        allowed_routes: ["*"],
      });
      const guardrail = await seed.createGuardrail(
        {
          name: `pt-unread-${mode}`,
          enabled: true,
          hook_point: "output",
          kind: "keyword",
          patterns: [{ kind: "literal", value: LITERAL }],
          ...row,
        },
        { attach: false },
      );
      await seed.update("guardrail_attachments", crypto.randomUUID(), {
        guardrail_id: guardrail.id,
        scope_type: "api_key",
        scope_id: key.id,
        priority: 1,
      });
    }
    await seed.createApiKey({ key_hash: sha256("sk-pt-unread-gate"), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, "sk-pt-unread-gate");
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    upstream?.closeAllConnections();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
    await sls?.close();
  });

  const send = async (mode: string, request: string, stream: string, text: string) => {
    const { path, body } = REQUESTS[request];
    const res = await fetch(`${app!.proxyUrl}/pt/${stream}/${encodeURIComponent(text)}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer sk-pt-unread-${mode}`, "content-type": "application/json" },
      body: JSON.stringify({ model: "m", stream: true, ...body }),
    });
    const received = await res.text();
    const id = res.headers.get("x-aisix-request-id");
    const row = await waitForSlsLog(sls!, LOGSTORE, (l) => l.get("request_id") === id, "the usage event");
    return { status: res.status, received, row };
  };
  const allowed = async (mode: string) =>
    sumMetric(await scrapeMetrics(app!.metricsUrl), "aisix_guardrail_latency_seconds_count", {
      guardrail: `pt-unread-${mode}`,
      result: "allowed",
    });
  const bypasses = async () =>
    sumMetric(await scrapeMetrics(app!.metricsUrl), "aisix_guardrail_bypasses_total", {
      reason: "unscannable_body",
    });

  for (const mode of Object.keys(MODES)) {
    test.for([...UNREAD, ...(mode === "monitor" ? UNREAD_COMPLETIONS : [])])(`${mode}: a %s request answered with %s is relayed as not checked`, async ([request, stream], ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const before = { allowed: await allowed(mode), bypasses: await bypasses() };
      const { status, received, row } = await send(mode, request, stream, LITERAL);
      expect(status).toBe(200);
      expect(received).toBe(STREAMS[stream](LITERAL));
      expect(row.get("guardrail_bypassed_reason")).toBe("unscannable_body");
      expect(await bypasses()).toBe(before.bypasses + 1);
      expect(await allowed(mode)).toBe(before.allowed);
    });

    test.for(READ)(`${mode}: a %s request answered with %s is checked`, async ([request, stream], ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const before = await bypasses();
      const { status, received, row } = await send(mode, request, stream, CLEAN);
      expect(status).toBe(200);
      expect(received).toBe(STREAMS[stream](CLEAN));
      expect(row.get("guardrail_bypassed_reason") ?? "").toBe("");
      expect(await bypasses()).toBe(before);
    });
  }

  test.for(["window_any", "buffer_full_any"])("%s: a rule that blocks whatever the text still blocks one", async (mode, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const before = await bypasses();
    const { received, row } = await send(mode, "chat", "cohere", LITERAL);
    // A window holds only frames it read text in.
    if (mode === "buffer_full_any") expect(received).not.toContain(LITERAL);
    expect(received).toContain("content_filter");
    expect(String(row.get("guardrail_blocked"))).toBe("true");
    expect(await bypasses()).toBe(before);
  });
});
