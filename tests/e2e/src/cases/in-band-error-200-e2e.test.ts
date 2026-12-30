import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  openResponseId,
  metricDelta,
  ProxyClient,
  scrapeMetrics,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import type { OpenAiUpstreamOptions } from "../harness/upstream-openai.js";

// An upstream that answers HTTP 200 and reports a failure in the body.
//
// OpenRouter does this when the provider it routed to fails: a non-stream
// answer is a bare `{"error":{...}}` object, and a stream sends keep-alive
// comments and then one chunk carrying `"choices": []` beside a top-level
// `error`. Both are upstream failures: the caller is told so with the status
// the embedded code maps to, and the usage row names the failure as the
// upstream's in-band error, with the provider's own message.
//
// When that provider breaks off mid-answer, the non-stream body is a normal
// completion holding the partial text, whose choice carries the `error` and
// `finish_reason: "error"`. The caller gets the error on every surface
// translated through chat, the tokens the upstream billed are recorded, and no
// other target runs the request again. A stream says it with a top-level
// `error` beside a choice finished with "error", after the partial text.
//
// An `error` that reports nothing (`{}`) beside a normal answer is not a
// failure; some OpenAI-compatible servers send one on every success.
//
// Observed through the SLS exporter, which receives the usage row as the
// control plane does.

const CALLER_PLAINTEXT = "sk-in-band-error-200";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "in-band-200-proj";
const LOGSTORE = "in-band-200-store";
const RESPONSES_GROUP = "ib-responses-group";

const PROVIDER_MESSAGE = "Upstream error from Phala: the provider is unavailable";
const PROVIDER_ERROR = {
  code: 502,
  message: PROVIDER_MESSAGE,
  metadata: { error_type: "provider_unavailable" },
};

const KEEP_ALIVE = ": OPENROUTER PROCESSING\n\n";

function errorChunk(withId: boolean): string {
  const chunk: Record<string, unknown> = {
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "qwen/qwen-2.5-7b-instruct",
    provider: "Phala",
    choices: [],
    error: PROVIDER_ERROR,
  };
  if (withId) chunk.id = "gen-in-band";
  return `data: ${JSON.stringify(chunk)}\n\n`;
}

const ANSWER = "a plain answer";
const FAILED_RESPONSE = {
  id: "resp_failed",
  object: "response",
  status: "failed",
  model: "gpt-4o",
  output: [],
  error: { code: "server_error", message: PROVIDER_MESSAGE },
  usage: { input_tokens: 7, output_tokens: 2, total_tokens: 9 },
};

const PARTIAL = "half of an ans";
const brokenOff = (choice: Record<string, unknown>) => ({
  id: "gen-broken-off",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "qwen/qwen-2.5-7b-instruct",
  choices: [{ index: 0, message: { role: "assistant", content: PARTIAL }, finish_reason: "error", ...choice }],
  usage: { prompt_tokens: 11, completion_tokens: 4, total_tokens: 15 },
});
const BROKEN_OFF_GROUP = "ib-broken-off-group";
const BROKEN_OFF_STREAM_GROUP = "ib-broken-off-stream-group";

const BLOCKED_PHRASE = "a phrase the upstream never says";
const AUDIO_ERROR_MESSAGE = "Audio transcription upstream is overloaded";
const audioFailureStream = (text: string): OpenAiUpstreamOptions => ({
  rawStreamFrames: [
    // No `transcript.text.done`: an error after it no longer fails the request.
    `data: ${JSON.stringify({
      type: "transcript.text.delta",
      delta: text,
      usage: { type: "tokens", input_tokens: 26, output_tokens: 12, total_tokens: 38 },
    })}\r\n\r\n`,
    `event: error\r\ndata: {"type":"error",\r\ndata: "error":{"code":429,"message":"${AUDIO_ERROR_MESSAGE}"}}\r\n\r\n`,
  ],
});
const AUDIO_FAILURE = audioFailureStream("a partial transcript");

function okChunk(delta: Record<string, unknown>, finish: string | null = null): string {
  return JSON.stringify({
    id: "chatcmpl-ok",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "relay-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
    error: {},
  });
}

const EMPTY_ERROR_STREAM: OpenAiUpstreamOptions = {
  streamEvents: [okChunk({ role: "assistant", content: ANSWER }), okChunk({}, "stop"), "[DONE]"],
};

interface Seeded {
  upstream: OpenAiUpstreamOptions;
  /** `chat` and `responses-native` keys declare the upstream's own
   *  `/v1/responses`; `responses-bridge` ones do not, so that surface is
   *  translated through chat. */
  kind: "chat" | "responses-native" | "responses-bridge" | "anthropic" | "audio";
}

const MODELS: Record<string, Seeded> = {
  "ib-chat-ns": { upstream: { nonStreamBody: { error: PROVIDER_ERROR } }, kind: "chat" },
  "ib-chat-stream-id": {
    upstream: { rawStreamFrames: [KEEP_ALIVE, KEEP_ALIVE, errorChunk(true)] },
    kind: "chat",
  },
  "ib-chat-stream-no-id": {
    upstream: { rawStreamFrames: [KEEP_ALIVE, KEEP_ALIVE, errorChunk(false)] },
    kind: "chat",
  },
  "ib-embed-ns": { upstream: { nonStreamBody: { error: PROVIDER_ERROR } }, kind: "chat" },
  "ib-responses-bridge-ns": {
    upstream: { nonStreamBody: { error: PROVIDER_ERROR } },
    kind: "responses-bridge",
  },
  "ib-messages-native-ns": {
    upstream: {
      nonStreamBody: {
        type: "error",
        error: { type: "overloaded_error", message: "Overloaded right now" },
      },
    },
    kind: "anthropic",
  },
  "ib-responses-native-failed-ns": {
    upstream: { nonStreamBody: FAILED_RESPONSE },
    kind: "responses-native",
  },
  "ib-responses-native-bare-ns": {
    upstream: { nonStreamBody: { error: PROVIDER_ERROR } },
    kind: "responses-native",
  },
  "ib-responses-group-first": {
    upstream: { nonStreamBody: { error: PROVIDER_ERROR } },
    kind: "responses-native",
  },
  "ib-responses-native-ok-ns": {
    upstream: {
      nonStreamBody: {
        id: "resp_ok",
        object: "response",
        status: "completed",
        model: "gpt-4o",
        output: [
          {
            type: "message",
            id: "msg_ok",
            role: "assistant",
            status: "completed",
            content: [{ type: "output_text", text: ANSWER, annotations: [] }],
          },
        ],
        error: null,
        incomplete_details: null,
        usage: { input_tokens: 5, output_tokens: 3, total_tokens: 8 },
      },
    },
    kind: "responses-native",
  },
  "ib-chat-empty-error-ns": {
    upstream: {
      nonStreamBody: {
        id: "chatcmpl-ok",
        object: "chat.completion",
        created: 1_700_000_000,
        model: "relay-mini",
        choices: [{ index: 0, message: { role: "assistant", content: ANSWER }, finish_reason: "stop" }],
        usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
        error: {},
      },
    },
    kind: "chat",
  },
  "ib-broken-off": { upstream: { nonStreamBody: brokenOff({ error: PROVIDER_ERROR }) }, kind: "responses-bridge" },
  "ib-broken-off-stream": {
    upstream: {
      streamEvents: [
        okChunk({ role: "assistant", content: PARTIAL }),
        JSON.stringify({ ...JSON.parse(okChunk({ content: "" }, "error")), error: PROVIDER_ERROR }),
      ],
    },
    kind: "responses-bridge",
  },
  "ib-broken-off-bare": { upstream: { nonStreamBody: brokenOff({}) }, kind: "responses-bridge" },
  "ib-chat-empty-error-stream": { upstream: EMPTY_ERROR_STREAM, kind: "chat" },
  "ib-audio-live": { upstream: AUDIO_FAILURE, kind: "audio" },
  "ib-audio-held": { upstream: AUDIO_FAILURE, kind: "audio" },
  "ib-audio-blocked": { upstream: audioFailureStream(BLOCKED_PHRASE), kind: "audio" },
};

const ROUTE_NS = "ib-route-ns";
const ROUTE_NS_PREFIX = "/passthrough/ib-ns";
const ROUTE_GUARDED = "ib-route-guarded";
const ROUTE_GUARDED_PREFIX = "/passthrough/ib-guarded";
const ROUTE_GUARDED_MIXED = "ib-route-guarded-mixed";
const ROUTE_GUARDED_MIXED_PREFIX = "/passthrough/ib-guarded-mixed";
const ROUTE_GUARDED_BESIDE = "ib-route-guarded-beside";
const ROUTE_GUARDED_BESIDE_PREFIX = "/passthrough/ib-guarded-beside";
const GUARDED_ERROR_MESSAGE = `${PROVIDER_MESSAGE}: ${BLOCKED_PHRASE}`;
const ROUTE_EMPTY = "ib-route-empty";
const ROUTE_EMPTY_PREFIX = "/passthrough/ib-empty";
const ROUTE_RESPONSES_FAILED_PREFIX = "/passthrough/ib-responses-failed";
const ROUTE_RESPONSES_OK_PREFIX = "/passthrough/ib-responses-ok";

describe("an upstream 200 that reports a failure in its body", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    sls = await startMockSls();
    app = await spawnApp({
      logLevel: "info",
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-in-band-200",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    const outputGuard = await seed.createGuardrail(
      {
        name: "ib-output-block",
        enabled: true,
        hook_point: "output",
        kind: "keyword",
        patterns: [{ kind: "literal", value: BLOCKED_PHRASE }],
      },
      { attach: false },
    );
    for (const [model, { upstream: opts, kind }] of Object.entries(MODELS)) {
      const upstream = await startOpenAiUpstream(opts);
      upstreams.push(upstream);
      if (kind === "anthropic") {
        const pk = await seed.createProviderKey({
          display_name: `${model}-pk`,
          api_key: "sk-ant-mock",
          api_base: upstream.baseUrl,
          provider: "anthropic",
          adapter: "anthropic",
        });
        await seed.createModel({
          display_name: model,
          provider: "anthropic",
          model_name: "claude-3-5-haiku-20241022",
          provider_key_id: pk.id,
        });
        continue;
      }
      const pk = await seed.createProviderKey({
        display_name: `${model}-pk`,
        api_key: "sk-mock",
        api_base: `${upstream.baseUrl}/v1`,
        ...(kind === "responses-bridge" ? { apis: {} } : {}),
      });
      const seededModel = await seed.createModel({
        display_name: model,
        provider: "openai",
        model_name: kind === "audio" ? "gpt-4o-transcribe" : "qwen/qwen-2.5-7b-instruct",
        provider_key_id: pk.id,
      });
      if (model === "ib-audio-held" || model === "ib-audio-blocked") {
        await seed.update("guardrail_attachments", randomUUID(), {
          guardrail_id: outputGuard.id,
          scope_type: "model",
          scope_id: seededModel.id,
          priority: 100,
        });
      }
    }
    for (const [name, prefix, opts] of [
      [ROUTE_NS, ROUTE_NS_PREFIX, { nonStreamBody: { error: PROVIDER_ERROR } }],
      // The error itself names the blocked phrase: scanning it would block.
      [
        ROUTE_GUARDED,
        ROUTE_GUARDED_PREFIX,
        { nonStreamBody: { message: BLOCKED_PHRASE, error: { ...PROVIDER_ERROR, message: GUARDED_ERROR_MESSAGE } } },
      ],
      [
        ROUTE_GUARDED_MIXED,
        ROUTE_GUARDED_MIXED_PREFIX,
        {
          nonStreamBody: {
            id: "chatcmpl-mixed",
            object: "chat.completion",
            created: 1_700_000_000,
            model: "relay-mini",
            choices: [
              { index: 0, message: { role: "assistant", content: BLOCKED_PHRASE }, finish_reason: "stop" },
            ],
            error: PROVIDER_ERROR,
          },
        },
      ],
      [
        ROUTE_GUARDED_BESIDE,
        ROUTE_GUARDED_BESIDE_PREFIX,
        { nonStreamBody: { response: BLOCKED_PHRASE, error: PROVIDER_ERROR } },
      ],
      [ROUTE_EMPTY, ROUTE_EMPTY_PREFIX, EMPTY_ERROR_STREAM],
      ["ib-route-responses-failed", ROUTE_RESPONSES_FAILED_PREFIX, MODELS["ib-responses-native-failed-ns"].upstream],
      ["ib-route-responses-ok", ROUTE_RESPONSES_OK_PREFIX, MODELS["ib-responses-native-ok-ns"].upstream],
    ] as const) {
      const upstream = await startOpenAiUpstream(opts);
      upstreams.push(upstream);
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        api_key: "sk-mock",
        api_base: `${upstream.baseUrl}/v1`,
      });
      const route = await seed.createPassthroughRoute({
        name,
        path_prefix: prefix,
        target_url: upstream.baseUrl,
        provider_key_id: pk.id,
      });
      if ([ROUTE_GUARDED, ROUTE_GUARDED_MIXED, ROUTE_GUARDED_BESIDE].includes(name)) {
        await seed.update("guardrail_attachments", randomUUID(), {
          guardrail_id: outputGuard.id,
          scope_type: "passthrough_route",
          scope_id: route.id,
          priority: 100,
        });
      }
    }
    await seed.createModel({
      display_name: RESPONSES_GROUP,
      routing: {
        strategy: "failover",
        targets: [
          { model: "ib-responses-group-first" },
          { model: "ib-responses-native-failed-ns" },
        ],
        max_fallbacks: 1,
      },
    });
    for (const [group, first, second] of [
      [BROKEN_OFF_GROUP, "ib-broken-off", "ib-chat-empty-error-ns"],
      [BROKEN_OFF_STREAM_GROUP, "ib-broken-off-stream", "ib-chat-empty-error-stream"],
    ]) {
      await seed.createModel({
        display_name: group,
        routing: { strategy: "failover", targets: [{ model: first }, { model: second }], max_fallbacks: 1 },
      });
    }
    // Seeded last: the key authenticating implies the whole seed set is in
    // the snapshot.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: [...Object.keys(MODELS), RESPONSES_GROUP, BROKEN_OFF_GROUP, BROKEN_OFF_STREAM_GROUP],
      allowed_routes: ["*"],
    });
    const probe = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    for (const u of upstreams) await u.close();
    await sls?.close();
  });

  async function post(path: string, body: Record<string, unknown>): Promise<{
    status: number;
    requestId: string;
    text: string;
  }> {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER_PLAINTEXT}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const requestId = res.headers.get("x-aisix-request-id") ?? "";
    expect(requestId).not.toBe("");
    return { status: res.status, requestId, text: await res.text() };
  }

  async function usageRow(requestId: string): Promise<Map<string, string>> {
    return waitForSlsLog(
      sls!,
      LOGSTORE,
      (log) => log.get("request_id") === requestId,
      `the usage row for ${requestId}`,
      20_000,
    );
  }

  async function postAudio(endpoint: string, model: string) {
    const form = new FormData();
    form.set("model", model);
    form.set("stream", "true");
    form.set("file", new Blob(["ID3"], { type: "audio/mpeg" }), "a.mp3");
    const res = await fetch(`${app!.proxyUrl}/v1/audio/${endpoint}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      body: form,
    });
    const requestId = res.headers.get("x-aisix-request-id") ?? "";
    expect(requestId).not.toBe("");
    return {
      status: res.status,
      contentType: res.headers.get("content-type"),
      requestId,
      text: await res.text(),
    };
  }

  function expectInBandFailure(row: Map<string, string>, status: string, message: string): void {
    expect(row.get("status_code")).toBe(status);
    expect(row.get("error_class")).toBe("upstream_in_band");
    expect(row.get("error_message")).toContain(message);
  }

  function expectClean(row: Map<string, string>): void {
    expect(row.get("status_code")).toBe("200");
    expect(row.get("error_class") ?? "").toBe("");
  }

  const chat = (model: string, stream: boolean) => ({
    model,
    messages: [{ role: "user", content: "hi" }],
    stream,
  });

  test.each<[string, string, Record<string, unknown>, string]>([
    ["chat/completions", "/v1/chat/completions", chat("ib-chat-ns", false), PROVIDER_MESSAGE],
    ["embeddings", "/v1/embeddings", { model: "ib-embed-ns", input: "hi" }, PROVIDER_MESSAGE],
    ["completions", "/v1/completions", { model: "ib-chat-ns", prompt: "hi" }, PROVIDER_MESSAGE],
    ["image generations", "/v1/images/generations", { model: "ib-chat-ns", prompt: "hi" }, PROVIDER_MESSAGE],
    ["translated responses", "/v1/responses", { model: "ib-responses-bridge-ns", input: "hi" }, PROVIDER_MESSAGE],
    ["native responses", "/v1/responses", { model: "ib-responses-native-bare-ns", input: "hi" }, PROVIDER_MESSAGE],
    [
      "native messages",
      "/v1/messages",
      { model: "ib-messages-native-ns", max_tokens: 64, messages: [{ role: "user", content: "hi" }] },
      "Overloaded right now",
    ],
    [
      "count_tokens",
      "/v1/messages/count_tokens",
      { model: "ib-messages-native-ns", messages: [{ role: "user", content: "hi" }] },
      "Overloaded right now",
    ],
  ])("%s: a failure in a whole body is not recorded as a stream's", async (_what, path, body, message) => {
    if (!etcdReachable || !app || !sls) return;
    const res = await post(path, body);
    expect(res.text).toContain(message);
    const row = await usageRow(res.requestId);
    expect(row.get("error_class")).toBe("upstream_in_band");
    expect(row.get("error_message")).toBe(`upstream reported an in-band error: ${message}`);
  });

  test("chat/completions: a bare error body is a 502 carrying the provider's message", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post("/v1/chat/completions", chat("ib-chat-ns", false));
    expect(res.status).toBe(502);
    expect(res.text).toContain(PROVIDER_MESSAGE);
    expectInBandFailure(await usageRow(res.requestId), "502", PROVIDER_MESSAGE);
  });

  for (const [path, request] of [
    ["/v1/chat/completions", { messages: [{ role: "user", content: "hi" }] }],
    ["/v1/messages", { max_tokens: 64, messages: [{ role: "user", content: "hi" }] }],
    ["/v1/responses", { input: "hi" }],
    ["/v1/completions", { prompt: "hi" }],
  ] as const) {
    test(`${path}: an answer the provider broke off is a failure that keeps its usage`, async (ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      for (const [model, message] of [
        [BROKEN_OFF_GROUP, PROVIDER_MESSAGE],
        ["ib-broken-off", PROVIDER_MESSAGE],
        ["ib-broken-off-bare", "failed during generation"],
      ]) {
        const res = await post(path, { model, ...request });
        expect(res.status, `${model}: ${res.text}`).toBe(502);
        expect(JSON.parse(res.text).error.message, model).toContain(message);
        expect(res.text, model).not.toContain(PARTIAL);
        const row = await usageRow(res.requestId);
        expectInBandFailure(row, "502", message);
        expect(row.get("prompt_tokens"), model).toBe("11");
        expect(row.get("completion_tokens"), model).toBe("4");
      }
    });

    if (path === "/v1/completions") continue; // answers whole only
    test(`${path}: a stream the provider broke off ends in its error, and no other target answers`, async (ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const res = await post(path, { model: BROKEN_OFF_STREAM_GROUP, stream: true, ...request });
      expect(res.status, res.text).toBe(200);
      expect(res.text).toContain(PARTIAL);
      expect(res.text).toContain(PROVIDER_MESSAGE);
      expect(res.text).not.toContain(ANSWER);
      const row = await usageRow(res.requestId);
      expectInBandFailure(row, "502", PROVIDER_MESSAGE);
      expect(Number(row.get("completion_tokens"))).toBeGreaterThan(0);
    });
  }

  for (const model of ["ib-chat-stream-id", "ib-chat-stream-no-id"]) {
    test(`chat/completions stream (${model}): an error chunk with empty choices is a failure`, async (ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const res = await post("/v1/chat/completions", chat(model, true));
      // The stream's head is already out; the caller reads the failure as
      // the stream's error event.
      expect(res.status).toBe(200);
      expect(res.text).toContain(PROVIDER_MESSAGE);
      expectInBandFailure(await usageRow(res.requestId), "502", PROVIDER_MESSAGE);
    });
  }

  test("embeddings: a bare error body is a 502 carrying the provider's message", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post("/v1/embeddings", { model: "ib-embed-ns", input: "hi" });
    expect(res.status).toBe(502);
    expect(res.text).toContain(PROVIDER_MESSAGE);
    expectInBandFailure(await usageRow(res.requestId), "502", PROVIDER_MESSAGE);
  });

  test("responses (translated): a bare error body is a 502 carrying the provider's message", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post("/v1/responses", { model: "ib-responses-bridge-ns", input: "hi" });
    expect(res.status).toBe(502);
    expect(res.text).toContain(PROVIDER_MESSAGE);
    expectInBandFailure(await usageRow(res.requestId), "502", PROVIDER_MESSAGE);
  });

  test("messages (native): an error body is a failure carrying the provider's message", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post("/v1/messages", {
      model: "ib-messages-native-ns",
      max_tokens: 64,
      messages: [{ role: "user", content: "hi" }],
    });
    expect(res.status).toBe(502);
    expect(res.text).toContain("Overloaded right now");
    expectInBandFailure(await usageRow(res.requestId), "502", "Overloaded right now");
  });

  test("chat/completions onto an Anthropic upstream: an error body is a failure", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post("/v1/chat/completions", chat("ib-messages-native-ns", false));
    expect(res.status).toBe(502);
    expect(res.text).toContain("Overloaded right now");
    expectInBandFailure(await usageRow(res.requestId), "502", "Overloaded right now");
  });

  test("messages/count_tokens: an error body is a failure, not a count", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post("/v1/messages/count_tokens", {
      model: "ib-messages-native-ns",
      messages: [{ role: "user", content: "hi" }],
    });
    expect(res.status).toBe(502);
    expect(res.text).toContain("Overloaded right now");
  });

  test("responses (native): a bare error body is a 502 carrying the provider's message", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post("/v1/responses", { model: "ib-responses-native-bare-ns", input: "hi" });
    expect(res.status).toBe(502);
    expect(res.text).toContain(PROVIDER_MESSAGE);
    expectInBandFailure(await usageRow(res.requestId), "502", PROVIDER_MESSAGE);
  });

  for (const route of ["native", "passthrough"]) {
    test(`responses (${route}): a failed response object is relayed with its usage and recorded as a failure`, async (ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const model = "ib-responses-native-failed-ns";
      const path = route === "native" ? "/v1/responses" : `${ROUTE_RESPONSES_FAILED_PREFIX}/v1/responses`;
      const before = await scrapeMetrics(app.metricsUrl);
      const res = await post(path, { model, input: "hi" });
      expect(res.status).toBe(200);
      const relayed = JSON.parse(res.text);
      if (route === "native") relayed.id = openResponseId(relayed.id)?.id;
      expect(relayed).toEqual({
        ...FAILED_RESPONSE,
        model: route === "native" ? model : FAILED_RESPONSE.model,
      });
      const row = await usageRow(res.requestId);
      expectInBandFailure(row, "502", PROVIDER_MESSAGE);
      expect(row.get("prompt_tokens")).toBe("7");
      expect(row.get("completion_tokens")).toBe("2");
      expect(row.get("total_tokens")).toBe("9");
      const line = await waitForLogLine(
        app,
        (line) => line.includes("proxy request completed") && line.includes(`request_id="${res.requestId}"`),
        "the failed response's access-log line",
      );
      expect(line).toContain(`status_code=${row.get("status_code")}`);
      expect(line).toContain(`error_class="${row.get("error_class")}"`);
      expect(line).toContain(`error=${JSON.stringify(row.get("error_message"))}`);
      if (route === "native") {
        const after = await scrapeMetrics(app.metricsUrl);
        expect(metricDelta(before, after, "aisix_deployment_failure_responses_total", { model })).toBe(1);
        expect(metricDelta(before, after, "aisix_deployment_success_responses_total", { model })).toBe(0);
      }
    });

    test(`responses (${route}): a completed response with a null error is a success`, async (ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const path = route === "native" ? "/v1/responses" : `${ROUTE_RESPONSES_OK_PREFIX}/v1/responses`;
      const res = await post(path, { model: "ib-responses-native-ok-ns", input: "hi" });
      expect(res.status).toBe(200);
      expect(res.text).toContain(ANSWER);
      expectClean(await usageRow(res.requestId));
    });
  }

  test("responses: a failed response object from a fallback counts as one failed deployment attempt", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const before = await scrapeMetrics(app.metricsUrl);
    const res = await post("/v1/responses", { model: RESPONSES_GROUP, input: "hi" });
    expect(res.status).toBe(200);
    expect(JSON.parse(res.text)).toMatchObject({ status: "failed", error: FAILED_RESPONSE.error });
    const row = await waitForSlsLog(
      sls,
      LOGSTORE,
      (row) => row.get("request_id") === res.requestId && row.get("is_final_attempt") === "true",
      "the fallback's terminal usage row",
    );
    expectInBandFailure(row, "502", PROVIDER_MESSAGE);
    expect(row.get("attempt_kind")).toBe("fallback");
    expect(row.get("total_tokens")).toBe("9");

    const later = await post("/v1/responses", { model: "ib-responses-native-ok-ns", input: "hi" });
    expect(later.status).toBe(200);
    await usageRow(later.requestId);
    expect(slsLogsFor(sls, LOGSTORE).filter(
      (row) => row.get("request_id") === res.requestId && row.get("attempt_kind") === "fallback",
    )).toHaveLength(1);

    const after = await scrapeMetrics(app.metricsUrl);
    const target = { model: "ib-responses-native-failed-ns" };
    const fallback = { model: RESPONSES_GROUP, fallback_model: target.model };
    expect(metricDelta(before, after, "aisix_deployment_requests_total", target)).toBe(1);
    expect(metricDelta(before, after, "aisix_deployment_failure_responses_total", target)).toBe(1);
    expect(metricDelta(before, after, "aisix_routing_failed_fallbacks_total", fallback)).toBe(1);
    expect(metricDelta(before, after, "aisix_routing_successful_fallbacks_total", fallback)).toBe(0);
  });

  for (const endpoint of ["transcriptions", "translations"]) {
    test(`audio ${endpoint}: a held stream records the same failure and usage as the live relay`, async (ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const held = await postAudio(endpoint, "ib-audio-held");
      const live = await postAudio(endpoint, "ib-audio-live");
      const refusal = await postAudio(endpoint, "ib-audio-blocked");

      expect(refusal.status).toBe(422);
      expect(JSON.parse(refusal.text).error.type).toBe("content_filter");
      // The later request's row follows the two relay requests in the exporter queue.
      const blockRow = await usageRow(refusal.requestId);
      expect(blockRow.get("error_class")).toBe("content_filter");
      expect(blockRow.get("prompt_tokens")).toBe("26");
      expect(blockRow.get("completion_tokens")).toBe("12");

      for (const res of [live, held]) {
        expect(res.status).toBe(200);
        expect(res.contentType).toContain("text/event-stream");
        expect(res.text).toBe(AUDIO_FAILURE.rawStreamFrames!.join(""));
        const rows = slsLogsFor(sls, LOGSTORE).filter((row) => row.get("request_id") === res.requestId);
        expect(rows).toHaveLength(1);
        expectInBandFailure(rows[0], "429", AUDIO_ERROR_MESSAGE);
        expect(rows[0].get("prompt_tokens")).toBe("26");
        expect(rows[0].get("completion_tokens")).toBe("12");
        expect(rows[0].get("total_tokens")).toBe("38");
      }
    });
  }

  test("passthrough route: a relayed error body records the failure", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post(`${ROUTE_NS_PREFIX}/v1/chat/completions`, chat("qwen/qwen-2.5-7b-instruct", false));
    // The route relays the upstream's answer as it came.
    expect(res.status).toBe(200);
    expect(JSON.parse(res.text)).toEqual({ error: PROVIDER_ERROR });
    expectInBandFailure(await usageRow(res.requestId), "502", PROVIDER_MESSAGE);
  });

  test("passthrough route behind an output guardrail: the error body is the provider's failure", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post(`${ROUTE_GUARDED_PREFIX}/v1/chat/completions`, chat("qwen/qwen-2.5-7b-instruct", false));
    expect(res.status).toBe(200);
    expect(JSON.parse(res.text)).toEqual({
      message: BLOCKED_PHRASE,
      error: { ...PROVIDER_ERROR, message: GUARDED_ERROR_MESSAGE },
    });
    const row = await usageRow(res.requestId);
    expectInBandFailure(row, "502", PROVIDER_MESSAGE);
    expect(row.get("guardrail_blocked") ?? "false").toBe("false");
  });

  test("passthrough route behind an output guardrail: answer text beside an error is still scanned", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    for (const prefix of [ROUTE_GUARDED_MIXED_PREFIX, ROUTE_GUARDED_BESIDE_PREFIX]) {
      const res = await post(`${prefix}/v1/chat/completions`, chat("qwen/qwen-2.5-7b-instruct", false));
      expect(res.status).toBe(422);
      expect(res.text).not.toContain(BLOCKED_PHRASE);
    }
  });

  // ── An `error` that reports nothing ────────────────────────────────

  test("chat/completions: an empty error beside an answer is a success", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post("/v1/chat/completions", chat("ib-chat-empty-error-ns", false));
    expect(res.status).toBe(200);
    expect(JSON.parse(res.text).choices[0].message.content).toBe(ANSWER);
    expectClean(await usageRow(res.requestId));
  });

  test("chat/completions stream: an empty error on every chunk is a success", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post("/v1/chat/completions", chat("ib-chat-empty-error-stream", true));
    expect(res.status).toBe(200);
    expect(res.text).toContain(ANSWER);
    expectClean(await usageRow(res.requestId));
  });

  test("passthrough route stream: an empty error on every chunk is a success", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await post(`${ROUTE_EMPTY_PREFIX}/v1/chat/completions`, chat("relay-mini", true));
    expect(res.status).toBe(200);
    expect(res.text).toContain(ANSWER);
    expectClean(await usageRow(res.requestId));
  });
});
