import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, SeedClient, metricDelta, scrapeMetrics, slsLogsFor, spawnApp, startMockSls, startOpenAiUpstream,
  taggedThoughtSignature, waitConfigPropagation, waitForSlsLog, type MockSls, type OpenAiUpstream, type SpawnedApp,
} from "../harness/index.js";

const CALLER = "native-gemini-caller";
const LOGSTORE = "gemini-usage";
const FULL_LOGSTORE = "gemini-usage-full";
const UPSTREAM_KEY = "native-gemini-provider-key";
const CLIENT_CREDENTIALS = {
  "x-aisix-api-key": CALLER,
  authorization: "Bearer client-upstream-token",
  "x-goog-api-key": "client-upstream-google-key",
};
const ASK = {
  contents: [{ role: "user", parts: [{ text: "Check the weather." }] }],
  tools: [{ functionDeclarations: [{ name: "weather", parameters: {
    type: "OBJECT", properties: { city: { type: "STRING" } },
  } }] }],
  generationConfig: { temperature: 0, candidateCount: 2 },
  futureRequestField: { enabled: true },
};
const CALL = {
  functionCall: { name: "weather", args: { city: "Singapore" } },
  thoughtSignature: "c2lnbmF0dXJl",
};
const CALL_CONTENT = {
  role: "model", parts: [
    { thought: true, text: "Plan", thoughtSignature: "YQo=" },
    { text: "Checking. " }, CALL, { text: "One moment." }, { futurePart: ["opaque"] },
  ],
};
const USAGE = {
  promptTokenCount: 12, candidatesTokenCount: 3, thoughtsTokenCount: 2,
  cachedContentTokenCount: 5, totalTokenCount: 17, futureUsageField: "reported",
};
const ANSWER = {
  candidates: [
    { index: 0, content: CALL_CONTENT, finishReason: "STOP", futureCandidateField: 7 },
    { index: 1, content: { role: "model", parts: [{ text: "另一项" }] }, finishReason: "STOP" },
  ],
  usageMetadata: USAGE, responseId: "google-response", modelVersion: "gemini-release",
  futureResponseField: [1, 2],
};
const TOOL_RESULT = {
  ...ASK,
  contents: [
    ...ASK.contents, CALL_CONTENT,
    { role: "user", parts: [{ functionResponse: { name: "weather", response: { temperature: 31 } } }] },
  ],
};
const FINAL = {
  candidates: [{ content: { role: "model", parts: [{ text: "31 °C." }] }, finishReason: "STOP" }],
  usageMetadata: USAGE,
};
const STREAM = [
  { candidates: ANSWER.candidates, responseId: "s1", futureMetadata: ["preserve"] },
  { usageMetadata: USAGE, modelVersion: "gemini-release" },
];
// Text the model has not finished.
const UNFINISHED = { candidates: ANSWER.candidates.map(({ finishReason: _, ...rest }) => rest) };
const GOOGLE_ERROR = {
  error: {
    code: 400, status: "INVALID_ARGUMENT", message: "Invalid function declaration.",
    details: [{ "@type": "type.googleapis.com/google.rpc.BadRequest", fieldViolations: [
      { field: "tools[0]", description: "Invalid parameter type" },
    ] }],
  },
};

const keyIds: Record<string, string> = {};
/** `value` with every `thoughtSignature` as the gateway tags it for `alias`'s provider key. */
function tagged<T>(value: T, alias: string): T {
  return JSON.parse(JSON.stringify(value), (name, v) =>
    name === "thoughtSignature" && typeof v === "string" ? taggedThoughtSignature(v, keyIds[alias]) : v);
}

describe("native Gemini generation", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let callerId: string;
  let nativeModelId: string;
  let releaseFirstEvent: () => void;
  const upstreams: Record<string, OpenAiUpstream> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    app = await spawnApp({
      exposeDebugHeaders: true,
      extraEnv: { SLS_CRED_GEMINI_AK_ID: "mock-akid", SLS_CRED_GEMINI_AK_SECRET: "mock-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "gemini-usage",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "gemini-e2e",
      logstore: LOGSTORE,
      credential_ref: "gemini",
      content_mode: "metadata_only",
    });
    await seed.createObservabilityExporter({
      name: "gemini-usage-full",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "gemini-e2e",
      logstore: FULL_LOGSTORE,
      credential_ref: "gemini",
      content_mode: "full",
    });
    upstreams.tools = await startOpenAiUpstream({
      scriptedResponses: [ANSWER, FINAL, ANSWER, FINAL].map((nonStreamBody) => ({ nonStreamBody })),
    });
    upstreams.stream = await startOpenAiUpstream({
      streamEvents: STREAM.map((frame) => JSON.stringify(frame)),
      afterFirstEvent: new Promise<void>((resolve) => { releaseFirstEvent = resolve; }),
    });
    upstreams.streamerror = await startOpenAiUpstream({
      streamEvents: [UNFINISHED, GOOGLE_ERROR].map((v) => JSON.stringify(v)),
    });
    upstreams.error = await startOpenAiUpstream({ status: 400, errorBody: GOOGLE_ERROR });
    upstreams.busy = await startOpenAiUpstream({ status: 503, errorBody: {
      error: { code: 503, status: "UNAVAILABLE", message: "Try later", details: [] },
    } });
    upstreams.mask = await startOpenAiUpstream({ nonStreamBody: {
      candidates: [{ content: { parts: [{ text: "owner@example.com" }, {
        functionCall: { name: "notify", args: { to: "owner@example.com" } },
        thoughtSignature: "c2lnbmF0dXJl",
      }] }, finishReason: "STOP" }], usageMetadata: USAGE,
    } });
    upstreams.maskstream = await startOpenAiUpstream({ streamEvents: [
      { candidates: [{ index: 1, content: { parts: [{ text: "owner@" }] } }] },
      { candidates: [{ index: 1, content: { parts: [{ text: "example.com" }, {
        functionCall: { name: "notify", args: { to: "second@example.com" } },
      }] }, finishReason: "STOP" }], usageMetadata: USAGE },
    ].map((v) => JSON.stringify(v)) });
    upstreams.legacy = await startOpenAiUpstream({});
    upstreams.undeclared = await startOpenAiUpstream({});
    upstreams.nativeonly = await startOpenAiUpstream({ nonStreamBody: ANSWER });
    upstreams.overrides = await startOpenAiUpstream({ nonStreamBody: ANSWER });
    // Google's OpenAI-compatible API wraps an error in an array of one.
    upstreams.compaterror = await startOpenAiUpstream({ status: 404, errorBody: [
      { error: { code: 404, status: "NOT_FOUND", message: "models/x is not found." } },
    ] });
    upstreams.anthropic = await startOpenAiUpstream({});
    upstreams.azure = await startOpenAiUpstream({});
    const guard = await seed.createGuardrail({
      name: "mask-email", kind: "pii", enabled: true, hook_point: "both",
      detectors: [{ type: "email", action: "mask" }],
    }, { attach: false });
    for (const [alias, up] of Object.entries(upstreams)) {
      const root = up.baseUrl + "/v1beta";
      const override = alias === "tools";
      const chat = ["legacy", "undeclared", "anthropic", "azure", "compaterror"].includes(alias);
      const surfaces = alias === "legacy" ? {} : {
        apis: chat ? {} : { gemini: override ? { base: root } : {} },
      };
      const pk = await seed.createProviderKey({
        display_name: "native-key-" + alias, api_key: UPSTREAM_KEY,
        ...(alias === "anthropic" ? { provider: "anthropic", adapter: "anthropic" } : {}),
        ...(alias === "nativeonly" ? { provider: "byo", adapter: undefined } : {}),
        api_base: chat || override ? up.baseUrl + "/v1beta/openai" : root, ...surfaces,
        ...(alias === "azure" ? { provider: "azure", adapter: "azure-openai", api_base: up.baseUrl } : {}),
        request: {
          forward_client_headers: alias === "tools" || alias === "legacy"
            ? ["authorization", "x-goog-api-key", "x-client-tag"]
            : alias === "stream" ? ["*"] : [],
          ...(alias === "overrides" ? {
            param_renames: { cachedContent: "cached_content" },
            default_body_fields: { systemInstruction: { parts: [{ text: "Default." }] }, labels: { team: "a" } },
            drop_params: ["generationConfig.topK", "safetySettings"],
          } : {}),
          ...(alias === "mask" ? { param_constraints: { temperature_max: 0.5 } } : {}),
        },
      });
      keyIds[alias] = pk.id;
      const model = await seed.createModel({
        display_name: alias, provider: "openai", provider_key_id: pk.id,
        model_name: "gemini-upstream",
      });
      if (alias === "nativeonly") nativeModelId = model.id;
      if (alias === "mask" || alias === "maskstream") {
        await seed.attachGuardrailToModel(guard.id, model.id);
      }
    }
    for (const [name, targets] of [
      ["mixed-chat", ["anthropic", "undeclared"]],
      ["mixed-cache", ["undeclared", "nativeonly"]],
    ] as const) {
      await seed.createModel({
        display_name: name, routing: {
          strategy: "failover", ...(name === "mixed-chat" ? { max_fallbacks: 0 } : {}),
          targets: targets.map(model => ({ model })),
        },
      });
      await seed.createCachePolicy({ name: name + "-policy", enabled: true, applies_to: "model:" + name });
    }
    await seed.createModel({
      display_name: "ensemble",
      ensemble: { panel: [{ model: "anthropic" }, { model: "undeclared" }], judge: { model: "legacy" } },
    });
    const caller = await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: [...Object.keys(upstreams), "mixed-chat", "mixed-cache", "ensemble"],
    });
    callerId = caller.id;
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    releaseFirstEvent?.();
    await app?.exit();
    await Promise.all(Object.values(upstreams).map((u) => u.close()));
    await sls?.close();
  });

  function call(alias: string, method: string, body: unknown, signal?: AbortSignal, version = "v1beta") {
    return fetch(app!.proxyUrl + `/${version}/models/` + alias + ":" + method, {
      method: "POST", signal, headers: {
        "content-type": "application/json", ...CLIENT_CREDENTIALS,
        "x-client-tag": "antigravity",
        "user-agent": "test-agent/1", "x-goog-api-client": "gl-test/1",
      }, body: JSON.stringify(body),
    });
  }

  // Google's SDKs default to /v1. The upstream address is the provider key's
  // either way.
  test.for(["v1beta", "v1"])("preserves native parts, unknown fields and an unsigned client tool result on /%s", async (version, ctx) => {
    if (!app) return ctx.skip();
    for (const [request, expected] of [[ASK, ANSWER], [TOOL_RESULT, FINAL]] as const) {
      const res = await call("tools", "generateContent", request, undefined, version);
      expect(res.status).toBe(200);
      expect(await res.json()).toEqual(tagged(expected, "tools"));
      const sent = upstreams.tools.receivedRequests.at(-1)!;
      expect(sent.method).toBe("POST");
      expect(sent.path).toBe("/v1beta/models/gemini-upstream:generateContent");
      expect(JSON.parse(sent.body)).toEqual(request);
      expect(sent.headers["x-goog-api-key"]).toBe(CLIENT_CREDENTIALS["x-goog-api-key"]);
      expect(sent.headers.authorization).toBe(CLIENT_CREDENTIALS.authorization);
      expect(sent.headers["x-aisix-api-key"]).toBeUndefined();
      expect(sent.headers["user-agent"]).toBe("test-agent/1");
      expect(sent.headers["x-goog-api-client"]).toBe("gl-test/1");
      expect(sent.headers["x-client-tag"]).toBe("antigravity");
    }
  });

  test("relays the first multi-candidate SSE event before upstream EOF and preserves the usage trailer", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("stream", "streamGenerateContent?alt=sse", TOOL_RESULT, AbortSignal.timeout(8_000));
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toMatch(/text\/event-stream/);
    const reader = res.body!.pipeThrough(new TextDecoderStream()).getReader();
    let wire = "";
    try {
      // Keep the upstream open until a complete data event reaches the client.
      while (!/^data:[^\n]*\r?\n\r?\n/m.test(wire)) {
        const { done, value } = await reader.read();
        expect(done).toBe(false);
        wire += value;
      }
      expect(JSON.parse(wire.match(/^data:([^\n]*)/m)![1])).toEqual(tagged(STREAM[0], "stream"));
    } finally {
      releaseFirstEvent();
    }
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      wire += value;
    }
    const frames = wire.split(/\r?\n/).filter((l) => l.startsWith("data:"))
      .map((line) => JSON.parse(line.slice(5)));
    expect(frames).toEqual(tagged(STREAM, "stream"));
    const [sent] = upstreams.stream.receivedRequests;
    expect(sent.headers["x-goog-api-key"]).toBe(UPSTREAM_KEY);
    expect(sent.headers.authorization).toBeUndefined();
    expect(sent.headers["x-aisix-api-key"]).toBeUndefined();
    expect(sent.path).toBe("/v1beta/models/gemini-upstream:streamGenerateContent?alt=sse");
    expect(JSON.parse(sent.body)).toEqual(TOOL_RESULT);
  });

  test.for(["", "?alt=json", "?alt=json&alt=sse"])("requires SSE for streaming requests with %s", async (query, ctx) => {
    if (!app) return ctx.skip();
    const before = upstreams.stream.receivedRequests.length;
    const res = await call("stream", "streamGenerateContent" + query, ASK);
    expect(res.status).toBe(400);
    expect(await res.json()).toMatchObject({
      error: { status: "INVALID_ARGUMENT", message: expect.stringContaining("alt=sse") },
    });
    expect(upstreams.stream.receivedRequests).toHaveLength(before);
  });

  for (const [name, model, action, body, reason] of [
    ["stream query", "native%6fnly", "streamGenerateContent?alt=json", ASK, "streamGenerateContent requires alt=sse"],
    ["model encoding", "%FF", "generateContent", ASK, "invalid UTF-8 model name"],
    ["generate translation", "nativeonly", "generateContent", { ...ASK, generationConfig: [] }, "expected generationConfig object"],
    ["stream translation", "nativeonly", "streamGenerateContent?alt=sse", { ...ASK, generationConfig: [] }, "expected generationConfig object"],
  ] as const) {
    test(`Gemini pre-dispatch ${name} rejection files an attributable zero-token usage event`, async (ctx) => {
      if (!app || !sls) return ctx.skip();
      const before = upstreams.nativeonly.receivedRequests.length;
      const res = await call(model, action, body);
      expect(res.status).toBe(400);
      const failure = await res.json();
      expect(failure).toMatchObject({
        error: { code: 400, status: "INVALID_ARGUMENT", message: expect.stringContaining(reason) },
      });
      expect(upstreams.nativeonly.receivedRequests).toHaveLength(before);

      const requestId = res.headers.get("x-aisix-request-id");
      expect(requestId).toBeTruthy();
      const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("request_id") === requestId, name);
      expect(row.get("api_key_id")).toBe(callerId);
      expect(row.get("inbound_protocol")).toBe("gemini");
      expect(row.get("operation")).toBe("chat");
      expect(row.get("status_code")).toBe("400");
      expect(row.get("error_class")).toBe("invalid_request_error");
      expect(row.get("error_message")).toContain(reason);
      expect(row.get("prompt_tokens")).toBe("0");
      expect(row.get("completion_tokens")).toBe("0");
      expect(row.get("provider_key_id")).toBeUndefined();
      expect(row.get("prompt")).toBeUndefined();
      const full = await waitForSlsLog(sls, FULL_LOGSTORE, (l) => l.get("request_id") === requestId, name);
      expect(JSON.parse(full.get("prompt") ?? "null")).toEqual(body);
      expect(JSON.parse(full.get("response") ?? "null")).toEqual(failure);
      if (name === "model encoding") {
        expect(row.get("requested_model")).toBeUndefined();
        expect(row.get("model_id")).toBeUndefined();
      } else {
        expect(row.get("requested_model")).toBe("nativeonly");
        expect(row.get("model_id")).toBe(nativeModelId);
      }
    });
  }

  test("Gemini parser and authentication rejections stay outside usage, and a valid SSE request records usage", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const path = `${app.proxyUrl}/v1beta/models/nativeonly:generateContent`;
    const ids = new Set<string | null>();
    for (const [status, headers, body] of [
      [400, CLIENT_CREDENTIALS, "{"],
      [401, {}, JSON.stringify({ ...ASK, generationConfig: [] })],
    ] as const) {
      const res = await fetch(path, {
        method: "POST", headers: { ...headers, "content-type": "application/json" }, body,
      });
      expect(res.status).toBe(status);
      await res.text();
      const id = res.headers.get("x-aisix-request-id");
      expect(id).toBeTruthy();
      ids.add(id);
    }
    const good = await call("maskstream", "streamGenerateContent?alt=sse", ASK);
    expect(good.status).toBe(200);
    expect(good.headers.get("content-type")).toContain("text/event-stream");
    expect(await good.text()).toContain("candidates");
    const goodId = good.headers.get("x-aisix-request-id");
    expect(goodId).toBeTruthy();
    const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("request_id") === goodId, "valid Gemini stream");
    expect(row.get("status_code")).toBe("200");
    expect(row.get("prompt_tokens")).toBe("12");
    expect(slsLogsFor(sls, LOGSTORE).filter((l) => ids.has(l.get("request_id") ?? null))).toHaveLength(0);
  });

  test.for(["legacy", "undeclared"])("a %s key uses chat without a native declaration", async (alias, ctx) => {
    if (!app) return ctx.skip();
    const res = await call(alias, "generateContent", ASK);
    expect(res.status).toBe(200);
    const answer = await res.json();
    expect(JSON.stringify(answer.candidates)).toContain("mock reply");
    const [sent] = upstreams[alias].receivedRequests;
    expect(sent.path).toBe("/v1beta/openai/chat/completions");
    expect(sent.headers.authorization).toBe(alias === "legacy" ? CLIENT_CREDENTIALS.authorization : "Bearer " + UPSTREAM_KEY);
    expect(sent.headers["x-goog-api-key"]).toBe(alias === "legacy" ? CLIENT_CREDENTIALS["x-goog-api-key"] : undefined);
    expect(sent.headers["x-aisix-api-key"]).toBeUndefined();
  });

  test("applies input and output masks to native text and tool arguments", async (ctx) => {
    if (!app) return ctx.skip();
    const ask = { contents: [{ parts: [{ text: "Write to owner@example.com" }] }], generationConfig: { temperature: 1 } };
    const res = await call("mask", "generateContent", ask);
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.candidates[0].content.parts).toEqual([
      { text: "[EMAIL_REDACTED]" },
      { functionCall: { name: "notify", args: { to: "[EMAIL_REDACTED]" } },
        thoughtSignature: taggedThoughtSignature("c2lnbmF0dXJl", keyIds.mask) },
    ]);
    const sent = JSON.parse(upstreams.mask.receivedRequests[0].body);
    expect(sent.contents[0].parts[0].text).toBe("Write to [EMAIL_REDACTED]");
    expect(sent.generationConfig.temperature).toBe(0.5);
  });

  test("a native-only key works without a Chat bridge", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("nativeonly", "generateContent", ASK);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual(tagged(ANSWER, "nativeonly"));
  });

  test.for(["nativeonly", "undeclared", "azure"])("%s preserves named function choices on its wire", async (alias, ctx) => {
    if (!app) return ctx.skip();
    const names = ["weather", "forecast"];
    const functions = [...names, "lookup"].map(name => ({ name }));
    const request = {
      contents: ASK.contents, tools: [{ functionDeclarations: functions }, { googleSearch: {} }],
      toolConfig: { functionCallingConfig: { mode: "ANY", allowedFunctionNames: names } },
    };
    const res = await call(alias, "generateContent", request);
    expect(res.status).toBe(200);
    await res.json();
    const sent = JSON.parse(upstreams[alias].receivedRequests.at(-1)!.body);
    if (alias === "nativeonly") {
      expect(sent).toEqual(request);
    } else {
      expect(sent.tools).toEqual(functions.map(f => ({ type: "function", function: f })));
      expect(sent.tool_choice).toEqual({
        type: "allowed_tools", allowed_tools: { mode: "required", tools: names.map(name => ({ type: "function", function: { name } })) },
      });
      expect(sent).not.toHaveProperty("web_search_options");
    }
  });

  test("a Gemini request selects only compatible targets in its routing plan", async (ctx) => {
    if (!app) return ctx.skip();
    const body = { contents: [{ parts: [{ text: "hello" }] }] };
    for (const name of ["anthropic", "ensemble"]) {
      const res = await call(name, "generateContent", body);
      expect(res.status).toBe(400);
      expect(await res.json()).toMatchObject({ error: { code: 400, status: "INVALID_ARGUMENT" } });
    }
    const before = upstreams.undeclared.receivedRequests.length;
    const fallback = await call("mixed-chat", "generateContent", ASK);
    expect(fallback.status).toBe(200);
    expect(JSON.stringify((await fallback.json()).candidates)).toContain("mock reply");
    expect(upstreams.undeclared.receivedRequests).toHaveLength(before + 1);
    expect(upstreams.anthropic.receivedRequests).toHaveLength(0);
  });

  test.for(["mixed-cache", "mixed-chat"])("the %s Gemini plan skips a warm Chat cache", async (alias, ctx) => {
    if (!app) return ctx.skip();
    const text = "Which wire is cached?";
    for (const expected of ["miss", "hit"]) {
      const res = await fetch(app.proxyUrl + "/v1/chat/completions", {
        method: "POST", headers: { "content-type": "application/json", ...CLIENT_CREDENTIALS },
        body: JSON.stringify({ model: alias, stream: false, messages: [{ role: "user", content: text }] }),
      });
      expect(res.status).toBe(200);
      expect(res.headers.get("x-aisix-cache")).toBe(expected);
      await res.json();
    }
    const before = upstreams.undeclared.receivedRequests.length;
    for (let i = 0; i < 2; i++) {
      const res = await call(alias, "generateContent", { contents: [{ parts: [{ text }] }] });
      expect(res.status).toBe(200);
      expect(res.headers.get("x-aisix-cache")).toBeNull();
      expect(JSON.stringify((await res.json()).candidates)).toContain("mock reply");
    }
    expect(upstreams.undeclared.receivedRequests).toHaveLength(before + 2);
  });

  test("masks a later stream candidate across frames and masks its tool arguments", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("maskstream", "streamGenerateContent?alt=sse", ASK);
    expect(res.status).toBe(200);
    const frames = (await res.text()).split(/\r?\n/).filter((line) => line.startsWith("data:"))
      .map((line) => JSON.parse(line.slice(5)));
    expect(frames).toHaveLength(2);
    const parts = frames.flatMap(f => f.candidates[0].content.parts);
    expect(parts.map(p => p.text ?? "").join("")).toBe("[EMAIL_REDACTED]");
    expect(parts.at(-1).functionCall.args.to).toBe("[EMAIL_REDACTED]");
    expect(frames.map(f => f.candidates[0].index)).toEqual([1, 1]);
  });

  test("returns Google's in-band error after the first native event", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("streamerror", "streamGenerateContent?alt=sse", ASK);
    expect(res.status).toBe(200);
    const frames = (await res.text()).split(/\r?\n/).filter((line) => line.startsWith("data:"))
      .map((line) => JSON.parse(line.slice(5)));
    expect(frames).toEqual([tagged(UNFINISHED, "streamerror"), GOOGLE_ERROR]);
  });

  test("applies request overrides to a field under either of its names", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("overrides", "generateContent", {
      contents: ASK.contents, system_instruction: { parts: [{ text: "Mine." }] },
      generation_config: { top_k: 3, topP: 0.5 }, safety_settings: [], cachedContent: "cachedContents/a",
    });
    expect(res.status).toBe(200);
    expect(JSON.parse(upstreams.overrides.receivedRequests.at(-1)!.body)).toEqual({
      contents: ASK.contents, system_instruction: { parts: [{ text: "Mine." }] },
      generation_config: { topP: 0.5 }, cached_content: "cachedContents/a", labels: { team: "a" },
    });
  });

  test("records gemini as the upstream protocol of a native request", async (ctx) => {
    if (!app) return ctx.skip();
    const before = await scrapeMetrics(app.metricsUrl);
    await (await call("nativeonly", "generateContent", ASK)).json();
    await expect.poll(async () => metricDelta(before, await scrapeMetrics(app!.metricsUrl), "aisix_llm_requests_total", {
      model: "nativeonly", inbound_protocol: "gemini", upstream_protocol: "gemini",
    }), { timeout: 5_000 }).toBe(1);
  });

  test("reads the error Google's OpenAI-compatible API wraps in an array", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await fetch(app.proxyUrl + "/v1/chat/completions", {
      method: "POST", headers: { "content-type": "application/json", authorization: "Bearer " + CALLER },
      body: JSON.stringify({ model: "compaterror", messages: [{ role: "user", content: "hi" }] }),
    });
    expect(res.status).toBe(404);
    expect((await res.json()).error.message).toBe("models/x is not found.");
  });

  test("reads the request shapes Google also accepts for a Chat upstream", async (ctx) => {
    if (!app) return ctx.skip();
    const sentFor = async (body: object) => {
      const res = await call("undeclared", "generateContent", body);
      expect(res.status, await res.text()).toBe(200);
      return JSON.parse(upstreams.undeclared.receivedRequests.at(-1)!.body);
    };
    const lone = await sentFor({
      systemInstruction: { parts: { text: "Be brief." } }, contents: { role: "user", parts: { text: "Hi" } },
      tools: [{ functionDeclarations: [{ name: "f" }] }], toolConfig: { functionCallingConfig: { mode: "any" } },
      generationConfig: { maxOutputTokens: 256.0 }, serviceTier: "FLEX",
    });
    expect(lone.messages).toEqual([{ role: "system", content: "Be brief." }, { role: "user", content: "Hi" }]);
    expect(lone).toMatchObject({ tool_choice: "required", service_tier: "flex" });

    // Google's own tools have no Chat counterpart, and a choice needs a tool.
    const search = await sentFor({
      contents: ASK.contents, tools: [{ googleSearch: {} }], toolConfig: { functionCallingConfig: { mode: "AUTO" } },
      serviceTier: "standard",
    });
    expect(search).not.toHaveProperty("tools");
    expect(search).not.toHaveProperty("tool_choice");
    expect(search.service_tier).toBe("default");
    expect(await sentFor({ contents: ASK.contents, serviceTier: "unspecified" })).not.toHaveProperty("service_tier");

    const thought = await sentFor({ contents: [
      ...ASK.contents, { role: "model", parts: [{ text: "Considering.", thought: true }] }, ...ASK.contents,
    ] });
    expect(thought.messages[1]).toMatchObject({ role: "assistant", content: "" });
  });

  test("converts a response schema's nested parts for a Chat upstream", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("undeclared", "generateContent", { contents: ASK.contents, generationConfig: {
      responseMimeType: "application/json", responseSchema: {
        type: "OBJECT", propertyOrdering: ["reason", "score"],
        properties: { score: { ref: "#/defs/Score" }, reason: { type: "STRING" } },
        additionalProperties: { type: "INTEGER" }, defs: { Score: { type: "NUMBER" } },
      },
    } });
    expect(res.status).toBe(200);
    const { schema } = JSON.parse(upstreams.undeclared.receivedRequests.at(-1)!.body).response_format.json_schema;
    expect(schema).toEqual({
      type: "object", properties: { reason: { type: "string" }, score: { $ref: "#/$defs/Score" } },
      additionalProperties: { type: "integer" }, $defs: { Score: { type: "number" } },
    });
    expect(Object.keys(schema.properties)).toEqual(["reason", "score"]);
  });

  test("keeps the Google service error's HTTP status consistent with its JSON body", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("busy", "generateContent", ASK);
    expect(res.status).toBe(503);
    expect(await res.json()).toEqual({
      error: { code: 503, status: "UNAVAILABLE", message: "Try later", details: [] },
    });
  });

  test.for(["generateContent", "streamGenerateContent?alt=sse"])(
    "%s preserves the upstream Google error and its details", async (method, ctx) => {
      if (!app) return ctx.skip();
      const res = await call("error", method, ASK);
      expect(res.status).toBe(400);
      expect(await res.json()).toEqual(GOOGLE_ERROR);
    },
  );
});
