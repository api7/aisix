import { createHash } from "node:crypto";
import { createServer, type IncomingHttpHeaders, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  scrapeMetrics,
  metricDelta,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MetricSample,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: token counting on its three ingresses — Anthropic's
// `/v1/messages/count_tokens`, OpenAI's `/v1/responses/input_tokens` and
// Gemini's `:countTokens` — for a target of every kind. A vendor with a
// token-counting API is asked for the count; any other target is counted by
// the gateway, without an upstream call. An upstream's failure is the
// answer, never an estimate.
//
// One mock plays every vendor. The provider keys carry the vendors' real
// host names, since the host is what decides who counts, and
// `resolve_addresses` points those names at the mock. Each vendor answers a
// number of its own, so a body tells which one counted.

const CALLER = "sk-token-counting-e2e";
const EXHAUSTED = "sk-token-counting-e2e-exhausted";
const FRESH = "sk-token-counting-e2e-fresh";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const LOGSTORE = "token-counting";
const REFUSED_TEXT = "fail-the-count";
/** Makes the mock answer 429, on a count or on a real request. */
const THROTTLED_TEXT = "throttle-this";
/** Makes the mock take a second over its answer. */
const SLOW_TEXT = "slow-to-count";
const PIXEL = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "base64");
const BLOCKED_WORD = "countsentinel";

const COUNTS = { openai: 101, mistral: 102, gemini: 103, anthropic: 104, deepseek: 105, bedrock: 106, vertexClaude: 107 };
const VERTEX_PROJECT = "proj-count";

interface Received {
  host: string;
  path: string;
  headers: IncomingHttpHeaders;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  body: any;
}

/** Overrides written for generation: a count takes none of these fields. */
const GENERATION_OVERRIDES = { default_body_fields: { service_tier: "flex", max_tokens: 4096 } };

const TOOL_PARAMS = { type: "object", properties: { city: { type: "string" } } };
const TEXT = "How many tokens is this request?";

/** The same prompt — a system text, one user turn, one tool — on each ingress. */
const REQUESTS = {
  messages: (model: string, text = TEXT) => ({
    path: "/v1/messages/count_tokens",
    body: {
      model,
      system: "Be brief.",
      messages: [{ role: "user", content: text }],
      tools: [{ name: "weather", description: "Weather", input_schema: TOOL_PARAMS }],
    } as Record<string, unknown>,
  }),
  responses: (model: string, text = TEXT) => ({
    path: "/v1/responses/input_tokens",
    body: {
      model,
      instructions: "Be brief.",
      input: [{ role: "user", content: text }],
      tools: [{ type: "function", name: "weather", description: "Weather", parameters: TOOL_PARAMS }],
    } as Record<string, unknown>,
  }),
  gemini: (model: string, text = TEXT) => ({
    path: `/v1beta/models/${model}:countTokens`,
    body: {
      contents: [{ role: "user", parts: [{ text }] }],
      systemInstruction: { parts: [{ text: "Be brief." }] },
      tools: [{ functionDeclarations: [{ name: "weather", description: "Weather", parameters: TOOL_PARAMS }] }],
    } as Record<string, unknown>,
  }),
};
type Ingress = keyof typeof REQUESTS;
const INGRESSES = Object.keys(REQUESTS) as Ingress[];

/** The success body each ingress answers a count of `n` with. */
const ANSWER: Record<Ingress, (n: number) => object> = {
  messages: (n) => ({ input_tokens: n }),
  responses: (n) => ({ object: "response.input_tokens", input_tokens: n }),
  gemini: (n) => ({ totalTokens: n }),
};
const PROTOCOL: Record<Ingress, string> = { messages: "anthropic", responses: "openai", gemini: "gemini" };
const ENDPOINT: Record<Ingress, string> = {
  messages: "/v1/messages/count_tokens",
  responses: "/v1/responses/input_tokens",
  gemini: "/v1beta/models/:model:countTokens",
};

describe("token counting on three ingresses", () => {
  let app: SpawnedApp | undefined;
  let mock: Server | undefined;
  let sls: MockSls | undefined;
  const received: Received[] = [];
  const keyIds: Record<string, string> = {};
  let port = 0;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    mock = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", async () => {
        const path = decodeURIComponent((req.url ?? "/").split("?")[0]);
        const host = (req.headers.host ?? "").replace(/:\d+$/, "");
        const raw = Buffer.concat(chunks).toString("utf8");
        const body = raw ? JSON.parse(raw) : undefined;
        received.push({ host, path, headers: req.headers, body });
        if (raw.includes(SLOW_TEXT) || path.includes("slow")) await new Promise((r) => setTimeout(r, 1000));
        if (path.endsWith("pixel.png")) {
          res.writeHead(200, { "content-type": "image/png" });
          return res.end(PIXEL);
        }
        const json = (status: number, value: unknown, headers: Record<string, string> = {}) => {
          res.writeHead(status, { "content-type": "application/json", ...headers });
          res.end(JSON.stringify(value));
        };
        if (raw.includes(REFUSED_TEXT)) {
          const message = "the vendor refuses to count this";
          return json(400, {
            error: path.endsWith(":countTokens")
              ? { code: 400, status: "INVALID_ARGUMENT", message }
              : { message, type: "invalid_request_error" },
          });
        }
        if (raw.includes(THROTTLED_TEXT)) {
          return json(429, { type: "error", error: { message: "slow down", type: "rate_limit_error", status: "RESOURCE_EXHAUSTED" } });
        }
        if (path === "/v1/responses/input_tokens") {
          return json(200, {
            object: "response.input_tokens",
            input_tokens: host === "api.mistral.ai" ? COUNTS.mistral : COUNTS.openai,
          });
        }
        if (path.endsWith(":countTokens")) {
          return json(200, { totalTokens: COUNTS.gemini, promptTokensDetails: [{ modality: "TEXT", tokenCount: COUNTS.gemini }] });
        }
        if (path === "/anthropic/v1/messages/count_tokens") return json(200, { input_tokens: COUNTS.deepseek });
        if (path === "/v1/messages/count_tokens") return json(200, { input_tokens: COUNTS.anthropic });
        if (path.endsWith("count-tokens:rawPredict")) return json(200, { input_tokens: COUNTS.vertexClaude });
        if (path.startsWith("/inference-profiles/")) {
          return json(200, { models: [{ modelArn: "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-lite-v1:0" }] });
        }
        if (path.endsWith("/count-tokens")) {
          return path.includes("llama")
            ? json(400, { message: "The provided model doesn't support counting tokens." }, { "x-amzn-errortype": "ValidationException" })
            : json(200, { inputTokens: COUNTS.bedrock });
        }
        if (path === "/v1/messages") {
          return json(200, {
            id: "msg_1", type: "message", role: "assistant", model: body?.model,
            content: [{ type: "text", text: "ok" }], stop_reason: "end_turn", usage: { input_tokens: 1, output_tokens: 1 },
          });
        }
        if (path.endsWith("/chat/completions")) {
          return json(200, {
            id: "chatcmpl-1", object: "chat.completion", created: 1, model: body?.model,
            choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
            usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
          });
        }
        return json(404, { error: { message: `no route ${host}${path}` } });
      });
    });
    mock.keepAliveTimeout = 120_000;
    mock.headersTimeout = 125_000;
    await new Promise<void>((resolve) => mock!.listen(0, "127.0.0.1", resolve));
    const addr = mock.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    port = addr.port;
    const own = `http://127.0.0.1:${port}`;

    sls = await startMockSls();
    app = await spawnApp({
      extra: { outbound: { ssrf_protection: { allowed_hosts: [`localhost:${port}`] } } },
      extraEnv: { SLS_CRED_COUNT_AK_ID: "mock-ak-id", SLS_CRED_COUNT_AK_SECRET: "mock-ak-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "token-counting-sls", enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "token-counting", logstore: LOGSTORE, credential_ref: "count", content_mode: "metadata_only",
    });

    const model = async (
      name: string, provider: string, upstream: string, key: Record<string, unknown>, extra: object = {},
    ) => {
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`, provider, api_key: `key-of-${name}`, ...key,
      });
      keyIds[name] = pk.id;
      await seed.createModel({ display_name: name, provider, model_name: upstream, provider_key_id: pk.id, ...extra });
    };
    const vendor = (host: string, path = "") => ({
      adapter: "openai",
      api_base: `http://${host}:${port}${path}`,
      resolve_addresses: ["127.0.0.1"],
    });
    const aws = {
      adapter: "bedrock", api_base: own,
      api_key: JSON.stringify({ access_key_id: "AKIAMOCK", secret_access_key: "mock", region: "us-east-1" }),
    };
    const vertex = {
      adapter: "vertex", api_base: own,
      api_key: JSON.stringify({ access_token: "ya29.count", project: VERTEX_PROJECT, region: "us-central1" }),
    };
    await model("tc-openai", "openai", "gpt-4o-mini", {
      ...vendor("api.openai.com", "/v1"),
      request: GENERATION_OVERRIDES,
    });
    await model("tc-openai-eu", "byo", "gpt-4o-mini", vendor("eu.api.openai.com", "/v1"));
    await model("tc-mistral", "mistral", "mistral-small-latest", vendor("api.mistral.ai", "/v1"));
    await model("tc-studio", "google", "models/gemini-3.5-flash", {
      ...vendor("generativelanguage.googleapis.com", "/v1beta/openai"),
      request: GENERATION_OVERRIDES,
    });
    await model("tc-studio-alpha", "google", "gemini-3.5-flash", {
      ...vendor("generativelanguage.googleapis.com", "/v1beta/openai"),
      apis: { gemini: { base: `http://generativelanguage.googleapis.com:${port}/v1alpha` } },
    });
    // An empty entry declares the surface and leaves its address to `api_base`.
    await model("tc-studio-empty", "google", "gemini-3.5-flash", {
      ...vendor("generativelanguage.googleapis.com", "/v1beta/openai/chat/completions"), apis: { gemini: {} },
    });
    await model("tc-gemini-only", "google", "gemini-3.5-flash", {
      ...vendor("generativelanguage.googleapis.com", "/v1beta/openai"),
      apis: { chat_completions: { enabled: false }, gemini: {} },
      request: { default_body_fields: { labels: { team: "a" } }, drop_params: ["tools"] },
    });
    await model("tc-gemini-custom", "google", "gemini-3.5-flash", {
      adapter: "openai", api_base: `${own}/custom/v1`, apis: { gemini: { base: `${own}/custom/v1beta` } },
    });
    await model("tc-vertex", "google-vertex", "gemini-2.5-pro", vertex);
    await model("tc-vertex-claude", "google-vertex", "claude-sonnet-4-5@20250929", vertex);
    await model("tc-vertex-llama", "google-vertex", "meta/llama-4-maverick-17b-128e-instruct-maas", vertex);
    await model("tc-claude", "anthropic", "claude-haiku-4-5", { adapter: "anthropic", api_base: own });
    await model("tc-claude-deadline", "anthropic", "claude-haiku-4-5", { adapter: "anthropic", api_base: own }, { timeout: 1500 });
    await model("tc-claude-overrides", "anthropic", "claude-haiku-4-5", {
      adapter: "anthropic", api_base: own, request: GENERATION_OVERRIDES,
    });
    await model("tc-deepseek", "deepseek", "deepseek-chat", {
      ...vendor("api.deepseek.com", "/v1"),
      request: GENERATION_OVERRIDES,
    });
    const forwarding = {
      request: { forward_client_headers: ["authorization"], default_headers: { authorization: "Bearer static-operator-value" } },
    };
    await model("tc-studio-forwarding", "google", "gemini-3.5-flash", {
      ...vendor("generativelanguage.googleapis.com", "/v1beta/openai"), ...forwarding,
    });
    await model("tc-deepseek-forwarding", "deepseek", "deepseek-chat", { ...vendor("api.deepseek.com", "/v1"), ...forwarding });
    // A credential forwarded in another slot than generation's, sent in place of the key's.
    await model("tc-deepseek-forwarding-slot", "deepseek", "deepseek-chat", {
      ...vendor("api.deepseek.com", "/v1"), request: { forward_client_headers: ["x-api-key"] },
    });
    await model("tc-declared-messages", "byo", "m", {
      adapter: "openai", api_base: `${own}/v1`, apis: { messages: { base: own } }, ...forwarding,
    });
    await model("tc-nova", "amazon-bedrock", "us.amazon.nova-lite-v1:0", aws);
    await model("tc-bedrock-claude", "amazon-bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v1:0", {
      ...aws,
      request: { default_body_fields: { anthropic_beta: ["context-1m-2025-08-07", "advanced-tool-use-2025-11-20", "files-api-2025-04-14"] } },
    });
    await model("tc-nova-profile", "amazon-bedrock", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/nova1", aws);
    await model("tc-llama", "amazon-bedrock", "us.meta.llama3-3-70b-instruct-v1:0", aws);
    await model("tc-local", "openai", "Qwen/Qwen3-32B", { adapter: "openai", api_base: `${own}/local/v1` });
    await model("tc-byo", "byo", "my-model", { adapter: "openai", api_base: `${own}/local/v1` });
    await model("tc-azure", "azure", "gpt-4o", { adapter: "azure-openai", api_base: own });
    // Named like the vendor's host, but not it.
    await model("tc-lookalike", "byo", "my-model", vendor("api.openai.com.example.test", "/v1"));

    const group = (name: string, strategy: string, targets: string[], extra: object = {}) =>
      seed.createModel({ display_name: name, routing: { strategy, targets: targets.map((m) => ({ model: m })) }, ...extra });
    await group("tc-first-local", "failover", ["tc-local", "tc-claude"]);
    await group("tc-refused-first", "failover", ["tc-llama", "tc-openai"]);
    const cooldown = { cooldown: { enabled: true, default_seconds: 300 } };
    await model("tc-cool-openai", "openai", "gpt-4o-mini", vendor("api.openai.com", "/v1"), cooldown);
    await model("tc-cool-claude", "anthropic", "claude-haiku-4-5", { adapter: "anthropic", api_base: own }, cooldown);
    await group("tc-cool-openai-group", "failover", ["tc-cool-openai", "tc-local"]);
    await group("tc-cool-claude-group", "failover", ["tc-cool-claude", "tc-local"]);
    await group("tc-rotation", "round_robin", ["tc-local", "tc-byo"]);
    await seed.createModel({
      display_name: "tc-ensemble", ensemble: { panel: [{ model: "tc-local" }], judge: { model: "tc-byo" } },
    });
    await group("tc-limited", "failover", ["tc-openai"], { rate_limit: { rpm: 1 } });

    await seed.createGuardrail({
      name: "tc-guard", enabled: true, hook_point: "input", kind: "keyword", fail_open: true,
      patterns: [{ kind: "literal", value: BLOCKED_WORD }],
    });

    for (const [key, limit] of [[EXHAUSTED, { rpm: 1 }], [FRESH, { rpm: 1, tpm: 1000, concurrency: 1 }]] as const) {
      await seed.createApiKey({ key_hash: sha256(key), allowed_models: ["*"], rate_limit: limit });
    }
    await seed.createApiKey({ key_hash: sha256(CALLER), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((resolve) => (mock ? mock.close(() => resolve()) : resolve()));
    await sls?.close();
  });

  async function post(path: string, body: unknown, key = CALLER, headers: Record<string, string> = {}) {
    const before = received.length;
    const res = await fetch(app!.proxyUrl + path, {
      method: "POST",
      headers: { ...(key ? { authorization: `Bearer ${key}` } : {}), "content-type": "application/json", "anthropic-version": "2023-06-01", ...headers },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    return {
      status: res.status,
      text,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      json: JSON.parse(text) as any,
      requestId: res.headers.get("x-aisix-request-id") ?? "",
      sent: received.slice(before),
    };
  }
  const count = (ingress: Ingress, model: string, text?: string, key?: string) => {
    const { path, body } = REQUESTS[ingress](model, text);
    return post(path, body, key);
  };
  const chat = (model: string, key: string) =>
    post("/v1/chat/completions", { model, messages: [{ role: "user", content: "hi" }] }, key);

  // Who counts, and the exact path and top-level fields that vendor gets.
  const VENDORS: Array<{
    model: string;
    count: number;
    host: string;
    path: string;
    ingresses?: Ingress[];
    fields: string[];
  }> = [
    { model: "tc-openai", count: COUNTS.openai, host: "api.openai.com", path: "/v1/responses/input_tokens", fields: ["input", "model", "tools"] },
    { model: "tc-openai-eu", count: COUNTS.openai, host: "eu.api.openai.com", path: "/v1/responses/input_tokens", fields: ["input", "model", "tools"] },
    { model: "tc-mistral", count: COUNTS.mistral, host: "api.mistral.ai", path: "/v1/responses/input_tokens", fields: ["input", "model", "tools"] },
    { model: "tc-studio", count: COUNTS.gemini, host: "generativelanguage.googleapis.com", path: "/v1beta/models/gemini-3.5-flash:countTokens", fields: ["generateContentRequest"] },
    { model: "tc-vertex", count: COUNTS.gemini, host: "127.0.0.1", path: `/v1/projects/${VERTEX_PROJECT}/locations/us-central1/publishers/google/models/gemini-2.5-pro:countTokens`, fields: ["contents", "systemInstruction", "tools"] },
    { model: "tc-claude", count: COUNTS.anthropic, host: "127.0.0.1", path: "/v1/messages/count_tokens", ingresses: ["messages", "responses"], fields: ["messages", "model", "system", "tools"] },
    { model: "tc-claude-overrides", count: COUNTS.anthropic, host: "127.0.0.1", path: "/v1/messages/count_tokens", ingresses: ["responses"], fields: ["messages", "model", "system", "tools"] },
    { model: "tc-studio-alpha", count: COUNTS.gemini, host: "generativelanguage.googleapis.com", path: "/v1alpha/models/gemini-3.5-flash:countTokens", fields: ["generateContentRequest"] },
    { model: "tc-studio-empty", count: COUNTS.gemini, host: "generativelanguage.googleapis.com", path: "/v1beta/models/gemini-3.5-flash:countTokens", fields: ["generateContentRequest"] },
    { model: "tc-deepseek", count: COUNTS.deepseek, host: "api.deepseek.com", path: "/anthropic/v1/messages/count_tokens", fields: ["messages", "model", "system", "tools"] },
    { model: "tc-vertex-claude", count: COUNTS.vertexClaude, host: "127.0.0.1", path: `/v1/projects/${VERTEX_PROJECT}/locations/us-central1/publishers/anthropic/models/count-tokens:rawPredict`, ingresses: ["messages", "responses"], fields: ["messages", "model", "system", "tools"] },
    { model: "tc-nova", count: COUNTS.bedrock, host: "127.0.0.1", path: "/model/amazon.nova-lite-v1:0/count-tokens", ingresses: ["messages", "responses"], fields: ["input"] },
  ];
  for (const v of VENDORS) {
    for (const ingress of v.ingresses ?? INGRESSES) {
      test(`${v.model} is counted by its vendor from ${ingress}`, async (ctx) => {
        if (!app) return ctx.skip();
        const r = await count(ingress, v.model);
        expect(r.status, r.text).toBe(200);
        // Gemini's own body reaches a Gemini caller whole.
        if (ingress === "gemini" && v.count === COUNTS.gemini) {
          expect(r.json.promptTokensDetails).toEqual([{ modality: "TEXT", tokenCount: COUNTS.gemini }]);
          expect(r.json.totalTokens).toBe(v.count);
        } else {
          expect(r.json).toEqual(ANSWER[ingress](v.count));
        }
        expect(r.sent).toHaveLength(1);
        const [sent] = r.sent;
        expect(sent.host).toBe(v.host);
        expect(sent.path).toBe(v.path);
        const fields = Object.keys(sent.body).filter(
          // Optional on the wire; `instructions` stays a field only when the caller sent it as one.
          (f) => !["tool_choice", "parallel_tool_calls", "instructions"].includes(f),
        );
        expect(fields.sort()).toEqual(v.fields);
        // The whole prompt got there: system text, user text and tool.
        const wire = JSON.stringify(sent.body);
        for (const part of ["Be brief.", TEXT, "weather"]) expect(wire).toContain(part);
      });
    }
  }

  for (const ingress of INGRESSES) {
    for (const model of ["tc-local", "tc-byo", "tc-azure", "tc-lookalike"]) {
      test(`${model} is counted by the gateway from ${ingress}`, async (ctx) => {
        if (!app) return ctx.skip();
        const r = await count(ingress, model);
        expect(r.status, r.text).toBe(200);
        const [value] = Object.values(r.json).filter((x) => typeof x === "number") as number[];
        expect(r.json).toEqual(ANSWER[ingress](value));
        expect(value).toBeGreaterThan(20);
        expect(value).toBeLessThan(120);
        expect(r.sent).toEqual([]);
      });
    }
  }

  test("Converse counts carry the messages, system prompt and tools the model would be sent", async (ctx) => {
    if (!app) return ctx.skip();
    const r = await count("messages", "tc-nova");
    const { converse } = r.sent[0].body.input;
    expect(converse.system).toEqual([{ text: "Be brief." }]);
    expect(converse.messages).toEqual([{ role: "user", content: [{ text: TEXT }] }]);
    expect(converse.toolConfig.tools[0].toolSpec.name).toBe("weather");
  });

  test("Claude on Bedrock is counted with the betas Bedrock takes, under its names", async (ctx) => {
    if (!app) return ctx.skip();
    const r = await count("responses", "tc-bedrock-claude");
    expect(r.json, r.text).toEqual(ANSWER.responses(COUNTS.bedrock));
    const invoke = JSON.parse(Buffer.from(r.sent[0].body.input.invokeModel.body, "base64").toString("utf8"));
    expect(invoke.anthropic_beta).toEqual(["context-1m-2025-08-07", "tool-search-tool-2025-10-19"]);
  });

  test("an application inference profile over a non-Claude model is counted as the model it routes to", async (ctx) => {
    if (!app) return ctx.skip();
    const r = await count("messages", "tc-nova-profile");
    expect(r.json, r.text).toEqual({ input_tokens: COUNTS.bedrock });
    expect(r.sent.at(-1)!.path).toBe("/model/amazon.nova-lite-v1:0/count-tokens");
    expect(r.sent.at(-1)!.body.input).toHaveProperty("converse");
  });

  test("a Vertex model of another publisher is counted by the gateway", async (ctx) => {
    if (!app) return ctx.skip();
    for (const ingress of ["messages", "responses"] as const) {
      const r = await count(ingress, "tc-vertex-llama");
      expect(r.status, r.text).toBe(200);
      expect(r.sent).toEqual([]);
    }
  });

  test("a key with a Gemini base of its own is counted there only for a Gemini request", async (ctx) => {
    if (!app) return ctx.skip();
    const native = await count("gemini", "tc-gemini-custom");
    expect(native.status, native.text).toBe(200);
    expect(native.sent.map((s) => s.path)).toEqual(["/custom/v1beta/models/gemini-3.5-flash:countTokens"]);
    for (const ingress of ["messages", "responses"] as const) {
      const r = await count(ingress, "tc-gemini-custom");
      expect(r.status, r.text).toBe(200);
      expect(r.sent).toEqual([]);
    }
  });

  test("both countTokens shapes reach each Gemini API in the shape it takes", async (ctx) => {
    if (!app) return ctx.skip();
    const flat = { ...REQUESTS.gemini("x").body, toolConfig: { functionCallingConfig: { mode: "AUTO" } } };
    const wrapped = { generateContentRequest: { model: "models/ignored", ...flat } };
    for (const body of [flat, wrapped]) {
      const studio = await post("/v1beta/models/tc-studio:countTokens", body);
      expect(studio.status, studio.text).toBe(200);
      expect(studio.sent[0].body).toEqual({
        generateContentRequest: { ...flat, model: "models/gemini-3.5-flash" },
      });
      expect(studio.sent[0].headers["x-goog-api-key"]).toBe("key-of-tc-studio");

      // Vertex AI refuses any field its count does not read.
      const vertex = await post("/v1beta/models/tc-vertex:countTokens", body);
      expect(vertex.status, vertex.text).toBe(200);
      expect(vertex.sent[0].body).toEqual(REQUESTS.gemini("x").body);

      const local = await post("/v1beta/models/tc-local:countTokens", body);
      expect(local.status, local.text).toBe(200);
      expect(local.json.totalTokens).toBeGreaterThan(20);
    }
    for (const path of [
      "/v1beta1/projects/p/locations/l/publishers/google/models/tc-studio:countTokens",
      "/v1/models/tc-studio:countTokens",
    ]) {
      const aliased = await post(path, flat);
      expect(aliased.json.totalTokens, aliased.text).toBe(COUNTS.gemini);
      expect(aliased.sent[0].path).toBe("/v1beta/models/gemini-3.5-flash:countTokens");
    }
  });

  test("OpenAI is sent a caller's own fields, and no generation field the gateway adds", async (ctx) => {
    if (!app) return ctx.skip();
    const { path, body } = REQUESTS.responses("tc-openai");
    const r = await post(path, { ...body, truncation: "auto", temperature: 0.5 });
    expect(r.sent[0].body).toEqual({ ...body, model: "gpt-4o-mini", truncation: "auto", temperature: 0.5 });
    expect(r.sent[0].headers.authorization).toBe("Bearer key-of-tc-openai");

    const messages = REQUESTS.messages("tc-openai").body;
    const converted = await post("/v1/messages/count_tokens", {
      ...messages, max_tokens: 9, temperature: 0.5, metadata: { user_id: "u" }, stream: true,
      thinking: { type: "enabled", budget_tokens: 2048 },
    });
    expect(converted.status, converted.text).toBe(200);
    for (const field of Object.keys(converted.sent[0].body)) {
      expect(["model", "input", "instructions", "tools", "tool_choice", "parallel_tool_calls", "reasoning", "text", "truncation"]).toContain(field);
    }
  });

  test("an upstream's failed count is an error in the caller's envelope, never an estimate", async (ctx) => {
    if (!app) return ctx.skip();
    const errors: Record<Ingress, (body: Record<string, any>) => string> = {
      messages: (b) => (b.type === "error" ? b.error.message : ""),
      responses: (b) => (b.object === undefined && "type" in b.error ? b.error.message : ""),
      gemini: (b) => (b.error.status === "INVALID_ARGUMENT" && b.error.code === 400 ? b.error.message : ""),
    };
    for (const ingress of INGRESSES) {
      for (const model of ["tc-openai", "tc-studio"]) {
        const r = await count(ingress, model, REFUSED_TEXT);
        expect(r.status, r.text).toBe(400);
        expect(errors[ingress](r.json), r.text).toContain("the vendor refuses to count this");
      }
    }
    for (const ingress of ["messages", "responses"] as const) {
      const r = await count(ingress, "tc-llama");
      expect(r.status, r.text).toBe(400);
      expect(errors[ingress](r.json)).toContain("doesn't support counting tokens");
      expect(r.sent).toHaveLength(1);
    }
  });

  test("a request its generation endpoint refuses is refused the same way", async (ctx) => {
    if (!app) return ctx.skip();
    const missing = [
      ["/v1/responses/input_tokens", { model: "tc-local" }],
      ["/v1/responses/input_tokens", { input: "hi" }],
      ["/v1/messages/count_tokens", { model: "tc-local" }],
      ["/v1beta/models/tc-local:countTokens", {}],
    ] as const;
    for (const [path, body] of missing) {
      const r = await post(path, body);
      expect(r.status, `${path} ${r.text}`).toBe(400);
    }
    // Claude and Converse have no Gemini ingress.
    for (const model of ["tc-claude", "tc-vertex-claude", "tc-nova"]) {
      const { body } = REQUESTS.gemini(model);
      const counted = await post(`/v1beta/models/${model}:countTokens`, body);
      const generated = await post(`/v1beta/models/${model}:generateContent`, body);
      expect(counted.status).toBeGreaterThanOrEqual(400);
      expect([counted.status, counted.json]).toEqual([generated.status, generated.json]);
      expect(counted.sent).toEqual([]);
    }
  });

  test("an ensemble is refused as each generation endpoint refuses it", async (ctx) => {
    if (!app) return ctx.skip();
    const generate = {
      messages: ["/v1/messages", { max_tokens: 16 }],
      responses: ["/v1/responses", {}],
      gemini: ["/v1beta/models/tc-ensemble:generateContent", {}],
    } as const;
    for (const ingress of INGRESSES) {
      const [path, extra] = generate[ingress];
      const counted = await count(ingress, "tc-ensemble");
      const generated = await post(path, { ...REQUESTS[ingress]("tc-ensemble").body, ...extra });
      expect([counted.status, counted.json]).toEqual([generated.status, generated.json]);
      expect(counted.status).toBeGreaterThanOrEqual(400);
    }
  });

  for (const [model, slot] of [["tc-studio-forwarding", "x-goog-api-key"], ["tc-deepseek-forwarding", "x-api-key"]]) {
    test(`${model} counts with one credential, the caller's own if it sent one`, async (ctx) => {
      if (!app) return ctx.skip();
      for (const ingress of INGRESSES) {
        const { path, body } = REQUESTS[ingress](model);
        const r = await post(path, body, "caller-vendor-key", { "x-aisix-api-key": CALLER });
        expect(r.status, r.text).toBe(200);
        expect(r.sent).toHaveLength(1);
        const { headers } = r.sent[0];
        expect([headers.authorization, headers[slot]], ingress).toEqual([undefined, "caller-vendor-key"]);

        const own = await post(path, body, "", { "x-aisix-api-key": CALLER });
        expect(own.status, own.text).toBe(200);
        expect([own.sent[0].headers.authorization, own.sent[0].headers[slot]], ingress).toEqual([undefined, `key-of-${model}`]);
      }
    });
  }

  test("a caller's forwarded x-api-key authenticates the count as it does generation", async (ctx) => {
    if (!app) return ctx.skip();
    for (const ingress of INGRESSES) {
      const { path, body } = REQUESTS[ingress]("tc-deepseek-forwarding-slot");
      const r = await post(path, body, CALLER, { "x-api-key": "caller-value" });
      expect(r.status, r.text).toBe(200);
      expect(r.sent[0].headers["x-api-key"], ingress).toBe("caller-value");
      expect(JSON.stringify(r.sent[0].headers), ingress).not.toContain("key-of-tc");
    }
  });

  test("a declared Messages API gets the same headers from every ingress", async (ctx) => {
    if (!app) return ctx.skip();
    for (const ingress of INGRESSES) {
      const { path, body } = REQUESTS[ingress]("tc-declared-messages");
      for (const [caller, authorization, key] of [
        ["", "Bearer static-operator-value", "key-of-tc-declared-messages"],
        ["caller-key", "Bearer caller-key", undefined],
      ] as const) {
        const r = await post(path, body, caller, { "x-aisix-api-key": CALLER });
        expect(r.status, r.text).toBe(200);
        const { headers } = r.sent[0];
        expect([headers.authorization, headers["x-api-key"]], ingress).toEqual([authorization, key]);
      }
    }
  });

  test("Mistral counts the request generation converts to, in the fields its count reads", async (ctx) => {
    if (!app) return ctx.skip();
    const { path, body } = REQUESTS.responses("tc-mistral");
    const r = await post(path, {
      ...body, tool_choice: "auto", reasoning: { effort: "low" }, truncation: "auto",
      tools: [...body.tools as object[], { type: "custom", name: "patch", description: "Patch" }, { type: "web_search" }],
    });
    expect(r.status, r.text).toBe(200);
    const sent = r.sent[0].body;
    expect(Object.keys(sent).sort()).toEqual(["input", "model", "tool_choice", "tools"]);
    expect(sent.input).toMatchObject([{ role: "system", content: "Be brief." }, { role: "user", content: TEXT }]);
    expect(sent.tools.map((t: { type: string; name: string }) => [t.type, t.name])).toEqual([
      ["function", "weather"], ["function", "patch"],
    ]);
  });

  test("a key whose chat goes to the Gemini API is counted there with its overrides", async (ctx) => {
    if (!app) return ctx.skip();
    for (const ingress of INGRESSES) {
      const r = await count(ingress, "tc-gemini-only");
      expect(r.status, r.text).toBe(200);
      const sent = r.sent[0].body.generateContentRequest;
      expect(sent.labels, ingress).toEqual({ team: "a" });
      expect(sent, ingress).not.toHaveProperty("tools");
    }
  });

  test("an image URL is downloaded for a count on a platform that reads none", async (ctx) => {
    if (!app) return ctx.skip();
    const url = `http://localhost:${port}/pixel.png`;
    const content = [{ type: "image", source: { type: "url", url } }, { type: "text", text: "What is this?" }];
    const image = { type: "image", source: { type: "base64", media_type: "image/png", data: PIXEL.toString("base64") } };
    for (const [model, sentBody] of [
      ["tc-vertex-claude", (b: any) => b],
      ["tc-bedrock-claude", (b: any) => JSON.parse(Buffer.from(b.input.invokeModel.body, "base64").toString())],
    ] as const) {
      const r = await post("/v1/messages/count_tokens", { model, messages: [{ role: "user", content }] });
      expect(r.status, r.text).toBe(200);
      const body = sentBody(r.sent.at(-1)!.body);
      expect(body.messages[0].content[0], model).toEqual(image);
    }
  });

  test("a count's media download and upstream call share one deadline", async (ctx) => {
    if (!app) return ctx.skip();
    const ask = (image: string) => post("/v1/responses/input_tokens", { model: "tc-claude-deadline", input: [{
      role: "user", content: [
        { type: "input_text", text: SLOW_TEXT }, { type: "input_image", image_url: `http://localhost:${port}/${image}` },
      ],
    }] });
    expect((await ask("pixel.png")).status).toBe(200);
    expect((await ask("slow-pixel.png")).status).toBe(504);
  });

  test("a group counts on the member that would serve, and a platform's refusal moves on", async (ctx) => {
    if (!app) return ctx.skip();
    for (const ingress of ["messages", "responses"] as const) {
      const first = await count(ingress, "tc-first-local");
      expect(first.status, first.text).toBe(200);
      expect(first.sent, "tc-local serves, so the gateway counts").toEqual([]);

      const next = await count(ingress, "tc-refused-first");
      expect(next.json, next.text).toEqual(ANSWER[ingress](COUNTS.openai));
      expect(next.sent).toHaveLength(2);
    }
  });

  test("counts do not advance the rotation requests are balanced by", async (ctx) => {
    if (!app) return ctx.skip();
    const served: string[] = [];
    for (let i = 0; i < 4; i++) {
      const r = await chat("tc-rotation", CALLER);
      expect(r.status, r.text).toBe(200);
      served.push(r.sent[0].body.model);
      expect((await count("messages", "tc-rotation")).status).toBe(200);
    }
    expect(served[1]).not.toBe(served[0]);
    expect(served.slice(2)).toEqual(served.slice(0, 2));
  });

  for (const target of ["tc-cool-openai", "tc-cool-claude"]) {
    test(`a count on ${target} neither starts nor ends a cooldown`, async (ctx) => {
      if (!app) return ctx.skip();
      const ingresses = target === "tc-cool-claude" ? (["messages", "responses"] as const) : INGRESSES;
      const generate = (text: string) =>
        post("/v1/chat/completions", { model: `${target}-group`, messages: [{ role: "user", content: text }] });
      const upstreamModel = target === "tc-cool-claude" ? "claude-haiku-4-5" : "gpt-4o-mini";

      for (const ingress of ingresses) {
        const failed = await count(ingress, target, THROTTLED_TEXT);
        expect(failed.status, failed.text).toBe(429);
        const real = await generate("hi");
        expect(real.status, real.text).toBe(200);
        expect(real.sent.map((s) => s.body.model), `after a throttled ${ingress} count`).toEqual([upstreamModel]);
      }

      // A real request's 429 does cool the target down.
      await generate(THROTTLED_TEXT);
      const cooled = await generate("hi");
      expect(cooled.status, cooled.text).toBe(200);
      expect(cooled.sent.map((s) => s.body.model)).toEqual(["Qwen/Qwen3-32B"]);
      for (const ingress of ingresses) {
        const counted = await count(ingress, target);
        expect(counted.status, counted.text).toBe(200);
        expect(counted.sent).toHaveLength(1);
        const real = await generate("hi");
        expect(real.status, real.text).toBe(200);
        expect(real.sent.map((s) => s.body.model), `after a ${ingress} count`).toEqual(["Qwen/Qwen3-32B"]);
      }
    });
  }

  test("counts neither check nor consume a rate limit", async (ctx) => {
    if (!app) return ctx.skip();
    await awaitWindowHeadroom();
    expect((await chat("tc-local", EXHAUSTED)).status).toBe(200);
    expect((await chat("tc-local", EXHAUSTED)).status).toBe(429);
    for (const ingress of INGRESSES) {
      for (const model of ["tc-openai", "tc-local", "tc-limited"]) {
        for (const key of [EXHAUSTED, FRESH]) {
          const r = await count(ingress, model, TEXT, key);
          expect(r.status, `${ingress} ${model} ${r.text}`).toBe(200);
        }
      }
    }
    // The counting key and group still have their whole quota.
    expect((await chat("tc-local", FRESH)).status).toBe(200);
  });

  test("an input guardrail refuses a count before anything is sent", async (ctx) => {
    if (!app) return ctx.skip();
    for (const ingress of INGRESSES) {
      for (const model of ["tc-openai", "tc-local"]) {
        const r = await count(ingress, model, `please ${BLOCKED_WORD}`);
        expect(r.status, r.text).toBe(422);
        expect(r.sent).toEqual([]);
      }
    }
  });

  test("each ingress reports its own endpoint and protocol, and zero tokens", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    for (const ingress of INGRESSES) {
      for (const model of ["tc-openai", "tc-local"]) {
        const local = model === "tc-local";
        const r = await count(ingress, model);
        const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("request_id") === r.requestId, `${ingress} ${model}`);
        expect(row.get("operation")).toBe("count_tokens");
        expect(row.get("inbound_protocol")).toBe(PROTOCOL[ingress]);
        expect(row.get("status_code")).toBe("200");
        expect(row.get("requested_model")).toBe(model);
        expect(row.get("prompt_tokens") ?? "0").toBe("0");
        expect(row.get("completion_tokens") ?? "0").toBe("0");
        // A count no upstream answered has no upstream facts.
        if (local) expect(row.get("upstream_latency_ms") ?? "0").toBe("0");
        expect(row.get("provider_key_id") ?? "").toBe(local ? "" : keyIds[model]);

        const line = await waitForLogLine(
          app, (l) => l.includes("proxy request completed") && l.includes(`"${r.requestId}"`), `access log ${ingress}`,
        );
        expect(line).toContain(ENDPOINT[ingress]);
      }
    }
  });

  test("a count is a request in the metrics, and not an LLM request, however it ends", async (ctx) => {
    if (!app) return ctx.skip();
    for (const ingress of INGRESSES) {
      const { path, body } = REQUESTS[ingress]("tc-openai");
      const cases: Array<[string, () => Promise<{ status: number }>]> = [
        ["200", () => count(ingress, "tc-openai")],
        ["200", () => count(ingress, "tc-local")],
        ["400", () => count(ingress, "tc-openai", REFUSED_TEXT)],
        ["404", () => count(ingress, "tc-no-such-model")],
        ["401", () => post(path, body, "sk-token-counting-e2e-unknown")],
      ];
      for (const [status, drive] of cases) {
        const before = await scrapeMetrics(app.metricsUrl);
        const res = await drive();
        expect(String(res.status), ingress).toBe(status);
        const labels = { endpoint: ENDPOINT[ingress], status };
        const requests = "aisix_proxy_requests_total";
        let after = await scrapeMetrics(app.metricsUrl);
        for (let i = 0; i < 50 && metricDelta(before, after, requests, labels) <= 0; i++) {
          await new Promise((r) => setTimeout(r, 100));
          after = await scrapeMetrics(app.metricsUrl);
        }
        expect(metricDelta(before, after, requests, labels), `${ingress} ${status}`).toBe(1);
        const llm = after.filter(
          (s) => s.name.startsWith("aisix_llm_") && s.labels.endpoint === ENDPOINT[ingress],
        );
        expect(llm, `${ingress} ${status}`).toEqual([]);
        const total = (samples: MetricSample[]) =>
          samples.filter((s) => s.name.startsWith("aisix_llm_")).reduce((sum, s) => sum + s.value, 0);
        expect(total(after), `${ingress} ${status}`).toBe(total(before));
      }
    }
  });
});
