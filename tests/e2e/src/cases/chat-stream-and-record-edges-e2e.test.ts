import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type OpenAiUpstreamOptions,
  type SpawnedApp,
} from "../harness/index.js";

// How a chat request that does not end in a plain answer reaches the caller
// and the record: a stream with nothing in it, a stream error on
// `/v1/messages`, several choices, a stalled ensemble judge, an answer an
// output guardrail refuses, a broken-off answer and a cached one.

const CALLER = "sk-chat-edges";
const LOGSTORE = "chat-edges";
const USAGE = {
  prompt_tokens: 100,
  completion_tokens: 50,
  total_tokens: 150,
  prompt_tokens_details: { cached_tokens: 80 },
};

const answer = (content: string, finish_reason = "stop") => ({
  id: "chatcmpl-edges",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content }, finish_reason }],
  usage: USAGE,
});
const chunk = (index: number, delta: object, finish_reason: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-edges",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    choices: [{ index, delta, finish_reason }],
  });
const usageChunk = JSON.stringify({
  id: "chatcmpl-edges",
  object: "chat.completion.chunk",
  model: "gpt-4o-mini",
  choices: [],
  usage: USAGE,
});

const UPSTREAMS: Record<string, OpenAiUpstreamOptions> = {
  "edge-done-only": { streamEvents: ["[DONE]"] },
  "edge-role-only": { streamEvents: [chunk(0, { role: "assistant", content: "" }), usageChunk, "[DONE]"] },
  "edge-stream-error": {
    streamEvents: [
      chunk(0, { role: "assistant", content: "Hel" }),
      JSON.stringify({ error: { message: "Rate limit reached", type: "tokens", code: 429 } }),
    ],
  },
  "edge-two-choices": {
    streamEvents: [
      chunk(0, { role: "assistant", content: "a" }),
      chunk(1, { role: "assistant", content: "b" }),
      chunk(0, {}, "stop"),
      chunk(1, {}, "length"),
      "[DONE]",
    ],
  },
  "edge-member": { nonStreamBody: answer("a candidate") },
  "edge-judge": {
    streamEvents: [chunk(0, { role: "assistant", content: "syn" }), chunk(0, {}, "stop"), "[DONE]"],
    eventDelayMs: 20_000,
  },
  "edge-blocked": { nonStreamBody: answer("the banned-word answer") },
  "edge-cached": {
    scriptedResponses: [
      { nonStreamBody: answer("half an ans", "error") },
      { nonStreamBody: answer("the whole answer") },
    ],
  },
  "edge-google": {
    status: 503,
    errorBody: { error: { code: 503, status: "UNAVAILABLE", message: "Try later" } },
  },
};

describe("chat requests that do not end in a plain answer", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let seed: SeedClient;
  const upstreams: Record<string, OpenAiUpstream> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    app = await spawnApp({
      exposeDebugHeaders: true,
      extraEnv: { SLS_CRED_EDGES_AK_ID: "mock-akid", SLS_CRED_EDGES_AK_SECRET: "mock-secret" },
    });
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "edges-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "edges-e2e",
      logstore: LOGSTORE,
      credential_ref: "edges",
      content_mode: "full",
    });
    const models: Record<string, string> = {};
    for (const [name, opts] of Object.entries(UPSTREAMS)) {
      const upstream = await startOpenAiUpstream(opts);
      upstreams[name] = upstream;
      const google = name === "edge-google";
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        api_key: "sk-mock",
        api_base: `${upstream.baseUrl}/${google ? "v1beta" : "v1"}`,
        ...(google ? { provider: "byo", apis: { chat_completions: { enabled: false }, gemini: {} } } : {}),
      });
      const model = await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
        retries: 0,
      });
      models[name] = model.id;
    }
    await seed.createModel({
      display_name: "edge-council",
      ensemble: {
        panel: [{ model: "edge-member" }],
        judge: { model: "edge-judge" },
        timeout_ms: 1_000,
      },
    });
    for (const guardrail of [
      { name: "edges-output", hook_point: "output", value: "banned-word" },
      { name: "edges-input", hook_point: "input", value: "forbidden-word" },
    ]) {
      const row = await seed.createGuardrail(
        {
          name: guardrail.name,
          enabled: true,
          hook_point: guardrail.hook_point,
          kind: "keyword",
          patterns: [{ kind: "literal", value: guardrail.value }],
        },
        { attach: false },
      );
      await seed.attachGuardrailToModel(row.id, models["edge-blocked"]);
    }
    const mask = await seed.createGuardrail(
      {
        name: "edges-mask",
        kind: "pii",
        enabled: true,
        hook_point: "input",
        detectors: [{ type: "email", action: "mask" }],
      },
      { attach: false },
    );
    // After the block, which then leaves nothing to rewrite.
    await seed.attachGuardrailToModel(mask.id, models["edge-blocked"], 50);
    await seed.createCachePolicy({ name: "edges-cache", enabled: true, applies_to: "model:edge-cached" });
    // Seeded last: the key authenticating implies the whole set is live.
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.arrayBuffer();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(Object.values(upstreams).map((u) => u.close()));
    await sls?.close();
  });

  async function ask(model: string, body: object = {}, path = "/v1/chat/completions") {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model, messages: [{ role: "user", content: "hi" }], ...body }),
      signal: AbortSignal.timeout(15_000),
    });
    const requestId = res.headers.get("x-aisix-request-id") ?? "";
    expect(requestId).not.toBe("");
    return { status: res.status, headers: res.headers, text: await res.text(), requestId };
  }
  const row = (requestId: string, kind?: string) =>
    waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId && (kind === undefined || l.get("attempt_kind") === kind),
      requestId,
    );
  const errorFrame = (text: string) => {
    const at = text.indexOf("event: error");
    expect(at, text).toBeGreaterThanOrEqual(0);
    return JSON.parse(/^data: (.*)$/m.exec(text.slice(at))![1]) as { error: { type: string; message: string } };
  };

  test.for(["edge-done-only", "edge-role-only"])(
    "a stream with no answer in it ends in an error: %s",
    async (model, ctx) => {
      if (!app || !sls) return ctx.skip();
      const res = await ask(model, { stream: true });
      expect(res.status).toBe(200);
      expect(errorFrame(res.text).error.message).toContain("empty stream");
      expect(res.text).not.toContain("[DONE]");
      const record = await row(res.requestId);
      expect(record.get("status_code")).toBe("502");
      expect(record.get("error_message")).toContain("empty stream");
    },
  );

  test("a stream error on /v1/messages names an Anthropic error type", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await ask("edge-stream-error", { stream: true, max_tokens: 16 }, "/v1/messages");
    expect(errorFrame(res.text).error.type).toBe("rate_limit_error");
  });

  test("a streamed answer with several choices records the first one's finish reason", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const res = await ask("edge-two-choices", { stream: true, n: 2 });
    expect(res.text).toContain("[DONE]");
    expect((await row(res.requestId)).get("finish_reason")).toBe("stop");
  });

  test("a judge that stalls mid-stream is cut off by the ensemble's timeout", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const res = await ask("edge-council", { stream: true });
    expect(res.text).toContain("syn");
    expect(errorFrame(res.text).error.type).toBe("timeout");
    expect((await row(res.requestId, "judge")).get("status_code")).toBe("504");
  });

  test("an answer the output guardrail refuses counts in the token metrics", async (ctx) => {
    if (!app) return ctx.skip();
    const before = await scrapeMetrics(app.metricsUrl);
    const res = await ask("edge-blocked");
    expect(res.status, res.text).toBe(422);
    const after = await scrapeMetrics(app.metricsUrl);
    const added = (name: string) => metricDelta(before, after, name, { model: "edge-blocked" });
    expect(added("aisix_llm_input_tokens_total")).toBe(100);
    expect(added("aisix_llm_output_tokens_total")).toBe(50);
    expect(added("aisix_llm_total_tokens_total")).toBe(150);
  });

  test.for([
    ["/v1/chat/completions", {}],
    ["/v1/messages", { max_tokens: 16 }],
    ["/v1/responses", { input: "forbidden-word from owner@example.com", messages: undefined }],
  ] as const)("a refused prompt records no mask on %s", async ([path, extra], ctx) => {
    if (!app || !sls) return ctx.skip();
    const messages = [{ role: "user", content: "forbidden-word from owner@example.com" }];
    const res = await ask("edge-blocked", { messages, ...extra }, path);
    expect(res.status, res.text).toBe(422);
    const record = await row(res.requestId);
    expect(record.get("redacted_entity_counts") ?? "{}").toBe("{}");
    expect(record.get("guardrail_enforced_hits") ?? "").not.toContain("masked");
    // The export still carries the masked text.
    const exported = record.get("prompt") ?? record.get("input_messages");
    expect(exported, JSON.stringify([...record])).toContain("forbidden-word");
    expect(exported).not.toContain("owner@example.com");
  });

  test("Google's 5xx reaches a caller of another API as a 502", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await ask("edge-google");
    expect(upstreams["edge-google"].receivedRequests.at(-1)!.path).toContain(":generateContent");
    expect(res.status, res.text).toBe(502);
  });

  test("a broken-off answer is not cached, and a hit counts no prompt-cache tokens", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const broken = await ask("edge-cached");
    expect(broken.status, broken.text).toBe(502);
    const whole = await ask("edge-cached");
    expect(whole.text).toContain("the whole answer");
    expect(whole.headers.get("x-aisix-cache")).toBe("miss");

    const beforeHit = await scrapeMetrics(app.metricsUrl);
    const hit = await ask("edge-cached");
    expect(hit.headers.get("x-aisix-cache")).toBe("hit");
    const afterHit = await scrapeMetrics(app.metricsUrl);
    const cachedTokens = (a: typeof beforeHit, b: typeof afterHit) =>
      metricDelta(a, b, "aisix_llm_cached_input_tokens_total", { model: "edge-cached" });
    expect(cachedTokens([], afterHit)).toBeGreaterThan(0);
    expect(cachedTokens(beforeHit, afterHit)).toBe(0);

    // The stored answer is refused once a guardrail covers it: still a hit.
    await seed.createGuardrail({
      name: "edges-late",
      enabled: true,
      hook_point: "output",
      kind: "keyword",
      patterns: [{ kind: "literal", value: "whole" }],
    });
    const hits = (samples: typeof afterHit) =>
      metricDelta([], samples, "aisix_cache_requests_total", (l) => Object.values(l).includes("hit_exact"));
    let before = await scrapeMetrics(app.metricsUrl);
    let refused = await ask("edge-cached");
    for (let i = 0; i < 50 && refused.status !== 422; i++) {
      await new Promise((r) => setTimeout(r, 100));
      before = await scrapeMetrics(app.metricsUrl);
      refused = await ask("edge-cached");
    }
    expect(refused.status).toBe(422);
    expect(hits(await scrapeMetrics(app.metricsUrl)) - hits(before)).toBe(1);
    const record = await row(refused.requestId);
    expect(record.get("cache_status")).toBe("hit");
    expect(record.get("cache_hit_layer")).toBe("exact");
  });
});
