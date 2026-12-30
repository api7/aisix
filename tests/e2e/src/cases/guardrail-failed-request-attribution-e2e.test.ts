import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// A request that fails after its input checks ran still reports what they
// found: `guardrail_monitor_hits` for a row in monitor mode and
// `redacted_entity_counts` for one that masked. Both belong to the request,
// so exactly one of its usage events carries them, however many attempts it
// made.
//
// Two rows cover every endpoint, each with its own detector, so one request
// text exercises both. Every case has its own model, which is how its rows
// are found.

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const CALLER = "sk-failed-attribution";
const LIMITED_CALLER = "sk-failed-attribution-limited";

const LOGSTORE = "failed-attribution";
const TEXT = "write to jane@example.com about acct-20417";
const REFUSED_ANSWER = "refused-answer-literal";

const completion = (content: string) => ({
  id: "chatcmpl-fa",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
  usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
});

const messages = [{ role: "user", content: TEXT }];

/** Endpoints whose one upstream call answers 404. */
const ENDPOINTS: Record<string, { path: string; body: Record<string, unknown> }> = {
  chat: { path: "/v1/chat/completions", body: { messages } },
  "chat-stream": { path: "/v1/chat/completions", body: { messages, stream: true } },
  completions: { path: "/v1/completions", body: { prompt: TEXT } },
  messages: { path: "/v1/messages", body: { messages, max_tokens: 16 } },
  "messages-stream": { path: "/v1/messages", body: { messages, max_tokens: 16, stream: true } },
  responses: { path: "/v1/responses", body: { input: TEXT } },
  "responses-stream": { path: "/v1/responses", body: { input: TEXT, stream: true } },
  embeddings: { path: "/v1/embeddings", body: { input: TEXT } },
  rerank: { path: "/v1/rerank", body: { query: TEXT, documents: ["a", "b"] } },
  images: { path: "/v1/images/generations", body: { prompt: TEXT } },
  speech: { path: "/v1/audio/speech", body: { input: TEXT, voice: "alloy" } },
};

describe("guardrail attribution on failed requests", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let notFound: OpenAiUpstream | undefined;
  let failing: OpenAiUpstream | undefined;
  let refused: OpenAiUpstream | undefined;
  let refusedText: OpenAiUpstream | undefined;
  let refusedResponse: OpenAiUpstream | undefined;
  let slow: OpenAiUpstream | undefined;
  let answering: OpenAiUpstream | undefined;
  let silent: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    const errorBody = { error: { message: "no such thing", type: "invalid_request_error" } };
    notFound = await startOpenAiUpstream({ status: 404, errorBody });
    failing = await startOpenAiUpstream({ status: 500, errorBody });
    refused = await startOpenAiUpstream({ nonStreamBody: completion(REFUSED_ANSWER) });
    refusedText = await startOpenAiUpstream({
      nonStreamBody: {
        ...completion(""),
        object: "text_completion",
        choices: [{ index: 0, text: REFUSED_ANSWER, finish_reason: "stop" }],
      },
    });
    refusedResponse = await startOpenAiUpstream({
      nonStreamBody: {
        id: "resp_fa",
        object: "response",
        status: "completed",
        model: "gpt-4o-mini",
        output: [
          {
            type: "message",
            role: "assistant",
            content: [{ type: "output_text", text: REFUSED_ANSWER }],
          },
        ],
        usage: { input_tokens: 5, output_tokens: 3, total_tokens: 8 },
      },
    });
    slow = await startOpenAiUpstream({ responseDelayMs: 30_000, streamEvents: ["[DONE]"] });

    silent = await startOpenAiUpstream({ responseDelayMs: 30_000 });
    answering = await startOpenAiUpstream({
      streamEvents: [
        JSON.stringify({
          ...completion(""),
          object: "chat.completion.chunk",
          choices: [
            { index: 0, delta: { role: "assistant", content: "ask sam@example.com" }, finish_reason: "stop" },
          ],
        }),
        "[DONE]",
      ],
    });

    app = await spawnApp({
      extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-failed-attribution",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: "mock",
      content_mode: "metadata_only",
    });

    const direct = async (names: string[], upstream: OpenAiUpstream) => {
      const pk = await seed.createProviderKey({
        display_name: `${names[0]}-pk`,
        api_key: "sk-mock",
        api_base: `${upstream.baseUrl}/v1`,
      });
      for (const name of names) {
        await seed.createModel({
          display_name: name,
          provider: "openai",
          model_name: "gpt-4o-mini",
          provider_key_id: pk.id,
        });
      }
      return pk;
    };
    await direct(
      [...Object.keys(ENDPOINTS).map((name) => `fa-${name}`), "fa-limited", "fa-tunnel"],
      notFound,
    );
    await direct(["fa-target-a", "fa-target-b"], failing);
    await direct(["fa-out-chat", "fa-out-messages", "fa-panel", "fa-judge"], refused);
    await direct(["fa-out-completions"], refusedText);
    await direct(["fa-out-responses"], refusedResponse);
    const slowKey = await direct(["fa-cancel"], slow);
    const answeringKey = await seed.createProviderKey({
      display_name: "fa-held-pk",
      api_key: "sk-mock",
      api_base: `${answering.baseUrl}/v1`,
    });
    const held = await seed.createModel({
      display_name: "fa-held",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: answeringKey.id,
    });
    await seed.createModel({
      display_name: "fa-group",
      routing: {
        strategy: "failover",
        targets: [{ model: "fa-target-a" }, { model: "fa-target-b" }],
      },
    });
    await seed.createModel({
      display_name: "fa-ensemble",
      ensemble: { panel: [{ model: "fa-panel" }], judge: { model: "fa-judge" }, min_responses: 1 },
    });
    // Nothing listens there, so the call fails instead of relaying an answer.
    await seed.createPassthroughRoute({
      name: "fa-route",
      path_prefix: "/passthrough/fa",
      target_url: "http://127.0.0.1:9",
      provider_key_id: slowKey.id,
    });

    await seed.createGuardrail({
      name: "fa-monitor",
      enabled: true,
      hook_point: "input",
      enforcement_mode: "monitor",
      kind: "pii",
      detectors: [{ type: "email", action: "mask" }],
    });
    await seed.createGuardrail({
      name: "fa-mask",
      enabled: true,
      hook_point: "input",
      kind: "pii",
      detectors: [],
      custom_patterns: [{ name: "account", regex: "acct-\\d+", action: "mask" }],
    });
    // On one model's answers: a local check in monitor mode, then a service
    // that does not reply before the caller is gone.
    for (const row of [
      {
        name: "fa-monitor-out",
        enforcement_mode: "monitor",
        kind: "pii",
        detectors: [{ type: "email", action: "mask" }],
      },
      {
        name: "fa-slow-service",
        kind: "lakera",
        endpoint: silent.baseUrl,
        api_key: "sk-mock",
        timeout_ms: 30_000,
      },
    ]) {
      const guardrail = await seed.createGuardrail(
        { enabled: true, hook_point: "output", ...row },
        { attach: false },
      );
      await seed.update("guardrail_attachments", randomUUID(), {
        guardrail_id: guardrail.id,
        scope_type: "model",
        scope_id: held.id,
        // The higher number runs first.
        priority: row.name === "fa-monitor-out" ? 200 : 100,
      });
    }
    await seed.createGuardrail({
      name: "fa-refuse",
      enabled: true,
      hook_point: "output",
      kind: "keyword",
      patterns: [{ kind: "literal", value: REFUSED_ANSWER }],
    });

    const callers = [
      { key: CALLER },
      { key: LIMITED_CALLER, rate_limit: { rpd: 1 } },
    ];
    for (const { key, ...rest } of callers) {
      await seed.createApiKey({
        key_hash: sha256(key),
        allowed_models: ["*"],
        allowed_routes: ["*"],
        ...rest,
      });
    }
    for (const { key } of callers) {
      const proxy = new ProxyClient(app.proxyUrl, key);
      await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
    }
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await notFound?.close();
    await failing?.close();
    await refused?.close();
    await refusedText?.close();
    await refusedResponse?.close();
    await slow?.close();
    await answering?.close();
    await silent?.close();
    await sls?.close();
  });

  const post = (
    path: string,
    body: Record<string, unknown>,
    { key = CALLER, signal }: { key?: string; signal?: AbortSignal } = {},
  ) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });

  /**
   * The usage events matching `pred`, exactly `count` of them: read once a
   * later request's own event is out too, which any surplus one precedes.
   */
  const rowsOf = async (pred: (row: Map<string, string>) => boolean, count: number) => {
    const matching = () => slsLogsFor(sls!, LOGSTORE).filter(pred);
    await waitConfigPropagation(async () => matching().length >= count);
    const marker = `fa-marker-${randomUUID()}`;
    await (await post("/v1/chat/completions", { model: marker, messages })).text();
    await waitConfigPropagation(async () => slsLogsFor(sls!, LOGSTORE).some(byModel(marker)));
    const rows = matching();
    expect(rows).toHaveLength(count);
    return rows;
  };
  const byModel = (model: string) => (row: Map<string, string>) =>
    row.get("requested_model") === model;

  const parsed = (row: Map<string, string>, field: string) => JSON.parse(row.get(field) || "null");

  /** One of `rows`, and only one, carries the hit and the mask count. */
  const expectAttributedOnce = (rows: Map<string, string>[], masked = true) => {
    const filled = (field: string) =>
      rows.filter((row) => {
        const value = parsed(row, field);
        return value !== null && Object.keys(value).length > 0;
      });
    const monitored = filled("guardrail_monitor_hits");
    expect(monitored).toHaveLength(1);
    expect(parsed(monitored[0], "guardrail_monitor_hits")).toMatchObject([
      {
        guardrail_name: "fa-monitor",
        hook: "input",
        action: masked ? "would_mask" : "would_mask_unsupported",
        counts: { email: 1 },
      },
    ]);
    const counted = filled("redacted_entity_counts");
    expect(counted).toHaveLength(masked ? 1 : 0);
    if (masked) {
      expect(counted[0]).toBe(monitored[0]);
      expect(parsed(counted[0], "redacted_entity_counts")).toEqual({ account: 1 });
    }
    return monitored[0];
  };

  for (const [name, { path, body }] of Object.entries(ENDPOINTS)) {
    test.concurrent(`${name}: the upstream answers 404`, async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const res = await post(path, { model: `fa-${name}`, ...body });
      expect(res.status, await res.text()).toBe(404);
      const row = expectAttributedOnce(await rowsOf(byModel(`fa-${name}`), 1));
      expect(row.get("status_code")).toBe("404");
    });
  }

  test.concurrent("a passthrough call that reaches no upstream", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await post("/passthrough/fa/v1/chat/completions", { model: "fa-tunnel", messages });
    expect(res.status, await res.text()).toBeGreaterThanOrEqual(500);
    // This surface relays the body as sent, so it never masks.
    expectAttributedOnce(
      await rowsOf((row) => row.get("passthrough_route_name") === "fa-route", 1),
      false,
    );
  });

  test.concurrent("a failed group reports it on the last attempt only", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await post("/v1/chat/completions", { model: "fa-group", messages });
    expect(res.status, await res.text()).toBeGreaterThanOrEqual(500);
    const attempts = () => failing!.receivedRequests.length;
    const rows = await rowsOf(byModel("fa-group"), attempts());
    expect(rows.length).toBeGreaterThanOrEqual(2);
    const carrier = expectAttributedOnce(rows);
    const last = Math.max(...rows.map((row) => Number(row.get("attempt_index") ?? "0")));
    expect(Number(carrier.get("attempt_index") ?? "0")).toBe(last);
  });

  test.concurrent("a rate limit refuses the request after its checks", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const first = await post("/v1/chat/completions", { model: "fa-limited", messages }, { key: LIMITED_CALLER });
    expect(first.status, await first.text()).toBe(404);
    const second = await post("/v1/chat/completions", { model: "fa-limited", messages }, { key: LIMITED_CALLER });
    expect(second.status, await second.text()).toBe(429);
    const rows = await rowsOf(byModel("fa-limited"), 2);
    const row = expectAttributedOnce(rows.filter((r) => r.get("status_code") === "429"));
    expect(row.get("status_code")).toBe("429");
  });

  test.concurrent("an output guardrail refuses the answer", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    for (const [model, path, body] of [
      ["fa-out-chat", "/v1/chat/completions", { messages }],
      ["fa-out-messages", "/v1/messages", { messages, max_tokens: 16 }],
      ["fa-out-completions", "/v1/completions", { prompt: TEXT }],
      ["fa-out-responses", "/v1/responses", { input: TEXT }],
    ] as const) {
      const res = await post(path, { model, ...body });
      expect(res.status, await res.text()).toBe(422);
      expectAttributedOnce(await rowsOf(byModel(model), 1));
    }
  });

  test.concurrent("a refused ensemble answer reports it on the terminal row", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await post("/v1/chat/completions", { model: "fa-ensemble", messages });
    expect(res.status, await res.text()).toBe(422);
    // The panel member, the judge, and the request's own row.
    const row = expectAttributedOnce(await rowsOf(byModel("fa-ensemble"), 3));
    expect(row.get("status_code")).toBe("422");
  });

  test.concurrent("the caller leaves before the response head", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const controller = new AbortController();
    const inflight = post(
      "/v1/chat/completions",
      { model: "fa-cancel", messages },
      { signal: controller.signal },
    );
    for (let i = 0; i < 400 && slow!.receivedRequests.length === 0; i++) {
      await new Promise((r) => setTimeout(r, 25));
    }
    expect(slow!.receivedRequests.length, "the gateway never dispatched").toBeGreaterThan(0);
    controller.abort();
    await expect(inflight).rejects.toThrow();

    const row = expectAttributedOnce(await rowsOf(byModel("fa-cancel"), 1));
    expect(row.get("status_code")).toBe("499");
    expect(parsed(row, "guardrail_enforced_hits")).toMatchObject([
      { guardrail_name: "fa-mask", action: "masked", counts: { account: 1 } },
    ]);
    expect(row.get("applied_guardrails")).toContain("pii");
  });

  test.concurrent("the caller leaves while the streamed answer is checked", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const controller = new AbortController();
    const res = await post(
      "/v1/chat/completions",
      { model: "fa-held", messages, stream: true },
      { signal: controller.signal },
    );
    expect(res.status).toBe(200);
    const reading = res.text();
    for (let i = 0; i < 400 && silent!.receivedRequests.length === 0; i++) {
      await new Promise((r) => setTimeout(r, 25));
    }
    expect(silent!.receivedRequests.length, "the service was never asked").toBeGreaterThan(0);
    controller.abort();
    await expect(reading).rejects.toThrow();

    const [row] = await rowsOf(byModel("fa-held"), 1);
    expect(row.get("status_code")).toBe("499");
    // What the first output check had found is kept, beside the input hit.
    expect(parsed(row, "guardrail_monitor_hits")).toMatchObject([
      { guardrail_name: "fa-monitor", hook: "input", action: "would_mask" },
      { guardrail_name: "fa-monitor-out", hook: "output", action: "would_mask" },
    ]);
    expect(parsed(row, "redacted_entity_counts")).toEqual({ account: 1 });
  });
});
