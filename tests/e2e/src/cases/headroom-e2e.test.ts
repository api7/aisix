import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, beforeEach, describe, expect, test } from "vitest";
import {
  ASSISTANT_HISTORY, DIAGNOSTIC, EMAIL, FINAL, HASH, HEADROOM_TOKEN, INVALID, MASKED_PROMPT,
  MODEL_TOKEN, PREFIX, REASONING, RETRIEVE, STREAM_FIRST, STREAM_LAST, STREAM_USAGE, SUMMARY, SURFACES, SYSTEM,
  TOKENS, UNAVAILABLE,
  generationRequest, startHeadroomFixture, startHeadroomModelFixture, usage, type Surface,
} from "../harness/headroom-fixture.js";
import {
  EtcdClient, ProxyClient, SeedClient, metricDelta, scrapeMetrics, slsLogsFor, spawnApp, startMockSls,
  waitConfigPropagation, waitForSlsLog, type MockSls, type SpawnedApp,
} from "../harness/index.js";

const CALLER_KEY = "sk-headroom-e2e-caller";
const RESPONSES_KEY = "sk-headroom-e2e-key-scope";
const sha256 = (key: string) => createHash("sha256").update(key).digest("hex");
const LOGSTORE = "headroom-e2e";
const UNATTACHED = "headroom-unattached";
const DISABLED = "headroom-disabled";
const BLOCKED = "blocked synthetic prompt";
const CHAT = SURFACES[0];

const failures = [
  { model: UNAVAILABLE, label: "unavailable", failOpen: false, status: 502 },
  { model: INVALID, label: "invalid", failOpen: false, status: 502 },
  { model: UNAVAILABLE, label: "unavailable", failOpen: true, status: 200 },
  { model: INVALID, label: "invalid", failOpen: true, status: 200 },
].map((c) => ({ ...c, entry: `headroom-${c.label}-${c.failOpen ? "open" : "closed"}` }));

describe("Headroom compression and remote CCR", () => {
  let app: SpawnedApp | undefined;
  let headroom: Awaited<ReturnType<typeof startHeadroomFixture>>;
  let upstream: Awaited<ReturnType<typeof startHeadroomModelFixture>>;
  let sls: MockSls | undefined;
  let finishStream: () => void;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    const streamTail = new Promise<void>((resolve) => { finishStream = resolve; });
    headroom = await startHeadroomFixture();
    upstream = await startHeadroomModelFixture(streamTail);
    sls = await startMockSls();
    app = await spawnApp({
      admin: false,
      extraEnv: { SLS_CRED_MOCK_AK_ID: "fixture-ak", SLS_CRED_MOCK_AK_SECRET: "fixture-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "headroom-usage", enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "headroom-e2e", logstore: LOGSTORE, credential_ref: "mock", content_mode: "metadata_only",
    });

    const openai = await seed.createProviderKey({
      display_name: "headroom-fixture-openai", api_key: MODEL_TOKEN, api_base: `${upstream.baseUrl}/v1`,
    });
    const anthropic = await seed.createProviderKey({
      display_name: "headroom-fixture-anthropic", api_key: MODEL_TOKEN, api_base: upstream.baseUrl,
      provider: "anthropic", adapter: "anthropic",
    });
    const direct = (entry: string, model: string, provider = "openai") => seed.createModel({
      display_name: entry, provider, model_name: model,
      provider_key_id: provider === "anthropic" ? anthropic.id : openai.id,
    });
    const unattached = await direct(UNATTACHED, CHAT.model);
    await direct(SURFACES[2].entry, SURFACES[2].model);
    const disabled = await direct(DISABLED, CHAT.model);
    const messages = await direct(SURFACES[1].entry, SURFACES[1].model, "anthropic");
    const group = await seed.createModel({
      display_name: CHAT.entry, routing: { strategy: "failover", targets: [{ model_id: unattached.id }] },
    });

    const headroomRule = (name: string, overrides: Record<string, unknown> = {}) => seed.createGuardrail({
      name, kind: "headroom", enabled: true, hook_point: "input", api_base: headroom.baseUrl,
      api_key: HEADROOM_TOKEN, timeout_ms: 3_000, ...overrides,
    }, { attach: false });
    const active = await headroomRule("active-headroom", { ccr_retrieval: true });
    await seed.attachGuardrailToModel(active.id, group.id);
    await seed.attachGuardrailToModel(active.id, messages.id);
    const responsesKeyID = randomUUID();
    await seed.update("guardrail_attachments", randomUUID(), {
      guardrail_id: active.id, scope_type: "api_key", scope_id: responsesKeyID, priority: 100, enabled: true,
    });
    await headroomRule("unattached-headroom");
    const inactive = await headroomRule("disabled-headroom", { enabled: false });
    await seed.attachGuardrailToModel(inactive.id, disabled.id);

    const closed = await headroomRule("default-closed-headroom");
    const open = await headroomRule("fail-open-headroom", { fail_open: true });
    for (const c of failures) {
      const model = await direct(c.entry, c.model);
      await seed.attachGuardrailToModel(c.failOpen ? open.id : closed.id, model.id);
    }
    await seed.createGuardrail({
      name: "mask-email-before-compression", kind: "pii", enabled: true, hook_point: "input",
      detectors: [{ type: "email", action: "mask" }],
    });
    await seed.createGuardrail({
      name: "block-before-compression", kind: "keyword", enabled: true, hook_point: "input",
      patterns: [{ kind: "literal", value: BLOCKED }],
    });

    await seed.createApiKey({ key_hash: sha256(CALLER_KEY), allowed_models: ["*"] });
    await seed.update("api_keys", responsesKeyID, {
      key_hash: sha256(RESPONSES_KEY), allowed_models: [SURFACES[2].entry],
    });
    for (const key of [CALLER_KEY, RESPONSES_KEY]) {
      const proxy = new ProxyClient(app.proxyUrl, key);
      await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
    }
  });

  beforeEach(() => {
    if (app) {
      headroom.calls.length = 0;
      upstream.calls.length = 0;
    }
  });

  afterAll(async () => {
    finishStream?.();
    await app?.exit();
    await Promise.all([headroom?.close(), upstream?.close(), sls?.close()]);
  });

  function generate(surface: Surface, entry: string = surface.entry, options: {
    key?: string; bypass?: boolean; stream?: boolean; blocked?: boolean; signal?: AbortSignal;
  } = {}) {
    const key = options.key ?? CALLER_KEY;
    const headers: Record<string, string> = { "content-type": "application/json" };
    if (surface.wire === "messages") headers["x-api-key"] = key;
    else headers.authorization = `Bearer ${key}`;
    if (options.bypass) headers["x-headroom-bypass"] = "true";
    const body = generationRequest(surface, entry, options.stream ?? false);
    if (options.blocked) body.messages = [...body.messages as unknown[], { role: "user", content: BLOCKED }];
    return fetch(`${app!.proxyUrl}${surface.path}`, {
      method: "POST", headers, body: JSON.stringify(body), signal: options.signal,
    });
  }

  function expectMasked(body: unknown) {
    const text = JSON.stringify(body);
    expect(text).toContain(MASKED_PROMPT);
    expect(text).not.toContain(EMAIL);
  }

  async function expectBilledRounds(requestId: string | null) {
    expect(requestId).toBeTruthy();
    const proxy = new ProxyClient(app!.proxyUrl, CALLER_KEY);
    const barrier = await proxy.chat({ model: UNATTACHED, messages: [{ role: "user", content: "usage export barrier" }] });
    expect(barrier.status).toBe(200);
    expect(barrier.requestId).toBeTruthy();
    await waitForSlsLog(sls!, LOGSTORE, (row) => row.get("request_id") === barrier.requestId, "usage export barrier");

    const rows = slsLogsFor(sls!, LOGSTORE).filter((row) => row.get("request_id") === requestId);
    expect(rows.map((row) => ({
      purpose: row.get("internal_call_purpose"), status: row.get("status_code"),
      input: row.get("prompt_tokens"), output: row.get("completion_tokens"),
    }))).toEqual(expect.arrayContaining([
      { purpose: "headroom_redrive", status: "200", input: "17", output: "3" },
      { purpose: undefined, status: "200", input: "37", output: "7" },
    ]));
    expect(rows).toHaveLength(2);
  }

  test.for(SURFACES)("$wire re-drives on the same provider wire and bills each round once", async (surface, ctx) => {
    if (!app) return ctx.skip();
    const { wire, model, path, entry } = surface;
    const metricsBefore = await scrapeMetrics(app.metricsUrl);
    const response = await generate(surface, entry, { key: wire === "responses" ? RESPONSES_KEY : CALLER_KEY });
    const text = await response.text();
    expect(response.status, text).toBe(200);
    expect(text).toContain(FINAL);
    expect(text).not.toContain(RETRIEVE);
    expect(text).not.toContain(HASH);
    expect(JSON.parse(text).usage).toMatchObject(usage(wire, 54, 10));

    expect(headroom.calls.map((c) => [c.method, c.path, c.headers.authorization])).toEqual([
      ["POST", "/v1/compress", `Bearer ${HEADROOM_TOKEN}`],
      ["POST", "/v1/compress/response", `Bearer ${HEADROOM_TOKEN}`],
      ["POST", "/v1/compress/response", `Bearer ${HEADROOM_TOKEN}`],
    ]);
    const [compress, first, second] = headroom.calls;
    expect(compress.body).toMatchObject({
      model, config: { mode: "ccr" },
      gateway: { can_redrive: true, can_relay_response: true, session_affinity: true },
    });
    if (wire === "messages") expect(compress.body.config).toMatchObject({ frozen_message_count: 1 });
    expectMasked(compress.body);
    expect(JSON.stringify(compress.body)).toContain(DIAGNOSTIC);
    expect(first.body).toMatchObject({ status: 200, round: 0, usage: usage(wire, 17, 3) });
    expect(second.body).toMatchObject({ status: 200, round: 1, usage: usage(wire, 37, 7) });
    expect(first.body.turn_id).toEqual(expect.any(String));
    expect(second.body.turn_id).toBe(first.body.turn_id);
    expect(JSON.stringify(first.body.response)).toContain(RETRIEVE);
    expect(JSON.stringify(second.body.response)).toContain(FINAL);

    expect(upstream.calls.map((c) => [c.method, c.path, c.body.model])).toEqual([
      ["POST", path, model], ["POST", path, model],
    ]);
    const [compressed, redrive] = upstream.calls;
    for (const call of upstream.calls) {
      expect(wire === "messages" ? call.headers["x-api-key"] : call.headers.authorization)
        .toBe(wire === "messages" ? MODEL_TOKEN : `Bearer ${MODEL_TOKEN}`);
      expectMasked(call.body);
      expect(JSON.stringify(call.body)).toContain(SYSTEM);
      expect(JSON.stringify(call.body)).toContain(ASSISTANT_HISTORY);
    }
    expect(JSON.stringify(compressed.body)).toContain(SUMMARY);
    expect(JSON.stringify(compressed.body)).not.toContain(DIAGNOSTIC);
    expect(JSON.stringify(compressed.body.tools)).toContain(RETRIEVE);
    expect(JSON.stringify(compressed.body.tools)).toContain("read_logs");
    if (wire === "messages") expect(compressed.body).toMatchObject({ max_tokens: 320, messages: expect.arrayContaining([
      { role: "user", content: [{ type: "text", text: PREFIX, cache_control: { type: "ephemeral" } }] },
    ]) });
    if (wire === "responses") expect(compressed.body.input).toEqual(expect.arrayContaining([
      { type: "reasoning", encrypted_content: REASONING, summary: [] },
    ]));
    expect(JSON.stringify(redrive.body)).toContain(DIAGNOSTIC);

    const metricsAfter = await scrapeMetrics(app.metricsUrl);
    for (const [phase, tokens] of Object.entries(TOKENS)) {
      expect(metricDelta(metricsBefore, metricsAfter, `aisix_headroom_tokens_${phase}_total`)).toBe(tokens);
    }
    expect(metricDelta(metricsBefore, metricsAfter, "aisix_guardrail_latency_seconds_count", {
      guardrail: "active-headroom", kind: "headroom",
    })).toBeGreaterThan(0);

    await expectBilledRounds(response.headers.get("x-aisix-request-id"));
  });

  test.for([
    { label: "caller bypass", surface: CHAT, entry: CHAT.entry, bypass: true },
    { label: "unattached definition", surface: CHAT, entry: UNATTACHED },
    { label: "disabled definition", surface: CHAT, entry: DISABLED },
    { label: "different API key", surface: SURFACES[2], entry: SURFACES[2].entry },
  ])("$label leaves the redacted transcript uncompressed", async ({ surface, entry, bypass }, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(surface, entry, { bypass });
    expect(response.status, await response.text()).toBe(200);
    expect(headroom.calls).toHaveLength(0);
    expect(upstream.calls).toHaveLength(1);
    expectMasked(upstream.calls[0].body);
    expect(JSON.stringify(upstream.calls[0].body)).toContain(DIAGNOSTIC);
  });

  test("input blocking stops both external calls", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, CHAT.entry, { blocked: true });
    expect(response.status, await response.text()).toBe(422);
    expect(headroom.calls).toHaveLength(0);
    expect(upstream.calls).toHaveLength(0);
  });

  test("streams compressed Chat chunks before the provider finishes, without a CCR turn", async (ctx) => {
    if (!app) return ctx.skip();
    let response: Response;
    let text = "";
    const decoder = new TextDecoder();
    try {
      response = await generate(CHAT, CHAT.entry, { stream: true, signal: AbortSignal.timeout(10_000) });
      expect(response.status).toBe(200);
      expect(response.headers.get("content-type")).toContain("text/event-stream");
      const reader = response.body!.getReader();
      while (!text.includes(STREAM_FIRST)) {
        const chunk = await reader.read();
        if (chunk.done) break;
        text += decoder.decode(chunk.value, { stream: true });
      }
      expect(text).toContain(STREAM_FIRST);
      finishStream();
      for (;;) {
        const chunk = await reader.read();
        if (chunk.done) break;
        text += decoder.decode(chunk.value, { stream: true });
      }
    } finally {
      finishStream();
    }
    expect(text).toContain(STREAM_LAST);
    expect(text).toContain("data: [DONE]");
    const chunks = text.split("\n").filter((line) => line.startsWith("data: {"))
      .map((line) => JSON.parse(line.slice(6)));
    expect(chunks).toContainEqual(expect.objectContaining({ usage: STREAM_USAGE }));
    expect(headroom.calls.map((c) => c.path)).toEqual(["/v1/compress"]);
    expect(headroom.calls[0].body).toMatchObject({
      stream: true, gateway: { can_redrive: false, can_relay_response: false },
    });
    const config = headroom.calls[0].body.config as { mode?: string } | undefined;
    expect(config?.mode).not.toBe("ccr");
    expect(upstream.calls).toHaveLength(1);
    expect(upstream.calls[0].body.stream).toBe(true);
    const sent = JSON.stringify(upstream.calls[0].body);
    expect(sent).toContain(SUMMARY);
    expect(sent).not.toContain(RETRIEVE);
    expect(sent).not.toContain(HASH);
    expect(sent).not.toContain(DIAGNOSTIC);
  });

  test.for(failures)("$entry returns $status when compression fails", async ({ entry, model, status, failOpen }, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, entry);
    const text = await response.text();
    expect(response.status, text).toBe(status);
    expect(headroom.calls.map((c) => [c.path, c.body.model])).toEqual([["/v1/compress", model]]);
    expectMasked(headroom.calls[0].body);
    expect(upstream.calls).toHaveLength(failOpen ? 1 : 0);
    if (failOpen) {
      expectMasked(upstream.calls[0].body);
      expect(JSON.stringify(upstream.calls[0].body)).toContain(DIAGNOSTIC);
    }
  });
});
