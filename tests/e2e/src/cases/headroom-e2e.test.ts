import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, beforeEach, describe, expect, test } from "vitest";
import {
  ASSISTANT_HISTORY, DEFERRED_APPLICATION_CALL, DIAGNOSTIC, DUPLICATE_CALL, DUPLICATE_RESULT,
  EMAIL, FAILED_RELAY, FINAL, FINAL_APPLICATION_CALL, HASH, HEADROOM_TOKEN, INVALID, LARGE_BODY,
  LOGS, MASKED_PROMPT, MISSING_USAGE, MIXED_TOOLS, MODEL_TOKEN, NO_MARKERS, PARTIAL_USAGE, PREFIX,
  RATE_LIMITED, REASONING, RESPONSES_BRIDGED_MODEL, RESPONSES_REASONING, RETRIEVE, STREAM_FIRST,
  STREAM_LAST, STREAM_USAGE, SUMMARY, SURFACES, SYSTEM, TOKENS, TRUNCATED_BODY, UNAVAILABLE,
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
const CACHED_CHAT = "headroom-cached-chat";
const WILDCARD = "headroom-wildcard/*";
const BRIDGED_RESPONSES = "headroom-responses-via-chat";
const HEADROOM_APPLIED = { kind: "headroom", hook: "input" };
const mixedEntry = (surface: Surface) => `${surface.entry}-mixed-tools`;

const failures = [
  { model: UNAVAILABLE, label: "unavailable", failOpen: false, status: 502 },
  { model: INVALID, label: "invalid", failOpen: false, status: 502 },
  { model: UNAVAILABLE, label: "unavailable", failOpen: true, status: 200 },
  { model: INVALID, label: "invalid", failOpen: true, status: 200 },
  { model: CHAT.model, label: "missing-endpoint", failOpen: false, status: 502 },
  { model: CHAT.model, label: "missing-endpoint", failOpen: true, status: 200 },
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
      exposeDebugHeaders: true,
      extraEnv: { SLS_CRED_MOCK_AK_ID: "fixture-ak", SLS_CRED_MOCK_AK_SECRET: "fixture-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "headroom-usage", enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "headroom-e2e", logstore: LOGSTORE, credential_ref: "mock", content_mode: "metadata_only",
    });

    const openai = await seed.createProviderKey({
      display_name: "headroom-fixture-openai", api_key: MODEL_TOKEN, api_base: `${upstream.baseUrl}/v1`,
      tags: { billing: "headroom-provider-key" },
    });
    const anthropic = await seed.createProviderKey({
      display_name: "headroom-fixture-anthropic", api_key: MODEL_TOKEN, api_base: upstream.baseUrl,
      provider: "anthropic", adapter: "anthropic",
    });
    const chatOnly = await seed.createProviderKey({
      display_name: "headroom-fixture-chat-only", api_key: MODEL_TOKEN, api_base: `${upstream.baseUrl}/v1`,
      apis: {},
    });
    const direct = (entry: string, model: string, provider = "openai") => seed.createModel({
      display_name: entry, provider, model_name: model,
      provider_key_id: provider === "anthropic" ? anthropic.id : openai.id,
      tags: { billing: entry },
    });
    const unattached = await direct(UNATTACHED, CHAT.model);
    await direct(SURFACES[2].entry, SURFACES[2].model);
    const disabled = await direct(DISABLED, CHAT.model);
    const messages = await direct(SURFACES[1].entry, SURFACES[1].model, "anthropic");
    const group = await seed.createModel({
      display_name: CHAT.entry, routing: { strategy: "failover", targets: [{ model_id: unattached.id }] },
      tags: { billing: CHAT.entry },
    });
    const cached = await direct(CACHED_CHAT, CHAT.model);
    const bridged = await seed.createModel({
      display_name: BRIDGED_RESPONSES, provider: "openai", model_name: RESPONSES_BRIDGED_MODEL,
      provider_key_id: chatOnly.id,
    });
    await seed.createCachePolicy({ name: "headroom-cache", applies_to: `model:${CACHED_CHAT}`, enabled: true });

    const headroomRule = (name: string, overrides: Record<string, unknown> = {}) => seed.createGuardrail({
      name, kind: "headroom", enabled: true, hook_point: "input", api_base: headroom.baseUrl,
      api_key: HEADROOM_TOKEN, timeout_ms: 3_000, ...overrides,
    }, { attach: false });
    const active = await headroomRule("active-headroom", { ccr_retrieval: true });
    await seed.attachGuardrailToModel(active.id, group.id);
    await seed.attachGuardrailToModel(active.id, messages.id);
    await seed.attachGuardrailToModel(active.id, cached.id);
    await seed.attachGuardrailToModel(active.id, bridged.id);
    for (const surface of SURFACES.slice(0, 2)) {
      const model = await direct(mixedEntry(surface), MIXED_TOOLS, surface.wire === "messages" ? "anthropic" : "openai");
      await seed.attachGuardrailToModel(active.id, model.id);
    }
    const wildcard = await direct(WILDCARD, "*");
    await seed.attachGuardrailToModel(active.id, wildcard.id);
    for (const name of [
      NO_MARKERS, PARTIAL_USAGE, MISSING_USAGE, FAILED_RELAY, DUPLICATE_CALL, DUPLICATE_RESULT,
      RATE_LIMITED, TRUNCATED_BODY, LARGE_BODY,
    ]) {
      const model = await direct(name, name);
      await seed.attachGuardrailToModel(active.id, model.id);
    }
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
      const policy = c.label === "missing-endpoint"
        ? await headroomRule(c.entry, { api_base: undefined, fail_open: c.failOpen })
        : c.failOpen ? open : closed;
      await seed.attachGuardrailToModel(policy.id, model.id);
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
    parallelTools?: boolean | null; noHistory?: boolean;
  } = {}) {
    const key = options.key ?? CALLER_KEY;
    const headers: Record<string, string> = { "content-type": "application/json" };
    if (surface.wire === "messages") headers["x-api-key"] = key;
    else headers.authorization = `Bearer ${key}`;
    if (options.bypass) headers["x-headroom-bypass"] = "true";
    const body = generationRequest(surface, entry, options.stream ?? false);
    if (options.parallelTools === null) delete body.parallel_tool_calls;
    else if (options.parallelTools !== undefined) body.parallel_tool_calls = options.parallelTools;
    if (options.noHistory) body.messages = [{ role: "user", content: "Check the latest log." }];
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

  async function billedRows(requestId: string | null) {
    expect(requestId).toBeTruthy();
    const proxy = new ProxyClient(app!.proxyUrl, CALLER_KEY);
    const barrier = await proxy.chat({ model: UNATTACHED, messages: [{ role: "user", content: "usage export barrier" }] });
    expect(barrier.status).toBe(200);
    expect(barrier.requestId).toBeTruthy();
    await waitForSlsLog(sls!, LOGSTORE, (row) => row.get("request_id") === barrier.requestId, "usage export barrier");

    return slsLogsFor(sls!, LOGSTORE).filter((row) => row.get("request_id") === requestId);
  }

  function applied(row: Map<string, string> | undefined): unknown[] {
    return JSON.parse(row?.get("applied_guardrails") ?? "[]");
  }

  async function expectBilledRounds(requestId: string | null, wire: Surface["wire"]) {
    const rows = await billedRows(requestId);
    expect(rows.map((row) => ({
      purpose: row.get("internal_call_purpose"), status: row.get("status_code"),
      input: row.get("prompt_tokens"), output: row.get("completion_tokens"),
    }))).toEqual(expect.arrayContaining([
      { purpose: "headroom_redrive", status: "200", input: "17", output: "3" },
      { purpose: undefined, status: "200", input: "37", output: "7" },
    ]));
    expect(rows).toHaveLength(2);
    const child = rows.find((row) => row.get("internal_call_purpose") === "headroom_redrive");
    expect(applied(child)).toEqual([]);
    const final = rows.find((row) => !row.get("internal_call_purpose"));
    expect(applied(final)).toEqual(expect.arrayContaining([
      HEADROOM_APPLIED,
      { kind: "pii", hook: "input" },
    ]));
    if (wire === "chat") {
      expect(child?.get("resource_tags.requested_model.billing")).toBe(CHAT.entry);
      expect(child?.get("resource_tags.model.billing")).toBe(UNATTACHED);
      expect(child?.get("resource_tags.provider_key.billing")).toBe("headroom-provider-key");
    }
    if (wire === "messages") {
      expect(child?.get("cache_creation_5m_tokens")).toBe("5");
      expect(child?.get("cache_creation_1h_tokens")).toBe("7");
    }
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
    const answer = JSON.parse(text);
    expect(answer.usage).toMatchObject(usage(wire, 54, 10, wire === "responses" ? 74 : 64));
    if (wire === "messages") expect(answer.usage).toMatchObject({
      cache_creation_input_tokens: 12, cache_read_input_tokens: 8,
      cache_creation: { ephemeral_5m_input_tokens: 5, ephemeral_1h_input_tokens: 7 },
    });
    if (wire === "responses") {
      expect(answer.tools).toEqual([
        { type: "function", name: "read_logs", parameters: { type: "object", properties: {} } },
      ]);
      expect(answer.usage.input_tokens_details).toMatchObject({
        cache_write_tokens: 20,
        cache_write_tokens_details: { ttl_30m_tokens: 20, ttl_12h_tokens: 0 },
      });
    }

    expect(headroom.calls.map((c) => [c.method, c.path, c.headers.authorization])).toEqual([
      ["POST", "/v1/compress", `Bearer ${HEADROOM_TOKEN}`],
      ["POST", "/v1/compress/response", `Bearer ${HEADROOM_TOKEN}`],
      ["POST", "/v1/compress/response", `Bearer ${HEADROOM_TOKEN}`],
    ]);
    const [compress, first, second] = headroom.calls;
    expect(compress.body).toMatchObject({
      model, config: { mode: "ccr" },
      gateway: { can_redrive: true, can_relay_response: false, session_affinity: true },
    });
    if (wire === "messages") expect(compress.body.config).toMatchObject({ frozen_message_count: 1 });
    if (wire === "responses") {
      expect(compress.body).not.toHaveProperty("input");
      expect(compress.body.messages).toEqual(expect.arrayContaining([
        { role: "tool", tool_call_id: "call_read_logs", content: LOGS },
      ]));
    }
    expectMasked(compress.body);
    expect(JSON.stringify(compress.body)).toContain(DIAGNOSTIC);
    expect(first.body).toMatchObject({ status: 200, round: 0, usage: usage(wire, 17, 3, wire === "responses" ? 24 : 20) });
    expect(second.body).toMatchObject({ status: 200, round: 1, usage: usage(wire, 37, 7, wire === "responses" ? 50 : 44) });
    expect(first.body.turn_id).toEqual(expect.any(String));
    expect(second.body.turn_id).toBe(first.body.turn_id);
    expect(JSON.stringify(first.body.response)).toContain(RETRIEVE);
    if (wire === "responses") {
      expect(first.body.response).toMatchObject({
        object: "chat.completion",
        choices: [{ message: { tool_calls: [{ id: `call_${RETRIEVE}`, function: { name: RETRIEVE } }] } }],
      });
      expect(JSON.stringify(first.body.response)).not.toContain(RESPONSES_REASONING.encrypted_content);
      expect(second.body.response).toMatchObject({ choices: [{ finish_reason: "stop" }] });
    } else {
      expect(JSON.stringify(second.body.response)).toContain(FINAL);
    }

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
    if (wire === "responses") {
      expect(compressed.body).not.toHaveProperty("messages");
      expect(compressed.body.input).toEqual(expect.arrayContaining([
        { type: "reasoning", encrypted_content: REASONING, summary: [] },
      ]));
      const initial = compressed.body.input as unknown[];
      expect((redrive.body.input as unknown[]).slice(0, initial.length)).toEqual(initial);
      expect((redrive.body.input as unknown[]).slice(initial.length)).toEqual([
        RESPONSES_REASONING,
        {
          type: "function_call", id: "fc_headroom", status: "completed", name: RETRIEVE,
          call_id: `call_${RETRIEVE}`, arguments: JSON.stringify({ hash: HASH }),
        },
        { type: "function_call_output", call_id: `call_${RETRIEVE}`, output: expect.any(String) },
      ]);
    }
    const retrieved = wire === "responses"
      ? (redrive.body.input as Array<{ output?: string }>).at(-1)?.output
      : wire === "messages"
        ? (redrive.body.messages as Array<{ content?: Array<{ content?: string }> }>).at(-1)?.content?.[0]?.content
        : (redrive.body.messages as Array<{ content?: string }>).at(-1)?.content;
    expect(JSON.parse(retrieved ?? "").original_content).toBe(LOGS);

    const metricsAfter = await scrapeMetrics(app.metricsUrl);
    for (const [phase, tokens] of Object.entries(TOKENS)) {
      expect(metricDelta(metricsBefore, metricsAfter, `aisix_headroom_tokens_${phase}_total`)).toBe(tokens);
    }
    expect(metricDelta(metricsBefore, metricsAfter, "aisix_guardrail_latency_seconds_count", {
      guardrail: "active-headroom", kind: "headroom",
    })).toBeGreaterThan(0);
    if (wire === "responses") expect(metricDelta(metricsBefore, metricsAfter, "aisix_llm_input_tokens_total", {
      endpoint: path, provider: "openai", upstream_model: model,
    })).toBe(54);

    await expectBilledRounds(response.headers.get("x-aisix-request-id"), wire);
  });

  test.for([true, null])("Responses with application tools and parallel_tool_calls %s uses marker-free compression", async (parallelTools, ctx) => {
    if (!app) return ctx.skip();
    const surface = SURFACES[2];
    const response = await generate(surface, surface.entry, { key: RESPONSES_KEY, parallelTools });
    expect(response.status).toBe(200);
    expect((await response.json()).usage).toMatchObject(usage("responses", 37, 7));
    expect(headroom.calls.map((call) => call.path)).toEqual(["/v1/compress"]);
    expect(headroom.calls[0].body.gateway).toMatchObject({ can_redrive: false, can_relay_response: false });
    expect(upstream.calls).toHaveLength(1);
    expect(upstream.calls[0].body.parallel_tool_calls).toBe(parallelTools ?? undefined);
    expect(JSON.stringify(upstream.calls[0].body)).toContain(SUMMARY);
    expect(JSON.stringify(upstream.calls[0].body)).not.toContain(RETRIEVE);
  });

  test("a buffered turn with no retrieval markers skips the response relay", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, NO_MARKERS);
    expect(response.status).toBe(200);
    expect(headroom.calls.map((call) => call.path)).toEqual(["/v1/compress"]);
    expect(headroom.calls[0].body.gateway).toMatchObject({ can_redrive: true, can_relay_response: false });
    expect(upstream.calls).toHaveLength(1);
  });

  test("bridged Responses combines cache writes reported by its Chat provider", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(SURFACES[2], BRIDGED_RESPONSES);
    const body = await response.json();
    expect(response.status, JSON.stringify(body)).toBe(200);
    expect(upstream.calls.map((call) => call.path)).toEqual([CHAT.path, CHAT.path]);
    expect(body.usage.input_tokens_details).toMatchObject({
      cache_write_tokens: 13,
      cache_write_tokens_details: { ttl_12h_tokens: 13 },
    });
    expect(body.usage.input_tokens_details.cache_write_tokens_details).not.toHaveProperty("ttl_30m_tokens");
  });

  test.for(SURFACES.slice(0, 2))("$wire re-plans an application tool after retrieving context", async (surface, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(surface, mixedEntry(surface));
    const body = await response.text();
    expect(response.status, body).toBe(200);
    expect(body).toContain(FINAL_APPLICATION_CALL);
    expect(body).not.toContain(RETRIEVE);
    expect(JSON.stringify(headroom.calls[1].body.response)).toContain(DEFERRED_APPLICATION_CALL);
    expect(upstream.calls).toHaveLength(2);
    expect(JSON.stringify(upstream.calls[1].body)).toContain(DIAGNOSTIC);
    expect(JSON.stringify(upstream.calls[1].body)).not.toContain(DEFERRED_APPLICATION_CALL);
  });

  test("redrive metrics collapse both names of a wildcard-served model", async (ctx) => {
    if (!app) return ctx.skip();
    const before = await scrapeMetrics(app.metricsUrl);
    const alias = WILDCARD.replace("*", "caller-alias");
    const response = await generate(CHAT, alias);
    expect(response.status, await response.text()).toBe(200);
    expect(upstream.calls.map((call) => call.body.model)).toEqual(["caller-alias", "caller-alias"]);
    const after = await scrapeMetrics(app.metricsUrl);
    const metric = "aisix_llm_input_tokens_total";
    const labels = { endpoint: CHAT.path, model: WILDCARD, upstream_model: "*" };
    expect(metricDelta(before, after, metric, labels)).toBe(54);
    expect(metricDelta(before, after, metric, { endpoint: CHAT.path, model: alias })).toBe(0);
    expect(metricDelta(before, after, metric, { endpoint: CHAT.path, upstream_model: "caller-alias" })).toBe(0);
  });

  test("a CCR provider 429 passes through without a response relay", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, RATE_LIMITED);
    expect(response.status).toBe(429);
    expect((await response.json()).error.message).toBe("fixture provider throttled");
    expect(headroom.calls.map((call) => call.path)).toEqual(["/v1/compress"]);
    expect(upstream.calls).toHaveLength(1);
  });

  test.for([TRUNCATED_BODY, LARGE_BODY])("%s keeps the provider body-error classification", async (model, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, model);
    expect(response.status).toBe(502);
    expect((await response.json()).error.type).toBe("upstream_decode_error");
    expect(headroom.calls.map((call) => call.path)).toEqual(["/v1/compress"]);
    expect(upstream.calls).toHaveLength(1);
    const rows = await billedRows(response.headers.get("x-aisix-request-id"));
    expect(rows).toHaveLength(1);
    expect(rows[0].get("error_class")).toBe("upstream_decode");
    expect(rows[0].get("provider_request_id")).toBe(model);
  });

  test.for([DUPLICATE_CALL, DUPLICATE_RESULT])("%s cannot reach a second provider call", async (model, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, model);
    expect(response.status).toBe(502);
    expect(upstream.calls).toHaveLength(1);
  });

  test("the chat cache replays the combined usage without another model call", async (ctx) => {
    if (!app) return ctx.skip();
    const first = await generate(CHAT, CACHED_CHAT);
    expect(first.status).toBe(200);
    expect((await first.json()).usage).toMatchObject(usage("chat", 54, 10));
    const replay = await generate(CHAT, CACHED_CHAT);
    expect(replay.status).toBe(200);
    expect(replay.headers.get("x-aisix-cache")).toBe("hit");
    expect((await replay.json()).usage).toMatchObject(usage("chat", 54, 10));
    expect(headroom.calls).toHaveLength(3);
    expect(upstream.calls).toHaveLength(2);
    const rows = await billedRows(replay.headers.get("x-aisix-request-id"));
    expect(rows).toHaveLength(1);
    expect(applied(rows[0])).not.toContainEqual(HEADROOM_APPLIED);
  });

  test("Headroom is absent from usage when the request has no eligible history", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, CHAT.entry, { noHistory: true });
    expect(response.status, await response.text()).toBe(200);
    expect(headroom.calls).toHaveLength(0);
    const rows = await billedRows(response.headers.get("x-aisix-request-id"));
    expect(rows).toHaveLength(1);
    expect(applied(rows[0])).not.toContainEqual(HEADROOM_APPLIED);
  });

  test.for([PARTIAL_USAGE, MISSING_USAGE])("a %s redrive estimates missing counters on that round", async (model, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, model);
    expect(response.status).toBe(200);
    const usage = (await response.json()).usage;
    const rows = await billedRows(response.headers.get("x-aisix-request-id"));
    expect(rows).toHaveLength(2);
    const child = rows.find((row) => row.get("internal_call_purpose") === "headroom_redrive");
    const last = rows.find((row) => !row.get("internal_call_purpose"));
    expect(last?.get("prompt_tokens")).toBe("37");
    expect(last?.get("completion_tokens")).toBe("7");
    expect(child?.get("usage_estimated")).toBe("true");
    const prompt = Number(child?.get("prompt_tokens"));
    const completion = Number(child?.get("completion_tokens"));
    expect(prompt).toBeGreaterThan(0);
    expect(prompt).toBeLessThan(500);
    if (model === PARTIAL_USAGE) expect(completion).toBe(0);
    else expect(completion).toBeGreaterThan(0);
    expect(usage).toMatchObject({
      prompt_tokens: 37 + prompt, completion_tokens: 7 + completion,
      total_tokens: 44 + prompt + completion,
    });
  });

  test("a failed response relay still records the completed provider call once", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, FAILED_RELAY);
    const text = await response.text();
    expect(response.status, text).toBe(502);
    expect(text).not.toContain(RETRIEVE);
    expect(upstream.calls).toHaveLength(1);

    const rows = await billedRows(response.headers.get("x-aisix-request-id"));
    expect(rows).toHaveLength(2);
    const child = rows.find((row) => row.get("internal_call_purpose") === "headroom_redrive");
    expect(child?.get("status_code")).toBe("200");
    expect(child?.get("usage_estimated")).toBe("true");
    expect(Number(child?.get("prompt_tokens"))).toBeGreaterThan(0);
    expect(Number(child?.get("completion_tokens"))).toBeGreaterThan(0);
    const terminal = rows.find((row) => !row.get("internal_call_purpose"));
    expect(terminal?.get("status_code")).toBe("502");
    expect(Number(terminal?.get("prompt_tokens") ?? "0")).toBe(0);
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
    if (bypass) {
      const rows = await billedRows(response.headers.get("x-aisix-request-id"));
      expect(rows).toHaveLength(1);
      expect(applied(rows[0])).not.toContainEqual(HEADROOM_APPLIED);
    }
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

  test.for(failures)("$entry returns $status when compression fails", async ({ entry, model, label, status, failOpen }, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, entry);
    const text = await response.text();
    expect(response.status, text).toBe(status);
    if (label === "missing-endpoint") {
      expect(headroom.calls).toHaveLength(0);
    } else {
      expect(headroom.calls.map((c) => [c.path, c.body.model])).toEqual([["/v1/compress", model]]);
      expectMasked(headroom.calls[0].body);
    }
    expect(upstream.calls).toHaveLength(failOpen ? 1 : 0);
    if (failOpen) {
      expectMasked(upstream.calls[0].body);
      expect(JSON.stringify(upstream.calls[0].body)).toContain(DIAGNOSTIC);
    }
    if (label === "unavailable" && !failOpen) {
      const rows = await billedRows(response.headers.get("x-aisix-request-id"));
      expect(rows).toHaveLength(1);
      expect(applied(rows[0])).toContainEqual(HEADROOM_APPLIED);
    }
  });
});
