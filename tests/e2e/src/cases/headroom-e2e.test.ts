import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, beforeEach, describe, expect, test } from "vitest";
import {
  ASSISTANT_HISTORY, CLAUDE_ON_CHAT, CLIENT_MARKER, DEFERRED_APPLICATION_CALL, DIAGNOSTIC, DUPLICATE_CALL, DUPLICATE_RESULT,
  EMAIL, EXPIRED_TURN, FAILED_RELAY, FINAL, FINAL_APPLICATION_CALL, FINAL_MISSING_USAGE, HASH, HEADROOM_TOKEN, INVALID, LARGE_BODY,
  LOGS, MASKED_PROMPT, MISSING_USAGE, MIXED_TOOLS, MODEL_TOKEN, NO_MARKERS, PARTIAL_USAGE, PREFIX,
  RATE_LIMITED, REASONING, RESPONSES_BRIDGED_MODEL, RESPONSES_REASONING, RETRIEVE, RETRIEVED_EXCERPT,
  SLOW_PROVIDER, SLOW_PROVIDER_BODY, SLOW_RELAY, STREAM_FIRST, STREAM_LAST, STREAM_USAGE, SUMMARY, SURFACES, SYSTEM,
  TOKENS, TRUNCATED_BODY, TRUNCATED_TEXT, TRUNCATED_TOOL, UNAVAILABLE,
  exchange, generationRequest, startHeadroomFixture, startHeadroomModelFixture, usage, type Surface,
} from "../harness/headroom-fixture.js";
import {
  EtcdClient, ProxyClient, SeedClient, metricDelta, scrapeMetrics, slsLogsFor, spawnApp, startMockSls,
  waitConfigPropagation, waitForLogLine, waitForSlsLog, type MockSls, type SpawnedApp,
} from "../harness/index.js";

const CALLER_KEY = "sk-headroom-e2e-caller";
const RESPONSES_KEY = "sk-headroom-e2e-key-scope";
const LOGICAL_KEY = "sk-headroom-e2e-logical-request-quota";
const SHARED_QUOTA_KEY = "sk-headroom-e2e-shared-quota";
const sha256 = (key: string) => createHash("sha256").update(key).digest("hex");
const LOGSTORE = "headroom-e2e";
const UNATTACHED = "headroom-unattached";
const DISABLED = "headroom-disabled";
const BLOCKED = "blocked synthetic prompt";
const CHAT = SURFACES[0];
const CACHED_CHAT = "headroom-cached-chat";
const WILDCARD = "headroom-wildcard/*";
const BRIDGED_RESPONSES = "headroom-responses-via-chat";
const BRIDGED_MESSAGES = "headroom-responses-via-messages";
const AUTO_CACHED_CLAUDE = "headroom-auto-cached-claude";
const AUTO_CACHED_CONVERSE = "headroom-auto-cached-converse";
const PROTECTED_TRUNCATION = "headroom-protected-truncation";
const LIMITED_MEMBER = "headroom-limited-member";
const LIMITED_PROVIDER_KEY = "headroom-limited-provider-key";
const DIRECT_SHARED_QUOTA = "headroom-direct-shared-quota";
const DIRECT_CALLER_QUOTAS = [
  { entry: "headroom-direct-caller-tag", dimension: "model_tag:tier", value: "gold", tags: { tier: "gold" }, groupBy: ["api_key"] },
  { entry: "headroom-direct-caller-name", dimension: "model_name", value: "headroom-direct-caller-name", tags: {}, groupBy: ["api_key"] },
  { entry: DIRECT_SHARED_QUOTA, dimension: "model", tags: {}, nextKey: SHARED_QUOTA_KEY },
];
const CARRIER_ON = "headroom-projected-on";
const CARRIER_OFF = "headroom-projected-off";
const HEADROOM_APPLIED = { kind: "headroom", hook: "input" };
const mixedEntry = (surface: Surface) => `${surface.entry}-mixed-tools`;
const finalUsageEntry = (surface: Surface) => `${surface.entry}-final-missing-usage`;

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
  // Records what Bedrock Converse receives; the reply is of no interest.
  let converse: Server;
  const converseBodies: any[] = [];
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
      logLevel: "info",
      extraEnv: { SLS_CRED_MOCK_AK_ID: "fixture-ak", SLS_CRED_MOCK_AK_SECRET: "fixture-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "headroom-usage", enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "headroom-e2e", logstore: LOGSTORE, credential_ref: "mock", content_mode: "full",
    });

    const openai = await seed.createProviderKey({
      display_name: "headroom-fixture-openai", api_key: MODEL_TOKEN, api_base: `${upstream.baseUrl}/v1`,
      tags: { billing: "headroom-provider-key" },
    });
    const anthropic = await seed.createProviderKey({
      display_name: "headroom-fixture-anthropic", api_key: MODEL_TOKEN, api_base: upstream.baseUrl,
      provider: "anthropic", adapter: "anthropic",
    });
    converse = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (chunk: Buffer) => chunks.push(chunk));
      req.on("end", () => {
        converseBodies.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
        res.writeHead(400, { "content-type": "application/json" });
        res.end(JSON.stringify({ message: "recorded" }));
      });
    });
    await new Promise<void>((resolve) => converse.listen(0, "127.0.0.1", resolve));
    const bedrock = await seed.createProviderKey({
      display_name: "headroom-fixture-bedrock", provider: "bedrock", adapter: "bedrock",
      api_key: JSON.stringify({ access_key_id: "AKIA-headroom", secret_access_key: "sk-headroom", region: "us-west-2" }),
      api_base: `http://127.0.0.1:${(converse.address() as AddressInfo).port}`,
    });
    const chatOnly = await seed.createProviderKey({
      display_name: "headroom-fixture-chat-only", api_key: MODEL_TOKEN, api_base: `${upstream.baseUrl}/v1`,
      apis: {},
    });
    const direct = (entry: string, model: string, provider = "openai", overrides: Record<string, unknown> = {}) => seed.createModel({
      display_name: entry, provider, model_name: model,
      provider_key_id: provider === "anthropic" ? anthropic.id : openai.id,
      tags: { billing: entry }, ...overrides,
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
    const bridgedMessages = await direct(BRIDGED_MESSAGES, SURFACES[1].model, "anthropic");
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
    await seed.attachGuardrailToModel(active.id, bridgedMessages.id);
    const autoCached = await direct(AUTO_CACHED_CLAUDE, SURFACES[1].model, "anthropic", {
      auto_prompt_caching: { enabled: true },
    });
    const autoCachedConverse = await direct(AUTO_CACHED_CONVERSE, "us.anthropic.claude-sonnet-4-5-20250929-v1:0", "bedrock", {
      provider_key_id: bedrock.id, auto_prompt_caching: { enabled: true },
    });
    await seed.attachGuardrailToModel(active.id, autoCached.id);
    await seed.attachGuardrailToModel(active.id, autoCachedConverse.id);
    for (const surface of SURFACES.slice(0, 2)) {
      const model = await direct(mixedEntry(surface), MIXED_TOOLS, surface.wire === "messages" ? "anthropic" : "openai");
      await seed.attachGuardrailToModel(active.id, model.id);
    }
    const wildcard = await direct(WILDCARD, "*");
    await seed.attachGuardrailToModel(active.id, wildcard.id);
    for (const name of [
      NO_MARKERS, PARTIAL_USAGE, MISSING_USAGE, FAILED_RELAY, EXPIRED_TURN, CLAUDE_ON_CHAT, DUPLICATE_CALL, DUPLICATE_RESULT,
      RATE_LIMITED, TRUNCATED_BODY, TRUNCATED_TOOL, LARGE_BODY,
    ]) {
      const model = await direct(name, name);
      await seed.attachGuardrailToModel(active.id, model.id);
    }
    for (const surface of SURFACES) {
      const model = await direct(finalUsageEntry(surface), FINAL_MISSING_USAGE, surface.wire === "messages" ? "anthropic" : "openai");
      await seed.attachGuardrailToModel(active.id, model.id);
    }

    const truncated = await direct(PROTECTED_TRUNCATION, TRUNCATED_BODY);
    const outputRule = await seed.createGuardrail({
      name: "protect-truncated-output", kind: "keyword", enabled: true, hook_point: "output",
      patterns: [{ kind: "literal", value: "unrelated blocked keyword" }],
    }, { attach: false });
    await seed.attachGuardrailToModel(active.id, truncated.id);
    await seed.attachGuardrailToModel(outputRule.id, truncated.id);

    const budgeted = { timeout: 500, retries: 0, cooldown: { enabled: true, trigger_on_timeout: true } };
    const slowRelay = await direct("headroom-slow-relay-target", SLOW_RELAY, "openai", budgeted);
    const slowProvider = await direct(SLOW_PROVIDER, SLOW_PROVIDER, "openai", budgeted);
    const slowBody = await direct("headroom-slow-body-target", SLOW_PROVIDER_BODY, "openai", budgeted);
    const limited = await direct("headroom-limited-target", CHAT.model, "openai", {
      retries: 0, rate_limit: { rpm: 1, window_type: "sliding" },
    });
    for (const [name, modelId] of [
      [SLOW_RELAY, slowRelay.id], [SLOW_PROVIDER_BODY, slowBody.id], [LIMITED_MEMBER, limited.id],
    ]) {
      const routed = await seed.createModel({
        display_name: name,
        rate_limit: name === SLOW_RELAY ? { rpm: 1, rpd: 1 } : undefined,
        routing: { strategy: "failover", targets: [{ model_id: modelId }, { model_id: unattached.id }] },
      });
      await seed.attachGuardrailToModel(active.id, routed.id);
    }
    await seed.attachGuardrailToModel(active.id, slowProvider.id);

    const limitedKey = await seed.createProviderKey({
      display_name: "headroom-provider-with-request-quota", api_key: MODEL_TOKEN, api_base: `${upstream.baseUrl}/v1`,
      tags: { headroom_quota: "limited" },
    });
    const keyLimited = await direct(LIMITED_PROVIDER_KEY, CHAT.model, "openai", { provider_key_id: limitedKey.id });
    await seed.attachGuardrailToModel(active.id, keyLimited.id);
    await seed.createRateLimitPolicy({
      name: "headroom-provider-request-quota", enabled: true,
      conditions: [{ dimension: "provider_key_tag:headroom_quota", operator: "==", value: "limited" }],
      group_by: ["provider_key"], limits: { rpd: 1 },
    });
    for (const { entry, dimension, value, tags, groupBy } of DIRECT_CALLER_QUOTAS) {
      const callerLimited = await direct(entry, CHAT.model, "openai", { tags });
      await seed.attachGuardrailToModel(active.id, callerLimited.id);
      await seed.createRateLimitPolicy({
        name: `${entry}-policy`, enabled: true,
        conditions: [{ dimension, operator: "==", value: value ?? callerLimited.id }],
        group_by: groupBy, limits: { rpd: 1, window_type: "sliding" },
      });
    }

    for (const name of [CARRIER_ON, CARRIER_OFF]) {
      const row = await direct(name, CHAT.model);
      const rule = await seed.createGuardrail({
        name, kind: "pii", enabled: false, hook_point: "input", fail_open: false,
        custom_patterns: name === CARRIER_OFF
          ? [{ name: "inactive", regex: "Check the unusual record", action: "block" }] : undefined,
        headroom: name === CARRIER_ON ? {
          api_base: headroom.baseUrl, api_key: HEADROOM_TOKEN, timeout_ms: 3_000, ccr_retrieval: true,
        } : undefined,
      }, { attach: false });
      await seed.attachGuardrailToModel(rule.id, row.id);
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
    await seed.createApiKey({
      key_hash: sha256(LOGICAL_KEY), allowed_models: [SLOW_RELAY], rate_limit: { rpm: 1, rpd: 1 },
    });
    await seed.createApiKey({ key_hash: sha256(SHARED_QUOTA_KEY), allowed_models: [DIRECT_SHARED_QUOTA] });
    await seed.update("api_keys", responsesKeyID, {
      key_hash: sha256(RESPONSES_KEY), allowed_models: [SURFACES[2].entry],
    });
    for (const key of [CALLER_KEY, RESPONSES_KEY, SHARED_QUOTA_KEY]) {
      const proxy = new ProxyClient(app.proxyUrl, key);
      await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
    }
  });

  beforeEach(() => {
    if (app) {
      headroom.calls.length = 0;
      upstream.calls.length = 0;
      converseBodies.length = 0;
    }
  });

  afterAll(async () => {
    finishStream?.();
    await app?.exit();
    await Promise.all([headroom?.close(), upstream?.close(), sls?.close()]);
    converse?.close();
  });

  function generate(surface: Surface, entry: string = surface.entry, options: {
    key?: string; bypass?: boolean; stream?: boolean; blocked?: boolean; signal?: AbortSignal;
    parallelTools?: boolean | null; noHistory?: boolean; history?: (rows: unknown[]) => unknown[];
    extra?: Record<string, unknown>;
  } = {}) {
    const key = options.key ?? CALLER_KEY;
    const headers: Record<string, string> = { "content-type": "application/json" };
    if (surface.wire === "messages") headers["x-api-key"] = key;
    else headers.authorization = `Bearer ${key}`;
    if (options.bypass) headers["x-headroom-bypass"] = "true";
    const body = { ...generationRequest(surface, entry, options.stream ?? false), ...options.extra };
    if (options.parallelTools === null) delete body.parallel_tool_calls;
    else if (options.parallelTools !== undefined) body.parallel_tool_calls = options.parallelTools;
    if (options.noHistory) body.messages = [{ role: "user", content: "Check the latest log." }];
    if (options.blocked) body.messages = [...body.messages as unknown[], { role: "user", content: BLOCKED }];
    if (options.history) {
      const key = surface.wire === "responses" ? "input" : "messages";
      body[key] = options.history(body[key] as unknown[]);
    }
    return fetch(`${app!.proxyUrl}${surface.path}`, {
      method: "POST", headers, body: JSON.stringify(body), signal: options.signal,
    });
  }

  function expectMasked(body: unknown) {
    const text = JSON.stringify(body);
    expect(text).toContain(MASKED_PROMPT);
    expect(text).not.toContain(EMAIL);
  }

  // The current prompt is protected from compression, so Headroom never
  // receives it, masked or not.
  function expectPromptWithheld(body: unknown) {
    const text = JSON.stringify(body);
    expect(text).not.toContain(MASKED_PROMPT);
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

  async function expectBilledRounds(requestId: string | null, wire?: Surface["wire"]) {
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
        audio_tokens: 8, image_tokens: 0,
        cache_write_tokens: 20,
        cache_write_tokens_details: { ttl_30m_tokens: 20, ttl_12h_tokens: 0 },
      });
      expect(answer.usage.output_tokens_details).toMatchObject({ audio_tokens: 0, image_tokens: 2 });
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
    expectPromptWithheld(compress.body);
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

  test("bridged Responses projects additive Messages usage from both rounds", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(SURFACES[2], BRIDGED_MESSAGES);
    const body = await response.json();
    expect(response.status, JSON.stringify(body)).toBe(200);
    expect(upstream.calls.map((call) => call.path)).toEqual([SURFACES[1].path, SURFACES[1].path]);
    expect(body.usage).toMatchObject({
      input_tokens: 74, output_tokens: 10, total_tokens: 84,
      input_tokens_details: { cached_tokens: 8, cache_creation_tokens: 12 },
    });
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

  test.for([
    { entry: TRUNCATED_BODY, model: TRUNCATED_BODY, raw: true },
    { entry: PROTECTED_TRUNCATION, model: TRUNCATED_BODY, raw: false },
    { entry: TRUNCATED_TOOL, model: TRUNCATED_TOOL, raw: false },
    { entry: LARGE_BODY, model: LARGE_BODY, raw: false },
  ])("$entry keeps the provider body-error classification and safe capture", async ({ entry, model, raw }, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, entry);
    expect(response.status).toBe(502);
    expect((await response.json()).error.type).toBe("upstream_decode_error");
    expect(headroom.calls.map((call) => call.path)).toEqual(["/v1/compress"]);
    expect(upstream.calls).toHaveLength(1);
    const rows = await billedRows(response.headers.get("x-aisix-request-id"));
    expect(rows).toHaveLength(1);
    expect(rows[0].get("error_class")).toBe("upstream_decode");
    expect(rows[0].get("provider_request_id")).toBe(model);
    const content = rows[0].get("response") ?? "";
    if (raw) expect(content).toContain(TRUNCATED_TEXT);
    else expect(content).not.toContain(TRUNCATED_TEXT);
    expect(content).not.toContain(HASH);
  });

  test("a slow Headroom relay leaves the provider deadline and routing health independent", async (ctx) => {
    if (!app) return ctx.skip();
    const before = await scrapeMetrics(app.metricsUrl);
    const response = await generate(CHAT, SLOW_RELAY, { key: LOGICAL_KEY });
    expect(response.status, await response.text()).toBe(200);
    expect(upstream.calls.map((call) => call.body.model)).toEqual([SLOW_RELAY, SLOW_RELAY]);
    const after = await scrapeMetrics(app.metricsUrl);
    expect(metricDelta(before, after, "aisix_deployment_cooled_down_total", {
      model: "headroom-slow-relay-target",
    })).toBe(0);
  });

  test("a slow provider continuation still times out and cools the target", async (ctx) => {
    if (!app) return ctx.skip();
    const before = await scrapeMetrics(app.metricsUrl);
    const response = await generate(CHAT, SLOW_PROVIDER);
    expect(response.status, await response.text()).toBe(504);
    expect(upstream.calls.map((call) => call.body.model)).toEqual([SLOW_PROVIDER, SLOW_PROVIDER]);
    const after = await scrapeMetrics(app.metricsUrl);
    expect(metricDelta(before, after, "aisix_deployment_cooled_down_total", { model: SLOW_PROVIDER })).toBe(1);
  });

  test("a CCR provider body deadline after success headers fails over and cools the target", async (ctx) => {
    if (!app) return ctx.skip();
    const before = await scrapeMetrics(app.metricsUrl);
    const response = await generate(CHAT, SLOW_PROVIDER_BODY, { signal: AbortSignal.timeout(5_000) });
    const after = await scrapeMetrics(app.metricsUrl);
    expect({
      status: response.status,
      upstreamModels: upstream.calls.map((call) => call.body.model),
      cooldowns: metricDelta(before, after, "aisix_deployment_cooled_down_total", { model: "headroom-slow-body-target" }),
    }).toEqual({ status: 200, upstreamModels: [SLOW_PROVIDER_BODY, CHAT.model, CHAT.model], cooldowns: 1 });
    const failed = (await billedRows(response.headers.get("x-aisix-request-id"))).find((row) => row.get("status_code") === "504");
    expect(failed?.get("error_class")).toBe("timeout");
  });

  test.for([LIMITED_MEMBER, LIMITED_PROVIDER_KEY])("$s rejects redrive at the actual target quota", async (entry, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, entry);
    const body = await response.json();
    expect(response.status, JSON.stringify(body)).toBe(429);
    expect(body.error.type).toBe("rate_limit_exceeded");
    if (entry === LIMITED_PROVIDER_KEY) {
      expect(body.error.policy?.name).toBe("headroom-provider-request-quota");
    }
    expect(Number(response.headers.get("retry-after"))).toBeGreaterThan(0);
    expect(response.headers.get("x-ratelimit-limit")).toBe("1");
    expect(response.headers.get("x-ratelimit-remaining")).toBe("0");
    expect(response.headers.get("x-ratelimit-scope")).toBe(entry === LIMITED_PROVIDER_KEY ? "rpd" : "rpm");
    expect(upstream.calls).toHaveLength(1);
    const rows = await billedRows(response.headers.get("x-aisix-request-id"));
    expect(rows).toHaveLength(2);
    const child = rows.find((row) => row.get("internal_call_purpose") === "headroom_redrive");
    expect(child?.get("prompt_tokens")).toBe("17");
    expect(child?.get("completion_tokens")).toBe("3");
    const terminal = rows.find((row) => !row.get("internal_call_purpose"));
    expect(terminal?.get("status_code")).toBe("429");
    expect(Number(terminal?.get("prompt_tokens") ?? "0")).toBe(0);
  });

  test.for(DIRECT_CALLER_QUOTAS)("$dimension request quota allows both CCR rounds and rejects the next request", async ({ entry, nextKey }, ctx) => {
    if (!app) return ctx.skip();
    const first = await generate(CHAT, entry);
    const answer = await first.json();
    expect(first.status, JSON.stringify(answer)).toBe(200);
    expect(answer.usage).toMatchObject(usage("chat", 54, 10));
    expect(upstream.calls).toHaveLength(2);

    const next = await generate(CHAT, entry, { bypass: true, key: nextKey });
    expect(next.status).toBe(429);
    expect(await next.json()).toMatchObject({ error: { policy: { name: `${entry}-policy` } } });
    expect(next.headers.get("x-ratelimit-scope")).toBe("rpd");
    expect(upstream.calls).toHaveLength(2);
  });

  test("etcd activates the projected Headroom object and leaves a disabled PII row inactive", async (ctx) => {
    if (!app) return ctx.skip();
    const config = await fetch(`${app.metricsUrl}/status/config`).then((status) => status.json());
    expect(config.partially_compatible).not.toContainEqual(expect.objectContaining({
      resource_kind: "guardrails", field: "headroom",
    }));
    const disabled = await generate(CHAT, CARRIER_OFF);
    expect(disabled.status).toBe(200);
    expect(headroom.calls).toHaveLength(0);
    expect(upstream.calls).toHaveLength(1);
    expect(JSON.stringify(upstream.calls[0].body)).toContain(DIAGNOSTIC);

    const blocked = await generate(CHAT, CARRIER_ON, { blocked: true });
    expect(blocked.status).toBe(422);
    expect(headroom.calls).toHaveLength(0);
    expect(upstream.calls).toHaveLength(1);

    const enabled = await generate(CHAT, CARRIER_ON);
    expect(enabled.status, await enabled.text()).toBe(200);
    expect(headroom.calls).toHaveLength(3);
    expectPromptWithheld(headroom.calls[0].body);
    expect(JSON.stringify(upstream.calls[1].body)).toContain(SUMMARY);
    await expectBilledRounds(enabled.headers.get("x-aisix-request-id"));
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

  test.for(SURFACES)("$wire estimates the final prompt from the physical continuation", async (surface, ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(surface, finalUsageEntry(surface));
    const answer = await response.json();
    expect(response.status, JSON.stringify(answer)).toBe(200);
    expect(upstream.calls).toHaveLength(2);
    expect(JSON.stringify(upstream.calls[0].body)).toContain(SUMMARY);
    const continuation = JSON.stringify(upstream.calls[1].body);
    expect(continuation).toContain(RETRIEVED_EXCERPT.split("\n")[0]);
    expect(continuation).not.toContain(LOGS.split("\n")[0]);
    const rows = await billedRows(response.headers.get("x-aisix-request-id"));
    const terminal = rows.find((row) => !row.get("internal_call_purpose"));
    expect(terminal?.get("usage_estimated")).toBe("true");
    expect(Number(terminal?.get("completion_tokens") ?? "0")).toBe(0);
    const prompt = Number(terminal?.get("prompt_tokens"));
    expect(prompt).toBeGreaterThan(0);
    expect(prompt).toBeLessThan(500);
    expect(answer.usage).toMatchObject(surface.wire === "chat"
      ? { prompt_tokens: prompt + 17, completion_tokens: 3 }
      : { input_tokens: prompt + 17, output_tokens: 3 });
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
    expect(terminal?.get("response") ?? "").not.toContain(RETRIEVE);
    expect(terminal?.get("response") ?? "").not.toContain(HASH);
  });

  test("a finished answer survives a relay Headroom refuses", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, EXPIRED_TURN);
    const text = await response.text();
    expect(response.status, text).toBe(200);
    expect(text).toContain(FINAL);
    expect(headroom.calls.map((c) => c.path)).toEqual(["/v1/compress", "/v1/compress/response"]);
    expect(upstream.calls).toHaveLength(1);
    const rows = await billedRows(response.headers.get("x-aisix-request-id"));
    expect(rows).toHaveLength(1);
    expect(rows[0].get("status_code")).toBe("200");
  });

  test("a Messages tool result of several text blocks is compressed as one", async (ctx) => {
    if (!app) return ctx.skip();
    const lines = LOGS.split("\n");
    const blocks = [lines.slice(0, 90), lines.slice(90)].map((part) => ({ type: "text", text: part.join("\n") }));
    const response = await generate(SURFACES[1], SURFACES[1].entry, {
      history: (rows) => JSON.parse(JSON.stringify(rows).replace(JSON.stringify(LOGS), JSON.stringify(blocks))),
    });
    const text = await response.text();
    expect(response.status, text).toBe(200);
    expect(text).toContain(FINAL);
    expect(toolResult("messages", upstream.calls[0].body, "read_logs"))
      .toEqual([{ type: "text", text: expect.stringContaining(SUMMARY) }]);
  });

  // Claude signs its thinking over the tools and everything before it, and
  // checks that on every later turn. Which texts are compressed changes as a
  // conversation grows, so a turn it may sign has to go out as sent.
  const signed = (thinking: string) => ({ type: "thinking", thinking, signature: "c2lnbmVk" });
  test.for([
    {
      name: "thinking is on", surface: SURFACES[1], entry: SURFACES[1].entry,
      extra: { thinking: { type: "adaptive" } }, first: [],
    },
    {
      name: "an earlier turn holds signed thinking", surface: SURFACES[1], entry: SURFACES[1].entry,
      extra: {}, first: [signed("The logs come first.")],
    },
    {
      name: "a Chat request turns thinking on", surface: CHAT, entry: BRIDGED_MESSAGES,
      extra: { thinking: { type: "adaptive" } }, first: [],
    },
  ])("a conversation Claude signs is sent as it is: $name", async ({ surface, entry, extra, first }, ctx) => {
    if (!app) return ctx.skip();
    type Row = { role: string; content: unknown };
    const { wire } = surface;
    // The caller's own cache marker would keep the history from compression.
    const turn = (rows: unknown[]) => (rows as Row[]).map((row) =>
      row.role === "assistant" && row.content !== ASSISTANT_HISTORY && first.length > 0
        ? { ...row, content: [...first, ...(row.content as unknown[])] }
        : row.role === "user" && JSON.stringify(row.content).includes("cache_control") ? { ...row, content: PREFIX } : row);
    const answer = { role: "assistant", content: [signed("Now the answer."), { type: "text", text: "Done." }] };
    for (const later of [[], [answer, { role: "user", content: "Continue." }]]) {
      const response = await generate(surface, entry, { extra, history: (rows) => [...turn(rows), ...later] });
      expect(response.status, await response.text()).toBe(200);
    }
    expect(headroom.calls).toHaveLength(0);
    const [before, after] = upstream.calls.map((call) => call.body as Record<string, unknown> & { messages: unknown[] });
    expect(after.messages.length).toBe(before.messages.length + 2);
    if (wire === "messages") expect(JSON.stringify(after.messages.at(-2))).toContain("Now the answer.");
    expect(JSON.stringify(after.messages.slice(0, -2))).toBe(JSON.stringify(before.messages));
    expect(JSON.stringify([after.system, after.tools])).toBe(JSON.stringify([before.system, before.tools]));
    expect(toolResult("messages", before, "read_logs") ?? JSON.stringify(before)).toContain(
      wire === "messages" ? LOGS : DIAGNOSTIC,
    );
    await waitForLogLine(app, (line) => line.includes("Headroom left the request uncompressed"), "the reason");
  });

  test("on Converse, a request that turns thinking on is sent as it is", async (ctx) => {
    if (!app) return ctx.skip();
    await (await generate(CHAT, AUTO_CACHED_CONVERSE, { stream: true, extra: { thinking: { type: "enabled", budget_tokens: 1024 } } })).text();
    expect(headroom.calls).toHaveLength(0);
    const sent = converseBodies.at(-1);
    expect(sent.additionalModelRequestFields.thinking).toMatchObject({ type: "enabled" });
    expect(JSON.stringify(sent)).toContain(DIAGNOSTIC);
  });

  test("a mid-conversation instruction sent as a user message leaves the user turn protected", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, SURFACES[1].entry, {
      history: (rows) => [
        ...rows, { role: "assistant", content: "Looking." }, { role: "system", content: "Answer in one sentence." },
      ],
    });
    expect(response.status, await response.text()).toBe(200);
    expectPromptWithheld(headroom.calls[0].body);
    expect(JSON.stringify(headroom.calls[0].body)).not.toContain("Answer in one sentence.");
    expectMasked(upstream.calls[0].body);
    expect(JSON.stringify(upstream.calls[0].body)).toContain("Answer in one sentence.");
  });

  test.for([true, false])("a history that already holds a Headroom marker is accepted (stream: %s)", async (stream, ctx) => {
    if (!app) return ctx.skip();
    finishStream();
    const response = await generate(CHAT, NO_MARKERS, {
      stream, history: (rows) => [{ role: "user", content: CLIENT_MARKER }, ...rows],
    });
    const text = await response.text();
    expect(response.status, text).toBe(200);
    const sent = JSON.stringify(upstream.calls[0].body);
    expect(sent).toContain(CLIENT_MARKER);
    expect(sent).toContain(SUMMARY);
  });

  test("a Claude model on Chat Completions retrieves from a plain-text history", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, CLAUDE_ON_CHAT, {
      history: () => [
        { role: "user", content: LOGS }, { role: "assistant", content: "Noted." },
        { role: "user", content: "Check the unusual record." },
      ],
    });
    const text = await response.text();
    expect(response.status, text).toBe(200);
    expect(text).toContain(FINAL);
    expect(upstream.calls).toHaveLength(2);
    const names = (upstream.calls[1].body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
    expect(names).toEqual(["read_logs", RETRIEVE]);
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

  test("streaming fallback estimates the compressed prompt while preserving reported zero", async (ctx) => {
    if (!app) return ctx.skip();
    finishStream();
    const response = await generate(CHAT, finalUsageEntry(CHAT), { stream: true });
    expect(response.status, await response.text()).toBe(200);
    expect(upstream.calls).toHaveLength(1);
    expect(JSON.stringify(upstream.calls[0].body)).toContain(SUMMARY);
    const [row] = await billedRows(response.headers.get("x-aisix-request-id"));
    expect(row.get("usage_estimated")).toBe("true");
    expect(Number(row.get("prompt_tokens"))).toBeGreaterThan(0);
    expect(Number(row.get("prompt_tokens"))).toBeLessThan(500);
    expect(Number(row.get("completion_tokens") ?? "0")).toBe(0);
  });

  // The most common agent turn ends with the tool result that answers the
  // latest assistant call, followed by the user's next prompt. The opening
  // prompt carries no cache breakpoint, so it stays compressible.
  const latestToolResult = (rows: unknown[]) => rows
    .filter((row) => (row as { content?: unknown }).content !== ASSISTANT_HISTORY)
    .map((row, i) => i === 0 ? { role: "user", content: PREFIX } : row);
  const occurrences = (body: unknown, text: string) => JSON.stringify(body).split(text).length - 1;
  // The result row answering the named fixture tool call, as the provider received it.
  function toolResult(wire: Surface["wire"], body: Record<string, unknown>, name: string): unknown {
    type Row = { tool_call_id?: string; call_id?: string; content?: unknown; output?: unknown };
    if (wire === "responses") {
      return (body.input as Row[]).find((row) => row.call_id === `call_${name}` && "output" in row)?.output;
    }
    if (wire === "messages") {
      const parts = (body.messages as Row[]).flatMap((row) => Array.isArray(row.content) ? row.content : []);
      return parts.find((part: { tool_use_id?: string }) => part.tool_use_id === `toolu_${name}`)?.content;
    }
    return (body.messages as Row[]).find((row) => row.tool_call_id === `call_${name}`)?.content;
  }

  test("automatic prompt caching marks the compressed history instead of keeping it from compression", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(CHAT, AUTO_CACHED_CLAUDE);
    const text = await response.text();
    expect(response.status, text).toBe(200);
    expect(text).toContain(FINAL);
    const [compress] = headroom.calls;
    expect(compress.body.config).toMatchObject({ frozen_message_count: 0 });
    expect(JSON.stringify(compress.body)).toContain(DIAGNOSTIC);
    expect(JSON.stringify(compress.body)).not.toContain("cache_control");
    const sent = upstream.calls[0].body as any;
    expect(JSON.stringify(sent)).toContain(SUMMARY);
    expect(JSON.stringify(sent)).not.toContain(DIAGNOSTIC);
    expect(sent.system.at(-1).cache_control).toEqual({ type: "ephemeral" });
    expect(sent.messages.at(-1).content.at(-1).cache_control).toEqual({ type: "ephemeral" });
  });

  test("on Converse, automatic caching leaves the history to compression and a request-level cache_control does not", async (ctx) => {
    if (!app) return ctx.skip();
    await (await generate(CHAT, AUTO_CACHED_CONVERSE, { stream: true })).text();
    expect(headroom.calls).toHaveLength(1);
    expect(headroom.calls[0].body.config).toMatchObject({ frozen_message_count: 0 });
    expect(JSON.stringify(headroom.calls[0].body)).not.toContain("cachePoint");
    const compressed = converseBodies.at(-1);
    expect(JSON.stringify(compressed)).toContain(SUMMARY);
    expect(JSON.stringify(compressed)).not.toContain(DIAGNOSTIC);
    expect(compressed.messages.at(-1).content.at(-1)).toEqual({ cachePoint: { type: "default" } });

    headroom.calls.length = 0;
    await (await generate(CHAT, AUTO_CACHED_CONVERSE, { stream: true, extra: { cache_control: { type: "ephemeral" } } })).text();
    expect(headroom.calls).toHaveLength(0);
    const kept = converseBodies.at(-1);
    expect(kept.additionalModelRequestFields).toEqual({ cache_control: { type: "ephemeral" } });
    expect(JSON.stringify(kept)).toContain(DIAGNOSTIC);
    expect(JSON.stringify(kept)).not.toContain("cachePoint");
  });

  test.for(SURFACES)("$wire keeps the latest tool result out of compression, retrieval and savings", async (surface, ctx) => {
    if (!app) return ctx.skip();
    const metricsBefore = await scrapeMetrics(app.metricsUrl);
    const response = await generate(surface, surface.entry, {
      key: surface.wire === "responses" ? RESPONSES_KEY : CALLER_KEY, history: latestToolResult,
    });
    const text = await response.text();
    expect(response.status, text).toBe(200);
    expect(text).toContain(FINAL);
    for (const call of headroom.calls) {
      expect(call.path).toBe("/v1/compress");
      expect(JSON.stringify(call.body)).not.toContain(DIAGNOSTIC);
    }
    expect(upstream.calls).toHaveLength(1);
    expect(occurrences(upstream.calls[0].body, DIAGNOSTIC)).toBe(1);
    expect(JSON.stringify(upstream.calls[0].body)).not.toContain(SUMMARY);
    expect(JSON.stringify(upstream.calls[0].body.tools)).not.toContain(RETRIEVE);
    const metricsAfter = await scrapeMetrics(app.metricsUrl);
    expect(metricDelta(metricsBefore, metricsAfter, "aisix_headroom_tokens_saved_total")).toBe(0);
  });

  test.for([
    { path: CHAT.path, entry: CHAT.entry, surface: CHAT },
    { path: SURFACES[1].path, entry: CHAT.entry, surface: SURFACES[1] },
    { path: SURFACES[2].path, entry: BRIDGED_RESPONSES, surface: SURFACES[2] },
  ])("streaming $path keeps the latest tool result out of compression and savings", async ({ entry, surface }, ctx) => {
    if (!app) return ctx.skip();
    finishStream();
    const metricsBefore = await scrapeMetrics(app.metricsUrl);
    const response = await generate(surface, entry, { stream: true, history: latestToolResult });
    const text = await response.text();
    expect(response.status, text).toBe(200);
    expect(text).toContain(STREAM_LAST);
    for (const call of headroom.calls) {
      expect(JSON.stringify(call.body)).not.toContain(DIAGNOSTIC);
    }
    expect(upstream.calls).toHaveLength(1);
    expect(upstream.calls[0].body.stream).toBe(true);
    expect(occurrences(upstream.calls[0].body, DIAGNOSTIC)).toBe(1);
    expect(JSON.stringify(upstream.calls[0].body)).not.toContain(SUMMARY);
    const metricsAfter = await scrapeMetrics(app.metricsUrl);
    expect(metricDelta(metricsBefore, metricsAfter, "aisix_headroom_tokens_saved_total")).toBe(0);
  });

  test("a tool output that answers no call does not take the user turn's protection on a bridged request", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await generate(SURFACES[2], BRIDGED_RESPONSES, {
      history: (rows) => [
        ...rows,
        { role: "assistant", content: "Looking." },
        { type: "function_call_output", name: "agent_log", namespace: "agent", output: LOGS },
      ],
    });
    expect(response.status, await response.text()).toBe(200);
    const [compress] = headroom.calls;
    expect(JSON.stringify(compress.body)).not.toContain(MASKED_PROMPT);
    const sent = (upstream.calls[0].body.messages as Array<{ role: string; content: string }>)
      .filter((row) => row.role === "user");
    expect(sent.at(-2)?.content).toBe(MASKED_PROMPT);
    expect(sent.at(-1)?.content).toContain(SUMMARY);
  });

  test.for(SURFACES)("$wire still compresses an earlier tool result next to a protected latest one", async (surface, ctx) => {
    if (!app) return ctx.skip();
    const metricsBefore = await scrapeMetrics(app.metricsUrl);
    const response = await generate(surface, surface.entry, {
      key: surface.wire === "responses" ? RESPONSES_KEY : CALLER_KEY,
      history: (rows) => [
        ...rows.slice(0, -1),
        { role: "user", content: `Read the latest logs and copy ${EMAIL}.` },
        ...exchange(surface.wire, "read_latest_logs", LOGS),
        ...rows.slice(-1),
      ],
    });
    const text = await response.text();
    expect(response.status, text).toBe(200);
    expect(text).toContain(FINAL);
    const [compress] = headroom.calls;
    expect(compress.path).toBe("/v1/compress");
    expect(occurrences(compress.body, DIAGNOSTIC)).toBe(1);
    // The message after the latest result and the question the call answers
    // are both protected.
    expect(JSON.stringify(compress.body)).not.toContain("Read the latest logs");
    expectPromptWithheld(compress.body);
    const [compressed] = upstream.calls;
    expect(JSON.stringify(compressed.body)).toContain("Read the latest logs and copy [EMAIL_REDACTED].");
    expect(toolResult(surface.wire, compressed.body, "read_logs")).toContain(SUMMARY);
    expect(toolResult(surface.wire, compressed.body, "read_latest_logs")).toBe(LOGS);
    expect(JSON.stringify(compressed.body.tools)).toContain(RETRIEVE);
    const metricsAfter = await scrapeMetrics(app.metricsUrl);
    expect(metricDelta(metricsBefore, metricsAfter, "aisix_headroom_tokens_saved_total")).toBe(TOKENS.saved);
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
      expectPromptWithheld(headroom.calls[0].body);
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
