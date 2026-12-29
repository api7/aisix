import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  awaitWindowHeadroom,
  spawnApp,
  startMockControlPlane,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MockControlPlane,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { waitForReady } from "../harness/app.js";

const CALLER = "sk-resource-tags";
const EXCLUDED_CALLER = "sk-resource-tags-excluded";
const BLOCK_TEXT = "screen-this-content";
const sha256 = (value: string) => createHash("sha256").update(value).digest("hex");

type Row = Awaited<ReturnType<SeedClient["createModel"]>>;
type TagMap = Record<string, string>;
interface UsageEvent {
  request_id: string;
  status_code: number;
  is_final_attempt: boolean;
  tags?: TagMap;
  resource_tags?: {
    requested_model?: TagMap;
    route_target_model?: TagMap;
    model?: TagMap;
    provider_key?: TagMap;
  };
}

describe("resolved resource tags", () => {
  let app: SpawnedApp;
  let cp: MockControlPlane;
  let seed: SeedClient;
  let primary: OpenAiUpstream;
  let fallback: OpenAiUpstream;
  let embedding: OpenAiUpstream;
  let pausedStream: OpenAiUpstream;
  let fallbackModel: Row;
  let streamKey: Row;
  let streamModel: Row;
  let primaryKey: Row;
  let fallbackKey: Row;
  let excludedCaller: Row;
  let caller: Row;
  const primaryTags = { pool: "sg", site: "primary" };
  const fallbackTags = { pool: "sg", screening: "strict" };
  const groupTags = { pool: "sg", entry: "router" };
  const wildcardTags = { pool: "alias" };
  const primaryKeyTags = { pool: "credential", site: "east" };
  const fallbackKeyTags = { pool: "credential", site: "west" };
  let releaseStream: () => void = () => undefined;

  const upstreamCounts = () => [
    primary.receivedRequests.length,
    fallback.receivedRequests.length,
  ];

  async function addCaller(plaintext: string) {
    return seed.createApiKey({
      key_hash: sha256(plaintext),
      allowed_models: ["*"],
      allowed_routes: ["*"],
      tags: { pool: "caller" },
    });
  }

  async function waitForWrites() {
    const sentinel = `sk-${randomUUID()}`;
    await addCaller(sentinel);
    const proxy = new ProxyClient(app.proxyUrl, sentinel);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }

  async function request(
    model: string,
    options: { text?: string; key?: string; stream?: boolean; upstreamToken?: string; signal?: AbortSignal } = {},
  ) {
    return fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      signal: options.signal,
      headers: {
        "x-aisix-api-key": options.key ?? CALLER,
        "content-type": "application/json",
        ...(options.upstreamToken ? { authorization: `Bearer ${options.upstreamToken}` } : {}),
      },
      body: JSON.stringify({
        model,
        stream: options.stream ?? false,
        messages: [{ role: "user", content: options.text ?? "hello" }],
      }),
    });
  }

  async function finish(response: Response) {
    await response.arrayBuffer();
    return usageFor(response);
  }

  async function usageFor(response: Response) {
    const requestId = response.headers.get("x-aisix-request-id");
    expect(requestId).toBeTruthy();
    const matching = () => cp.telemetryBodies
      .flatMap((batch) => (JSON.parse(batch) as { events: UsageEvent[] }).events)
      .filter((event) => event.request_id === requestId);
    await waitConfigPropagation(async () => matching().some((event) => event.is_final_attempt), 20_000);
    return matching();
  }

  async function status(model: string, options?: Parameters<typeof request>[1]) {
    const response = await request(model, options);
    await response.arrayBuffer();
    return response.status;
  }

  async function withPolicy(
    policy: Record<string, unknown>,
    run: () => Promise<void>,
  ) {
    const row = await seed.createRateLimitPolicy({ name: randomUUID(), ...policy });
    try {
      await waitForWrites();
      await run();
    } finally {
      await seed.delete("rate_limit_policies", row.id);
    }
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    primary = await startOpenAiUpstream({ status: 502 });
    fallback = await startOpenAiUpstream();
    const embeddings = (count: number) => ({
      object: "list",
      model: "tag-embedding",
      data: Array.from({ length: count }, (_, index) => ({ object: "embedding", index, embedding: [1, 0, 0] })),
      usage: { prompt_tokens: count, total_tokens: count },
    });
    embedding = await startOpenAiUpstream({
      scriptedResponses: [{ nonStreamBody: embeddings(2) }],
      nonStreamBody: embeddings(1),
    });
    const chunk = (content: string, finish: string | null) => JSON.stringify({
      id: "tag-stream-mock",
      object: "chat.completion.chunk",
      model: "gpt-4o-mini",
      choices: [{ index: 0, delta: { content }, finish_reason: finish }],
    });
    pausedStream = await startOpenAiUpstream({
      scriptedResponses: [{
        streamEvents: [chunk("before reload", null), chunk("after reload", "stop"), "[DONE]"],
        afterFirstEvent: new Promise<void>((resolve) => { releaseStream = resolve; }),
      }],
    });
    cp = await startMockControlPlane();
    app = await spawnApp({ extra: { managed: cp.managed }, awaitProxyListener: false });
    seed = new SeedClient(etcd, `${app.etcdPrefix}/${cp.envId}`);
    const key = (name: string, upstream: OpenAiUpstream, tags: TagMap) =>
      seed.createProviderKey({
        display_name: name,
        api_key: `sk-${name}`,
        api_base: `${upstream.baseUrl}/v1`,
        tags,
        telemetry_tags: { pk_label: "upstream" },
        request: { forward_client_headers: ["authorization"] },
      });
    const model = (name: string, key: Row, tags: TagMap, extra = {}) =>
      seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: key.id,
        tags,
        ...extra,
      });
    primaryKey = await key("primary", primary, primaryKeyTags);
    fallbackKey = await key("fallback", fallback, fallbackKeyTags);
    streamKey = await key("stream", pausedStream, { version: "before" });
    await model("tag-primary", primaryKey, primaryTags, { retries: 1 });
    fallbackModel = await model("tag-fallback", fallbackKey, fallbackTags);
    await model("tag-fallback-second", fallbackKey, { pool: "second" });
    await model("tag-alias-*", fallbackKey, wildcardTags);
    streamModel = await model("tag-stream", streamKey, { version: "before" });
    await seed.createModel({
      display_name: "tag-group",
      tags: groupTags,
      routing: {
        strategy: "failover",
        targets: [{ model: "tag-primary", priority: 2 }, { model: "tag-fallback", priority: 1 }],
        retries: 0,
        max_fallbacks: 1,
      },
    });
    await seed.createModel({
      display_name: "tag-ensemble",
      tags: groupTags,
      ensemble: {
        panel: [{ model: "tag-fallback" }, { model: "tag-fallback-second" }],
        judge: { model: "tag-fallback" },
        min_responses: 2,
      },
    });
    caller = await addCaller(CALLER);
    excludedCaller = await addCaller(EXCLUDED_CALLER);
    await waitForReady(`${app.proxyUrl}/livez`, 10_000);
    await waitForWrites();
  });

  afterAll(async () => {
    releaseStream();
    await app?.exit();
    await cp?.close();
    await Promise.all([primary?.close(), fallback?.close(), embedding?.close(), pausedStream?.close()]);
  });

  test("fallback snapshots carry the resource of each attempt, and wildcard aliases use their resolved row", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await request("tag-group");
    expect(response.status).toBe(200);
    const failedAttempt = {
      status_code: 502,
      tags: { pool: "caller" },
      resource_tags: {
        requested_model: groupTags,
        model: primaryTags,
        provider_key: primaryKeyTags,
      },
    };
    expect(await finish(response)).toMatchObject([
      { ...failedAttempt, attempt_kind: "initial" },
      { ...failedAttempt, attempt_kind: "retry" },
      {
        status_code: 200,
        tags: { pool: "caller" },
        resource_tags: {
          requested_model: groupTags,
          model: fallbackTags,
          provider_key: fallbackKeyTags,
        },
      },
    ]);
    const wildcard = await request("tag-alias-gpt");
    expect(wildcard.status).toBe(200);
    expect(await finish(wildcard)).toMatchObject([{
      resource_tags: { requested_model: wildcardTags, model: wildcardTags },
    }]);
  });

  test("a shared entry match counts a fallback request once, then a direct request shares the cap", async (ctx) => {
    if (!app) return ctx.skip();
    await withPolicy({
      conditions: [{ dimension: "model_tag:pool", operator: "==", value: "sg" }],
      limits: { rpd: 2 },
    }, async () => {
      const before = upstreamCounts();
      expect(await status("tag-group")).toBe(200);
      expect(upstreamCounts().map((count, i) => count - before[i]!)).toEqual([2, 1]);
      expect(await status("tag-fallback")).toBe(200);
      expect(await status("tag-fallback")).toBe(429);
      expect(await status("tag-fallback-second")).toBe(200);
    });
  });

  test("an ensemble entry shares the request cap across its panel and judge", async (ctx) => {
    if (!app) return ctx.skip();
    await withPolicy({
      conditions: [{ dimension: "model_tag:pool", operator: "==", value: "sg" }],
      limits: { rpd: 1 },
    }, async () => {
      const before = fallback.receivedRequests.length;
      const response = await request("tag-ensemble");
      expect(response.status).toBe(200);
      expect(await finish(response)).toMatchObject([
        { resource_tags: { requested_model: groupTags, model: fallbackTags, provider_key: fallbackKeyTags } },
        { resource_tags: { requested_model: groupTags, model: { pool: "second" }, provider_key: fallbackKeyTags } },
        { resource_tags: { requested_model: groupTags, model: fallbackTags, provider_key: fallbackKeyTags } },
      ]);
      expect(fallback.receivedRequests.length - before).toBe(3);
      expect(await status("tag-fallback")).toBe(429);
    });
  });

  test.for([
    { subcall: "panel", dimension: "model_tag:site", value: "primary", groupBy: "model", status: 200 },
    { subcall: "judge", dimension: "provider_key_tag:site", value: "east", groupBy: "provider_key", status: 429 },
  ])("an ensemble $subcall's retry must pass the attempt tag policy", async (scenario, ctx) => {
    if (!app) return ctx.skip();
    const name = `tag-retrying-${scenario.subcall}`;
    await seed.createModel({
      display_name: name,
      ensemble: {
        panel: scenario.subcall === "panel"
          ? [{ model: "tag-primary" }, { model: "tag-fallback" }]
          : [{ model: "tag-fallback" }, { model: "tag-fallback-second" }],
        judge: { model: scenario.subcall === "panel" ? "tag-fallback" : "tag-primary" },
        min_responses: 1,
      },
    });
    await withPolicy({
      conditions: [{ dimension: scenario.dimension, operator: "==", value: scenario.value }],
      group_by: [scenario.groupBy],
      limits: { rpm: 1 },
    }, async () => {
      await awaitWindowHeadroom();
      const before = primary.receivedRequests.length;
      const outcome = await status(name);
      expect(primary.receivedRequests.length - before).toBe(1);
      expect(outcome).toBe(scenario.status);
    });
  });

  test("a model bucket is consumed once per admitted attempt even when both entry and target match", async (ctx) => {
    if (!app) return ctx.skip();
    await withPolicy({
      conditions: [{ dimension: "model_tag:pool", operator: "==", value: "sg" }],
      group_by: ["model"],
      limits: { rpd: 1 },
    }, async () => {
      expect(await status("tag-group")).toBe(200);
      const before = upstreamCounts();
      expect(await status("tag-primary")).toBe(429);
      expect(await status("tag-fallback")).toBe(429);
      expect(upstreamCounts()).toEqual(before);
    });
  });

  test("a semantic router's selected group consumes its shared policy once across retries and fallback", async (ctx) => {
    if (!app) return ctx.skip();
    const embeddingKey = await seed.createProviderKey({
      display_name: "tag-embedding-key",
      api_key: "sk-tag-embedding",
      api_base: `${embedding.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "tag-embedding",
      provider: "openai",
      model_name: "tag-embedding",
      provider_key_id: embeddingKey.id,
      embedding: { dimensions: 3, normalize: true },
    });
    await seed.createModel({
      display_name: "tag-semantic-group",
      tags: { site: "intermediate" },
      routing: {
        strategy: "failover",
        targets: [{ model: "tag-primary", priority: 2 }, { model: "tag-fallback", priority: 1 }],
        max_fallbacks: 1,
      },
    });
    await seed.createModel({
      display_name: "tag-semantic",
      semantic: {
        embedding_model: "tag-embedding",
        routes: [{ name: "selected", target: "tag-semantic-group", examples: ["hello"], threshold: 0.9 }],
        default: "tag-fallback",
        match: { threshold: 0.9 },
      },
    });
    await withPolicy({
      conditions: [{ dimension: "model_tag:site", operator: "==", value: "intermediate" }],
      limits: { rpm: 1 },
    }, async () => {
      await awaitWindowHeadroom();
      const before = upstreamCounts();
      const result = await request("tag-semantic");
      const body = await result.text();
      expect(upstreamCounts().map((count, i) => count - before[i]!), body).toEqual([2, 1]);
      expect(result.status, body).toBe(200);
      expect(await status("tag-semantic")).toBe(429);
    });
  });

  test("a configured credential's legacy budget denial consumes no shared tag attempt quota", async (ctx) => {
    if (!app) return ctx.skip();
    const budgetId = randomUUID();
    const relayPath = "/tag-budget-relay";
    await seed.createPassthroughRoute({
      name: "tag-budget-relay",
      path_prefix: relayPath,
      target_url: primary.baseUrl,
      auth_mode: "header_key",
      auth_header_name: "x-route-gateway-key",
      credential_mode: "inject",
      provider_key_id: primaryKey.id,
    });
    await seed.update("budgets", budgetId, {
      scope: "provider_key",
      scope_ref: primaryKey.id,
      period: "month",
      exhausted: { reason: { scope: "provider_key", message: "configured credential budget exhausted" } },
    });
    try {
      await withPolicy({
        conditions: [{ dimension: "provider_key_tag:pool", operator: "==", value: "credential" }],
        limits: { rpm: 1 },
      }, async () => {
        await awaitWindowHeadroom();
        const before = upstreamCounts();
        const response = await fetch(`${app.proxyUrl}${relayPath}/v1/chat/completions`, {
          method: "POST",
          headers: { "x-route-gateway-key": CALLER, "content-type": "application/json" },
          body: "{}",
        });
        expect(response.status).toBe(429);
        expect(await response.json()).toMatchObject({ error: { code: "budget_exceeded", scope: "provider_key" } });
        expect(await status("tag-fallback")).toBe(200);
        expect(await status("tag-fallback")).toBe(429);
        expect(upstreamCounts().map((count, i) => count - before[i]!)).toEqual([0, 1]);
      });
    } finally {
      await seed.delete("budgets", budgetId);
    }
  });

  test("an injected relay borrows model limits and budgets its actual credential", async (ctx) => {
    if (!app) return ctx.skip();
    const name = "tag-relay-conditional";
    const nativeName = `${name}-native`;
    const modelBudgetId = randomUUID();
    const credentialBudgetId = randomUUID();
    const exhausted = { reason: { limit: "0", spent: "0" } };
    const budget = (id: string, dimension: string, value: string) =>
      seed.update("budgets", id, {
        scope: "api_key", scope_ref: caller.id, period: "month",
        conditional: {
          conditions: [
            { dimension: "api_key", operator: "==", value: caller.id },
            { dimension, operator: "==", value },
          ],
          exhausted,
        },
      });
    await seed.createModel({
      display_name: name,
      provider: "openai",
      model_name: nativeName,
      provider_key_id: primaryKey.id,
      rate_limit: { rpd: 1 },
      tags: { relay: name },
    });
    await seed.createPassthroughRoute({
      name,
      path_prefix: `/${name}`,
      target_url: fallback.baseUrl,
      auth_mode: "header_key",
      auth_header_name: "x-route-gateway-key",
      credential_mode: "inject",
      provider_key_id: fallbackKey.id,
    });
    const relay = (model: string) => fetch(`${app.proxyUrl}/${name}/v1/chat/completions`, {
      method: "POST",
      headers: { "x-route-gateway-key": CALLER, "content-type": "application/json" },
      body: JSON.stringify({ model, messages: [{ role: "user", content: "hello" }] }),
    });
    try {
      await budget(modelBudgetId, "model_tag:relay", name);
      await waitForWrites();
      const job = await fetch(`${app.proxyUrl}/v1/batches?model=${name}`, {
        headers: { "x-aisix-api-key": CALLER },
      });
      expect(job.status).toBe(429);
      expect(await job.json()).toMatchObject({ error: { code: "budget_exceeded", scope: "conditional" } });

      await awaitWindowHeadroom(15, 86_400);
      const before = upstreamCounts();
      const passed = await relay(name);
      expect(passed.status, await passed.text()).toBe(200);
      expect(upstreamCounts().map((count, i) => count - before[i]!)).toEqual([0, 1]);
      expect(fallback.receivedRequests.at(-1)?.headers.authorization).toBe("Bearer sk-fallback");

      const limited = await relay(nativeName);
      expect(limited.status).toBe(429);
      expect(await limited.json()).toMatchObject({ error: { type: "rate_limit_exceeded" } });
      const event = (await usageFor(passed)).find((event) => event.is_final_attempt);
      expect(event?.resource_tags).toMatchObject({ provider_key: fallbackKeyTags });
      expect(event?.resource_tags).not.toHaveProperty("model");

      await budget(credentialBudgetId, "provider_key", fallbackKey.id);
      await waitForWrites();
      const blocked = await relay(name);
      expect(blocked.status).toBe(429);
      expect(await blocked.json()).toMatchObject({ error: { code: "budget_exceeded", scope: "conditional" } });
      expect(upstreamCounts().map((count, i) => count - before[i]!)).toEqual([0, 1]);
    } finally {
      await seed.delete("budgets", modelBudgetId);
      await seed.delete("budgets", credentialBudgetId);
    }
  });

  test("a local unsupported capability response refunds only the attempt policy", async (ctx) => {
    if (!app) return ctx.skip();
    await seed.createModel({
      display_name: "tag-unsupported-video",
      provider: "anthropic",
      model_name: "not-a-video-model",
      provider_key_id: fallbackKey.id,
    });
    await seed.createModel({
      display_name: "tag-unsupported-video-group",
      routing: { strategy: "failover", targets: [{ model: "tag-unsupported-video" }] },
    });
    await withPolicy({
      conditions: [{ dimension: "provider_key_tag:site", operator: "==", value: "west" }],
      limits: { rpm: 1 },
    }, async () => {
      await awaitWindowHeadroom();
      const before = upstreamCounts();
      const response = await fetch(`${app.proxyUrl}/v1/videos`, {
        method: "POST",
        headers: { "x-aisix-api-key": CALLER, "content-type": "application/json" },
        body: JSON.stringify({ model: "tag-unsupported-video-group", prompt: "hello" }),
      });
      expect(response.status).toBe(501);
      await response.arrayBuffer();
      expect(upstreamCounts()).toEqual(before);
      expect(await status("tag-fallback")).toBe(200);
      expect(await status("tag-fallback")).toBe(429);
      expect(upstreamCounts().map((count, i) => count - before[i]!)).toEqual([0, 1]);
    });
  });

  test.for(["buffered", "stream", "disconnect"])("a %s injected relay settles reported tokens on its tag policy once", async (mode, ctx) => {
    if (!app) return ctx.skip();
    const name = `tag-relay-${mode}`;
    const path = `/${name}`;
    const abort = new AbortController();
    let release = () => {};
    const pause = new Promise<void>((resolve) => { release = resolve; });
    const usage = { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 };
    const upstream = await startOpenAiUpstream({
      scriptedResponses: mode === "buffered" ? [] : [{
        streamEvents: [JSON.stringify({
          id: "tag-relay-stream",
          object: "chat.completion.chunk",
          model: name,
          choices: [{ index: 0, delta: { content: "hi" } }],
          usage,
        }), "[DONE]"],
        afterFirstEvent: mode === "disconnect" ? pause : undefined,
      }],
    });
    try {
      const providerKey = await seed.createProviderKey({
        display_name: name,
        api_key: "sk-tag-relay",
        tags: { relay: mode },
      });
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: providerKey.id,
        tags: { relay: mode },
      });
      await seed.createPassthroughRoute({
        name,
        path_prefix: path,
        target_url: upstream.baseUrl,
        auth_mode: "header_key",
        auth_header_name: "x-route-gateway-key",
        credential_mode: "inject",
        provider_key_id: providerKey.id,
      });
      const relay = (stream = false) => fetch(`${app.proxyUrl}${path}/v1/chat/completions`, {
        method: "POST",
        headers: { "x-route-gateway-key": CALLER, "content-type": "application/json" },
        body: JSON.stringify({ model: name, messages: [{ role: "user", content: "hello" }], stream }),
        signal: abort.signal,
      });
      await withPolicy({
        conditions: [{ dimension: mode === "buffered" ? "model_tag:relay" : "provider_key_tag:relay", operator: "==", value: mode }],
        limits: { tpd: 16 },
      }, async () => {
        const first = await relay(mode !== "buffered");
        expect(first.status).toBe(200);
        if (mode === "disconnect") {
          const reader = first.body!.getReader();
          const frame = await reader.read();
          expect(new TextDecoder().decode(frame.value)).toContain("prompt_tokens");
          await reader.cancel();
          expect(await usageFor(first)).toMatchObject([{ status_code: 499 }]);
        } else {
          await finish(first);
        }
        const second = await relay();
        expect(second.status).toBe(200);
        await second.arrayBuffer();
        const third = await relay();
        expect(third.status).toBe(429);
        await third.arrayBuffer();
        expect(upstream.receivedRequests).toHaveLength(2);
      });
    } finally {
      abort.abort();
      release();
      await upstream.close();
    }
  });

  test("a credential policy splits by the actual key and ignores a forwarded caller credential", async (ctx) => {
    if (!app) return ctx.skip();
    await withPolicy({
      conditions: [
        { dimension: "api_key", operator: "==", value: caller.id },
        { dimension: "tag:pool", operator: "==", value: "caller" },
        { dimension: "provider_key_tag:pool", operator: "==", value: "credential" },
      ],
      group_by: ["provider_key"],
      limits: { rpd: 1 },
    }, async () => {
      const beforeRetry = upstreamCounts();
      expect(await status("tag-primary")).toBe(429);
      expect(upstreamCounts().map((count, i) => count - beforeRetry[i]!)).toEqual([1, 0]);
      const before = upstreamCounts();
      expect(await status("tag-group")).toBe(200);
      expect(upstreamCounts().map((count, i) => count - before[i]!)).toEqual([0, 1]);
      expect(await status("tag-fallback-second")).toBe(429);
      const forwarded = await request("tag-fallback-second", { upstreamToken: "caller-upstream" });
      expect(forwarded.status).toBe(200);
      expect(fallback.receivedRequests.at(-1)?.headers.authorization).toBe("Bearer caller-upstream");
      const events = await finish(forwarded);
      expect(events[0]?.resource_tags).not.toHaveProperty("provider_key");
    });
  });

  test.for([
    { endpoint: "chat/completions", kind: "model", scope: "model_tag" },
    { endpoint: "completions", kind: "provider_key", scope: "provider_key_tag" },
    { endpoint: "completions", kind: "provider_key", scope: "conditional" },
  ])("$endpoint checks newly exhausted $scope on fallback using the request's tags", async (scenario, ctx) => {
    if (!app) return ctx.skip();
    const name = `tag-budget-refresh-${scenario.scope}`;
    const budgetId = randomUUID();
    const abort = new AbortController();
    let release = () => {};
    const first = await startOpenAiUpstream({
      status: 502,
      rawErrorBodyChunks: [JSON.stringify({ error: { message: "primary failed" } })],
      afterFirstEvent: new Promise<void>((resolve) => { release = resolve; }),
    });
    const second = await startOpenAiUpstream({
      nonStreamBody: scenario.kind === "provider_key" ? {
        id: "fallback-completion",
        object: "text_completion",
        model: "gpt-4o-mini",
        choices: [{ text: "ok", index: 0, finish_reason: "stop" }],
        usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
      } : undefined,
    });
    const key = (role: string, upstream: OpenAiUpstream, tags: TagMap) => seed.createProviderKey({
      display_name: `${name}-${role}`,
      api_key: "sk-tag-budget-refresh",
      api_base: `${upstream.baseUrl}/v1`,
      tags,
    });
    const model = (role: string, providerKey: Row, tags: TagMap) => seed.createModel({
      display_name: `${name}-${role}`,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: providerKey.id,
      tags,
      retries: 0,
    });
    const call = (modelName: string) => fetch(`${app.proxyUrl}/v1/${scenario.endpoint}`, {
      method: "POST",
      headers: { "x-aisix-api-key": CALLER, "content-type": "application/json" },
      signal: AbortSignal.any([abort.signal, AbortSignal.timeout(15_000)]),
      body: JSON.stringify(scenario.kind === "model"
        ? { model: modelName, messages: [{ role: "user", content: "hello" }] }
        : { model: modelName, prompt: "hello" }),
    });
    let pending: Promise<Response> | undefined;
    try {
      await model("first", await key("first", first, {}), {});
      const secondKey = await key("second", second, { rollout: name });
      const secondModel = await model("second", secondKey, { rollout: name });
      const fallbackName = `${name}-second`;
      await seed.createModel({
        display_name: name,
        routing: {
          strategy: "failover",
          targets: [{ model: `${name}-first`, priority: 2 }, { model: fallbackName, priority: 1 }],
          max_fallbacks: 1,
          retries: 0,
        },
      });
      const selector = { dimension: `${scenario.kind}_tag:rollout`, operator: "==", value: name };
      await withPolicy({
        conditions: [selector],
        limits: { rpd: 1 },
      }, async () => {
        pending = call(name);
        void pending.catch(() => undefined);
        await waitConfigPropagation(async () => first.receivedRequests.length === 1, 5000);
        const exhausted = { reason: { message: "fallback tag budget exhausted" } };
        await seed.update("budgets", budgetId, {
          scope: "org",
          scope_ref: randomUUID(),
          period: "month",
          ...(scenario.scope === "conditional" ? {
            conditional: {
              conditions: [{ dimension: "api_key", operator: "==", value: caller.id }, selector],
              exhausted,
            },
          } : {
            resource_tag: { kind: scenario.kind, key: "rollout", value: name, exhausted },
          }),
        });
        await waitForWrites();
        const probe = await call(fallbackName);
        expect(probe.status).toBe(429);
        expect(await probe.json()).toMatchObject({ error: { code: "budget_exceeded", scope: scenario.scope } });

        const resource = scenario.kind === "model" ? secondModel : secondKey;
        const collection = scenario.kind === "model" ? "models" : "provider_keys";
        await seed.update(collection, resource.id, { ...resource.value, tags: { rollout: "changed" } });
        await waitForWrites();
        release();

        const response = await pending;
        expect(second.receivedRequests).toHaveLength(0);
        expect(response.status).toBe(429);
        expect(await response.json()).toMatchObject({ error: { code: "budget_exceeded", scope: scenario.scope } });
        expect(await usageFor(response)).toContainEqual(expect.objectContaining({
          attempt_kind: "fallback",
          status_code: 429,
          error_class: "billing_error",
        }));

        await seed.delete("budgets", budgetId);
        await seed.update(collection, resource.id, resource.value);
        await waitForWrites();
        const allowed = await call(fallbackName);
        expect(allowed.status).toBe(200);
        await allowed.arrayBuffer();
        expect(second.receivedRequests).toHaveLength(1);
      });
    } finally {
      release();
      abort.abort();
      await pending?.catch(() => undefined);
      await seed.delete("budgets", budgetId);
      await Promise.all([first.close(), second.close()]);
    }
  });

  test.for(["provider_key_tag", "conditional"])("an ensemble judge rechecks its %s budget before retrying", async (scope, ctx) => {
    if (!app) return ctx.skip();
    const budgetId = randomUUID();
    const name = `tag-budget-judge-${scope}`;
    const abort = new AbortController();
    let release = () => {};
    const judge = await startOpenAiUpstream({
      scriptedResponses: [{
        status: 502,
        rawErrorBodyChunks: [JSON.stringify({ error: { message: "judge failed" } })],
        afterFirstEvent: new Promise<void>((resolve) => { release = resolve; }),
      }],
    });
    let pending: Promise<Response> | undefined;
    try {
      const key = await seed.createProviderKey({
        display_name: `${name}-key`,
        api_key: "sk-tag-budget-judge",
        api_base: `${judge.baseUrl}/v1`,
        tags: { rollout: name },
      });
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: key.id,
        retries: 1,
      });
      await seed.createModel({
        display_name: `${name}-ensemble`,
        ensemble: {
          panel: [{ model: "tag-fallback" }, { model: "tag-fallback-second" }],
          judge: { model: name },
          min_responses: 2,
        },
      });
      await waitForWrites();
      pending = request(`${name}-ensemble`, {
        signal: AbortSignal.any([abort.signal, AbortSignal.timeout(15_000)]),
      });
      void pending.catch(() => undefined);
      await waitConfigPropagation(async () => judge.receivedRequests.length === 1, 5000);
      const exhausted = { reason: { message: "judge credential budget exhausted" } };
      await seed.update("budgets", budgetId, {
        scope: "org",
        scope_ref: randomUUID(),
        period: "month",
        ...(scope === "conditional" ? {
          conditional: {
            conditions: [
              { dimension: "api_key", operator: "==", value: caller.id },
              { dimension: "provider_key_tag:rollout", operator: "==", value: name },
            ],
            exhausted,
          },
        } : {
          resource_tag: { kind: "provider_key", key: "rollout", value: name, exhausted },
        }),
      });
      await waitForWrites();
      expect(await status(name)).toBe(429);
      release();
      const response = await pending;
      expect(judge.receivedRequests).toHaveLength(1);
      expect(response.status).toBe(429);
      expect(await response.json()).toMatchObject({ error: { code: "budget_exceeded", scope } });
      expect(await usageFor(response)).toContainEqual(expect.objectContaining({
        attempt_kind: "judge",
        status_code: 429,
        error_class: "billing_error",
      }));
    } finally {
      release();
      abort.abort();
      await pending?.catch(() => undefined);
      await seed.delete("budgets", budgetId);
      await judge.close();
    }
  });

  test("a streaming ensemble judge uses a budget lifted while the panel is running", async (ctx) => {
    if (!app) return ctx.skip();
    const name = "tag-ensemble-budget-lifted";
    const judge = `${name}-judge`;
    const panel = `${name}-panel`;
    const budgetId = randomUUID();
    const body = JSON.stringify({
      id: "panel-response", object: "chat.completion", model: "gpt-4o-mini",
      choices: [{ index: 0, message: { role: "assistant", content: "panel answer" }, finish_reason: "stop" }],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    });
    const abort = new AbortController();
    let release = () => {};
    const upstream = await startOpenAiUpstream({
      rawBodyChunks: [body.slice(0, 20), body.slice(20)],
      rawContentType: "application/json",
      afterFirstEvent: new Promise<void>((resolve) => { release = resolve; }),
    });
    const judgeUpstream = await startOpenAiUpstream({
      streamEvents: [
        JSON.stringify({
          id: "judge-response", object: "chat.completion.chunk", model: "gpt-4o-mini",
          choices: [{ index: 0, delta: { content: "judged" }, finish_reason: "stop" }],
        }),
        "[DONE]",
      ],
    });
    let pending: Promise<Response> | undefined;
    try {
      const panelKey = await seed.createProviderKey({
        display_name: panel, api_key: "sk-panel", api_base: `${upstream.baseUrl}/v1`,
      });
      await seed.createModel({
        display_name: panel, provider: "openai", model_name: "gpt-4o-mini", provider_key_id: panelKey.id,
      });
      const judgeKey = await seed.createProviderKey({
        display_name: judge, api_key: "sk-judge", api_base: `${judgeUpstream.baseUrl}/v1`,
      });
      await seed.createModel({
        display_name: judge, provider: "openai", model_name: "gpt-4o-mini",
        provider_key_id: judgeKey.id, tags: { judge: name },
      });
      await seed.createModel({
        display_name: name,
        ensemble: {
          panel: [{ model: panel }, { model: "tag-fallback" }],
          judge: { model: judge },
          min_responses: 2,
        },
      });
      await seed.update("budgets", budgetId, {
        scope: "api_key", scope_ref: caller.id, period: "month",
        conditional: {
          conditions: [
            { dimension: "api_key", operator: "==", value: caller.id },
            { dimension: "model_tag:judge", operator: "==", value: name },
          ],
          exhausted: { reason: {} },
        },
      });
      await waitForWrites();
      expect(await status(judge)).toBe(429);

      const before = fallback.receivedRequests.length;
      pending = request(name, { stream: true, signal: AbortSignal.any([abort.signal, AbortSignal.timeout(15_000)]) });
      void pending.catch(() => undefined);
      await waitConfigPropagation(async () => upstream.receivedRequests.length === 1, 5000);
      await seed.delete("budgets", budgetId);
      await waitForWrites();
      release();

      const response = await pending;
      const wire = await response.text();
      expect(response.status, wire).toBe(200);
      expect(wire).toContain("[DONE]");
      expect(fallback.receivedRequests).toHaveLength(before + 1);
      expect(judgeUpstream.receivedRequests).toHaveLength(1);
      expect(JSON.parse(judgeUpstream.receivedRequests[0]!.body)).toMatchObject({ stream: true });
    } finally {
      release();
      abort.abort();
      await pending?.catch(() => undefined);
      await seed.delete("budgets", budgetId);
      await upstream.close();
      await judgeUpstream.close();
    }
  });

  test("only nested exhaustion blocks the addressed model or removes the candidate", async (ctx) => {
    if (!app) return ctx.skip();
    const id = randomUUID();
    const org = randomUUID();
    const reason = { message: "tag budget exceeded", limit: "3", spent: "4", remaining: "-1" };
    const write = async (kind: string, key: string, value: string, exhausted: boolean) => {
      await seed.update("budgets", id, {
        scope: "org",
        scope_ref: org,
        period: "month",
        exhausted: { reason: { message: "legacy compatibility block", scope: "org" } },
        resource_tag: { kind, key, value, ...(exhausted ? { exhausted: { reason } } : {}) },
      });
      await waitForWrites();
    };
    try {
      await write("model", "entry", "router", false);
      expect(await status("tag-group")).toBe(200);
      await write("model", "entry", "router", true);
      const before = upstreamCounts();
      const blocked = await request("tag-group");
      expect(blocked.status).toBe(429);
      expect(await blocked.json()).toMatchObject({
        error: { code: "budget_exceeded", scope: "model_tag", spent: "4.00" },
      });
      expect(upstreamCounts()).toEqual(before);
      expect(await status("tag-fallback")).toBe(200);

      for (const [kind, value] of [["model", "primary"], ["provider_key", "east"]]) {
        await write(kind!, "site", value!, true);
        const before = upstreamCounts();
        const response = await request("tag-group");
        expect(response.status).toBe(200);
        expect(await finish(response)).toMatchObject([{
          resource_tags: { requested_model: groupTags, model: fallbackTags, provider_key: fallbackKeyTags },
        }]);
        expect(upstreamCounts().map((count, i) => count - before[i]!)).toEqual([0, 1]);
        const refusedDirect = await request("tag-primary");
        expect(refusedDirect.status).toBe(429);
        expect(await refusedDirect.json()).toMatchObject({
          error: { code: "budget_exceeded", scope: `${kind}_tag` },
        });
      }
      expect(await status("tag-primary", { upstreamToken: "caller-upstream" })).toBe(502);
    } finally {
      await seed.delete("budgets", id);
    }
  });

  test("guardrail tag scope follows the entry and any enabled exclusion wins over positives", async (ctx) => {
    if (!app) return ctx.skip();
    const guard = await seed.createGuardrail({
      name: "tag-screening",
      kind: "keyword",
      hook_point: "input",
      patterns: [{ kind: "literal", value: BLOCK_TEXT }],
    }, { attach: false });
    const env = { guardrail_id: guard.id, scope_type: "env", scope_id: null, priority: 0 };
    const attach = (entry: Record<string, unknown>) =>
      seed.update("guardrail_attachments", randomUUID(), { ...env, ...entry });
    await attach({ model_tag: { key: "screening", value: "strict" } });
    await attach({ exclusion: { scope_type: "api_key", scope_id: excludedCaller.id }, enabled: false });
    await attach({
      exclusion: { scope_type: "model", scope_id: fallbackModel.id, enabled: false },
      enabled: false,
    });
    await attach({
      exclusion: { scope_type: "model_tag", model_tag: { key: "exception", value: "yes" } },
      enabled: false,
    });
    await waitForWrites();
    const text = { text: BLOCK_TEXT };
    expect(await status("tag-fallback", text)).toBe(422);
    expect(await status("tag-group", text)).toBe(200);
    expect(await status("tag-fallback", { ...text, key: EXCLUDED_CALLER })).toBe(200);
    await seed.attachGuardrailToModel(guard.id, fallbackModel.id);
    await seed.update("models", fallbackModel.id, {
      ...fallbackModel.value,
      tags: { ...fallbackTags, exception: "yes" },
    });
    await waitForWrites();
    expect(await status("tag-fallback", text)).toBe(200);
    // Remove the tag exemption, keeping both positive attachments.
    await seed.update("models", fallbackModel.id, fallbackModel.value);
    await waitForWrites();
    expect(await status("tag-fallback", text)).toBe(422);
    // An enabled model exclusion wins even when both positives match.
    await attach({ exclusion: { scope_type: "model", scope_id: fallbackModel.id }, enabled: false });
    await waitForWrites();
    expect(await status("tag-fallback", text)).toBe(200);
  });

  test("a stream retains the model and credential tags it started with through reload", async (ctx) => {
    if (!app) return ctx.skip();
    let response: Response;
    let tail: Promise<string>;
    let reachedEOF = false;
    try {
      response = await request("tag-stream", { stream: true, signal: AbortSignal.timeout(15_000) });
      expect(response.status).toBe(200);
      expect(response.headers.get("content-type")).toContain("text/event-stream");
      const reader = response.body!.getReader();
      const first = await reader.read();
      expect(first.done).toBe(false);
      expect(new TextDecoder().decode(first.value)).toContain("before reload");
      tail = (async () => {
        const decoder = new TextDecoder();
        let wire = "";
        for (let next = await reader.read(); !next.done; next = await reader.read()) {
          wire += decoder.decode(next.value, { stream: true });
        }
        reachedEOF = true;
        return wire + decoder.decode();
      })();
      void tail.catch(() => undefined);
      await seed.update("models", streamModel.id, { ...streamModel.value, tags: { version: "after" } });
      await seed.update("provider_keys", streamKey.id, { ...streamKey.value, tags: { version: "after" } });
      await waitForWrites();
      expect(reachedEOF).toBe(false);
    } finally {
      releaseStream();
    }
    const wire = await tail;
    expect(wire).toContain("after reload");
    expect(wire).toContain("[DONE]");
    expect(reachedEOF).toBe(true);
    const requestId = response.headers.get("x-aisix-request-id");
    const events = () => cp.telemetryBodies
      .flatMap((body) => (JSON.parse(body) as { events: UsageEvent[] }).events)
      .filter((event) => event.request_id === requestId && event.is_final_attempt);
    await waitConfigPropagation(async () => events().length > 0, 20_000);
    expect(events()).toMatchObject([{
      resource_tags: {
        requested_model: { version: "before" },
        model: { version: "before" },
        provider_key: { version: "before" },
      },
    }]);
    expect(await finish(await request("tag-stream"))).toMatchObject([{
      resource_tags: {
        requested_model: { version: "after" },
        model: { version: "after" },
        provider_key: { version: "after" },
      },
    }]);
  });
});
