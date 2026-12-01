import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockControlPlane,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MockControlPlane,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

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
  let pausedStream: OpenAiUpstream;
  let fallbackModel: Row;
  let streamKey: Row;
  let streamModel: Row;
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
    options: { text?: string; key?: string; stream?: boolean; upstreamToken?: string } = {},
  ) {
    return fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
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
    expect(await etcd.ping()).toBe(true);
    primary = await startOpenAiUpstream({ status: 502 });
    fallback = await startOpenAiUpstream();
    pausedStream = await startOpenAiUpstream({
      afterFirstEvent: new Promise<void>((resolve) => { releaseStream = resolve; }),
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
    const model = (name: string, key: Row, tags: TagMap) =>
      seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: key.id,
        tags,
      });
    const primaryKey = await key("primary", primary, primaryKeyTags);
    fallbackKey = await key("fallback", fallback, fallbackKeyTags);
    streamKey = await key("stream", pausedStream, { version: "before" });
    await model("tag-primary", primaryKey, primaryTags);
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
    await waitForWrites();
  });

  afterAll(async () => {
    releaseStream();
    await app?.exit();
    await cp?.close();
    await Promise.all([primary?.close(), fallback?.close(), pausedStream?.close()]);
  });

  test("fallback snapshots carry the resource of each attempt, and wildcard aliases use their resolved row", async () => {
    const response = await request("tag-group");
    expect(response.status).toBe(200);
    expect(await finish(response)).toMatchObject([
      {
        status_code: 502,
        tags: { pool: "caller" },
        resource_tags: {
          requested_model: groupTags,
          model: primaryTags,
          provider_key: primaryKeyTags,
        },
      },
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

  test("a shared entry match counts a fallback request once, then a direct request shares the cap", async () => {
    await withPolicy({
      conditions: [{ dimension: "model_tag:pool", operator: "==", value: "sg" }],
      limits: { rpd: 2 },
    }, async () => {
      const before = upstreamCounts();
      expect(await status("tag-group")).toBe(200);
      expect(upstreamCounts().map((count, i) => count - before[i]!)).toEqual([1, 1]);
      expect(await status("tag-fallback")).toBe(200);
      expect(await status("tag-fallback")).toBe(429);
      expect(await status("tag-fallback-second")).toBe(200);
    });
  });

  test("an ensemble entry shares the request cap across its panel and judge", async () => {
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

  test("a model bucket is consumed once per admitted attempt even when both entry and target match", async () => {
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

  test("a credential policy splits by the actual key and ignores a forwarded caller credential", async () => {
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

  test("only nested exhaustion blocks the addressed model or removes the candidate", async () => {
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

  test("guardrail tag scope follows the entry and any enabled exclusion wins over positives", async () => {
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

  test("a stream retains the model and credential tags it started with through reload", async () => {
    const response = await request("tag-stream", { stream: true });
    expect(response.status).toBe(200);
    const reader = response.body!.getReader();
    const first = await reader.read();
    expect(first.done).toBe(false);
    try {
      await seed.update("models", streamModel.id, { ...streamModel.value, tags: { version: "after" } });
      await seed.update("provider_keys", streamKey.id, { ...streamKey.value, tags: { version: "after" } });
      await waitForWrites();
    } finally {
      releaseStream();
    }
    while (!(await reader.read()).done) {
      // Wait for the terminal usage event.
    }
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
