import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  awaitWindowHeadroom,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const condition = (dimension: string, value: string) => ({ dimension, operator: "==", value });
const caller = (name: string) => ({ id: randomUUID(), token: `sk-bc-e2e-${name}` });
const keyA = caller("a");
const keyB = caller("b");
const keyTeam = caller("team");
const keyScoped = caller("scoped");
const keyLifted = caller("lifted");
const keySentinel = caller("sentinel");
const teamId = randomUUID();
const memberId = randomUUID();
const upgradeBlock = { reason: { message: "upgrade compatibility block", scope: "org" } };
const exhausted = { reason: { limit: "0", spent: "0" } };
const messages = [{ role: "user", content: "hello" }];
const refundCases = [
  { path: "completions", key: caller("refund-completions"), body: { model: "on-google", prompt: "hello" } },
  { path: "messages", key: caller("refund-messages"), body: { model: "on-google", max_tokens: 8, messages } },
  { path: "responses", key: caller("refund-responses"), body: { model: "on-google", input: "hello" } },
  { path: "messages/count_tokens", key: caller("refund-count"), body: { model: "on-google-anthropic", messages } },
  { path: "responses/input_tokens", key: caller("refund-input-tokens"), body: { model: "on-google", input: "hello" } },
];

describe("conditional spend budgets", () => {
  let app: SpawnedApp;
  let google: OpenAiUpstream;
  let aws: OpenAiUpstream;
  let classifier: OpenAiUpstream;
  let seed: SeedClient;
  let etcdReachable: boolean;

  const chat = async (key: typeof keyA, model: string, upstreamToken?: string) => {
    const response = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "x-aisix-api-key": key.token,
        "content-type": "application/json",
        ...(upstreamToken ? { authorization: `Bearer ${upstreamToken}` } : {}),
      },
      body: JSON.stringify({ model, messages: [{ role: "user", content: "hello" }] }),
    });
    return { status: response.status, body: await response.json(), headers: response.headers };
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    google = await startOpenAiUpstream();
    aws = await startOpenAiUpstream();
    const embeddings = (count: number) => ({
      object: "list",
      model: "conditional-embedding",
      data: Array.from({ length: count }, (_, index) => ({ object: "embedding", index, embedding: [1, 0, 0] })),
      usage: { prompt_tokens: count, total_tokens: count },
    });
    classifier = await startOpenAiUpstream({
      scriptedResponses: [{ nonStreamBody: embeddings(2) }],
      nonStreamBody: embeddings(1),
    });
    app = await spawnApp({ exposeDebugHeaders: true });
    seed = new SeedClient(etcd, app.etcdPrefix);
    const googleKey = await seed.createProviderKey({
      display_name: "google-credential",
      api_key: "sk-mock-google",
      api_base: `${google.baseUrl}/v1`,
      request: { forward_client_headers: ["authorization"] },
    });
    const awsKey = await seed.createProviderKey({
      display_name: "aws-credential",
      api_key: "sk-mock-aws",
      api_base: `${aws.baseUrl}/v1`,
      tags: { site: "west" },
    });
    const sharedKey = await seed.createProviderKey({
      display_name: "shared-credential",
      api_key: "sk-mock-shared",
      api_base: `${google.baseUrl}/v1`,
    });
    const model = (name: string, providerKeyId: string, tags = {}) =>
      seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: providerKeyId,
        tags,
      });
    await model("on-google", googleKey.id, { pool: "premium" });
    await model("on-google-second", googleKey.id);
    await model("on-aws", awsKey.id);
    await model("on-shared", sharedKey.id);
    const googleAnthropicKey = await seed.createProviderKey({
      display_name: "google-anthropic-credential",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-mock-anthropic",
      api_base: google.baseUrl,
    });
    await seed.createModel({
      display_name: "on-google-anthropic",
      provider: "anthropic",
      model_name: "claude-sonnet-4-5",
      provider_key_id: googleAnthropicKey.id,
    });
    const group = (name: string, first: string, second: string, tags = {}) =>
      seed.createModel({
        display_name: name,
        tags,
        routing: {
          strategy: "failover",
          targets: [{ model: first, priority: 2 }, { model: second, priority: 1 }],
          max_fallbacks: 0,
        },
      });
    await group("mixed", "on-google", "on-aws");
    await group("google-only", "on-google", "on-google-second");
    await group("premium-entry", "on-google", "on-aws", { pool: "premium" });
    await group("semantic-group", "on-google-second", "on-aws", { path: "selected-group" });
    const embeddingKey = await seed.createProviderKey({
      display_name: "conditional-embedding-key",
      api_key: "sk-mock-embedding",
      api_base: `${classifier.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "conditional-embedding",
      provider: "openai",
      model_name: "conditional-embedding",
      provider_key_id: embeddingKey.id,
      embedding: { dimensions: 3, normalize: true },
    });
    await seed.createModel({
      display_name: "semantic-entry",
      semantic: {
        embedding_model: "conditional-embedding",
        routes: [{ name: "selected", target: "semantic-group", examples: ["hello"], threshold: 0.9 }],
        default: "on-google-second",
        match: { threshold: 0.9 },
      },
    });

    await seed.update("teams", teamId, { name: "conditional-budget-team", tags: { dept: "sales" } });
    await seed.update("users", memberId, { name: "conditional-budget-member" });
    const budget = (doc: Record<string, unknown>) => seed.update("budgets", randomUUID(), doc);
    await budget({
      scope: "api_key", scope_ref: keyA.id, period: "month", exhausted: upgradeBlock,
      conditional: {
        conditions: [condition("api_key", keyA.id), condition("provider_key", googleKey.id)],
        exhausted,
      },
    });
    await budget({
      scope: "provider_key", scope_ref: sharedKey.id, period: "month",
      exhausted: { reason: { limit: "0", spent: "0" } },
    });
    await budget({
      scope: "team", scope_ref: teamId, period: "month", exhausted: upgradeBlock,
      conditional: {
        conditions: [condition("team", teamId), condition("model_tag:pool", "premium")],
        exhausted,
      },
    });
    await budget({
      scope: "team", scope_ref: teamId, period: "month", exhausted: upgradeBlock,
      conditional: {
        conditions: [
          condition("team", teamId),
          condition("model_tag:path", "selected-group"),
          condition("provider_key", googleKey.id),
        ],
        exhausted,
      },
    });
    await budget({
      scope: "org", scope_ref: randomUUID(), period: "month", exhausted: upgradeBlock,
      quarterly: { exhausted: upgradeBlock },
      conditional: {
        conditions: [condition("member", memberId), condition("tag:dept", "sales")],
        exhausted,
      },
    });
    await budget({
      scope: "api_key", scope_ref: keyLifted.id, period: "month", exhausted: upgradeBlock,
      quarterly: { exhausted: upgradeBlock },
      conditional: {
        conditions: [condition("api_key", keyLifted.id), condition("provider_key_tag:site", "west")],
        exhausted: {
          period_start: "2026-01-01T00:00:00Z",
          period_end: "2026-04-01T00:00:00Z",
          reason: { limit: "10", spent: "12" },
        },
      },
    });
    await budget({
      scope: "api_key", scope_ref: keyB.id, period: "month", exhausted: upgradeBlock,
      conditional: {
        conditions: [condition("api_key", keyB.id), condition("model_tag:pool", "premium")],
      },
    });
    for (const scenario of refundCases) {
      const credential = scenario.body.model === "on-google" ? googleKey : googleAnthropicKey;
      await budget({
        scope: "api_key", scope_ref: scenario.key.id, period: "month", exhausted: upgradeBlock,
        conditional: {
          conditions: [condition("api_key", scenario.key.id), condition("provider_key", credential.id)],
          exhausted,
        },
      });
    }

    const key = ({ id, token }: typeof keyA, extra: Record<string, unknown> = {}) =>
      seed.update("api_keys", id, {
        key_hash: createHash("sha256").update(token).digest("hex"),
        allowed_models: ["*"],
        ...extra,
      });
    await key(keyA);
    await key(keyB);
    await key(keyTeam, { team_id: teamId });
    await key(keyScoped, { team_id: teamId, user_id: memberId });
    await key(keyLifted);
    for (const scenario of refundCases) {
      await key(scenario.key, { rate_limit: { rpm: 1 } });
    }
    await key(keySentinel);
    await waitConfigPropagation(
      async () => (await new ProxyClient(app.proxyUrl, keySentinel.token).listModels()).status === 200,
    );
  });

  afterAll(async () => {
    await app?.exit();
    await google?.close();
    await aws?.close();
    await classifier?.close();
  });

  test("an exhausted caller and credential combination removes only its own targets", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const googleBefore = google.receivedRequests.length;
    const awsBefore = aws.receivedRequests.length;
    expect((await chat(keyA, "mixed")).status).toBe(200);
    expect((await chat(keyA, "on-aws")).status).toBe(200);
    expect(aws.receivedRequests).toHaveLength(awsBefore + 2);
    const denied = await chat(keyA, "google-only");
    expect(denied.status).toBe(429);
    expect(denied.body).toMatchObject({
      error: { code: "budget_exceeded", scope: "conditional", limit: "0.00" },
    });
    expect(google.receivedRequests).toHaveLength(googleBefore);
    expect((await chat(keyB, "on-google")).status).toBe(200);
    expect((await chat(keyA, "on-google", "caller-credential")).status).toBe(200);
    expect(google.receivedRequests).toHaveLength(googleBefore + 2);
    expect(google.receivedRequests.at(-1)?.headers.authorization).toBe("Bearer caller-credential");
    for (const key of [keyA, keyB]) {
      const shared = await chat(key, "on-shared");
      expect(shared.status).toBe(429);
      expect(shared.body).toMatchObject({ error: { scope: "provider_key" } });
    }
    expect(google.receivedRequests).toHaveLength(googleBefore + 2);
  });

  test("a team and model tag rule matches the addressed model and each target", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const googleBefore = google.receivedRequests.length;
    const awsBefore = aws.receivedRequests.length;
    expect((await chat(keyTeam, "mixed")).status).toBe(200);
    expect(aws.receivedRequests).toHaveLength(awsBefore + 1);
    expect(google.receivedRequests).toHaveLength(googleBefore);
    const denied = await chat(keyTeam, "premium-entry");
    expect(denied.status).toBe(429);
    expect(denied.body).toMatchObject({ error: { scope: "conditional" } });
    expect((await chat(keyB, "premium-entry")).status).toBe(200);
    expect(google.receivedRequests).toHaveLength(googleBefore + 1);
  });

  test.for(refundCases)("/v1/$path refunds the caller's request quota when its credential budget blocks", async (scenario, ctx) => {
    if (!etcdReachable) return ctx.skip();
    await awaitWindowHeadroom();
    const googleBefore = google.receivedRequests.length;
    const awsBefore = aws.receivedRequests.length;
    const refused = await fetch(`${app.proxyUrl}/v1/${scenario.path}`, {
      method: "POST",
      headers: {
        "x-aisix-api-key": scenario.key.token,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
      },
      body: JSON.stringify(scenario.body),
    });
    expect(refused.status, await refused.text()).toBe(429);
    expect(google.receivedRequests).toHaveLength(googleBefore);
    expect((await chat(scenario.key, "on-aws")).status).toBe(200);
    expect(aws.receivedRequests).toHaveLength(awsBefore + 1);
    const limited = await chat(scenario.key, "on-aws");
    expect(limited.status).toBe(429);
    expect(limited.body).toMatchObject({ error: { type: "rate_limit_exceeded" } });
  });

  test("a semantic group's model tag combines with the caller and each actual credential", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const googleBefore = google.receivedRequests.length;
    const awsBefore = aws.receivedRequests.length;
    const routed = await chat(keyTeam, "semantic-entry");
    expect(routed.status).toBe(200);
    expect(routed.headers.get("x-aisix-route")).toBe("selected");
    expect(google.receivedRequests).toHaveLength(googleBefore);
    expect(aws.receivedRequests).toHaveLength(awsBefore + 1);
    expect((await chat(keyTeam, "on-google-second")).status).toBe(200);
    expect(google.receivedRequests).toHaveLength(googleBefore + 1);
  });

  test("caller-only conditions use effective tags and nested quarterly exhaustion", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const awsBefore = aws.receivedRequests.length;
    const denied = await chat(keyScoped, "on-aws");
    expect(denied.status).toBe(429);
    expect(denied.body).toMatchObject({ error: { scope: "conditional", period: "quarter" } });
    expect(Number(denied.headers.get("retry-after"))).toBeGreaterThan(0);
    expect(aws.receivedRequests).toHaveLength(awsBefore);
    expect((await chat(keyTeam, "on-aws")).status).toBe(200);
    expect((await chat(keyLifted, "on-aws")).status).toBe(200);
    expect(aws.receivedRequests).toHaveLength(awsBefore + 2);
  });
});
