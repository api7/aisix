import { createHash, randomUUID } from "node:crypto";
import { expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  completeLines,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLines,
  type SpawnedApp,
} from "../harness/index.js";

test("policy candidates follow creation, identity edits, fallback conditions and deletion", async (ctx) => {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) {
    ctx.skip();
    return;
  }
  const upstream = await startOpenAiUpstream();
  let app: SpawnedApp | undefined;
  try {
    app = await spawnApp();
    const prefix = app.etcdPrefix;
    const provider = randomUUID();
    const model = randomUUID();
    const policy = `${prefix}/rate_limit_policies/${randomUUID()}`;
    const callers = [randomUUID(), randomUUID()];
    const secrets = callers.map((id) => `sk-${id}`);
    const key = (secret: string, member: string) => JSON.stringify({
      key_hash: createHash("sha256").update(secret).digest("hex"),
      allowed_models: ["*"], user_id: member,
    });
    await etcd.put(`${prefix}/provider_keys/${provider}`, JSON.stringify({
      provider: "openai", adapter: "openai", display_name: "candidate-provider",
      api_key: "sk-mock", api_base: `${upstream.baseUrl}/v1`,
    }));
    await etcd.put(`${prefix}/models/${model}`, JSON.stringify({
      display_name: "candidate-model", provider: "openai", model_name: "gpt-4o-mini",
      provider_key_id: provider,
    }));
    const conditional = (conditions: unknown[]) => JSON.stringify({
      name: "candidate-policy", conditions, limits: { rpd: 1 },
    });
    const member = (value: string) => ({ dimension: "member", operator: "==", value });
    await etcd.put(policy, conditional([member("unrelated")]));
    for (let i = 0; i < callers.length; i++) {
      await etcd.put(`${prefix}/api_keys/${callers[i]}`, key(secrets[i], callers[i]));
    }
    // A fresh caller written after each mutation observes its complete prefix
    // without consuming the policy's quota while waiting for propagation.
    const synced = async () => {
      const id = randomUUID();
      const secret = `sk-marker-${id}`;
      await etcd.put(`${prefix}/api_keys/${id}`, key(secret, "readiness"));
      const client = new ProxyClient(app!.proxyUrl, secret);
      await waitConfigPropagation(async () => (await client.listModels()).status === 200);
    };
    const request = async (caller: number, status: number) => {
      const client = new ProxyClient(app!.proxyUrl, secrets[caller]);
      const response = await client.chat({
        model: "candidate-model", messages: [{ role: "user", content: "hello" }],
      });
      expect(response.status, JSON.stringify(response.body)).toBe(status);
    };
    // Every step below reads counters of one UTC day. The wait, when it
    // happens, is part of this test's timeout.
    await awaitWindowHeadroom(30, 86_400);
    await synced();
    await request(0, 200);
    await request(1, 200);

    await etcd.put(policy, conditional([member(callers[0])]));
    await synced();
    await request(0, 200);
    await request(0, 429);
    await request(1, 200);

    await etcd.put(policy, conditional([member(callers[1])]));
    await synced();
    await request(0, 200);
    // The unchanged policy id retains its shared counter across the edit.
    await request(1, 429);

    await etcd.put(policy, conditional([
      { logic: "or", children: [member(callers[0]), member("unrelated")] },
    ]));
    await synced();
    await request(0, 429);
    await request(1, 200);
    await etcd.delete(policy);
    await synced();
    await request(0, 200);

    const classic = (caller: number) => JSON.stringify({
      name: "classic-candidate", scope: "api_key", scope_ref: callers[caller],
      window: "day", max_requests: 1,
    });
    await etcd.put(policy, classic(0));
    await synced();
    await request(0, 200);
    await request(0, 429);
    await request(1, 200);
    await etcd.put(policy, classic(1));
    await synced();
    await request(0, 200);
    await request(1, 200);
    await request(1, 429);
    await etcd.delete(policy);
    await synced();
    await request(1, 200);
  } finally {
    await app?.exit();
    await upstream.close();
  }
}, 90_000);

test("a token cap on a window that counts none is reported once, not on every request", async (ctx) => {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) return ctx.skip();
  const upstream = await startOpenAiUpstream();
  let app: SpawnedApp | undefined;
  try {
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "inert-pk", api_key: "sk-mock", api_base: `${upstream.baseUrl}/v1`,
    });
    const model = await seed.createModel({
      display_name: "inert-model", provider: "openai", model_name: "gpt-4o-mini", provider_key_id: pk.id,
    });
    await seed.createRateLimitPolicy({
      name: "hourly-tokens", scope: "model", scope_ref: model.id,
      window: "hour", max_requests: 1000, max_tokens: 1000,
    });
    const secret = `sk-${randomUUID()}`;
    await seed.createApiKey({
      key_hash: createHash("sha256").update(secret).digest("hex"), allowed_models: ["*"],
    });
    const client = new ProxyClient(app.proxyUrl, secret);
    await waitConfigPropagation(async () => (await client.listModels()).status === 200);
    const served = (l: string) =>
      l.includes("proxy request completed") && l.includes("/v1/chat/completions");
    for (let i = 0; i < 4; i++) {
      const res = await client.chat({
        model: "inert-model", messages: [{ role: "user", content: "hello" }],
      });
      expect(res.status, JSON.stringify(res.body)).toBe(200);
    }
    // The last request's line follows every warning the first three wrote.
    await waitForLogLines(app, served, 4, "the requests' access-log lines");
    const warned = completeLines(app).filter((l) => l.includes("max_tokens ignored"));
    expect(warned).toHaveLength(1);
    expect(warned[0]).toContain("hourly-tokens");
  } finally {
    await app?.exit();
    await upstream.close();
  }
}, 60_000);
