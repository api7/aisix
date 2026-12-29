import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitStatusConfigSynced,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// Removing one etcd document must not take another one out of service: not
// the other row of the same name, and not the row whose id a document
// written under the wrong prefix happens to share.

const CALLER = "sk-config-row-removal";

describe("removing a configuration row", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcd: EtcdClient;
  let seed: SeedClient;
  let proxy: ProxyClient;
  let providerKeyId = "";
  let etcdReachable = false;

  const model = (name: string, upstreamModel: string) =>
    seed.createModel({
      display_name: name,
      provider: "openai",
      model_name: upstreamModel,
      provider_key_id: providerKeyId,
    });

  /** Status of one chat call, and the upstream model it was sent to. */
  async function chat(name: string): Promise<{ status: number; sentTo?: string }> {
    const before = upstream!.receivedRequests.length;
    const res = await proxy.chat({ model: name, messages: [{ role: "user", content: "hi" }] });
    const sent = upstream!.receivedRequests[before];
    return { status: res.status, sentTo: sent && (JSON.parse(sent.body) as { model: string }).model };
  }

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    proxy = new ProxyClient(app.proxyUrl, CALLER);
    providerKeyId = (
      await seed.createProviderKey({
        display_name: "pk",
        api_key: "sk-mock",
        api_base: `${upstream.baseUrl}/v1`,
      })
    ).id;
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("of two models with one name, the latest serves, and the other once it is gone", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    await model("shared-name", "older");
    const newer = await model("shared-name", "newer");
    await waitStatusConfigSynced(app!.metricsUrl, seed);
    expect(await chat("shared-name")).toEqual({ status: 200, sentTo: "newer" });

    await seed.delete("models", newer.id);
    await waitStatusConfigSynced(app!.metricsUrl, seed);
    expect(await chat("shared-name")).toEqual({ status: 200, sentTo: "older" });
  });

  test("a document written under the global prefix by mistake is deleted alone", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const kept = await model("kept", "kept-upstream");
    const misplaced = `${app!.etcdPrefix}/global/models/${kept.id}`;
    await etcd.put(misplaced, JSON.stringify(kept.value));
    const refused = async () => {
      const res = await fetch(`${app!.metricsUrl}/status/config`);
      return ((await res.json()) as { unknown_kinds?: unknown[] }).unknown_kinds?.length ?? 0;
    };
    await waitConfigPropagation(async () => (await refused()) === 1);

    await etcd.delete(misplaced);
    await waitConfigPropagation(async () => (await refused()) === 0);
    expect(await chat("kept")).toEqual({ status: 200, sentTo: "kept-upstream" });
  });
});
