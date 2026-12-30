import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitStatusConfigSynced,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: prompt-response cache policy, identical-request short-circuit.
// With a `CachePolicy{applies_to: "all", enabled: true}` in scope, two
// identical chat completions must result in the upstream being hit only
// once — the second response is served from cache. The gateway emits
// a public `x-aisix-cache: hit|miss` response header (per
// `docs/api-proxy.md` §3 — `hit` if served from cache, `miss`
// otherwise; absent for streaming responses and absent when no
// enabled cache_policy applies to the request). The header is
// observed by cp-api and the dashboard's /logs view via the
// telemetry path; both the header and the persisted
// `usage_events.cache_status` field expose the cache outcome.
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) for
// the request/response shape.

const CALLER_PLAINTEXT = "sk-cache-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("cache policy e2e: identical request hits cache", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp({ exposeDebugHeaders: true });
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "cache-e2e-pk",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "cache-e2e",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    // A policy requires `name`, `enabled`, and `applies_to` to take
    // effect.
    await seed.createCachePolicy({
      name: "cache-e2e-policy",
      enabled: true,
      applies_to: "all",
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["cache-e2e"],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("second identical request is served from cache, upstream not re-hit", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }

    const client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
    });

    const baseline = upstream.receivedRequests.length;

    // First call with a fresh fingerprint — cache miss, upstream hit.
    const first = await client.chat.completions.create({
      model: "cache-e2e",
      messages: [{ role: "user", content: "cached prompt" }],
    });
    expect(upstream.receivedRequests.length).toBe(baseline + 1);

    // Second identical call — cache hit, upstream NOT re-hit.
    const second = await client.chat.completions.create({
      model: "cache-e2e",
      messages: [{ role: "user", content: "cached prompt" }],
    });
    expect(upstream.receivedRequests.length).toBe(baseline + 1);

    // Cache must replay the original response, not synthesize a new
    // one — caller can't distinguish cache hit from upstream re-call.
    expect(second.choices[0]?.message.content).toBe(
      first.choices[0]?.message.content,
    );
    expect(second.choices[0]?.message.role).toBe("assistant");

    // Caller-observable cache signaling — the gateway emits an
    // `x-aisix-cache: hit|miss` header (`miss` on first call when
    // an enabled policy applies, `hit` on identical follow-up).
    // The header is absent when no enabled cache_policy matches
    // the request — that "no header" outcome is pinned in the Rust
    // unit `disabled_cache_policy_does_not_cache_and_emits_no_header`.
    // The OpenAI SDK swallows response headers, so drop down to
    // fetch directly to verify. Use a fresh prompt so this header
    // check doesn't reuse the cache entry built up by the SDK calls
    // above.
    const headerCheckHeaders = {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    };
    const headerCheckBody = JSON.stringify({
      model: "cache-e2e",
      messages: [{ role: "user", content: "header-check-prompt" }],
    });
    const missResp = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: headerCheckHeaders,
      body: headerCheckBody,
    });
    expect(missResp.status).toBe(200);
    expect(missResp.headers.get("x-aisix-cache")).toBe("miss");
    await missResp.text();

    const hitResp = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: headerCheckHeaders,
      body: headerCheckBody,
    });
    expect(hitResp.status).toBe(200);
    expect(hitResp.headers.get("x-aisix-cache")).toBe("hit");
    await hitResp.text();
  });

  test("a policy that names the model or key is used before one for all, and one of no known scope is not used", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const etcd = new EtcdClient();
    const other = await spawnApp({ exposeDebugHeaders: true });
    try {
      const own = new SeedClient(etcd, other.etcdPrefix);
      const pk = await own.createProviderKey({
        display_name: "cache-scope-pk",
        api_key: "sk-mock",
        api_base: `${upstream!.baseUrl}/v1`,
      });
      const model = async (display_name: string) =>
        own.createModel({ display_name, provider: "openai", model_name: "gpt-4o-mini", provider_key_id: pk.id });
      await model("cache-scope-plain");
      await model("cache-scope-named");
      await own.createCachePolicy({ name: "unknown", enabled: true, applies_to: "team:42" });
      const key = await own.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
      const auth = { authorization: `Bearer ${CALLER_PLAINTEXT}`, "content-type": "application/json" };
      const ask = async (name: string, prompt: string) => {
        const res = await fetch(`${other.proxyUrl}/v1/chat/completions`, {
          method: "POST",
          headers: auth,
          body: JSON.stringify({ model: name, messages: [{ role: "user", content: prompt }] }),
        });
        await res.text();
        expect(res.status).toBe(200);
        return res.headers.get("x-aisix-cache");
      };
      await waitStatusConfigSynced(other.metricsUrl, own);
      expect(await ask("cache-scope-plain", "a")).toBeNull();
      expect(await ask("cache-scope-plain", "a")).toBeNull();
      const line = await waitForLogLine(other, (l) => l.includes("cache policy matches no request"), "the unknown scope");
      expect(line).toContain("team:42");

      // `all` keeps an answer for an hour and the named ones for a second, so
      // how long one is kept tells which policy was used.
      await own.createCachePolicy({ name: "for-all", enabled: true, applies_to: "all", ttl_seconds: 3600 });
      await own.createCachePolicy({ name: "for-one", enabled: true, applies_to: "model:cache-scope-named", ttl_seconds: 1 });
      await waitStatusConfigSynced(other.metricsUrl, own);
      for (const [name, later] of [["cache-scope-plain", "hit"], ["cache-scope-named", "miss"]] as const) {
        expect(await ask(name, "b")).toBe("miss");
        await new Promise((r) => setTimeout(r, 1_500));
        expect(await ask(name, "b")).toBe(later);
      }
      await own.createCachePolicy({ name: "for-key", enabled: true, applies_to: `api_key:${key.id}`, ttl_seconds: 1 });
      await waitStatusConfigSynced(other.metricsUrl, own);
      expect(await ask("cache-scope-plain", "c")).toBe("miss");
      await new Promise((r) => setTimeout(r, 1_500));
      expect(await ask("cache-scope-plain", "c")).toBe("miss");
    } finally {
      await other.exit();
    }
  }, 60_000);
});
