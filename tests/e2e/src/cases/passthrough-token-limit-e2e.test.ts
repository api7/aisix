import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the tokens of a passthrough-route answer count towards every token
// limit the caller is subject to, as they do on /v1/chat/completions: the
// key's own, a policy on its team, and the configured Model the request
// names. Each caller below spends its limit with one 12-token answer, so the
// next request is refused before it reaches the upstream.

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const TEAM_ID = "team-pt-tokens";
const LIMIT = 10;

const usage = { prompt_tokens: 6, completion_tokens: 6, total_tokens: 12 };
const chatBody = (withUsage: boolean) => ({
  id: "chatcmpl-pt",
  object: "chat.completion",
  created: 0,
  model: "gpt-pt",
  choices: [{ index: 0, message: { role: "assistant", content: "hello" }, finish_reason: "stop" }],
  ...(withUsage ? { usage } : {}),
});
const chunk = (json: Record<string, unknown>) =>
  JSON.stringify({ id: "chatcmpl-pt", object: "chat.completion.chunk", created: 0, model: "gpt-pt", ...json });
const delta = (content: string) => chunk({ choices: [{ index: 0, delta: { content }, finish_reason: null }] });
const LONG_ANSWER = "The regional sales team grew revenue in every month of the quarter, led by new accounts.";

type Endpoint = "buffered" | "sse" | "silent" | "silent-sse" | "unrecognised" | "paused-sse" | "cached" | "ranking";

describe("passthrough e2e: answers count towards the caller's token limits", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let keys = 0;
  let release: () => void = () => {};
  const upstreams = {} as Record<Endpoint, OpenAiUpstream>;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    const paused = new Promise<void>((resolve) => (release = resolve));
    upstreams.buffered = await startOpenAiUpstream({ nonStreamBody: chatBody(true) });
    upstreams.sse = await startOpenAiUpstream({
      streamEvents: [delta("hello"), chunk({ choices: [], usage }), "[DONE]"],
    });
    upstreams.silent = await startOpenAiUpstream({ nonStreamBody: chatBody(false) });
    upstreams.unrecognised = await startOpenAiUpstream({ nonStreamBody: { status: "queued", text: LONG_ANSWER } });
    upstreams["silent-sse"] = await startOpenAiUpstream({ streamEvents: [delta(LONG_ANSWER), "[DONE]"] });
    upstreams["paused-sse"] = await startOpenAiUpstream({
      streamEvents: [delta(LONG_ANSWER), delta("never read"), "[DONE]"],
      afterFirstEvent: paused,
    });
    // Anthropic reports the cache read beside the input tokens.
    upstreams.cached = await startOpenAiUpstream({
      nonStreamBody: {
        id: "msg_pt",
        type: "message",
        role: "assistant",
        model: "claude-pt",
        content: [{ type: "text", text: "hello" }],
        stop_reason: "end_turn",
        usage: { input_tokens: 2, output_tokens: 2, cache_read_input_tokens: 8 },
      },
    });
    upstreams.ranking = await startOpenAiUpstream({
      nonStreamBody: { rankings: [{ index: 0, logit: 1.5 }], usage: { prompt_tokens: 12, total_tokens: 12 } },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [name, upstream] of Object.entries(upstreams)) {
      const pk = await seed.createProviderKey({
        display_name: `pt-tokens-${name}`,
        api_key: "sk-mock",
        api_base: `${upstream.baseUrl}/v1`,
        tags: { relay: name },
      });
      await seed.createPassthroughRoute({
        name: `pt-tokens-${name}`,
        path_prefix: `/relay/${name}`,
        target_url: upstream.baseUrl,
        provider_key_id: pk.id,
      });
      if (name === "buffered") {
        await seed.createModel({
          display_name: "pt-limited-model",
          provider: "openai",
          model_name: "gpt-pt",
          provider_key_id: pk.id,
          rate_limit: { tpm: LIMIT },
        });
      }
    }
    await seed.createRateLimitPolicy({
      name: "pt-team",
      scope: "team",
      scope_ref: TEAM_ID,
      window: "minute",
      max_tokens: LIMIT,
    });
    await seed.createRateLimitPolicy({
      name: "pt-credential",
      conditions: [{ dimension: "provider_key_tag:relay", operator: "==", value: "sse" }],
      group_by: ["api_key"],
      limits: { tpm: 20 },
    });
  });

  afterAll(async () => {
    release();
    await app?.exit();
    await Promise.all(Object.values(upstreams).map((u) => u.close()));
  });

  /** A fresh caller key, live once this resolves. */
  const caller = async (fields: Record<string, unknown>): Promise<string> => {
    const plaintext = `sk-pt-tokens-${++keys}`;
    await seed!.createApiKey({
      key_hash: sha256(plaintext),
      allowed_models: ["*"],
      allowed_routes: ["*"],
      ...fields,
    });
    await waitConfigPropagation(
      async () => (await new ProxyClient(app!.proxyUrl, plaintext).listModels()).status === 200,
    );
    await awaitWindowHeadroom();
    return plaintext;
  };

  const paths: Partial<Record<Endpoint, string>> = { cached: "messages", ranking: "ranking" };
  const send = (key: string, endpoint: Endpoint, model = "unregistered", signal?: AbortSignal) =>
    fetch(`${app!.proxyUrl}/relay/${endpoint}/v1/${paths[endpoint] ?? "chat/completions"}`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify(
        endpoint === "ranking"
          ? { model, query: { text: "hi" }, passages: [{ text: "hello" }] }
          : {
              model,
              max_tokens: 64,
              stream: endpoint.endsWith("sse"),
              messages: [{ role: "user", content: "hi" }],
            },
      ),
      signal,
    });

  /** Send, read the answer to its end, and return the response. */
  const call = async (key: string, endpoint: Endpoint, model?: string) => {
    const res = await send(key, endpoint, model);
    const body = await res.text();
    return { status: res.status, headers: res.headers, body };
  };

  for (const endpoint of ["buffered", "sse", "cached", "ranking"] as const) {
    test(`a ${endpoint} answer spends the key's token limit`, async (ctx) => {
      if (!app) return ctx.skip();
      const key = await caller({ rate_limit: { tpm: LIMIT } });
      expect((await call(key, endpoint)).status).toBe(200);
      const sent = upstreams[endpoint].receivedRequests.length;

      const refused = await call(key, endpoint);
      expect(refused.status).toBe(429);
      expect(refused.headers.get("retry-after")).toBeTruthy();
      expect(refused.headers.get("x-ratelimit-scope")).toBe("tpm");
      expect(JSON.parse(refused.body).error.type).toBe("rate_limit_exceeded");
      expect(upstreams[endpoint].receivedRequests.length).toBe(sent);
    });
  }

  test("answers spend a team policy shared by two keys", async (ctx) => {
    if (!app) return ctx.skip();
    // One spends it buffered, the other is refused on the streamed route.
    const first = await caller({ team_id: TEAM_ID, user_id: "a" });
    const second = await caller({ team_id: TEAM_ID, user_id: "b" });
    expect((await call(first, "buffered")).status).toBe(200);
    const refused = await call(second, "sse");
    expect(refused.status).toBe(429);
    expect(JSON.parse(refused.body).error.policy.name).toBe("pt-team");
  });

  test("a model's token limit applies only to requests naming it", async (ctx) => {
    if (!app) return ctx.skip();
    const key = await caller({});
    expect((await call(key, "buffered", "pt-limited-model")).status).toBe(200);
    expect((await call(key, "buffered", "pt-limited-model")).status).toBe(429);
    expect((await call(key, "buffered")).status).toBe(200);
  });

  test("an answer is charged once to the key and once to a credential policy", async (ctx) => {
    if (!app) return ctx.skip();
    // 12 tokens a call against 20: a double charge would refuse the second.
    const key = await caller({ rate_limit: { tpm: 20 } });
    expect((await call(key, "sse")).status).toBe(200);
    expect((await call(key, "sse")).status).toBe(200);
    expect((await call(key, "sse")).status).toBe(429);
  });

  test("a completed answer without usage charges an estimate", async (ctx) => {
    if (!app) return ctx.skip();
    for (const endpoint of ["silent", "silent-sse"] as const) {
      const key = await caller({ rate_limit: { tpm: 1 } });
      expect((await call(key, endpoint)).status).toBe(200);
      expect((await call(key, endpoint)).status).toBe(429);
    }
  });

  test("an answer that is not the request's protocol charges nothing", async (ctx) => {
    if (!app) return ctx.skip();
    const key = await caller({ rate_limit: { tpm: 1 } });
    for (let i = 0; i < 3; i++) {
      expect((await call(key, "unrecognised")).status).toBe(200);
    }
  });

  test("a stream the client abandons charges what was generated so far", async (ctx) => {
    if (!app) return ctx.skip();
    const key = await caller({ rate_limit: { tpm: LIMIT } });
    const abort = new AbortController();
    const res = await send(key, "paused-sse", undefined, abort.signal);
    expect(res.status).toBe(200);
    const first = await res.body!.getReader().read();
    expect(new TextDecoder().decode(first.value)).toContain("regional sales");
    abort.abort();

    // The unrecognised answer adds nothing, so only the abandoned stream can
    // have spent the limit.
    await expect
      .poll(async () => (await call(key, "unrecognised")).status, { timeout: 8_000, interval: 100 })
      .toBe(429);
  });
});
