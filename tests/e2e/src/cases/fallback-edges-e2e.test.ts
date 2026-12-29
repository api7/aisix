import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: routing failover edge cases. The existing fallback-e2e covers
// the happy path (5xx → fallback → 200). Two real user pain points
// that prior coverage didn't pin:
//
//   1. Non-retryable client errors (400 bad request) MUST NOT trigger
//      fallback. The caller's bug should surface immediately, not get
//      silently re-routed to a different upstream that might 200 on a
//      different prompt — that would mask request bugs and is a real
//      production debugging trap.
//
//   2. When all targets fail, the caller must see a clean error
//      envelope. Hangs or generic 500s break SDK error-handling
//      assumptions.
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) for
// the request/response shape; the gateway's fallback policy is its
// own contract.

const CALLER_PLAINTEXT = "sk-fb-edges-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("fallback edge cases e2e", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  // Each test sets up its own pair/triple of mock upstreams so the
  // request-count assertions stay isolated across cases.
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    // Wildcard ApiKey lets the same caller reach every per-test
    // virtual model without re-issuing keys.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  test("non-retryable 4xx (400) does NOT trigger fallback — caller sees the 4xx", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    // First target returns a 400 with an OpenAI-shape error envelope.
    // The point of fallback is to insulate callers from upstream
    // *infrastructure* failures (timeouts, 5xx, connection resets) —
    // not from the caller's own bad input. A 400 means "your request
    // is malformed"; falling over to a different upstream and getting
    // a 200 there would tell the caller "you know what, try again, it
    // worked the second time" — which is misleading.
    const badRequestUpstream = await startOpenAiUpstream({
      status: 400,
      errorBody: {
        error: {
          message: "Invalid 'model' parameter",
          type: "invalid_request_error",
          code: "invalid_model",
        },
      },
    });
    const goodUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-good",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "should NOT be reached" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });
    upstreams.push(badRequestUpstream, goodUpstream);

    const badPk = await seed.createProviderKey({
      display_name: "fb-edges-400-pk",
      api_key: "sk-mock",
      api_base: `${badRequestUpstream.baseUrl}/v1`,
    });
    const goodPk = await seed.createProviderKey({
      display_name: "fb-edges-400-good-pk",
      api_key: "sk-mock",
      api_base: `${goodUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "fb-edges-400-bad",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: badPk.id,
    });
    await seed.createModel({
      display_name: "fb-edges-400-good",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: goodPk.id,
    });
    await seed.createModel({
      display_name: "fb-edges-400-virtual",
      routing: {
        strategy: "failover",
        targets: [
          { model: "fb-edges-400-bad" },
          { model: "fb-edges-400-good" },
        ],
      },
    });

    const client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
      maxRetries: 0,
    });

    await waitConfigPropagation(async () => {
      try {
        await client.chat.completions.create({
          model: "fb-edges-400-good",
          messages: [{ role: "user", content: "ready-probe-good" }],
        });
        return true;
      } catch {
        return false;
      }
    });
    // Second propagation gate on the virtual model itself. Without
    // this, a slow CI that loaded `fb-edges-400-good` first but
    // hadn't yet registered the routing block could still emit a
    // 400 here — but from "unknown virtual model", not from the bad
    // target's 400 the test is meant to verify. The "good upstream
    // count == 0" assertion would then trivially pass on a broken
    // gateway. The expected outcome here is APIError 400 (the bad
    // target propagating up); 200 means the bad target wasn't
    // tried, which is the wrong config state.
    await waitConfigPropagation(async () => {
      try {
        await client.chat.completions.create({
          model: "fb-edges-400-virtual",
          messages: [{ role: "user", content: "ready-probe-virtual" }],
        });
        return false; // 200 means bad target wasn't reached
      } catch (e) {
        return e instanceof APIError && e.status === 400;
      }
    });

    const badBaseline = badRequestUpstream.receivedRequests.length;
    const goodBaseline = goodUpstream.receivedRequests.length;

    let caught: unknown;
    try {
      await client.chat.completions.create({
        model: "fb-edges-400-virtual",
        messages: [{ role: "user", content: "trigger 400" }],
      });
    } catch (e) {
      caught = e;
    }

    // The caller MUST see the 400 propagated, not a 200 from the
    // fallback target. If the gateway silently re-routed, this
    // assertion would fail because the call would have succeeded.
    expect(caught).toBeInstanceOf(APIError);
    if (!(caught instanceof APIError)) {
      throw new Error("unreachable: caught is not APIError");
    }
    expect(caught.status).toBe(400);
    // Disambiguate "bad target's 400 propagated" from "unknown
    // virtual model 400" — same envelope-discrimination pattern
    // allowed-models-e2e uses. The bad target's mock body declares
    // type `invalid_request_error`; a "model not found" 400 would
    // contain that phrase in the message.
    const errMsg = (caught.error as { message?: unknown })?.message;
    expect(typeof errMsg).toBe("string");
    expect((errMsg as string).toLowerCase()).not.toContain("not found");

    // Bad target was called exactly once (the dispatch attempt).
    // Good target was NOT called: a 4xx is not a retryable signal,
    // so dispatch must short-circuit instead of walking the list.
    expect(badRequestUpstream.receivedRequests.length - badBaseline).toBe(1);
    expect(goodUpstream.receivedRequests.length - goodBaseline).toBe(0);
  });

  test("all targets fail → caller sees a clean error envelope, not hang", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    // Both targets return retryable 5xx — fallback walks the list,
    // exhausts options, must surface a clean error to the caller.
    // A regression that hung indefinitely or returned a non-OpenAI-
    // shape generic 500 would break SDK error handling.
    const bad1 = await startOpenAiUpstream({
      status: 503,
      errorBody: { error: { message: "bad1 down", type: "server_error" } },
    });
    const bad2 = await startOpenAiUpstream({
      status: 502,
      errorBody: { error: { message: "bad2 down", type: "server_error" } },
    });
    upstreams.push(bad1, bad2);

    const pk1 = await seed.createProviderKey({
      display_name: "fb-edges-allfail-1-pk",
      api_key: "sk-mock",
      api_base: `${bad1.baseUrl}/v1`,
    });
    const pk2 = await seed.createProviderKey({
      display_name: "fb-edges-allfail-2-pk",
      api_key: "sk-mock",
      api_base: `${bad2.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "fb-edges-allfail-1",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk1.id,
    });
    await seed.createModel({
      display_name: "fb-edges-allfail-2",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk2.id,
    });
    await seed.createModel({
      display_name: "fb-edges-allfail-virtual",
      routing: {
        strategy: "failover",
        targets: [
          { model: "fb-edges-allfail-1" },
          { model: "fb-edges-allfail-2" },
        ],
      },
    });

    const client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
      // 30s leaves headroom for dispatch + retry walk + envelope
      // render even on a constrained CI runner; small enough that
      // a true gateway hang still surfaces as a test failure within
      // a reasonable bound rather than running indefinitely.
      timeout: 30_000,
      maxRetries: 0,
    });

    await waitConfigPropagation(async () => {
      // Probe via the virtual model directly. Both real targets are
      // down; the only positive outcome the test cares about is the
      // routing block being loaded so the dispatcher can walk both
      // targets. A 5xx from the SDK proves snapshot is loaded; a
      // 4xx (e.g. unknown model) means routing config hasn't landed
      // yet.
      try {
        await client.chat.completions.create({
          model: "fb-edges-allfail-virtual",
          messages: [{ role: "user", content: "ready-probe" }],
        });
        return false; // unexpected 200
      } catch (e) {
        return e instanceof APIError && (e.status ?? 0) >= 500;
      }
    });

    const bad1Baseline = bad1.receivedRequests.length;
    const bad2Baseline = bad2.receivedRequests.length;

    let caught: unknown;
    try {
      await client.chat.completions.create({
        model: "fb-edges-allfail-virtual",
        messages: [{ role: "user", content: "all should fail" }],
      });
    } catch (e) {
      caught = e;
    }

    expect(caught).toBeInstanceOf(APIError);
    if (!(caught instanceof APIError)) {
      throw new Error("unreachable: caught is not APIError");
    }
    // 5xx is the correct family: dispatch was attempted, all upstreams
    // failed, the gateway gives up and reports a server-side error.
    // Anything in the 4xx family would mislead callers into thinking
    // their request was malformed.
    expect(caught.status).toBeGreaterThanOrEqual(500);
    expect(caught.status).toBeLessThan(600);

    // OpenAI-shape error envelope: `error.type` and `error.message`
    // both populated. A regression that surfaced a Rust panic
    // wrapped in a generic Axum 500 would have empty / missing
    // fields here.
    expect(typeof caught.error).toBe("object");
    const errType = (caught.error as { type?: unknown })?.type;
    const errMsg = (caught.error as { message?: unknown })?.message;
    expect(typeof errType).toBe("string");
    expect((errType as string).length).toBeGreaterThan(0);
    expect(typeof errMsg).toBe("string");
    expect((errMsg as string).length).toBeGreaterThan(0);

    // The fail-over walk visits both targets, and the retry budget makes
    // the counts asymmetric on purpose:
    //
    //   target 1 — a fallback is queued behind it, so the (unconfigured)
    //              default budget defers: one attempt, then move on.
    //   target 2 — last in line with nothing to fall over to, so the
    //              default budget applies: initial + 2 retries.
    //
    // A regression that bailed after the first failure would drop bad2 to
    // 0; one that ground every target would inflate bad1 to 3.
    expect(bad1.receivedRequests.length - bad1Baseline).toBe(1);
    expect(bad2.receivedRequests.length - bad2Baseline).toBe(3);
  });

  test("a target the gateway cannot address as configured is passed over for the next one", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }
    const chat = {
      id: "cmpl-good",
      object: "chat.completion",
      created: 1,
      model: "gpt-4o-mini",
      choices: [{ index: 0, message: { role: "assistant", content: "served" }, finish_reason: "stop" }],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    };
    const embedding = {
      object: "list",
      model: "text-embedding-3-small",
      data: [{ object: "embedding", index: 0, embedding: [0.5] }],
      usage: { prompt_tokens: 1, total_tokens: 1 },
    };
    const chatUpstream = await startOpenAiUpstream({ nonStreamBody: chat });
    const embedUpstream = await startOpenAiUpstream({ nonStreamBody: embedding });
    upstreams.push(chatUpstream, embedUpstream);

    const model = async (name: string, key: Record<string, unknown>, modelName = "gpt-4o-mini") => {
      const pk = await seed!.createProviderKey({ display_name: `${name}-pk`, api_key: "sk-mock", ...key });
      await seed!.createModel({
        display_name: name,
        provider: (key.provider as string) ?? "openai",
        model_name: modelName,
        provider_key_id: pk.id,
      });
    };
    await model("fb-edges-chat-good", { api_base: `${chatUpstream.baseUrl}/v1` });
    await model("fb-edges-embed-good", { api_base: `${embedUpstream.baseUrl}/v1` }, "text-embedding-3-small");
    // Each broken in the target's own configuration, and the status that
    // configuration earns when nothing behind it can serve.
    const broken: Record<string, number> = {
      "fb-edges-endpoint": 400,
      "fb-edges-credentials": 401,
      "fb-edges-adapter": 503,
      "fb-edges-no-base": 400,
    };
    await model("fb-edges-endpoint", {
      provider: "azure",
      adapter: "azure-openai",
      api_base: "acme.example.invalid",
    });
    await model(
      "fb-edges-credentials",
      {
        provider: "amazon-bedrock",
        adapter: "bedrock",
        api_key: JSON.stringify({
          access_key_id: "AKID\nBROKEN",
          secret_access_key: "s",
          region: "us-east-1",
        }),
      },
      "amazon.titan-embed-text-v2:0",
    );
    await model("fb-edges-adapter", { provider: "no-such-vendor", adapter: undefined });
    await model("fb-edges-no-base", { provider: "deepseek", adapter: "openai" });
    for (const name of Object.keys(broken)) {
      for (const [suffix, good] of [
        ["chat", "fb-edges-chat-good"],
        ["embed", "fb-edges-embed-good"],
        ["alone", name],
      ]) {
        await seed.createModel({
          display_name: `${name}-${suffix}`,
          routing: {
            strategy: "failover",
            targets: good === name ? [{ model: name }] : [{ model: name }, { model: good }],
          },
        });
      }
    }

    const post = (path: string, body: Record<string, unknown>) =>
      fetch(`${app!.proxyUrl}${path}`, {
        method: "POST",
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}`, "content-type": "application/json" },
        body: JSON.stringify(body),
      });
    const messages = [{ role: "user", content: "hi" }];
    const surfaces: [string, string, Record<string, unknown>][] = [
      ["/v1/chat/completions", "chat", { messages }],
      ["/v1/chat/completions", "chat", { messages, stream: true }],
      ["/v1/messages", "chat", { messages, max_tokens: 16 }],
      ["/v1/messages/count_tokens", "chat", { messages }],
      ["/v1/responses", "chat", { input: "hi" }],
      ["/v1/embeddings", "embed", { input: "hi" }],
    ];
    // This endpoint builds the upstream URL itself and serves OpenAI-wire
    // targets only.
    const speech: (typeof surfaces)[number] = ["/v1/audio/speech", "chat", { input: "hi", voice: "alloy" }];
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      return (await res.text()).includes("fb-edges-no-base-alone");
    });

    for (const [name, status] of Object.entries(broken)) {
      for (const [path, group, body] of name === "fb-edges-no-base" ? [...surfaces, speech] : surfaces) {
        const served = await post(path, { model: `${name}-${group}`, ...body });
        expect(served.status, `${name} ${path}: ${await served.text()}`).toBe(200);
        // The tokens of these targets are counted without calling them.
        if (path === "/v1/messages/count_tokens" && ["fb-edges-endpoint", "fb-edges-no-base"].includes(name)) continue;
        const alone = await post(path, { model: `${name}-alone`, ...body });
        expect(alone.status, `${name} alone ${path}: ${await alone.text()}`).toBe(status);
      }
    }
    // The misconfiguration stays visible once another target serves for it.
    await waitForLogLine(app, (line) => line.includes("WARN") && line.includes("fb-edges-endpoint"), "the failed attempt's warning");
  });
});
