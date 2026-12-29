import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import OpenAI, { APIError } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  awaitWindowHeadroom,
  waitConfigPropagation,
  type MetricSample,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: per-ApiKey RPM=1 rate limit. The first chat completion in a
// minute window succeeds; the second surfaces to the OpenAI SDK as
// `APIError` with `.status === 429` and a populated `Retry-After`
// header (the load-bearing contract for SDK exponential back-off).
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) and
// RFC 7231 §7.1.3 for the `Retry-After` header semantics
// (https://datatracker.ietf.org/doc/html/rfc7231#section-7.1.3).

const CALLER_PLAINTEXT = "sk-rl-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("rate limit e2e: RPM=1 second call gets 429", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "rl-e2e-pk",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "rl-e2e",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    // Rate limit is per-ApiKey here (matching the unit-level
    // `seed_snapshot_with_limits` pattern). RPM=1 means the first
    // call inside a 60s window succeeds; the second is rejected.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["rl-e2e"],
      rate_limit: { rpm: 1 },
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("second call within RPM=1 window surfaces as APIError 429", async (ctx) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return;
    }

    // Use ProxyClient.listModels as the readiness probe — it does not
    // consume the RPM=1 slot, leaving the test its full quota.
    const probe = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    await waitConfigPropagation(async () => {
      const res = await probe.listModels();
      if (res.status !== 200) return false;
      const data = (res.body as { data?: Array<{ id?: string }> }).data ?? [];
      return data.some((m) => m.id === "rl-e2e");
    });

    // maxRetries=0 keeps the SDK from silently retrying around the
    // 429 — without this, the test could falsely pass because the SDK
    // sleeps long enough for the next minute window to open.
    const client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
      maxRetries: 0,
    });

    // The limiter buckets on fixed wall-clock minutes, so a burst that
    // straddles a boundary gets a fresh allowance and the 429 assertion
    // below flaps. Keep the whole burst inside one window.
    await awaitWindowHeadroom();
    // First call burns the only allowed slot.
    const ok = await client.chat.completions.create({
      model: "rl-e2e",
      messages: [{ role: "user", content: "first" }],
    });
    expect(ok.choices[0]?.message.role).toBe("assistant");

    // Second call within the minute → APIError with status 429 AND a
    // populated `Retry-After` header. The header is the load-bearing
    // contract for SDK back-off — drop the assertion and the test
    // would still pass on a gateway that returned 429 with no
    // `Retry-After`, breaking every SDK that relies on it for
    // exponential back-off.
    let caught: unknown;
    try {
      await client.chat.completions.create({
        model: "rl-e2e",
        messages: [{ role: "user", content: "second" }],
      });
    } catch (e) {
      caught = e;
    }
    expect(caught).toBeInstanceOf(APIError);
    if (!(caught instanceof APIError)) {
      // Narrows TS; the expect above already failed if this hits.
      throw new Error("unreachable: caught is not APIError");
    }
    expect(caught.status).toBe(429);
    // OpenAI Node SDK 4.x's APIError.headers is a Proxy that lowercases
    // lookups (createResponseHeaders in core.js), so the lowercase form
    // is the canonical access path.
    const retryAfter = caught.headers?.["retry-after"];
    expect(retryAfter).toBeDefined();
    const retryAfterSeconds = Number.parseInt(String(retryAfter), 10);
    // RPM=1 means the window is at most 60 seconds; a value above
    // that is either a unit confusion or a wall-clock leak. Below 1
    // would tell the SDK to retry immediately, defeating the limit.
    expect(retryAfterSeconds).toBeGreaterThan(0);
    expect(retryAfterSeconds).toBeLessThanOrEqual(60);
  });
});

// E2E: RateLimitPolicy.schedules — recurring suspension windows
// (AISIX-Cloud#1104), driven through etcd exactly as cp-api writes
// them. Windows are picked relative to "now" so the test is
// deterministic without waiting for wall-clock boundaries:
// - an all-week 00:00–24:00 window is always active → suspended
// - a fixed past date (2000-01-01) never matches → enforced
// Also pins the upgrade contract: a pre-`schedules` row (field absent)
// enforces unchanged, and toggling schedules never touches the bucket,
// so the window's burned count survives a suspend/resume cycle.
const SCHED_CALLER = "sk-rlp-sched-e2e-caller";
const SCHED_KEY_ID = "c0000000-0000-0000-0000-000000000011";
const SCHED_POLICY_ID = "d0000000-0000-0000-0000-000000000011";

describe("rate limit policy schedules e2e (AISIX-Cloud#1104)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  const policyDoc = (
    schedules?: Array<Record<string, unknown>>,
  ): Record<string, unknown> => ({
    name: "sched-cap",
    scope: "api_key",
    scope_ref: SCHED_KEY_ID,
    window: "minute",
    max_requests: 1,
    // cp-api omits `schedules` when empty so schedule-less rows stay
    // parseable by pre-`schedules` strict data planes.
    ...(schedules ? { schedules } : {}),
  });

  const alwaysOn = [
    {
      timezone: "UTC",
      days_of_week: ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
      start_time: "00:00",
      end_time: "24:00",
    },
  ];
  const neverOn = [
    {
      timezone: "UTC",
      dates: ["2000-01-01"],
      start_time: "00:00",
      end_time: "24:00",
    },
  ];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "rlp-sched-pk",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "rlp-sched",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    // Start from the pre-`schedules` shape (field absent). Written
    // BEFORE the caller key, so the key authenticating implies the policy
    // is in the snapshot too (tests/e2e/AGENTS.md) — the spec's first
    // assertion is that this policy is already enforcing.
    await seed.update("rate_limit_policies", SCHED_POLICY_ID, policyDoc());
    // api_key scope matches on the key's etcd entry id, so the key
    // needs a fixed id — seed it straight to etcd.
    await etcd.put(
      `${app.etcdPrefix}/api_keys/${SCHED_KEY_ID}`,
      JSON.stringify({
        key_hash: createHash("sha256").update(SCHED_CALLER).digest("hex"),
        allowed_models: ["rlp-sched"],
      }),
    );
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("suspension window pauses the policy; leaving it resumes the same bucket", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    const probe = new ProxyClient(app.proxyUrl, SCHED_CALLER);
    await waitConfigPropagation(async () => {
      const res = await probe.listModels();
      if (res.status !== 200) return false;
      const data = (res.body as { data?: Array<{ id?: string }> }).data ?? [];
      return data.some((m) => m.id === "rlp-sched");
    });

    const client = new OpenAI({
      apiKey: SCHED_CALLER,
      baseURL: `${app.proxyUrl}/v1`,
      maxRetries: 0,
    });
    const callStatus = async (): Promise<number> => {
      try {
        await client.chat.completions.create({
          model: "rlp-sched",
          messages: [{ role: "user", content: "hi" }],
        });
        return 200;
      } catch (e) {
        if (e instanceof APIError) return e.status ?? -1;
        throw e;
      }
    };

    // Keep the burn → suspend → resume sequence inside one fixed
    // minute window so the final 429 provably reuses the burned count.
    await awaitWindowHeadroom(30);

    // Pre-`schedules` row enforces: first call burns the single slot.
    expect(await callStatus()).toBe(200);
    expect(await callStatus()).toBe(429);

    // Enter a suspension window → propagation lands when a call passes
    // again. Suspended probes reserve nothing, so counts stay intact.
    await seed.update(
      "rate_limit_policies",
      SCHED_POLICY_ID,
      policyDoc(alwaysOn),
    );
    await waitConfigPropagation(async () => (await callStatus()) === 200);

    // Leave the window (schedule no longer matches). The bucket still
    // holds the burned slot from this minute, so enforcement resumes
    // as 429 — suspension must not reset quotas.
    await seed.update(
      "rate_limit_policies",
      SCHED_POLICY_ID,
      policyDoc(neverOn),
    );
    await waitConfigPropagation(async () => (await callStatus()) === 429);
  });
});

describe("rate limit e2e: expired local keys are reclaimed under traffic while live quotas and held streams survive", () => {
  const MODEL_NAME = "rl-reclaim-m";
  const DRIVER_KEY = "sk-rl-rec-driver";
  const QUOTA_KEY = "sk-rl-rec-quota";
  const STREAM_KEY = "sk-rl-rec-stream";
  const FRESH_KEY = "sk-rl-rec-fresh";
  const EPHEMERAL_KEYS = Array.from(
    { length: 32 },
    (_, i) => `sk-rl-rec-ephem-${i}`,
  );
  const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

  let app: SpawnedApp | undefined;
  let upstreamServer: Server | undefined;
  let etcdReachable = false;
  let releaseHeldStream: (() => void) | undefined;
  let markStreamOpened: (() => void) | undefined;

  function localKeysOf(samples: MetricSample[]): number {
    const found = samples.find(
      (s) =>
        s.name === "aisix_component_entries" &&
        s.labels.component === "ratelimit_local_keys",
    );
    return found ? found.value : NaN;
  }

  async function pollLocalKeys(
    target: SpawnedApp,
    pred: (count: number) => boolean,
    what: string,
    timeoutMs = 10_000,
  ): Promise<number> {
    const until = Date.now() + timeoutMs;
    let last = NaN;
    while (Date.now() < until) {
      last = localKeysOf(await scrapeMetrics(target.metricsUrl));
      if (Number.isFinite(last) && pred(last)) return last;
      await new Promise((r) => setTimeout(r, 50));
    }
    throw new Error(`timed out waiting for ${what} (last=${last})`);
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstreamServer = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}") as {
          stream?: boolean;
          messages?: Array<{ content?: string }>;
        };
        if (parsed.stream) {
          res.writeHead(200, {
            "content-type": "text/event-stream",
            "cache-control": "no-cache",
            connection: "keep-alive",
          });
          res.write(
            `data: ${JSON.stringify({
              id: "cmpl-stream",
              object: "chat.completion.chunk",
              created: 0,
              model: "gpt-4o-mini",
              choices: [{ index: 0, delta: { role: "assistant", content: "hi" }, finish_reason: null }],
            })}\n\n`,
          );
          markStreamOpened?.();
          releaseHeldStream = () => {
            res.write(
              `data: ${JSON.stringify({
                id: "cmpl-stream",
                object: "chat.completion.chunk",
                created: 0,
                model: "gpt-4o-mini",
                choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
                usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
              })}\n\ndata: [DONE]\n\n`,
            );
            res.end();
          };
          return;
        }

        const burnTokens = parsed.messages?.[0]?.content === "burn-tokens";
        const usage = burnTokens
          ? { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 }
          : { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            id: "cmpl-rec",
            object: "chat.completion",
            created: 0,
            model: "gpt-4o-mini",
            choices: [
              {
                index: 0,
                message: { role: "assistant", content: "ok" },
                finish_reason: "stop",
              },
            ],
            usage,
          }),
        );
      });
    });
    await new Promise<void>((resolve) =>
      upstreamServer!.listen(0, "127.0.0.1", () => resolve()),
    );
    const port = (upstreamServer.address() as AddressInfo).port;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "rl-reclaim-pk",
      api_key: "sk-mock",
      api_base: `http://127.0.0.1:${port}/v1`,
    });
    await seed.createModel({
      display_name: MODEL_NAME,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });

    await seed.createApiKey({
      key_hash: sha256(DRIVER_KEY),
      allowed_models: [MODEL_NAME],
      rate_limit: { rps: 50_000 },
    });
    await seed.createApiKey({
      key_hash: sha256(QUOTA_KEY),
      allowed_models: [MODEL_NAME],
      rate_limit: { rpm: 2, tpm: 100 },
    });
    await seed.createApiKey({
      key_hash: sha256(STREAM_KEY),
      allowed_models: [MODEL_NAME],
      rate_limit: { concurrency: 1 },
    });
    await Promise.all(
      EPHEMERAL_KEYS.map((k) =>
        seed.createApiKey({
          key_hash: sha256(k),
          allowed_models: [MODEL_NAME],
          rate_limit: { rps: 2, tpm: 500 },
        }),
      ),
    );
    // Seeded strictly last so readiness probing on FRESH_KEY guarantees all 32
    // EPHEMERAL_KEYS (at earlier etcd revisions) are already in the snapshot.
    await seed.createApiKey({
      key_hash: sha256(FRESH_KEY),
      allowed_models: [MODEL_NAME],
      rate_limit: { rpm: 5, tpm: 200 },
    });
  });

  afterAll(async () => {
    releaseHeldStream?.();
    await app?.exit();
    if (upstreamServer) {
      await new Promise<void>((resolve) => upstreamServer!.close(() => resolve()));
    }
  });

  test("opportunistic sweeps drop ratelimit_local_keys while preserving active quotas, held streams, and x-ratelimit-* headers", async (ctx) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return;
    }
    const proxyUrl = app.proxyUrl;

    const probe = new ProxyClient(proxyUrl, FRESH_KEY);
    await waitConfigPropagation(async () => {
      const res = await probe.listModels();
      if (res.status !== 200) return false;
      const data = (res.body as { data?: Array<{ id?: string }> }).data ?? [];
      return data.some((m) => m.id === MODEL_NAME);
    });

    const postChat = async (
      apiKey: string,
      content = "ping",
      stream = false,
    ): Promise<Response> =>
      fetch(`${proxyUrl}/v1/chat/completions`, {
        method: "POST",
        headers: {
          authorization: `Bearer ${apiKey}`,
          "content-type": "application/json",
        },
        body: JSON.stringify({
          model: MODEL_NAME,
          stream,
          messages: [{ role: "user", content }],
        }),
      });

    await awaitWindowHeadroom(30);

    // 1. Hold an in-flight stream (`in_flight == 1`) across the entire sweep.
    const streamOpened = new Promise<void>((resolve) => {
      markStreamOpened = resolve;
    });
    const heldStreamPromise = postChat(STREAM_KEY, "hold", true).then(async (r) => ({
      status: r.status,
      text: await r.text(),
    }));
    await streamOpened;

    // 2. Burn 1 request + 8 tokens on the live minute/day quota key.
    const quotaFirst = await postChat(QUOTA_KEY, "burn-tokens");
    expect(quotaFirst.status).toBe(200);
    expect(quotaFirst.headers.get("x-ratelimit-limit-requests")).toBe("2");
    expect(quotaFirst.headers.get("x-ratelimit-remaining-requests")).toBe("1");
    expect(quotaFirst.headers.get("x-ratelimit-remaining-tokens")).toBe("92");
    await quotaFirst.text();

    // 3. Populate 32 short-lived (1s RPS, 0 tokens) keys in parallel.
    const ephemResponses = await Promise.all(
      EPHEMERAL_KEYS.map((k) => postChat(k, "zero-tokens")),
    );
    for (const r of ephemResponses) {
      expect(r.status).toBe(200);
      expect(r.headers.get("x-ratelimit-limit-tokens")).toBe("500");
      expect(r.headers.get("x-ratelimit-remaining-tokens")).toBe("500");
      await r.text();
    }

    // Not all 34: the burst itself drives a few sweep ticks, and when it
    // straddles a second boundary they already reclaim some of its keys.
    const keysBefore = await pollLocalKeys(
      app,
      (n) => n >= 20,
      "ratelimit_local_keys >= 20",
    );
    expect(keysBefore).toBeGreaterThanOrEqual(20);

    // 4. Wait past the 1-second RPS window so all 32 ephemeral keys expire,
    //    then send parallel traffic past the 64-partition sweep cadence.
    await new Promise((r) => setTimeout(r, 1_500));
    for (let batch = 0; batch < 24; batch++) {
      const batchRes = await Promise.all(
        Array.from({ length: 50 }, () => postChat(DRIVER_KEY, "sweep-tick")),
      );
      for (const r of batchRes) {
        expect(r.status).toBe(200);
        await r.text();
      }
    }

    const keysAfter = await pollLocalKeys(
      app,
      (n) => n <= 3,
      "ratelimit_local_keys <= 3 after opportunistic reclamation",
    );
    // Only QUOTA_KEY (live RPM/TPM/TPD), STREAM_KEY (in_flight == 1), and
    // DRIVER_KEY (current-second RPS) can remain.
    expect(keysAfter).toBeLessThanOrEqual(3);

    // 5. In-flight stream reservation must still enforce concurrency=1 (429).
    const streamCollision = await postChat(STREAM_KEY, "collide");
    expect(streamCollision.status).toBe(429);
    expect(streamCollision.headers.get("x-ratelimit-scope")).toBe("concurrency");
    expect(streamCollision.headers.get("x-ratelimit-remaining")).toBe("0");
    await streamCollision.text();

    releaseHeldStream?.();
    const heldDone = await heldStreamPromise;
    expect(heldDone.status).toBe(200);

    // 6. Live RPM=2 / TPM=100 quota must still enforce its burned count.
    const quotaSecond = await postChat(QUOTA_KEY, "zero-tokens");
    expect(quotaSecond.status).toBe(200);
    expect(quotaSecond.headers.get("x-ratelimit-remaining-requests")).toBe("0");
    expect(quotaSecond.headers.get("x-ratelimit-remaining-tokens")).toBe("92");
    await quotaSecond.text();

    const quotaThird = await postChat(QUOTA_KEY, "zero-tokens");
    expect(quotaThird.status).toBe(429);
    expect(quotaThird.headers.get("x-ratelimit-limit")).toBe("2");
    expect(quotaThird.headers.get("x-ratelimit-remaining")).toBe("0");
    await quotaThird.text();

    // 7. A reclaimed key re-entering traffic reports full fresh headroom, and
    //    a never-seen restricted key reports accurate initial headers.
    const reclaimedAgain = await postChat(EPHEMERAL_KEYS[0], "burn-tokens");
    expect(reclaimedAgain.status).toBe(200);
    expect(reclaimedAgain.headers.get("x-ratelimit-limit-tokens")).toBe("500");
    expect(reclaimedAgain.headers.get("x-ratelimit-remaining-tokens")).toBe("492");
    await reclaimedAgain.text();

    const freshRes = await postChat(FRESH_KEY, "zero-tokens");
    expect(freshRes.status).toBe(200);
    expect(freshRes.headers.get("x-ratelimit-limit-requests")).toBe("5");
    expect(freshRes.headers.get("x-ratelimit-remaining-requests")).toBe("4");
    expect(freshRes.headers.get("x-ratelimit-remaining-tokens")).toBe("200");
    await freshRes.text();
  });
});
