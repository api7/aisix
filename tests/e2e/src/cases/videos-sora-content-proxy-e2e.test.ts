import { createHash, randomUUID } from "node:crypto";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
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
  signedVideoId,
} from "../harness/index.js";

// E2E: OpenAI Sora on /v1/videos — the FIRST Proxy-delivery consumer of the
// content-streaming proxy (AISIX-Cloud#1118 content-proxy design).
//
// Unlike the four signed-URL providers (Alibaba/Zhipu/Volcengine/Runway),
// which 302-redirect the caller to a credential-free URL, Sora's finished
// video is fetched from the provider's own authenticated content endpoint.
// The gateway therefore GETs `…/videos/{id}/content` with the provider
// bearer injected and STREAMS the bytes back — it never redirects and never
// exposes the credential.
//
//   Sora:  submit  → {id, status: queued, progress: 0}
//          poll    → {status: in_progress, progress: 40}
//          content → poll {status: completed} then GET …/content → MP4 bytes,
//                    streamed back to the client as video/mp4 with the
//                    provider bearer on the upstream leg (never leaked).
//
// Plus the upstream-error contract: a 403 on the content GET must surface as
// a JSON error envelope, NOT a video body.
//
// The four signed-URL providers' 302 journeys stay covered by
// videos-providers-e2e.test.ts (they must still 302, not proxy).

const CALLER_PLAINTEXT = "sk-videos-sora-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PROVIDER_SECRET = "sk-sora-provider-secret";
const SORA_MODEL = "videos-e2e-sora-model";
const SORA_ERR_MODEL = "videos-e2e-sora-err-model";
const SORA_PROBE_MODEL = "videos-e2e-sora-probe";
const MP4_BYTES = "MP4-BYTES-SORA-e2e-streamed-payload";

describe("videos e2e: openai Sora content-streaming proxy", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let soraErrModelId = "";
  let soraProbeId = "";
  const upstreams: OpenAiUpstream[] = [];

  const headers = {
    authorization: `Bearer ${CALLER_PLAINTEXT}`,
    "content-type": "application/json",
  };

  const submit = async (model: string, extra: Record<string, unknown> = {}) =>
    fetch(`${app!.proxyUrl}/v1/videos`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model,
        prompt: "a paper boat in the rain",
        ...extra,
      }),
    });

  const getVideo = async (id: string, suffix = "") =>
    fetch(`${app!.proxyUrl}/v1/videos/${id}${suffix}`, {
      method: "GET",
      headers: { authorization: headers.authorization },
      redirect: "manual",
    });

  let callerKeyId = "";
  const syntheticId = (modelId: string, alias: string, task: string) =>
    signedVideoId(modelId, alias, task, callerKeyId);

  let soraUpstream: OpenAiUpstream | undefined;

  async function readyAfterWrites() {
    const marker = `sk-${randomUUID()}`;
    await seed!.createApiKey({
      key_hash: createHash("sha256").update(marker).digest("hex"),
      allowed_models: ["*"],
    });
    const probe = new ProxyClient(app!.proxyUrl, marker);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  }

  async function seedCredentialPolicy(
    upstream: OpenAiUpstream,
    limits: Record<string, number>,
  ) {
    const scope = randomUUID();
    const alias = `sora-attempt-${scope}`;
    const pk = await seed!.createProviderKey({
      display_name: alias,
      provider: "openai",
      api_key: PROVIDER_SECRET,
      api_base: `${upstream.baseUrl}/v1`,
      tags: { video_pool: scope },
      request: { forward_client_headers: ["authorization"] },
    });
    const model = await seed!.createModel({
      display_name: alias,
      provider: "openai",
      model_name: "sora-2-mock",
      provider_key_id: pk.id,
      retries: 1,
    });
    const policy = await seed!.createRateLimitPolicy({
      name: alias,
      conditions: [{ dimension: "provider_key_tag:video_pool", operator: "==", value: scope }],
      group_by: ["provider_key"],
      limits,
    });
    await readyAfterWrites();
    const id = syntheticId(model.id, alias, "video_attempt");
    const call = (suffix = "", bearer?: string, signal?: AbortSignal) =>
      fetch(`${app!.proxyUrl}/v1/videos/${id}${suffix}`, {
        signal,
        headers: {
          "x-aisix-api-key": CALLER_PLAINTEXT,
          ...(bearer ? { authorization: `Bearer ${bearer}` } : {}),
        },
      });
    return { scope, policy, call };
  }

  const completed = {
    object: "video",
    id: "video_attempt",
    status: "completed",
    progress: 100,
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    // Journey upstream — request order: submit, poll (in_progress),
    // content-route poll (completed), content GET (MP4 bytes).
    soraUpstream = await startOpenAiUpstream({
      scriptedResponses: [
        {
          nonStreamBody: {
            id: "video_e2e_1",
            object: "video",
            model: "sora-2-mock",
            status: "queued",
            progress: 0,
            created_at: 1770000000,
          },
        },
        {
          nonStreamBody: {
            id: "video_e2e_1",
            object: "video",
            model: "sora-2-mock",
            status: "in_progress",
            progress: 40,
            size: "1280x720",
            created_at: 1770000000,
          },
        },
        {
          nonStreamBody: {
            id: "video_e2e_1",
            object: "video",
            model: "sora-2-mock",
            status: "completed",
            progress: 100,
            seconds: "8",
            created_at: 1770000000,
          },
        },
        { rawBody: MP4_BYTES, rawContentType: "video/mp4" },
      ],
    });
    upstreams.push(soraUpstream);

    // Error-case upstream — content-route poll returns completed, then the
    // content GET returns a 403 (expired download).
    const soraErrUpstream = await startOpenAiUpstream({
      scriptedResponses: [
        {
          nonStreamBody: {
            id: "video_err",
            object: "video",
            model: "sora-2-mock",
            status: "completed",
            progress: 100,
          },
        },
        {
          status: 403,
          errorBody: {
            error: { code: "expired", message: "download URL has expired" },
          },
        },
      ],
    });
    upstreams.push(soraErrUpstream);

    // Probe upstream — any poll returns a completed task, so readiness
    // probing never consumes the scripted journey steps above.
    const soraProbeUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "video_probe",
        object: "video",
        model: "sora-2-mock",
        status: "completed",
        progress: 100,
      },
    });
    upstreams.push(soraProbeUpstream);

    const seedModel = async (name: string, apiBase: string) => {
      const pk = await seed!.createProviderKey({
        display_name: `${name}-pk`,
        api_key: PROVIDER_SECRET,
        api_base: apiBase,
        provider: "openai",
      });
      return seed!.createModel({
        display_name: name,
        provider: "openai",
        model_name: "sora-2-mock",
        provider_key_id: pk.id,
      });
    };

    await seedModel(SORA_MODEL, soraUpstream.baseUrl);
    const errModel = await seedModel(SORA_ERR_MODEL, soraErrUpstream.baseUrl);
    const probe = await seedModel(SORA_PROBE_MODEL, soraProbeUpstream.baseUrl);
    soraErrModelId = errModel.id;
    soraProbeId = probe.id;

    callerKeyId = (
      await seed.createApiKey({
        key_hash: CALLER_KEY_HASH,
        allowed_models: ["*"],
      })
    ).id;

    // Readiness: the probe model must answer a completed poll, proving the
    // apikey + provider-key + model rows propagated to the data plane.
    await waitConfigPropagation(async () => {
      try {
        const r = await getVideo(
          syntheticId(soraProbeId, SORA_PROBE_MODEL, "probe-task"),
        );
        if (r.status !== 200) {
          await r.text();
          return false;
        }
        const rj = (await r.json()) as { status?: unknown };
        return rj.status === "completed";
      } catch {
        return false;
      }
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  test.for(["", "/content"])("a retrying video poll%s consumes a credential policy slot per attempt", async (suffix, ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const upstream = await startOpenAiUpstream({
      scriptedResponses: [{ status: 502 }, { nonStreamBody: completed }],
    });
    upstreams.push(upstream);
    const { call, policy } = await seedCredentialPolicy(upstream, { rpm: 1 });
    await awaitWindowHeadroom();
    const reply = await call(suffix);
    expect(upstream.receivedRequests.map((r) => r.path)).toEqual(["/v1/videos/video_attempt"]);
    expect(reply.status).toBe(429);
    expect(await reply.json()).toMatchObject({ error: { policy: { id: policy.id } } });
  });

  test("an authenticated video download needs a credential policy slot after its poll", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const upstream = await startOpenAiUpstream({
      scriptedResponses: [
        { nonStreamBody: completed },
        { rawBody: MP4_BYTES, rawContentType: "video/mp4" },
      ],
    });
    upstreams.push(upstream);
    const { call, policy } = await seedCredentialPolicy(upstream, { rpm: 1 });
    await awaitWindowHeadroom();
    const reply = await call("/content");
    expect(upstream.receivedRequests.map((r) => r.path)).toEqual(["/v1/videos/video_attempt"]);
    expect(reply.status).toBe(429);
    expect(await reply.json()).toMatchObject({ error: { policy: { id: policy.id } } });
  });

  test("a video poll rechecks its credential tag budget before retrying", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const budgetId = randomUUID();
    const abort = new AbortController();
    let release = () => {};
    const upstream = await startOpenAiUpstream({
      scriptedResponses: [{
        status: 502,
        rawErrorBodyChunks: [JSON.stringify({ error: { message: "poll failed" } })],
        afterFirstEvent: new Promise<void>((resolve) => { release = resolve; }),
      }],
      nonStreamBody: completed,
    });
    upstreams.push(upstream);
    let pending: Promise<Response> | undefined;
    try {
      const { call, scope } = await seedCredentialPolicy(upstream, { rpd: 2 });
      pending = call("", undefined, AbortSignal.any([abort.signal, AbortSignal.timeout(15_000)]));
      void pending.catch(() => undefined);
      await waitConfigPropagation(async () => upstream.receivedRequests.length === 1, 5000);
      await seed.update("budgets", budgetId, {
        scope: "org",
        scope_ref: randomUUID(),
        period: "month",
        resource_tag: {
          kind: "provider_key",
          key: "video_pool",
          value: scope,
          exhausted: { reason: { message: "poll credential budget exhausted" } },
        },
      });
      await readyAfterWrites();
      const probe = await call();
      expect(probe.status).toBe(429);
      await probe.arrayBuffer();
      release();
      const response = await pending;
      expect(upstream.receivedRequests).toHaveLength(1);
      expect(response.status).toBe(429);
      expect(await response.json()).toMatchObject({ error: { code: "budget_exceeded", scope: "provider_key_tag" } });

      await seed.delete("budgets", budgetId);
      await readyAfterWrites();
      const allowed = await call();
      expect(allowed.status).toBe(200);
      await allowed.arrayBuffer();
      expect(upstream.receivedRequests).toHaveLength(2);
    } finally {
      release();
      abort.abort();
      await pending?.catch(() => undefined);
      await seed.delete("budgets", budgetId);
    }
  });

  test("a video download holds the actual credential's concurrency slot until EOF", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    let release: () => void = () => undefined;
    const resume = new Promise<void>((resolve) => { release = resolve; });
    const upstream = await startOpenAiUpstream({
      nonStreamBody: completed,
      scriptedResponses: [
        { nonStreamBody: completed },
        {
          rawBodyChunks: ["MP4-FIRST", "MP4-LAST"],
          rawContentType: "video/mp4",
          afterFirstEvent: resume,
        },
      ],
    });
    upstreams.push(upstream);
    const { call, policy } = await seedCredentialPolicy(upstream, { concurrency: 1 });
    try {
      const reply = await call("/content", undefined, AbortSignal.timeout(8000));
      expect(reply.status).toBe(200);
      const reader = reply.body!.getReader();
      expect((await reader.read()).done).toBe(false);

      const poll = await call();
      expect(upstream.receivedRequests.map((r) => r.path)).toEqual([
        "/v1/videos/video_attempt",
        "/v1/videos/video_attempt/content",
      ]);
      expect(poll.status).toBe(429);
      expect(await poll.json()).toMatchObject({ error: { policy: { id: policy.id } } });

      release();
      while (!(await reader.read()).done) {
        // The downstream stream has to drain before the next poll.
      }
      expect((await call()).status).toBe(200);
    } finally {
      release();
    }
  });

  test("a video download that stalls part-way is broken off", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    // Without a `Content-Length`, which would show the short read by itself.
    const upstream = createServer((req, res) => {
      if (!req.url!.endsWith("/content")) {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify(completed));
        return;
      }
      res.writeHead(200, { "content-type": "video/mp4" });
      res.write("partial");
    });
    await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
    try {
      const pk = await seed.createProviderKey({
        display_name: "sora-stall-pk",
        provider: "openai",
        api_key: PROVIDER_SECRET,
        api_base: `http://127.0.0.1:${(upstream.address() as AddressInfo).port}/v1`,
      });
      const model = await seed.createModel({
        display_name: "sora-stall",
        provider: "openai",
        model_name: "sora-2-mock",
        provider_key_id: pk.id,
        stream_timeout: 500,
      });
      await readyAfterWrites();
      const res = await getVideo(syntheticId(model.id, "sora-stall", "video_attempt"), "/content");
      expect(res.status).toBe(200);
      const reader = res.body!.getReader();
      expect(Buffer.from((await reader.read()).value!).toString()).toBe("partial");
      await expect(reader.read()).rejects.toThrow();
    } finally {
      upstream.closeAllConnections();
      upstream.close();
    }
  });

  test("a forwarded credential avoids the stored key's exhausted tag budget", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const upstream = await startOpenAiUpstream({
      scriptedResponses: [
        { nonStreamBody: completed },
        { rawBody: MP4_BYTES, rawContentType: "video/mp4" },
      ],
    });
    upstreams.push(upstream);
    const { call, scope } = await seedCredentialPolicy(upstream, { rpm: 1 });
    await seed.update("budgets", randomUUID(), {
      scope: "org",
      scope_ref: randomUUID(),
      period: "month",
      resource_tag: {
        kind: "provider_key",
        key: "video_pool",
        value: scope,
        exhausted: { reason: { message: "video budget exhausted" } },
      },
    });
    await readyAfterWrites();
    const denied = await call("/content");
    expect(denied.status).toBe(429);
    expect(await denied.json()).toMatchObject({
      error: { code: "budget_exceeded", scope: "provider_key_tag" },
    });
    expect(upstream.receivedRequests).toHaveLength(0);

    const forwarded = await call("/content", "caller-video-key");
    expect(forwarded.status).toBe(200);
    expect(await forwarded.text()).toBe(MP4_BYTES);
    expect(upstream.receivedRequests.map((r) => [r.path, r.headers.authorization])).toEqual([
      ["/v1/videos/video_attempt", "Bearer caller-video-key"],
      ["/v1/videos/video_attempt/content", "Bearer caller-video-key"],
    ]);
  });

  test("sora: submit → poll(progress) → content PROXY streams bytes, key not leaked", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    const created = await submit(SORA_MODEL, { seconds: 8, size: "1280x720" });
    expect(created.status).toBe(200);
    const video = (await created.json()) as Record<string, unknown>;
    expect(video.object).toBe("video");
    // The submit response carries a real status; a fresh job is queued.
    expect(video.status).toBe("queued");
    expect(video.model).toBe(SORA_MODEL);
    const id = video.id as string;
    expect(typeof id).toBe("string");

    // Submit wire shape: flat {model, prompt, seconds string, size} on the
    // documented /v1/videos path.
    expect(soraUpstream!.receivedRequests.length).toBe(1);
    const sub = soraUpstream!.receivedRequests[0]!;
    expect(sub.method).toBe("POST");
    expect(sub.path).toBe("/v1/videos");
    const wire = JSON.parse(sub.body) as Record<string, unknown>;
    expect(wire.model).toBe("sora-2-mock");
    expect(wire.prompt).toBe("a paper boat in the rain");
    // seconds is rendered as the string enum the create param types.
    expect(wire.seconds).toBe("8");
    expect(wire.size).toBe("1280x720");

    // Poll passes the real granular progress through (not the binary 0/100).
    const poll = await getVideo(id);
    expect(poll.status).toBe(200);
    const polled = (await poll.json()) as Record<string, unknown>;
    expect(polled.status).toBe("in_progress");
    expect(polled.progress).toBe(40);
    expect(polled.size).toBe("1280x720");
    expect(soraUpstream!.receivedRequests[1]!.path).toBe(
      "/v1/videos/video_e2e_1",
    );

    // Content: PROXY delivery. The gateway streams the MP4 bytes back — no
    // 302 redirect — and the response is labelled video/mp4.
    const content = await getVideo(id, "/content");
    expect(content.status).toBe(200);
    expect(content.headers.get("content-type")).toBe("video/mp4");
    expect(content.headers.get("content-disposition")).toContain("attachment");
    const bodyText = await content.text();
    expect(bodyText).toBe(MP4_BYTES);
    // The provider credential must NEVER appear in the client-visible bytes.
    expect(bodyText).not.toContain(PROVIDER_SECRET);
    // ...nor echo the upstream auth header back to the client.
    expect(content.headers.get("authorization")).toBeNull();

    // The upstream content GET carried the provider bearer (injected by the
    // gateway) — and the client never saw it.
    const contentReq = soraUpstream!.receivedRequests.find((r) =>
      r.path.endsWith("/content"),
    );
    expect(contentReq).toBeDefined();
    expect(contentReq!.method).toBe("GET");
    expect(contentReq!.path).toBe("/v1/videos/video_e2e_1/content");
    expect(contentReq!.headers["authorization"]).toBe(
      `Bearer ${PROVIDER_SECRET}`,
    );
  });

  test("sora: a download is relayed as the upstream answers it", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const paths: string[] = [];
    const server = createServer((req, res) => {
      const url = new URL(req.url ?? "/", "http://upstream");
      if (!url.pathname.endsWith("/content")) {
        res.setHeader("content-type", "application/json");
        return res.end(JSON.stringify({ ...completed, id: "video_dl" }));
      }
      paths.push(url.pathname + url.search);
      if (url.searchParams.get("variant") === "a b&c") {
        res.setHeader("content-type", "image/webp");
        return res.end("WEBP");
      }
      res.setHeader("content-type", "video/mp4");
      if (url.searchParams.get("variant") === "stall") {
        // Chunked, and never ended.
        return res.write(MP4_BYTES);
      }
      const from = Number(/^bytes=(\d+)-$/.exec(req.headers.range ?? "")?.[1] ?? 0);
      const part = MP4_BYTES.slice(from);
      res.setHeader("accept-ranges", "bytes");
      res.setHeader("etag", '"v1"');
      res.setHeader("content-length", part.length);
      if (from > 0) {
        res.statusCode = 206;
        res.setHeader("content-range", `bytes ${from}-${MP4_BYTES.length - 1}/${MP4_BYTES.length}`);
      }
      return res.end(part);
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    try {
      const pk = await seed.createProviderKey({
        display_name: "sora-download-pk",
        provider: "openai",
        api_key: PROVIDER_SECRET,
        api_base: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
        request: { forward_client_headers: ["range"] },
      });
      const model = await seed.createModel({
        display_name: "sora-download",
        provider: "openai",
        model_name: "sora-2-mock",
        provider_key_id: pk.id,
        stream_timeout: 1_000,
      });
      await readyAfterWrites();
      const id = syntheticId(model.id, "sora-download", "video_dl");
      const download = (query: string, extra: Record<string, string> = {}) =>
        fetch(`${app!.proxyUrl}/v1/videos/${id}/content${query}`, {
          headers: { authorization: headers.authorization, ...extra },
        });

      const image = await download(`?variant=${encodeURIComponent("a b&c")}&other=1`);
      expect(image.status).toBe(200);
      expect(image.headers.get("content-type")).toBe("image/webp");
      expect(image.headers.get("content-disposition")).toBeNull();
      expect(await image.text()).toBe("WEBP");
      expect(paths).toEqual(["/v1/videos/video_dl/content?variant=a+b%26c"]);

      const part = await download("", { range: "bytes=4-" });
      expect(part.status).toBe(206);
      expect(part.headers.get("content-range")).toBe(`bytes 4-${MP4_BYTES.length - 1}/${MP4_BYTES.length}`);
      expect(part.headers.get("accept-ranges")).toBe("bytes");
      expect(part.headers.get("etag")).toBe('"v1"');
      expect(await part.text()).toBe(MP4_BYTES.slice(4));

      const stalled = await download("?variant=stall");
      expect(stalled.status).toBe(200);
      await expect(stalled.text()).rejects.toThrow();
    } finally {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });

  test("sora: upstream 403 on content GET → JSON error envelope, not a video body", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    const id = syntheticId(soraErrModelId, SORA_ERR_MODEL, "video_err");
    const content = await getVideo(id, "/content");

    // Not a 200 video stream and not a 302 — a typed error response.
    expect(content.status).not.toBe(200);
    expect(content.status).not.toBe(302);
    // The error must not be mislabelled as an MP4.
    expect(content.headers.get("content-type") ?? "").not.toContain(
      "video/mp4",
    );
    const body = (await content.json()) as {
      error?: { message?: unknown };
    };
    expect(String(body.error?.message)).toContain("download URL has expired");
  });
});
