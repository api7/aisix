import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitStatusConfigSynced,
  type OpenAiUpstream,
  type OpenAiUpstreamOptions,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER_PLAINTEXT = "sk-latency-routing-e2e-caller";
const REFUSED_PLAINTEXT = "sk-lat-aware-refused";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function okBody(content: string) {
  return {
    id: `cmpl-${content}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "gpt-4o-mini",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
}

describe("latency-aware (least_latency) routing e2e", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createApiKey({
      key_hash: createHash("sha256").update(REFUSED_PLAINTEXT).digest("hex"),
      allowed_models: ["*"],
      rate_limit: { rpd: 1 },
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  async function createOpenAiModel(
    displayName: string,
    upstream: OpenAiUpstream,
    extra: Record<string, unknown> = {},
  ): Promise<void> {
    if (!seed) throw new Error("seed client not initialized");
    const providerKey = await seed.createProviderKey({
      display_name: `${displayName}-pk`,
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
      ...(extra.provider === "anthropic" ? { provider: "anthropic", adapter: "anthropic" } : {}),
    });
    await seed.createModel({
      display_name: displayName,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: providerKey.id,
      ...extra,
    });
  }

  function client(): OpenAI {
    return new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app?.proxyUrl}/v1`,
      maxRetries: 0,
    });
  }

  test("routes to the fastest target once latencies are learned", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    const slow = await startOpenAiUpstream({
      responseDelayMs: 400,
      nonStreamBody: okBody("slow-served"),
    });
    const fast = await startOpenAiUpstream({ nonStreamBody: okBody("fast-served") });
    upstreams.push(slow, fast);

    await createOpenAiModel("lat-slow", slow);
    await createOpenAiModel("lat-fast", fast);
    // Declare the slow target FIRST — least_latency must reorder by observed
    // latency, not honor declaration order.
    await seed.createModel({
      display_name: "lat-virtual",
      routing: {
        strategy: "least_latency",
        targets: [{ model: "lat-slow" }, { model: "lat-fast" }],
      },
    });

    const c = client();
    // Wait for the virtual to dispatch through the DP snapshot. The probe is
    // expected to 404 until the watch loop applies the record, so a failed
    // attempt legitimately retries here. This also seeds cold-start latency
    // samples (unmeasured targets are tried in declaration order first).
    await waitConfigPropagation(async () => {
      try {
        const p = await c.chat.completions.create({
          model: "lat-virtual",
          messages: [{ role: "user", content: "warmup" }],
        });
        return ["slow-served", "fast-served"].includes(
          p.choices[0]?.message.content ?? "",
        );
      } catch {
        return false;
      }
    });
    // Extra warmup so BOTH targets definitely have a latency EWMA (cold-start
    // tries them in declaration order, one per request).
    for (let i = 0; i < 3; i++) {
      await c.chat.completions.create({
        model: "lat-virtual",
        messages: [{ role: "user", content: `warm-${i}` }],
      });
    }

    const slowBaseline = slow.receivedRequests.length;
    const fastBaseline = fast.receivedRequests.length;
    const contents: string[] = [];
    for (let i = 0; i < 5; i++) {
      const r = await c.chat.completions.create({
        model: "lat-virtual",
        messages: [{ role: "user", content: `measure-${i}` }],
      });
      contents.push(r.choices[0]?.message.content ?? "");
    }

    // Steady state: every request now goes to the fast target.
    expect(contents).toEqual([
      "fast-served",
      "fast-served",
      "fast-served",
      "fast-served",
      "fast-served",
    ]);
    expect(fast.receivedRequests.length - fastBaseline).toBe(5);
    expect(slow.receivedRequests.length - slowBaseline).toBe(0);
  });

  test("a target with no latency yet is measured by one request at a time", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const [measured, unmeasured] = await createGroup("lat-one-probe", [
      { nonStreamBody: okBody("ok") },
      { nonStreamBody: okBody("ok"), responseDelayMs: 1_000 },
    ]);
    expect((await chat("lat-one-probe")).status).toBe(200);
    expect(measured.receivedRequests.length).toBe(1);

    const together = await Promise.all(Array.from({ length: 4 }, () => chat("lat-one-probe")));
    expect(together.map((r) => r.status)).toEqual([200, 200, 200, 200]);
    expect(unmeasured.receivedRequests.length).toBe(1);
    expect(measured.receivedRequests.length).toBe(4);
  });

  function errorBody(status: number) {
    return { error: { message: `upstream ${status}`, type: "upstream" } };
  }

  /**
   * A `least_latency` group over one upstream per entry, in declaration
   * order, once the gateway has applied it.
   */
  async function createGroup(
    name: string,
    targets: OpenAiUpstreamOptions[],
    model: Record<string, unknown> = {},
  ): Promise<OpenAiUpstream[]> {
    if (!app || !seed) throw new Error("app not started");
    const started: OpenAiUpstream[] = [];
    for (const [i, options] of targets.entries()) {
      const upstream = await startOpenAiUpstream(options);
      started.push(upstream);
      upstreams.push(upstream);
      await createOpenAiModel(`${name}-${i}`, upstream, model);
    }
    await seed.createModel({
      display_name: name,
      routing: {
        strategy: "least_latency",
        targets: targets.map((_, i) => ({ model: `${name}-${i}` })),
      },
    });
    await waitStatusConfigSynced(app.metricsUrl, seed);
    return started;
  }

  async function post(path: string, body: Record<string, unknown>, key = CALLER_PLAINTEXT) {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${key}`,
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    return { status: res.status, text: await res.text() };
  }

  const chat = (model: string) =>
    post("/v1/chat/completions", {
      model,
      messages: [{ role: "user", content: "hi" }],
    });

  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  // Past the interval after which a failed target is tried again.
  const RETRY_DUE_MS = 5_500;

  const messages = [{ role: "user", content: "hi" }];
  const endpoints: Array<[string, string, Record<string, unknown>]> = [
    ["chat completions", "/v1/chat/completions", { messages }],
    ["streamed chat completions", "/v1/chat/completions", { messages, stream: true }],
    ["messages", "/v1/messages", { messages, max_tokens: 16 }],
    ["responses", "/v1/responses", { input: "hi" }],
    ["embeddings", "/v1/embeddings", { input: "hi" }],
  ];
  test.concurrent.each(endpoints)(
    "a target that has only failed stops being tried first on %s",
    async (label, path, body) => {
      if (!etcdReachable) return;
      const name = `lat-401-${label.replaceAll(" ", "-")}`;
      const healthy: OpenAiUpstreamOptions =
        path === "/v1/embeddings"
          ? {
              nonStreamBody: {
                object: "list",
                model: "gpt-4o-mini",
                data: [{ object: "embedding", index: 0, embedding: [0.1] }],
                usage: { prompt_tokens: 1, total_tokens: 1 },
              },
            }
          : path === "/v1/responses"
            ? {
                nonStreamBody: {
                  id: "resp_1",
                  object: "response",
                  status: "completed",
                  model: "gpt-4o-mini",
                  output: [],
                  usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
                },
              }
            : body.stream
              ? {
                  streamEvents: [
                    JSON.stringify({
                      id: "c",
                      object: "chat.completion.chunk",
                      created: 1,
                      model: "gpt-4o-mini",
                      choices: [
                        { index: 0, delta: { content: "ok" }, finish_reason: "stop" },
                      ],
                    }),
                    "[DONE]",
                  ],
                }
              : { nonStreamBody: okBody("ok") };
      const [broken, working] = await createGroup(name, [
        { status: 401, errorBody: errorBody(401) },
        healthy,
      ]);

      expect((await post(path, { model: name, ...body })).status).toBe(401);
      for (let i = 0; i < 3; i++) {
        expect((await post(path, { model: name, ...body })).status).toBe(200);
      }
      expect(broken.receivedRequests.length).toBe(1);
      expect(working.receivedRequests.length).toBe(3);
    },
  );

  test.concurrent("a target that breaks its streams off stops being tried first", async () => {
    if (!etcdReachable) return;
    const chunk = (finish_reason: string | null) =>
      JSON.stringify({
        id: "c",
        object: "chat.completion.chunk",
        created: 1,
        model: "gpt-4o-mini",
        choices: [{ index: 0, delta: { content: "ok" }, finish_reason }],
      });
    const [broken, working] = await createGroup("lat-cut", [
      { streamEvents: [chunk(null), chunk(null)], disconnectAfterEvents: 1 },
      { streamEvents: [chunk("stop"), "[DONE]"] },
    ]);
    const stream = () =>
      post("/v1/chat/completions", { model: "lat-cut", messages, stream: true });

    expect((await stream()).text).not.toContain("[DONE]");
    for (let i = 0; i < 3; i++) expect((await stream()).text).toContain("[DONE]");
    expect(broken.receivedRequests.length).toBe(1);
    expect(working.receivedRequests.length).toBe(3);
  });

  // An upstream can answer 200 as soon as it accepts the request and only then
  // start on the first token.
  const chatEvent = JSON.stringify({
    id: "c",
    object: "chat.completion.chunk",
    created: 1,
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: { content: "ok" }, finish_reason: "stop" }],
  });
  const responseEvent = JSON.stringify({
    type: "response.completed",
    response: { id: "resp_1", object: "response", status: "completed", model: "m", output: [] },
  });
  const messageEvents = [
    { type: "message_start", message: { id: "msg_1", type: "message", role: "assistant", model: "m", content: [], usage: { input_tokens: 1, output_tokens: 1 } } },
    { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 1 } },
    { type: "message_stop" },
  ].map((e) => JSON.stringify(e));
  const anthropic = { provider: "anthropic", model_name: "claude" };
  test.concurrent.for([
    ["chat", "/v1/chat/completions", { messages }, [chatEvent, "[DONE]"], {}],
    ["messages", "/v1/messages", { messages, max_tokens: 16 }, messageEvents, anthropic],
    ["converted-messages", "/v1/messages", { messages, max_tokens: 16 }, [chatEvent, "[DONE]"], {}],
    ["responses", "/v1/responses", { input: "hi" }, [responseEvent], {}],
    ["converted-responses", "/v1/responses", { input: "hi" }, messageEvents, anthropic],
  ] as const)("a %s stream is ranked by its first token, not its headers", async ([label, path, body, streamEvents, model], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const name = `lat-ttft-${label}`;
    const [slow, fast] = await createGroup(
      name,
      [
        { streamEvents: [...streamEvents], firstEventDelayMs: 1_500 },
        { streamEvents: [...streamEvents], responseDelayMs: 100 },
      ],
      model,
    );
    for (let i = 0; i < 5; i++) {
      const res = await post(path, { model: name, stream: true, ...body });
      expect(res.text).not.toContain("error\":{");
    }
    expect(slow.receivedRequests.length).toBe(1);
    expect(fast.receivedRequests.length).toBe(4);
  });

  test.concurrent("a failed target gets one request once its retry is due", async () => {
    if (!etcdReachable) return;
    let release!: () => void;
    const respondAfter = new Promise<void>((resolve) => (release = resolve));
    const refusal = { status: 403, errorBody: errorBody(403) };
    const [broken, working] = await createGroup("lat-retry", [
      { ...refusal, scriptedResponses: [refusal, { ...refusal, respondAfter }] },
      { nonStreamBody: okBody("ok") },
    ]);
    expect((await chat("lat-retry")).status).toBe(403);
    expect((await chat("lat-retry")).status).toBe(200);

    await sleep(RETRY_DUE_MS);
    const statuses = [];
    const probe = chat("lat-retry");
    while (broken.receivedRequests.length < 2) await sleep(10);
    for (let i = 0; i < 4; i++) statuses.push((await chat("lat-retry")).status);
    release();
    expect(statuses).toEqual([200, 200, 200, 200]);
    expect((await probe).status).toBe(403);
    expect(broken.receivedRequests.length).toBe(2);
    expect(working.receivedRequests.length).toBe(5);
  });

  test.concurrent("one success gives a target its rank back", async () => {
    if (!etcdReachable) return;
    const [fast, slow] = await createGroup("lat-recover", [
      {
        nonStreamBody: okBody("fast"),
        scriptedResponses: [
          { nonStreamBody: okBody("fast") },
          { status: 500, errorBody: errorBody(500) },
        ],
      },
      // Slower than the first call to a target, which opens the connection.
      { nonStreamBody: okBody("slow"), responseDelayMs: 1_500 },
    ]);
    // Measure both, then have the fast one fail once: the request fails over.
    expect((await chat("lat-recover")).text).toContain("fast");
    expect((await chat("lat-recover")).text).toContain("slow");
    expect((await chat("lat-recover")).text).toContain("slow");
    const served = async () => (await chat("lat-recover")).text.includes("fast");
    expect(await served()).toBe(false);
    expect(fast.receivedRequests.length).toBe(2);

    await sleep(RETRY_DUE_MS);
    expect([await served(), await served(), await served()]).toEqual([true, true, true]);
    expect(slow.receivedRequests.length).toBe(3);
  });

  test.concurrent("a rejected request says nothing about the target", async () => {
    if (!etcdReachable) return;
    for (const status of [400, 422]) {
      const name = `lat-${status}`;
      const [first, second] = await createGroup(name, [
        {
          nonStreamBody: okBody("first"),
          scriptedResponses: [{ status, errorBody: errorBody(status) }],
        },
        { nonStreamBody: okBody("second") },
      ]);
      expect((await chat(name)).status).toBe(status);
      expect((await chat(name)).text).toContain("first");
      expect(first.receivedRequests.length).toBe(2);
      expect(second.receivedRequests.length).toBe(0);
    }
  });

  test.concurrent("a stream refused for what the request holds says nothing about the target", async () => {
    if (!etcdReachable) return;
    const error = {
      message: "too long", type: "invalid_request_error", code: "context_length_exceeded",
    };
    const [first] = await createGroup(
      "lat-in-band",
      [{ streamEvents: [JSON.stringify({ error })] }, { nonStreamBody: okBody("other") }],
      { stream_timeout: 5_000 },
    );
    const stream = () =>
      post("/v1/chat/completions", { model: "lat-in-band", messages, stream: true });
    await stream();
    const tried = first.receivedRequests.length;
    expect(tried).toBeGreaterThan(0);
    await stream();
    expect(first.receivedRequests.length).toBe(tried * 2);
  });

  test.concurrent("a request that is never sent does not use up a failed target's retry", async () => {
    if (!etcdReachable) return;
    const [recovered] = await createGroup("lat-refused", [
      {
        nonStreamBody: okBody("recovered"),
        scriptedResponses: [{ status: 403, errorBody: errorBody(403) }],
      },
      { nonStreamBody: okBody("other"), responseDelayMs: 50 },
    ]);
    expect((await chat("lat-refused")).status).toBe(403);
    const refused = () =>
      post("/v1/chat/completions", { model: "lat-refused", messages }, REFUSED_PLAINTEXT);
    expect((await refused()).text).toContain("other");

    await sleep(RETRY_DUE_MS);
    expect((await refused()).status).toBe(429);
    expect((await chat("lat-refused")).text).toContain("recovered");
    expect(recovered.receivedRequests.length).toBe(2);
  });

  test.concurrent("a group whose targets have all failed keeps trying them in turn", async () => {
    if (!etcdReachable) return;
    const [a, b] = await createGroup("lat-all-failed", [
      { status: 401, errorBody: errorBody(401) },
      {
        nonStreamBody: okBody("back"),
        scriptedResponses: [{ status: 429, errorBody: errorBody(429) }],
      },
    ]);
    const statuses = [];
    for (let i = 0; i < 4; i++) statuses.push((await chat("lat-all-failed")).status);
    expect(statuses).toEqual([401, 429, 401, 200]);
    expect(a.receivedRequests.length).toBe(2);
    expect(b.receivedRequests.length).toBe(2);
  });

  test.concurrent("a failed token count leaves the ranking alone", async () => {
    if (!etcdReachable) return;
    const answer = {
      nonStreamBody: {
        id: "msg_1",
        type: "message",
        role: "assistant",
        model: "claude",
        content: [{ type: "text", text: "ok" }],
        stop_reason: "end_turn",
        usage: { input_tokens: 1, output_tokens: 1 },
      },
    };
    const [first, second] = await createGroup(
      "lat-count",
      [{ ...answer, scriptedResponses: [{ status: 404, errorBody: errorBody(404) }] }, answer],
      { provider: "anthropic", model_name: "claude" },
    );
    await post("/v1/messages/count_tokens", { model: "lat-count", messages });
    expect(first.receivedRequests.length).toBe(1);
    const res = await post("/v1/messages", { model: "lat-count", messages, max_tokens: 16 });
    expect(res.status).toBe(200);
    expect(first.receivedRequests.length).toBe(2);
    expect(second.receivedRequests.length).toBe(0);
  });
});
