import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the client-facing `model` field echoes the alias the CALLER
// addressed, on every endpoint that answers with one.
//
// The scenario every case here is built on is the one a gateway alias
// exists for: the operator configures `model_name` (what to ask the
// provider for) and the provider answers with a DIFFERENT id — a dated
// snapshot, or a name it remaps server-side. That is the ordinary case,
// not an edge: ask OpenAI for `gpt-4o-mini` and it answers
// `gpt-4o-mini-2024-07-18`.
//
// Every upstream below therefore reports `UPSTREAM_REPORTED_MODEL`,
// which matches NEITHER the caller's alias NOR the configured
// `model_name`. A gateway that echoes the upstream's document, or that
// only restamps when the upstream happened to repeat the configured
// name back, fails these assertions; one that echoes the alias passes.
//
// Coverage is per endpoint AND per response form, because the two are
// produced by different code on the native passthrough paths: a
// buffered JSON body is restamped once, while a streamed one carries
// the field inside SSE frames that are relayed as bytes.

const CALLER_PLAINTEXT = "sk-model-echo-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** What the operator configured as the upstream model id. */
const CONFIGURED_MODEL_NAME = "provider-model-v1";
/** What the provider actually answers with — deliberately neither of the other two. */
const UPSTREAM_REPORTED_MODEL = "provider-model-v1-20260101";

const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

/**
 * Assert on the whole payload, not just the `model` field: a stream that
 * silently dropped or reordered frames while restamping would otherwise
 * pass. `text` is the concatenated response body.
 */
function expectAliasNotUpstreamId(text: string, alias: string): void {
  expect(text).toContain(`"model":"${alias}"`);
  expect(text).not.toContain(UPSTREAM_REPORTED_MODEL);
  expect(text).not.toContain(`"model":"${CONFIGURED_MODEL_NAME}"`);
}

describe("client-facing model echo e2e: the response names what the caller asked for", () => {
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
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  /**
   * Seed a provider key + model, then the caller key LAST and gate on it
   * authenticating — that single condition implies the whole seed set is
   * in the snapshot (see this directory's AGENTS.md).
   */
  async function seedAlias(
    alias: string,
    upstream: OpenAiUpstream,
    opts: { provider?: string; adapter?: string; modelName?: string } = {},
  ): Promise<void> {
    const pk = await seed!.createProviderKey({
      display_name: `pk-${alias}`,
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
      provider: opts.provider ?? "openai",
      adapter: opts.adapter ?? "openai",
    });
    await seed!.createModel({
      display_name: alias,
      provider: opts.provider ?? "openai",
      model_name: opts.modelName ?? CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed!.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      const ok = r.status === 200;
      const body = ok ? ((await r.json()) as { data?: Array<{ id?: string }> }) : undefined;
      if (!ok) await r.text();
      return !!body?.data?.some((m) => m.id === alias);
    });
  }

  test("/v1/messages native passthrough: buffered response echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "msg_echo_01",
        type: "message",
        role: "assistant",
        model: UPSTREAM_REPORTED_MODEL,
        content: [{ type: "text", text: "ok" }],
        stop_reason: "end_turn",
        usage: { input_tokens: 4, output_tokens: 2 },
      },
    });
    upstreams.push(upstream);
    await seedAlias("echo-messages", upstream, {
      provider: "anthropic",
      adapter: "anthropic",
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-messages",
        max_tokens: 16,
        messages: [{ role: "user", content: "say ok" }],
      }),
    });
    expect(res.status).toBe(200);
    expectAliasNotUpstreamId(await res.text(), "echo-messages");
  });

  test("/v1/messages native passthrough: a message_start split over two data: lines still echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // #1105: the event-stream spec lets one frame spell its payload over
    // several `data:` lines, joined with a newline. A reader that takes
    // only the first line sees invalid JSON, forwards the frame
    // untouched, and the caller is answered with the upstream's own model
    // id instead of the alias they addressed.
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: message_start\ndata: {"type":"message_start","message":{"id":"msg_echo_ml","type":"message","role":"assistant",\ndata: "model":"${UPSTREAM_REPORTED_MODEL}","content":[],"usage":{"input_tokens":4,"output_tokens":0}}}\n\n`,
        `event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n`,
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n`,
        `event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n`,
        `event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n`,
        `event: message_stop\ndata: {"type":"message_stop"}\n\n`,
      ],
      eventDelayMs: 5,
    });
    upstreams.push(upstream);
    await seedAlias("echo-messages-multiline", upstream, {
      provider: "anthropic",
      adapter: "anthropic",
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-messages-multiline",
        max_tokens: 16,
        stream: true,
        messages: [{ role: "user", content: "say ok" }],
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expectAliasNotUpstreamId(text, "echo-messages-multiline");
    // The continuation line is still a continuation line: the restamp
    // writes back into the line the value came from rather than
    // re-flowing the frame, so the client parses what the provider framed.
    expect(text).toContain('\ndata: "model":"echo-messages-multiline"');
    expect(text).toContain('"text":"ok"');
    expect(text).toContain('"output_tokens":2');
  });

  test("/v1/messages native passthrough: streamed message_start echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // Written as verbatim frames so the assertion is against the real
    // Anthropic wire shape: `model` is nested under `message`, and it
    // appears on `message_start` only.
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: message_start\ndata: {"type":"message_start","message":{"id":"msg_echo_02","type":"message","role":"assistant","model":"${UPSTREAM_REPORTED_MODEL}","content":[],"usage":{"input_tokens":4,"output_tokens":0}}}\n\n`,
        `event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n`,
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n`,
        `event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n`,
        `event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n`,
        `event: message_stop\ndata: {"type":"message_stop"}\n\n`,
      ],
      eventDelayMs: 5,
    });
    upstreams.push(upstream);
    await seedAlias("echo-messages-stream", upstream, {
      provider: "anthropic",
      adapter: "anthropic",
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-messages-stream",
        max_tokens: 16,
        stream: true,
        messages: [{ role: "user", content: "say ok" }],
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expectAliasNotUpstreamId(text, "echo-messages-stream");
    // The rest of the stream is relayed intact: every frame the upstream
    // wrote is still there, in order, and the deltas are untouched.
    const positions = [
      "message_start",
      "content_block_start",
      "content_block_delta",
      "content_block_stop",
      "message_delta",
      "message_stop",
    ].map((t) => text.indexOf(`"type":"${t}"`));
    expect(positions.every((p) => p >= 0)).toBe(true);
    expect(positions).toEqual([...positions].sort((a, b) => a - b));
    expect(text).toContain('"text":"ok"');
    expect(text).toContain('"output_tokens":2');
  });

  test("/v1/responses native passthrough: buffered response echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "resp_echo_01",
        object: "response",
        created_at: Math.floor(Date.now() / 1000),
        status: "completed",
        model: UPSTREAM_REPORTED_MODEL,
        output: [
          {
            id: "msg_echo_r1",
            type: "message",
            role: "assistant",
            content: [{ type: "output_text", text: "ok" }],
          },
        ],
        usage: { input_tokens: 4, output_tokens: 2, total_tokens: 6 },
      },
    });
    upstreams.push(upstream);
    await seedAlias("echo-responses", upstream);

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({ model: "echo-responses", input: "say ok" }),
    });
    expect(res.status).toBe(200);
    expectAliasNotUpstreamId(await res.text(), "echo-responses");
  });

  test("/v1/responses native passthrough: every streamed snapshot frame echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // The Responses stream names the model on each snapshot event, not
    // just the first: a restamp that only fixed `response.created` would
    // still hand the upstream id back on `response.completed`, which is
    // the event SDKs build their final Response object from.
    const snapshot = (status: string) =>
      `"id":"resp_echo_02","object":"response","status":"${status}","model":"${UPSTREAM_REPORTED_MODEL}"`;
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{${snapshot("in_progress")}}}\n\n`,
        `event: response.in_progress\ndata: {"type":"response.in_progress","response":{${snapshot("in_progress")}}}\n\n`,
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"ok"}\n\n`,
        `event: response.completed\ndata: {"type":"response.completed","response":{${snapshot("completed")},"usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6}}}\n\n`,
        `data: [DONE]\n\n`,
      ],
      eventDelayMs: 5,
    });
    upstreams.push(upstream);
    await seedAlias("echo-responses-stream", upstream);

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-responses-stream",
        input: "say ok",
        stream: true,
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expectAliasNotUpstreamId(text, "echo-responses-stream");
    // All THREE snapshot frames, not just the first.
    expect(text.split(`"model":"echo-responses-stream"`).length - 1).toBe(3);
    // Relay integrity: the delta and the terminal sentinel survive.
    expect(text).toContain('"delta":"ok"');
    expect(text).toContain('"total_tokens":6');
    expect(text.trimEnd().endsWith("data: [DONE]")).toBe(true);
  });

  test("/v1/responses streamed: a final frame the upstream never terminated still echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // Mid-stream a fragment is a frame still arriving and must be held. At
    // EOF it is a frame the upstream never closed — and on this surface that
    // is `response.completed`, the event an SDK builds its final Response
    // object from. No guardrail here: this is the ordinary configuration, so
    // it is the likelier way to meet the bug, not the exotic one.
    //
    // That the LIVE relay serves this is a property of the suite, not of the
    // assertions — the buffered branch would satisfy them too. It holds
    // because this describe seeds no guardrail and `seedAlias` creates only a
    // provider key, a model and a caller key, so `runs_on_output` is false.
    // Adding a guardrail to this describe would silently move the coverage.
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{"id":"resp_eof","object":"response","status":"in_progress","model":"${UPSTREAM_REPORTED_MODEL}"}}\n\n`,
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"ok"}\n\n`,
        // Deliberately no trailing blank line on the last frame.
        `event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_eof","object":"response","status":"completed","model":"${UPSTREAM_REPORTED_MODEL}","usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6}}}`,
      ],
    });
    upstreams.push(upstream);
    await seedAlias("echo-eof-tail", upstream);

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-eof-tail",
        input: "say ok",
        stream: true,
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expectAliasNotUpstreamId(text, "echo-eof-tail");
    // Both snapshot frames, the unterminated one included.
    expect(text.split('"model":"echo-eof-tail"').length - 1).toBe(2);
    // The tail is delivered, not withheld: there is no scan to bypass here.
    expect(text).toContain('"total_tokens":6');
    expect(text).toContain('"delta":"ok"');
  });

  test.for(["absent", "null"])("/v1/chat/completions streams text before the tail with usage %s", async (usageField, ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const alias = `echo-chat-text-${usageField}`;
    const header = {
      id: "chatcmpl-echo",
      object: "chat.completion.chunk",
      created: 1_700_000_000,
      model: UPSTREAM_REPORTED_MODEL,
    };
    const usage = { prompt_tokens: 9, completion_tokens: 4, total_tokens: 13 };
    const words = ["The", " moon", " is", " bright."];
    const sse = (event: object) => `data: ${JSON.stringify(event)}\n\n`;
    const deltas = words.map((content, i) =>
      sse({
        ...header,
        ...(i === 2 ? { id: "chatcmpl-changed", system_fingerprint: "fp_echo" } : {}),
        ...(usageField === "null" ? { usage: null } : {}),
        choices: [{ index: 0, delta: { content }, finish_reason: null, logprobs: null }],
      }),
    );
    // Hold everything after the first two complete events until the caller
    // has received both, regardless of how HTTP splits or combines writes.
    let release!: () => void;
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        deltas[0] + deltas[1],
        ...deltas.slice(2),
        sse({ ...header, choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
        sse({ ...header, choices: [], usage }),
        "data: [DONE]\n\n",
      ],
      afterFirstEvent: new Promise<void>((resolve) => { release = resolve; }),
    });
    upstreams.push(upstream);
    await seedAlias(alias, upstream);

    let text = "";
    const events: string[] = [];
    try {
      const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
        method: "POST",
        headers: HEADERS,
        signal: AbortSignal.timeout(5_000),
        body: JSON.stringify({
          model: alias,
          messages: [{ role: "user", content: "Describe the moon." }],
          stream: true,
          stream_options: { include_usage: true },
        }),
      });
      expect(res.status).toBe(200);
      const reader = res.body!.pipeThrough(new TextDecoderStream()).getReader();
      let pending = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        text += value;
        const complete = (pending + value).split(/\r?\n\r?\n/);
        pending = complete.pop()!;
        for (const frame of complete) {
          if (!frame.startsWith("data:")) continue;
          events.push(frame.slice(5).trim());
          if (events.length === 2) {
            expect(events.map((s) => JSON.parse(s).choices[0].delta.content)).toEqual(words.slice(0, 2));
            release();
          }
        }
      }
      expect(pending).toBe("");
    } finally {
      release();
    }
    expectAliasNotUpstreamId(text, alias);
    expect(events.pop()).toBe("[DONE]");
    const frames = events.map((s) => JSON.parse(s));
    expect(frames).toHaveLength(words.length + 2);
    expect(frames[0].created).toBeGreaterThan(header.created);
    for (const frame of frames) {
      expect(frame).toMatchObject({ ...header, model: alias, created: frames[0].created });
    }
    for (const [i, content] of words.entries()) {
      expect(frames[i].choices).toEqual([{ index: 0, delta: { content } }]);
      expect(frames[i]).not.toHaveProperty("usage");
    }
    expect(frames[2].system_fingerprint).toBe("fp_echo");
    expect(frames.at(-2).choices[0].finish_reason).toBe("stop");
    expect(frames.at(-1)).toMatchObject({ choices: [], usage });
  });

  test("/v1/completions echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl_echo_01",
        object: "text_completion",
        created: Math.floor(Date.now() / 1000),
        model: UPSTREAM_REPORTED_MODEL,
        choices: [{ index: 0, text: "ok", finish_reason: "stop" }],
        usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 },
      },
    });
    upstreams.push(upstream);
    await seedAlias("echo-completions", upstream);

    const res = await fetch(`${app.proxyUrl}/v1/completions`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({ model: "echo-completions", prompt: "say ok" }),
    });
    expect(res.status).toBe(200);
    expectAliasNotUpstreamId(await res.text(), "echo-completions");
  });

  test("/v1/rerank: a Jina-shaped response echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // Among the supported rerank backends only Jina's response names a
    // model, and it names it at the top level. Cohere's and the
    // OpenAI-compatible shape carry none, so they are covered by the
    // byte-for-byte relay assertions in `rerank-e2e` rather than here.
    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        model: UPSTREAM_REPORTED_MODEL,
        results: [
          { index: 2, relevance_score: 0.92, document: { text: "Paris" } },
          { index: 0, relevance_score: 0.31, document: { text: "Berlin" } },
        ],
        usage: { total_tokens: 11 },
      },
    });
    upstreams.push(upstream);
    await seedAlias("echo-rerank", upstream, { provider: "jina" });

    const res = await fetch(`${app.proxyUrl}/v1/rerank`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-rerank",
        query: "What is the capital of France?",
        documents: ["Berlin", "London", "Paris"],
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expectAliasNotUpstreamId(text, "echo-rerank");
    // The rest of the document is relayed as the provider wrote it — the
    // scores above all, since a re-serialised body would silently reorder
    // or re-spell them and break a RAG caller's ranking.
    const body = JSON.parse(text) as {
      results?: Array<{ index?: number; relevance_score?: number }>;
      usage?: { total_tokens?: number };
    };
    expect(body.results?.[0]?.index).toBe(2);
    expect(body.results?.[0]?.relevance_score).toBe(0.92);
    expect(body.results?.[1]?.index).toBe(0);
    expect(body.results?.[1]?.relevance_score).toBe(0.31);
    expect(body.usage?.total_tokens).toBe(11);
  });

  test("/v1/videos: the poll echoes the name the caller submitted under, not the wildcard row's", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    // A wildcard row serves many caller-minted names, so the row's own
    // `display_name` (`wan-echo/*`) is NOT what the caller addressed. The
    // submit response already echoed the caller's name; the poll answers
    // about the same job and must not rename it mid-flight.
    // Static (not scripted): submit and poll parse the same DashScope
    // envelope, and the readiness probe would otherwise consume a step.
    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        output: { task_id: "task-echo-01", task_status: "RUNNING" },
        request_id: "req-echo-01",
      },
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-videos",
      api_key: "sk-mock-dashscope",
      api_base: upstream.baseUrl,
      provider: "alibaba",
    });
    await seed.createModel({
      display_name: "wan-echo/*",
      provider: "alibaba",
      model_name: "wan-echo-upstream",
      provider_key_id: pk.id,
    });
    // This row takes the hash over from the ones that earlier tests seeded, and
    // a video belongs to the key row that submitted it. So it has to land before
    // the submit: between submit and poll, it would turn the poll into a 404.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    // A wildcard row is deliberately absent from `/v1/models`, so it cannot
    // be the gate — and neither can the caller key, which earlier tests in
    // this suite already seeded under the same hash, leaving that condition
    // true before this test writes anything. Seed a sentinel row LAST
    // instead: etcd applies in revision order, so the sentinel showing up
    // implies that every row before it landed too.
    // The gate must not be a submit — that is behavior this test asserts, and
    // a broken submit would surface as a propagation timeout rather than as
    // the assertion naming the defect.
    await seed.createModel({
      display_name: "wan-echo-ready",
      provider: "alibaba",
      model_name: "wan-echo-upstream",
      provider_key_id: pk.id,
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "wan-echo-ready");
    });

    const created = await fetch(`${app.proxyUrl}/v1/videos`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({ model: "wan-echo/turbo", prompt: "a cardboard city" }),
    });
    expect(created.status).toBe(200);
    const video = (await created.json()) as { id?: string; model?: unknown };
    expect(video.model).toBe("wan-echo/turbo");

    const polled = await fetch(`${app.proxyUrl}/v1/videos/${video.id}`, {
      method: "GET",
      headers: { authorization: HEADERS.authorization },
      redirect: "manual",
    });
    expect(polled.status).toBe(200);
    const job = (await polled.json()) as { model?: unknown; id?: unknown };
    expect(job.id).toBe(video.id);
    // The failure this pins: the poll used to answer with the row's
    // `display_name`, renaming the caller's job to `wan-echo/*`.
    expect(job.model).toBe("wan-echo/turbo");

    // The alias rides in the id the CLIENT holds, so a forged one must never
    // be echoed back as though the gateway had attested it: an id carrying a
    // name the row does not serve, minted outside the gateway, names no job.
    const forged = Buffer.from(
      `${randomUUID()}:${Buffer.from("not-a-name-this-row-serves").toString("base64url")}:task-echo-01`,
    ).toString("base64url");
    const forgedPoll = await fetch(`${app.proxyUrl}/v1/videos/${forged}`, {
      method: "GET",
      headers: { authorization: HEADERS.authorization },
      redirect: "manual",
    });
    expect(forgedPoll.status).toBe(404);
    await forgedPoll.text();
  });

  test("/v1/embeddings echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        object: "list",
        model: UPSTREAM_REPORTED_MODEL,
        data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
        usage: { prompt_tokens: 4, total_tokens: 4 },
      },
    });
    upstreams.push(upstream);
    await seedAlias("echo-embeddings", upstream);

    const res = await fetch(`${app.proxyUrl}/v1/embeddings`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({ model: "echo-embeddings", input: "say ok" }),
    });
    expect(res.status).toBe(200);
    expectAliasNotUpstreamId(await res.text(), "echo-embeddings");
  });
});

// A block-capable output guardrail must see the whole response before any of
// it reaches the caller, so a streamed `/v1/responses` request with one
// attached is BUFFERED and returned as a single body — never touching the
// live relay that splices frame-by-frame. That branch needs the same restamp,
// or attaching a guardrail silently changes which model name the caller is
// told. Its own app: an env-scoped attachment applies to every request, so it
// cannot share the suite above.
describe("client-facing model echo e2e: a buffering output guardrail keeps the alias", () => {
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
    // BOTH tests here need the hold-back policy in force, so it is seeded
    // once for the app rather than by whichever test happens to run first.
    // `keyword` on the output hook is block-capable, which is what makes the
    // gateway buffer a streamed response instead of forwarding it live. The
    // pattern deliberately never matches: the point is the buffered delivery
    // path, not a block.
    await seed.createGuardrail({
      name: "gr-model-echo-holdback",
      enabled: true,
      hook_point: "output",
      kind: "keyword",
      patterns: [{ kind: "literal", value: "ABSOLUTELYFORBIDDENWORD" }],
    });
    // Mask-capable, for the #1091 cases below: a buffered response's last
    // frame has to be masked as well as scanned, and those are two different
    // passes over the same bytes. Masks nothing in the cases above.
    await seed.createGuardrail({
      name: "gr-model-echo-mask",
      enabled: true,
      hook_point: "output",
      kind: "pii",
      detectors: [{ type: "email", action: "mask" }],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  test("/v1/responses streamed behind a block-capable output guardrail still echoes the alias", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const snapshot = (status: string) =>
      `"id":"resp_guarded","object":"response","status":"${status}","model":"${UPSTREAM_REPORTED_MODEL}"`;
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{${snapshot("in_progress")}}}\n\n`,
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"perfectly fine text"}\n\n`,
        `event: response.completed\ndata: {"type":"response.completed","response":{${snapshot("completed")},"usage":{"input_tokens":4,"output_tokens":3,"total_tokens":7}}}\n\n`,
        `data: [DONE]\n\n`,
      ],
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-guarded",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "echo-guarded",
      provider: "openai",
      model_name: CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "echo-guarded");
    });

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-guarded",
        input: "say something fine",
        stream: true,
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expectAliasNotUpstreamId(text, "echo-guarded");
    // Both snapshot frames, and the held stream released intact.
    expect(text.split('"model":"echo-guarded"').length - 1).toBe(2);
    expect(text).toContain('"delta":"perfectly fine text"');
    expect(text.trimEnd().endsWith("data: [DONE]")).toBe(true);
  });

  // The same hold-back policy on `/v1/messages`, with an upstream that dies
  // mid-JSON. Nothing can extract that fragment's text, so no pass can scan
  // it, and releasing it would be a way around the very check hold-back
  // exists to apply — it is cut. (A fragment that PARSES is a different
  // case: it is sealed and released, scanned and masked like any other
  // frame. That one is two tests below.)
  test("/v1/messages hold-back drops an unscannable tail instead of releasing it", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: message_start\ndata: {"type":"message_start","message":{"id":"msg_tail","type":"message","role":"assistant","model":"${UPSTREAM_REPORTED_MODEL}","content":[],"usage":{"input_tokens":4,"output_tokens":0}}}\n\n`,
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"delivered text"}}\n\n`,
        // No terminator: the stream ends mid-frame.
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"NEVERSCANNEDTAIL"`,
      ],
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-tail",
      api_key: "sk-mock",
      api_base: upstream.baseUrl,
      provider: "anthropic",
      adapter: "anthropic",
    });
    await seed.createModel({
      display_name: "echo-tail",
      provider: "anthropic",
      model_name: CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    // Gate on THIS test's row, not on the key: the preceding test in this
    // suite already seeded the same key hash, so key-authenticates-200 is
    // true before this test writes anything and would not wait at all.
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "echo-tail");
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-tail",
        max_tokens: 16,
        stream: true,
        messages: [{ role: "user", content: "say ok" }],
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    // The scanned frames are delivered, with the alias restamped...
    expect(text).toContain('"model":"echo-tail"');
    expect(text).toContain('"text":"delivered text"');
    // ...and the unparseable, never-scanned tail is not.
    expect(text).not.toContain("NEVERSCANNEDTAIL");
  });
  // #1091. An upstream that ends mid-frame leaves a fragment behind, and the
  // two passes a buffered response goes through used to read it differently:
  // the block scan walks lines, the redactor walks terminator-delimited
  // frames. Whichever pass missed it, something unscanned reached the caller.
  // The three cases below are the shapes that produced, in order: a forbidden
  // literal nobody scanned, and PII nobody masked — on both routes that
  // buffer.

  test("/v1/responses: a truncated final frame is dropped, not released past the block scan", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{"id":"resp_cut","object":"response","status":"in_progress","model":"${UPSTREAM_REPORTED_MODEL}"}}\n\n`,
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"m","delta":"perfectly fine text"}\n\n`,
        // Cut mid-JSON. The scan reads `data:` lines and parses each one, so
        // this frame's text is invisible to it — including the literal the
        // guardrail blocks on.
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"m","delta":"ABSOLUTELYFORBIDDENWORD`,
      ],
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-cut-tail",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "echo-cut-tail",
      provider: "openai",
      model_name: CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "echo-cut-tail");
    });

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-cut-tail",
        input: "say something",
        stream: true,
      }),
    });
    // 200, not a 422: the scanned frames cleared, so the response is
    // delivered — with the unscannable frame cut out of it. Asserting the
    // status is what separates "dropped" from "blocked" here, since a block
    // envelope would also not carry the literal.
    expect(res.status).toBe(200);
    const text = await res.text();
    expect(text).toContain('"delta":"perfectly fine text"');
    expect(text).not.toContain("ABSOLUTELYFORBIDDENWORD");
  });

  test("/v1/responses: a final frame missing only its terminator is masked, not released raw", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{"id":"resp_tail","object":"response","status":"in_progress","model":"${UPSTREAM_REPORTED_MODEL}"}}\n\n`,
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"m","delta":"write to "}\n\n`,
        // Complete JSON — only the blank line is missing. The block scan sees
        // this one; the redactor did not, and appended it verbatim.
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"m","delta":"tail@example.com"}`,
      ],
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-mask-tail",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "echo-mask-tail",
      provider: "openai",
      model_name: CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "echo-mask-tail");
    });

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-mask-tail",
        input: "who do I write to",
        stream: true,
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expect(text).not.toContain("tail@example.com");
    // Kept and masked, not dropped: the frame parses, so it is scanned
    // content like any other — and the caller gets a frame it can parse.
    expect(text).toContain("[EMAIL_REDACTED]");
    expect(text.endsWith("\n\n")).toBe(true);
  });

  test("/v1/messages hold-back: a final frame missing only its terminator is masked too", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: message_start\ndata: {"type":"message_start","message":{"id":"msg_mask_tail","type":"message","role":"assistant","model":"${UPSTREAM_REPORTED_MODEL}","content":[],"usage":{"input_tokens":4,"output_tokens":0}}}\n\n`,
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"write to "}}\n\n`,
        // Parseable, so the hold-back keeps it (#1086) — but it reached the
        // released bytes without ever passing the redaction pass.
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"tail@example.com"}}`,
      ],
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-mask-tail-anthropic",
      api_key: "sk-mock",
      api_base: upstream.baseUrl,
      provider: "anthropic",
      adapter: "anthropic",
    });
    await seed.createModel({
      display_name: "echo-mask-tail-anthropic",
      provider: "anthropic",
      model_name: CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "echo-mask-tail-anthropic");
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-mask-tail-anthropic",
        max_tokens: 16,
        stream: true,
        messages: [{ role: "user", content: "who do I write to" }],
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expect(text).not.toContain("tail@example.com");
    expect(text).toContain("[EMAIL_REDACTED]");
    expect(text.endsWith("\n\n")).toBe(true);
  });

  // #1100. The sibling of the three cases above, in the frames BEFORE the
  // fragment. A COMPLETE, terminated frame was scanned and masked only if
  // its `data:` payload happened to be exactly one JSON document, and two
  // shapes are not:
  //
  //   - a payload that is not JSON at all — the scan `continue`s past a line
  //     it cannot parse and the redactor skips a frame with no parsed
  //     payload, so it went out byte-for-byte having been read by nothing;
  //   - a payload written over several `data:` lines, which the spec joins
  //     with `\n` — only the first was read, so a literal on a later line was
  //     never seen and a mask deleted every line after the first.
  //
  // Neither is reachable from the providers proxied today, which is why the
  // upstreams below are hand-written frames.

  test("/v1/responses: a terminated frame whose payload is not JSON is scanned, not released", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const snapshot = (status: string) =>
      `"id":"resp_raw","object":"response","status":"${status}","model":"${UPSTREAM_REPORTED_MODEL}"`;
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{${snapshot("in_progress")}}}\n\n`,
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"m","delta":"perfectly fine text"}\n\n`,
        // Complete and terminated, but its payload is plain text. Both passes
        // used to skip it, so the guardrail's literal rode out untouched in a
        // 200.
        `data: ABSOLUTELYFORBIDDENWORD arrived as plain text\n\n`,
        `event: response.completed\ndata: {"type":"response.completed","response":{${snapshot("completed")},"usage":{"input_tokens":4,"output_tokens":3,"total_tokens":7}}}\n\n`,
        `data: [DONE]\n\n`,
      ],
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-raw-frame",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "echo-raw-frame",
      provider: "openai",
      model_name: CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "echo-raw-frame");
    });

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-raw-frame",
        input: "say something",
        stream: true,
      }),
    });
    // Blocked, not delivered: the block pass reads raw text, so a payload
    // nothing can parse is still scanned. Pre-fix this was a 200 carrying the
    // literal.
    expect(res.status).toBe(422);
    const text = await res.text();
    expect(text).not.toContain("ABSOLUTELYFORBIDDENWORD");
    // Which refusal matters. `unscannable_body` — the arm for a buffer the
    // cut emptied — is the same 422 and the same `content_filter` type, so
    // a status-only assertion would still pass if the excised frame's text
    // never reached the block scan. Only a keyword verdict names the
    // guardrail; the unavailable arm names the tag instead.
    expect(text).toContain("gr-model-echo-holdback");
    expect(text).not.toContain("unscannable_body");
  });

  test("/v1/responses: a frame whose payload spans several data lines is masked whole", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const snapshot = (status: string) =>
      `"id":"resp_multiline","object":"response","status":"${status}","model":"${UPSTREAM_REPORTED_MODEL}"`;
    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: response.created\ndata: {"type":"response.created","response":{${snapshot("in_progress")}}}\n\n`,
        // ONE frame, ONE JSON document, two `data:` lines. The maskable
        // literal is on the second — invisible while only the first was read.
        `event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"m",\ndata: "delta":"write to tail@example.com"}\n\n`,
        `event: response.completed\ndata: {"type":"response.completed","response":{${snapshot("completed")},"usage":{"input_tokens":4,"output_tokens":3,"total_tokens":7}}}\n\n`,
        `data: [DONE]\n\n`,
      ],
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-multiline",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "echo-multiline",
      provider: "openai",
      model_name: CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "echo-multiline");
    });

    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-multiline",
        input: "who do I write to",
        stream: true,
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expect(text).not.toContain("tail@example.com");
    expect(text).toContain("[EMAIL_REDACTED]");
    // The second line's content survives the rewrite — the frame is
    // re-emitted as the whole document, not truncated to its first line.
    expect(text).toContain("write to [EMAIL_REDACTED]");
    expect(text).toContain('"item_id":"m"');
  });

  test("/v1/messages hold-back: a terminated frame whose payload is not JSON is scanned, not released", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: message_start\ndata: {"type":"message_start","message":{"id":"msg_raw","type":"message","role":"assistant","model":"${UPSTREAM_REPORTED_MODEL}","content":[],"usage":{"input_tokens":4,"output_tokens":0}}}\n\n`,
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"perfectly fine text"}}\n\n`,
        `data: ABSOLUTELYFORBIDDENWORD arrived as plain text\n\n`,
        `event: message_stop\ndata: {"type":"message_stop"}\n\n`,
      ],
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-raw-frame-anthropic",
      api_key: "sk-mock",
      api_base: upstream.baseUrl,
      provider: "anthropic",
      adapter: "anthropic",
    });
    await seed.createModel({
      display_name: "echo-raw-frame-anthropic",
      provider: "anthropic",
      model_name: CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "echo-raw-frame-anthropic");
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-raw-frame-anthropic",
        max_tokens: 16,
        stream: true,
        messages: [{ role: "user", content: "say something" }],
      }),
    });
    // The stream committed its 200 before the scan; the block is in-band.
    expect(res.status).toBe(200);
    const text = await res.text();
    // The Anthropic-shape terminal error frame. `error.type` is
    // `invalid_request_error` here, matching this endpoint's HTTP 422 half —
    // Anthropic's error-type enum has no `content_filter` member.
    expect(text).toContain("event: error");
    expect(text).toContain('"type":"invalid_request_error"');
    expect(text).not.toContain("ABSOLUTELYFORBIDDENWORD");
    // As on /v1/responses above: `unscannable_body` produces the same
    // error frame, so name the guardrail to pin that the block came from
    // scanning the excised frame's text and not from the buffer having been
    // emptied.
    expect(text).toContain("gr-model-echo-holdback");
    expect(text).not.toContain("unscannable_body");
    // Hold-back: nothing was forwarded before the verdict, so the frames
    // that DID clear are withheld too.
    expect(text).not.toContain("perfectly fine text");
  });

  test("/v1/messages hold-back: a frame whose payload spans several data lines is masked whole", async (ctx) => {
    if (!etcdReachable || !app || !seed) return void ctx.skip();

    const upstream = await startOpenAiUpstream({
      rawStreamFrames: [
        `event: message_start\ndata: {"type":"message_start","message":{"id":"msg_multiline","type":"message","role":"assistant","model":"${UPSTREAM_REPORTED_MODEL}","content":[],"usage":{"input_tokens":4,"output_tokens":0}}}\n\n`,
        `event: content_block_delta\ndata: {"type":"content_block_delta","index":0,\ndata: "delta":{"type":"text_delta","text":"write to tail@example.com"}}\n\n`,
        `event: message_stop\ndata: {"type":"message_stop"}\n\n`,
      ],
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "pk-echo-multiline-anthropic",
      api_key: "sk-mock",
      api_base: upstream.baseUrl,
      provider: "anthropic",
      adapter: "anthropic",
    });
    await seed.createModel({
      display_name: "echo-multiline-anthropic",
      provider: "anthropic",
      model_name: CONFIGURED_MODEL_NAME,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      if (r.status !== 200) {
        await r.text();
        return false;
      }
      const j = (await r.json()) as { data?: Array<{ id?: string }> };
      return !!j.data?.some((m) => m.id === "echo-multiline-anthropic");
    });

    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({
        model: "echo-multiline-anthropic",
        max_tokens: 16,
        stream: true,
        messages: [{ role: "user", content: "who do I write to" }],
      }),
    });
    expect(res.status).toBe(200);
    const text = await res.text();
    expect(text).not.toContain("tail@example.com");
    expect(text).toContain("[EMAIL_REDACTED]");
    expect(text).toContain("write to [EMAIL_REDACTED]");
    // The line the payload continued onto is still there.
    expect(text).toContain('"text_delta"');
  });
});
