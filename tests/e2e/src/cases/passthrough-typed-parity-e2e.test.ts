import { createHash } from "node:crypto";
import { createServer, type Server, type ServerResponse } from "node:http";
import { gzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  pickFreePort,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockDatadog, waitForDatadogLog, type MockDatadog } from "../harness/datadog-mock.js";

// E2E: once a passthrough route recognises an LLM protocol, its usage event
// records what the first-class endpoint of that protocol records for the
// same request and the same answer: the token counts (estimated where the
// upstream reported none, and then spent from token limits), the response
// id, the served model and the finish reason. An answer an output guardrail
// refuses keeps all of it, because the upstream billed it.

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const CALLER = "sk-pt-parity";
const DD_KEY = "dd-pt-parity";
const FORBIDDEN = "paritysecret";
const ANSWER = "The regional sales team grew revenue in every month of the quarter.";
/** Text the moderation service never answers for. */
const UNANSWERED = "please hold the line";
const QUESTION = "How did the sales team do last quarter, month by month?";

type Protocol = "chat" | "messages" | "responses" | "completions" | "embeddings" | "images";

const PATHS: Record<Protocol, string> = {
  chat: "/v1/chat/completions",
  messages: "/v1/messages",
  responses: "/v1/responses",
  completions: "/v1/completions",
  embeddings: "/v1/embeddings",
  images: "/v1/images/generations",
};

const requestBody = (protocol: Protocol, model: string, stream = false): Record<string, unknown> => ({
  model,
  ...(stream ? { stream } : {}),
  ...{
    chat: { messages: [{ role: "user", content: QUESTION }] },
    messages: { max_tokens: 64, messages: [{ role: "user", content: QUESTION }] },
    responses: { input: QUESTION },
    completions: { prompt: QUESTION },
    embeddings: { input: [QUESTION, "second input"] },
    images: { prompt: QUESTION },
  }[protocol],
});

/** A complete answer in each protocol, without its `usage`. */
const answerBody = (protocol: Protocol, text = ANSWER): Record<string, unknown> =>
  ({
    chat: {
      id: "chatcmpl-parity",
      object: "chat.completion",
      created: 0,
      model: "served-chat-2026",
      choices: [{ index: 0, message: { role: "assistant", content: text }, finish_reason: "length" }],
    },
    messages: {
      id: "msg_parity",
      type: "message",
      role: "assistant",
      model: "served-claude-2026",
      content: [{ type: "text", text }],
      stop_reason: "max_tokens",
    },
    responses: {
      id: "resp_parity",
      object: "response",
      status: "completed",
      model: "served-responses-2026",
      output: [
        { type: "message", id: "m1", role: "assistant", content: [{ type: "output_text", text, annotations: [] }] },
      ],
    },
    completions: {
      id: "cmpl-parity",
      object: "text_completion",
      created: 0,
      model: "served-completions-2026",
      choices: [{ index: 0, text, finish_reason: "stop" }],
    },
    embeddings: {
      object: "list",
      model: "served-embeddings-2026",
      data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
    },
    images: { created: 0, data: [{ url: "https://img.test/a.png", revised_prompt: "a chart" }] },
  })[protocol];

const USAGE: Record<Protocol, Record<string, number>> = {
  chat: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 },
  messages: { input_tokens: 11, output_tokens: 7 },
  responses: { input_tokens: 11, output_tokens: 7, total_tokens: 18 },
  completions: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 },
  embeddings: { prompt_tokens: 11, total_tokens: 11 },
  images: { input_tokens: 11, output_tokens: 7, total_tokens: 18 },
};

const frame = (data: unknown, event?: string) =>
  `${event ? `event: ${event}\n` : ""}data: ${typeof data === "string" ? data : JSON.stringify(data)}\n\n`;

/** The same answers streamed, `ANSWER` split over two frames. */
const answerFrames = (protocol: Protocol, text = ANSWER): string[] => {
  const cut = text.indexOf(" ", text.length / 2);
  const halves = [text.slice(0, cut), text.slice(cut)];
  if (protocol === "messages") {
    return [
      frame(
        {
          type: "message_start",
          message: { id: "msg_parity", type: "message", role: "assistant", model: "served-claude-2026", content: [] },
        },
        "message_start",
      ),
      frame({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }, "content_block_start"),
      ...halves.map((t) =>
        frame({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: t } }, "content_block_delta"),
      ),
      frame({ type: "content_block_stop", index: 0 }, "content_block_stop"),
      frame({ type: "message_delta", delta: { stop_reason: "max_tokens" } }, "message_delta"),
      frame({ type: "message_stop" }, "message_stop"),
    ];
  }
  if (protocol === "responses") {
    return [
      frame({ type: "response.created", response: { id: "resp_parity", status: "in_progress" } }, "response.created"),
      ...halves.map((delta) =>
        frame(
          { type: "response.output_text.delta", item_id: "m1", output_index: 0, content_index: 0, delta },
          "response.output_text.delta",
        ),
      ),
      frame({ type: "response.completed", response: answerBody("responses", text) }, "response.completed"),
    ];
  }
  const chunk = (choice: Record<string, unknown>) =>
    frame(
      protocol === "chat"
        ? { id: "chatcmpl-parity", object: "chat.completion.chunk", created: 0, model: "served-chat-2026", choices: [choice] }
        : { id: "cmpl-parity", object: "text_completion", created: 0, model: "served-completions-2026", choices: [choice] },
    );
  const piece = (t: string) => (protocol === "chat" ? { delta: { content: t } } : { text: t });
  return [
    ...halves.map((t) => chunk({ index: 0, ...piece(t), finish_reason: null })),
    chunk({ index: 0, ...piece(""), finish_reason: "length" }),
    frame("[DONE]"),
  ];
};

/** The stream up to and including the first half of the text. */
const cutFrames = (protocol: Protocol) => {
  const frames = answerFrames(protocol);
  return frames.slice(0, frames.findIndex((f) => f.includes("regional")) + 1);
};

type Answer = (res: ServerResponse) => void;
const json =
  (body: unknown, headers: Record<string, string> = {}): Answer =>
  (res) =>
    res.writeHead(200, { "content-type": "application/json", ...headers }).end(JSON.stringify(body));
const sse =
  (frames: string[], end: "close" | "break" | "hang" = "close"): Answer =>
  (res) => {
    res.writeHead(200, { "content-type": "text/event-stream" });
    for (const f of frames) res.write(f);
    if (end === "close") res.end();
    if (end === "break") setTimeout(() => res.destroy(), 50);
  };

const TEXT_PROTOCOLS = ["chat", "messages", "responses", "completions"] as const;
const PROTOCOLS = [...TEXT_PROTOCOLS, "embeddings"] as const;
const STREAMED = ["chat", "messages", "responses"] as const;

/** The upstream's answers, addressed by the first segment of the path. */
const ANSWERS: Record<string, Answer> = {
  ...Object.fromEntries(PROTOCOLS.map((p) => [`silent-${p}`, json(answerBody(p))])),
  ...Object.fromEntries(
    [...PROTOCOLS, "images" as const].map((p) => [`usage-${p}`, json({ ...answerBody(p), usage: USAGE[p] })]),
  ),
  ...Object.fromEntries(TEXT_PROTOCOLS.map((p) => [`silent-sse-${p}`, sse(answerFrames(p))])),
  ...Object.fromEntries(TEXT_PROTOCOLS.map((p) => [`broken-sse-${p}`, sse(cutFrames(p), "break")])),
  ...Object.fromEntries(TEXT_PROTOCOLS.map((p) => [`hung-sse-${p}`, sse(cutFrames(p), "hang")])),
  ...Object.fromEntries(
    TEXT_PROTOCOLS.map((p) => [
      `forbidden-${p}`,
      json({ ...answerBody(p, `it is ${FORBIDDEN}`), usage: USAGE[p] }),
    ]),
  ),
  "forbidden-silent-chat": json(answerBody("chat", `it is ${FORBIDDEN}`)),
  "forbidden-sse-chat": sse(answerFrames("chat", `it is ${FORBIDDEN} as you see`)),
  "azure-images": json({
    created: 0,
    data: [
      {
        url: "https://img.test/a.png",
        revised_prompt: "a chart",
        content_filter_results: { hate: { filtered: false, severity: "safe" } },
        prompt_filter_results: { hate: { filtered: false, severity: "safe" } },
      },
    ],
  }),
  "done-chat": sse(answerFrames("chat"), "hang"),
  "done-responses": sse(answerFrames("responses"), "hang"),
  // Its last frame alone is past what the `tight` route's guardrail holds.
  "done-long-responses": sse(
    [
      ...answerFrames("responses").slice(0, -1),
      frame(
        {
          type: "response.completed",
          response: { ...answerBody("responses", ANSWER.repeat(4)), usage: USAGE.responses },
        },
        "response.completed",
      ),
    ],
    "hang",
  ),
  "unscanned-chat": json({ ...answerBody("chat", UNANSWERED), usage: USAGE.chat }),
  "b64-images": json({ created: 0, data: [{ b64_json: "aGVsbG8=" }], usage: USAGE.images }),
  "sse-images": sse([
    frame(
      { type: "image_generation.partial_image", b64_json: "aGVsbG8=", partial_image_index: 0 },
      "image_generation.partial_image",
    ),
    frame({ type: "image_generation.completed", b64_json: "aGVsbG8=", usage: USAGE.images }, "image_generation.completed"),
  ]),
  // Carries generated text no known answer envelope defines.
  "unknown-shape": json({ data: [{ caption: ANSWER }], usage: USAGE.chat }),
  // An embeddings list with an answer's text beside it.
  "mixed-embeddings": json({
    ...answerBody("embeddings"),
    data: [
      { object: "embedding", index: 0, embedding: [0.1] },
      { object: "text", text: FORBIDDEN },
    ],
  }),
  "nested-images": json({ created: 0, data: [{ b64_json: { text: FORBIDDEN } }] }),
  "nested-embeddings": json({ object: "list", data: [{ object: "embedding", index: 0, embedding: { text: FORBIDDEN } }] }),
  "raw-forbidden-images": json({ created: 0, data: [{ url: "https://img.test/a.png", revised_prompt: FORBIDDEN }] }),
  "error-503": (res) =>
    res.writeHead(503, { "content-type": "application/json" }).end(JSON.stringify(answerBody("chat"))),
  gzip: (res) =>
    res
      .writeHead(200, { "content-type": "application/json", "content-encoding": "gzip" })
      .end(gzipSync(JSON.stringify(answerBody("chat")))),
  "gzip-sse": (res) =>
    res
      .writeHead(200, { "content-type": "text/event-stream", "content-encoding": "gzip" })
      .end(gzipSync(answerFrames("chat").join(""))),
  "unknown-sse": sse([frame({ status: "queued", note: ANSWER })]),
  "in-band-error": json({ error: { message: "overloaded", type: "server_error", code: 503 } }),
  // The head and part of the body, then a dropped connection.
  "cut-body": (res) => {
    res.writeHead(200, { "content-type": "application/json", "content-length": "4096" });
    res.write('{"id":"chatcmpl-parity",');
    setTimeout(() => res.destroy(), 50);
  },
};

type Event = Record<string, unknown>;

/** Event fields the log intake names its own way. */
const SPELLED: Record<string, string> = {
  "gen_ai.response.model": "provider_model_version",
  "gen_ai.response.id": "provider_request_id",
  "gen_ai.response.finish_reason": "finish_reason",
  "gen_ai.usage.input_tokens": "prompt_tokens",
  "gen_ai.usage.output_tokens": "completion_tokens",
  "http.response.status_code": "status_code",
};

describe("passthrough e2e: a recognised protocol is recorded as its own endpoint records it", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient;
  let dd: MockDatadog;
  let upstream: Server | undefined;
  let moderation: Server | undefined;
  let moderationAsked: () => void = () => {};
  let keys = 0;
  /** Every request whose event a test read. */
  const readIds = new Set<string>();
  const pkIds: Record<string, string> = {};

  const listen = async (server: Server): Promise<string> => {
    const port = await pickFreePort();
    await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
    return `http://127.0.0.1:${port}`;
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    upstream = createServer((req, res) => {
      req.resume();
      req.on("end", () => ANSWERS[(req.url ?? "").split("/")[1]]!(res));
    });
    const upstreamUrl = await listen(upstream);
    moderation = createServer((req, res) => {
      let body = "";
      req.on("data", (c: Buffer) => (body += c.toString()));
      req.on("end", () => {
        if (body.includes(UNANSWERED)) return moderationAsked();
        json({ id: "modr", model: "m", results: [{ flagged: false, categories: {}, category_scores: {} }] })(res);
      });
    });
    const moderationUrl = await listen(moderation);

    dd = await startMockDatadog();
    app = await spawnApp({ extraEnv: { DD_CRED_PTPARITY_API_KEY: DD_KEY } });
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "pt-parity-dd",
      enabled: true,
      kind: "datadog",
      site: dd.site,
      credential_ref: "ptparity",
      service: "aisix-pt-parity",
      content_mode: "metadata_only",
    });

    const relay = await seed.createProviderKey({
      display_name: "pt-parity-relay",
      provider: "openai",
      api_key: "sk-mock",
      api_base: upstreamUrl,
    });
    pkIds.relay = relay.id;
    // `open` has no guardrail; `closed` refuses what it cannot read;
    // `lenient` lets it through and records the bypass. `tight` holds little
    // more than the answer's text, and releases it all past that.
    const routes = {} as Record<"open" | "closed" | "lenient" | "tight", string>;
    for (const name of ["open", "closed", "lenient", "tight"] as const) {
      const route = await seed.createPassthroughRoute({
        name: `pt-parity-${name}`,
        path_prefix: `/${name}`,
        target_url: upstreamUrl,
        provider_key_id: relay.id,
      });
      routes[name] = route.id;
    }
    const keyword = await seed.createGuardrail(
      {
        name: "pt-parity-keyword",
        enabled: true,
        hook_point: "output",
        kind: "keyword",
        patterns: [{ kind: "literal", value: FORBIDDEN }],
      },
      { attach: false },
    );
    await seed.attachGuardrailToRoute(keyword.id, routes.closed);
    const lenient = await seed.createGuardrail(
      {
        name: "pt-parity-moderation",
        enabled: true,
        hook_point: "output",
        kind: "openai_moderation",
        endpoint: moderationUrl,
        api_key: "sk-local-moderation",
        output_fail_open: true,
      },
      { attach: false },
    );
    await seed.attachGuardrailToRoute(lenient.id, routes.lenient);

    const tight = await seed.createGuardrail(
      {
        name: "pt-parity-tight",
        enabled: true,
        hook_point: "output",
        kind: "pii",
        detectors: [{ type: "email", action: "block" }],
        stream_processing_mode: "buffer_full",
        max_buffer_bytes: ANSWER.length + 8,
        on_buffer_exceeded: "fail_open",
      },
      { attach: false },
    );
    await seed.attachGuardrailToRoute(tight.id, routes.tight);

    // The same answers behind the first-class endpoints.
    for (const [answer, protocol] of [
      ...PROTOCOLS.flatMap((p) => [
        [`silent-${p}`, p],
        [`usage-${p}`, p],
      ]),
      ...STREAMED.flatMap((p) => [[`silent-sse-${p}`, p]]),
    ] as [string, Protocol][]) {
      const anthropic = protocol === "messages";
      const pk = await seed.createProviderKey({
        display_name: `pt-parity-${answer}`,
        provider: anthropic ? "anthropic" : "openai",
        api_key: "sk-mock",
        api_base: anthropic ? `${upstreamUrl}/${answer}` : `${upstreamUrl}/${answer}/v1`,
      });
      await seed.createModel({
        display_name: `m-${answer}`,
        provider: anthropic ? "anthropic" : "openai",
        model_name: `m-${answer}`,
        provider_key_id: pk.id,
      });
    }
    await seed.createApiKey({ key_hash: sha256(CALLER), allowed_models: ["*"], allowed_routes: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 90_000);

  afterAll(async () => {
    upstream?.closeAllConnections();
    await app?.exit();
    await dd?.close();
    upstream?.close();
    moderation?.close();
  });

  const post = (path: string, body: unknown, key = CALLER, signal?: AbortSignal) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });

  /** Read `res` until `text` has arrived. */
  const readUntil = async (res: Response, text: string) => {
    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    for (let seen = ""; !seen.includes(text); ) {
      const { done, value } = await reader.read();
      if (done) throw new Error(`the stream ended without ${text}`);
      seen += decoder.decode(value, { stream: true });
    }
  };

  /** The one usage event of the request `res` answered. */
  const eventOf = async (res: Response): Promise<Event> => {
    const id = res.headers.get("x-aisix-request-id")!;
    expect(id).toBeTruthy();
    const log = await waitForDatadogLog(dd, (l) => l["aisix.request_id"] === id, `request ${id}`);
    readIds.add(id);
    return Object.fromEntries(
      Object.entries(log).map(([k, v]) => [SPELLED[k] ?? k.replace(/^aisix\./, ""), v]),
    );
  };

  const relay = async (route: string, answer: string, protocol: Protocol, stream = false) => {
    const res = await post(`/${route}/${answer}${PATHS[protocol]}`, requestBody(protocol, `m-${answer}`, stream));
    const text = await res.text().catch(() => "");
    return { status: res.status, text, event: await eventOf(res) };
  };

  /** A fresh caller key whose limit any counted answer spends. */
  const limitedCaller = async (): Promise<string> => {
    const plaintext = `sk-pt-parity-${++keys}`;
    await seed.createApiKey({
      key_hash: sha256(plaintext),
      allowed_models: ["*"],
      allowed_routes: ["*"],
      rate_limit: { tpm: 5 },
    });
    await waitConfigPropagation(async () => (await new ProxyClient(app!.proxyUrl, plaintext).listModels()).status === 200);
    await awaitWindowHeadroom();
    return plaintext;
  };

  const RECORDED = [
    "status_code",
    "requested_model",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "usage_estimated",
    "provider_request_id",
    "provider_model_version",
    "finish_reason",
  ] as const;
  const recorded = (event: Event) => Object.fromEntries(RECORDED.map((k) => [k, event[k]]));

  for (const kind of ["silent", "usage"] as const) {
    for (const protocol of PROTOCOLS) {
      test.concurrent(`a ${kind} ${protocol} answer is recorded as ${PATHS[protocol]} records it`, async (ctx) => {
        if (!app) return ctx.skip();
        const answer = `${kind}-${protocol}`;
        const typed = await post(PATHS[protocol], requestBody(protocol, `m-${answer}`));
        expect(typed.status).toBe(200);
        await typed.text();
        const expected = recorded(await eventOf(typed));

        const { status, text, event } = await relay("open", answer, protocol);
        expect(status).toBe(200);
        // The bytes stay the upstream's: an estimate is recorded, not told.
        expect(JSON.parse(text)).toEqual({
          ...answerBody(protocol),
          ...(kind === "usage" ? { usage: USAGE[protocol] } : {}),
        });
        expect(event.operation).toBe("passthrough");
        expect(event.provider_key_id).toBe(pkIds.relay);
        expect(recorded(event)).toEqual(expected);
        expect(Boolean(event.usage_estimated)).toBe(kind === "silent");
        expect(event.prompt_tokens).toBeGreaterThan(0);
      });
    }
  }

  for (const protocol of STREAMED) {
    test.concurrent(`a silent streamed ${protocol} answer is recorded as ${PATHS[protocol]} records it`, async (ctx) => {
      if (!app) return ctx.skip();
      const answer = `silent-sse-${protocol}`;
      const typed = await post(PATHS[protocol], requestBody(protocol, `m-${answer}`, true));
      expect(typed.status).toBe(200);
      await typed.text();
      const expected = recorded(await eventOf(typed));

      const { status, text, event } = await relay("open", answer, protocol, true);
      expect(status).toBe(200);
      expect(text).toBe(answerFrames(protocol).join(""));
      expect(recorded(event)).toEqual(expected);
      expect(event.usage_estimated).toBe(true);
      expect(event.completion_tokens).toBeGreaterThan(5);
    });
  }

  test.concurrent("a silent streamed completions answer is estimated", async (ctx) => {
    if (!app) return ctx.skip();
    const { status, event } = await relay("open", "silent-sse-completions", "completions", true);
    expect(status).toBe(200);
    // The buffered answer has the same text behind the same request.
    const buffered = await relay("open", "silent-completions", "completions");
    expect(event.usage_estimated).toBe(true);
    expect(event.completion_tokens).toBe(buffered.event.completion_tokens);
    expect(event.prompt_tokens).toBe(buffered.event.prompt_tokens);
    expect(event.provider_request_id).toBe("cmpl-parity");
  });

  for (const protocol of TEXT_PROTOCOLS) {
    test.concurrent(`a ${protocol} stream the upstream breaks off records and spends what it generated`, async (ctx) => {
      if (!app) return ctx.skip();
      const key = await limitedCaller();
      const answer = `broken-sse-${protocol}`;
      const path = `/open/${answer}${PATHS[protocol]}`;
      const res = await post(path, requestBody(protocol, "unregistered", true), key);
      await res.text().catch(() => "");
      const event = await eventOf(res);
      expect(event.status_code).toBe(502);
      expect(event.usage_estimated).toBe(true);
      expect(event.prompt_tokens).toBeGreaterThan(0);
      expect(event.completion_tokens).toBeGreaterThan(0);
      expect((await post(path, requestBody(protocol, "unregistered", true), key)).status).toBe(429);
    });

    test.concurrent(`a ${protocol} stream the client abandons records and spends what it generated`, async (ctx) => {
      if (!app) return ctx.skip();
      const key = await limitedCaller();
      const answer = `hung-sse-${protocol}`;
      const path = `/open/${answer}${PATHS[protocol]}`;
      const abort = new AbortController();
      const res = await post(path, requestBody(protocol, "unregistered", true), key, abort.signal);
      await readUntil(res, "regional");
      abort.abort();
      const event = await eventOf(res);
      expect(event.status_code).toBe(499);
      expect(event.usage_estimated).toBe(true);
      expect(event.prompt_tokens).toBeGreaterThan(0);
      expect(event.completion_tokens).toBeGreaterThan(0);
      expect((await post(path, requestBody(protocol, "unregistered", true), key)).status).toBe(429);
    });
  }

  for (const answer of ["error-503", "gzip", "gzip-sse", "in-band-error", "unknown-shape", "unknown-sse"]) {
    test.concurrent(`nothing is estimated for a ${answer} answer`, async (ctx) => {
      if (!app) return ctx.skip();
      const { event } = await relay("open", answer, "chat", answer.endsWith("sse"));
      expect(Boolean(event.usage_estimated)).toBe(false);
      expect(event.completion_tokens ?? 0).toBe(answer === "unknown-shape" ? 7 : 0);
    });
  }

  // An embeddings or image answer has no answer text for an output guardrail
  // to read.
  for (const [answer, protocol] of [
    ["usage-embeddings", "embeddings"],
    ["silent-embeddings", "embeddings"],
    ["usage-images", "images"],
    ["b64-images", "images"],
    ["azure-images", "images"],
    ["sse-images", "images"],
  ] as [string, Protocol][]) {
    test.concurrent(`a ${answer} answer passes an output guardrail with no bypass`, async (ctx) => {
      if (!app) return ctx.skip();
      for (const route of ["closed", "lenient"]) {
        const { status, event } = await relay(route, answer, protocol, answer.startsWith("sse"));
        expect([route, status]).toEqual([route, 200]);
        expect(event.guardrail_bypassed_reason ?? "").toBe("");
        expect(event.guardrail_blocked ?? false).toBe(false);
      }
    });
  }

  for (const [answer, protocol] of [
    ["unknown-shape", "images"],
    ["unknown-shape", "embeddings"],
    ["mixed-embeddings", "embeddings"],
    ["nested-embeddings", "embeddings"],
    ["nested-images", "images"],
  ] as [string, Protocol][]) {
    test.concurrent(`a ${protocol} call answered with ${answer} is scanned as an ordinary body`, async (ctx) => {
      if (!app) return ctx.skip();
      const closed = await relay("closed", answer, protocol);
      expect(closed.status).toBe(answer === "unknown-shape" ? 200 : 422);
      expect(closed.text).not.toContain(FORBIDDEN);
      expect(closed.text).not.toContain("unscannable_body");
      const lenient = await relay("lenient", answer, protocol);
      expect(lenient.status).toBe(200);
      expect(lenient.event.guardrail_bypassed_reason ?? "").toBe("");
    });
  }

  test.concurrent("the prompt a model rewrote for its image is scanned", async (ctx) => {
    if (!app) return ctx.skip();
    const { status, text, event } = await relay("closed", "raw-forbidden-images", "images");
    expect(status).toBe(422);
    expect(text).not.toContain(FORBIDDEN);
    // Refused for what it says, not as an answer nobody could read.
    expect(event.error_message).not.toMatch(/unscannable/i);
    expect(event.guardrail_blocked).toBe(true);
  });

  test.concurrent("an answer to a multipart image edit is still scanned as opaque text", async (ctx) => {
    if (!app) return ctx.skip();
    const form = new FormData();
    form.set("model", "m-images");
    form.set("prompt", QUESTION);
    form.set("image", new Blob(["png"]), "a.png");
    const res = await fetch(`${app.proxyUrl}/closed/raw-forbidden-images/v1/images/edits`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}` },
      body: form,
    });
    expect(res.status).toBe(422);
  });

  for (const protocol of TEXT_PROTOCOLS) {
    test.concurrent(`a ${protocol} answer an output guardrail refuses keeps what the upstream billed`, async (ctx) => {
      if (!app) return ctx.skip();
      const answer = `forbidden-${protocol}`;
      const { status, text, event } = await relay("closed", answer, protocol);
      expect(status).toBe(422);
      expect(text).not.toContain(FORBIDDEN);
      const allowed = await relay("open", answer, protocol);
      expect(recorded(event)).toEqual({ ...recorded(allowed.event), status_code: 422 });
      expect(event).toMatchObject({
        guardrail_blocked: true,
        provider_key_id: pkIds.relay,
        requested_model: `m-${answer}`,
        prompt_tokens: 11,
        completion_tokens: 7,
      });
    });
  }

  test.concurrent("a refused answer without usage is recorded estimated and spends the limit, buffered and streamed", async (ctx) => {
    if (!app) return ctx.skip();
    for (const [answer, stream] of [
      ["forbidden-silent-chat", false],
      ["forbidden-sse-chat", true],
    ] as const) {
      const key = await limitedCaller();
      const path = `/closed/${answer}${PATHS.chat}`;
      const res = await post(path, requestBody("chat", "unregistered", stream), key);
      expect(await res.text()).not.toContain(FORBIDDEN);
      const event = await eventOf(res);
      expect(event).toMatchObject({ status_code: 422, guardrail_blocked: true, usage_estimated: true });
      expect(event.prompt_tokens).toBeGreaterThan(0);
      expect(event.completion_tokens).toBeGreaterThan(0);
      expect((await post(path, requestBody("chat", "unregistered", stream), key)).status).toBe(429);
    }
  });

  for (const [route, answer, protocol, last] of [
    ["open", "done-chat", "chat", "[DONE]"],
    ["open", "done-responses", "responses", "response.completed"],
    ["tight", "done-long-responses", "responses", "response.completed"],
  ] as [string, string, Protocol, string][]) {
    test.concurrent(`a client that closes at the last frame of ${answer} got the whole answer`, async (ctx) => {
      if (!app) return ctx.skip();
      const abort = new AbortController();
      const path = `/${route}/${answer}${PATHS[protocol]}`;
      const res = await post(path, requestBody(protocol, "m-done", true), CALLER, abort.signal);
      await readUntil(res, last);
      abort.abort();
      const event = await eventOf(res);
      expect(event.status_code).toBe(200);
      expect(event.provider_request_id).toBeTruthy();
      expect(event.completion_tokens).toBeGreaterThan(0);
      if (answer === "done-long-responses") expect(event.completion_tokens).toBe(USAGE.responses.output_tokens);
    });
  }

  test.concurrent("a client that leaves while its answer is scanned is recorded as gone, with the usage", async (ctx) => {
    if (!app) return ctx.skip();
    const asked = new Promise<void>((resolve) => (moderationAsked = resolve));
    const abort = new AbortController();
    const call = post(`/lenient/unscanned-chat${PATHS.chat}`, requestBody("chat", "m-left"), CALLER, abort.signal);
    const answered = call.then((res) => {
      throw new Error(`answered ${res.status} before the scan`);
    });
    await Promise.race([asked, answered]);
    abort.abort();
    await expect(answered).rejects.toThrow(/abort/i);
    const log = await waitForDatadogLog(dd, (l) => l["aisix.requested_model"] === "m-left", "the abandoned call");
    readIds.add(log["aisix.request_id"] as string);
    expect(log).toMatchObject({
      "http.response.status_code": 499,
      "aisix.error_class": "client_disconnected",
      "aisix.provider_key_id": pkIds.relay,
      "gen_ai.usage.input_tokens": 11,
      "gen_ai.usage.output_tokens": 7,
    });
  });

  test.concurrent("an answer that cannot be read to its end keeps its model and provider key", async (ctx) => {
    if (!app) return ctx.skip();
    const { status, event } = await relay("open", "cut-body", "chat");
    expect(status).toBe(502);
    expect(event).toMatchObject({
      status_code: 502,
      requested_model: "m-cut-body",
      provider_key_id: pkIds.relay,
      passthrough_route_name: "pt-parity-open",
    });
    expect(Boolean(event.usage_estimated)).toBe(false);
  });

  // Last: a duplicate may arrive after the event a test waited for.
  test("every request above was recorded once", async (ctx) => {
    if (!app) return ctx.skip();
    const before = [...readIds];
    // Whatever was emitted before this call's event has arrived with it.
    await relay("open", "usage-chat", "chat");
    const counts = before.map((id) => dd.logs.filter((l) => l["aisix.request_id"] === id).length);
    expect(counts).toEqual(before.map(() => 1));
  });
});
