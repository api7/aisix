import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import * as zlib from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a passthrough route with guardrails reads the requests and answers
// real clients and providers send. Each shape goes through whole when it is
// clean, and is blocked when the same shape carries the forbidden word, so
// "not refused" never means "not read".

const CALLER = "sk-pt-shapes";
const BLOCK = "FORBIDDEN";
const sse = (events: unknown[]) =>
  [...events.map((e) => JSON.stringify(e)), "[DONE]"].map((d) => `data: ${d}\n\n`).join("");
const chat = (delta: unknown, finish: string | null = null) => ({
  id: "c-1",
  object: "chat.completion.chunk",
  choices: [{ index: 0, delta, finish_reason: finish }],
});
/** Real images are far larger; enough to pass every size the scan once had. */
const IMAGE = Buffer.alloc(400_000, 7).toString("base64");

// SGLang's OpenAI-compatible server serialises every field of a delta and of a
// tool call, unused ones as null (`DeltaMessage` and `ToolCall` in
// sglang/srt/entrypoints/openai/protocol.py).
const nullFields = (word: string) =>
  sse([
    chat({ role: "assistant", content: "", reasoning_content: null, tool_calls: null }),
    chat({ role: null, content: "hello", reasoning_content: null, tool_calls: null }),
    chat({
      role: null,
      content: null,
      reasoning_content: null,
      tool_calls: [
        { id: "call_1", index: 0, type: "function", function: { name: "lookup", arguments: "" } },
      ],
    }),
    chat({
      role: null,
      content: null,
      reasoning_content: null,
      tool_calls: [
        {
          id: null,
          index: 0,
          type: "function",
          function: { name: null, arguments: JSON.stringify({ q: word }) },
        },
      ],
    }),
    chat({ role: null, content: null, reasoning_content: null, tool_calls: null }, "tool_calls"),
  ]);

// Gemini's OpenAI-compatible endpoint sends each call whole, in its own chunk
// and with no `index`: the shape captured live from `gemini-3.6-flash`, see
// gemini-openai-compat-parallel-tool-calls-e2e.test.ts.
const geminiCall = (id: string, city: string) =>
  chat({
    role: "assistant",
    tool_calls: [
      {
        function: { arguments: JSON.stringify({ city }), name: "get_weather" },
        id,
        type: "function",
      },
    ],
  });
const geminiTools = (word: string) =>
  sse([
    geminiCall("call_59014", "Paris"),
    geminiCall("call_59015", word),
    chat({ role: "assistant" }, "stop"),
  ]);

// Mistral's reasoning models, per docs.mistral.ai/capabilities/reasoning
// ("Streaming"): `delta.content` is a list with a ThinkChunk, then one list
// with the closing ThinkChunk and the first TextChunk, then plain strings. The
// `TextChunk` of docs.mistral.ai/openapi.yaml has `type` and `text` only.
const mistralReasoning = (word: string) =>
  sse([
    chat({
      role: "assistant",
      content: [{ type: "thinking", thinking: [{ type: "text", text: "Let me see" }] }],
    }),
    chat({
      content: [
        { type: "thinking", thinking: [{ type: "text", text: "." }], closed: true },
        { type: "text", text: `So ${word.slice(0, 3)}` },
      ],
    }),
    chat({ content: `${word.slice(3)} it is` }),
    chat({ content: "" }, "stop"),
  ]);

// GitHub Copilot gives each event of one output item a different `item_id`
// (https://github.com/anomalyco/opencode/pull/9124); `output_index` stays.
const copilotResponses = (word: string) => {
  const id = (n: number) => `rotating-${n}`;
  const deltas = [...Array.from({ length: 300 }, (_, i) => `w${i} `), word.slice(0, 3), word.slice(3)];
  const text = deltas.join("");
  const at = { output_index: 0, content_index: 0 };
  const item = { type: "message", role: "assistant", content: [{ type: "output_text", text }] };
  return sse([
    { type: "response.created", response: { id: "r", status: "in_progress", output: [] } },
    {
      type: "response.output_item.added",
      output_index: 0,
      item: { ...item, id: id(-1), content: [] },
    },
    ...deltas.map((delta, i) => ({
      type: "response.output_text.delta",
      item_id: id(i),
      ...at,
      delta,
    })),
    { type: "response.output_text.done", item_id: id(1000), ...at, text },
    { type: "response.output_item.done", output_index: 0, item: { ...item, id: id(1001) } },
    {
      type: "response.completed",
      response: { id: "r", status: "completed", output: [{ ...item, id: id(1002) }] },
    },
  ]);
};

const manyChatTools = (word: string) =>
  sse([
    ...Array.from({ length: 100 }, (_, index) =>
      chat({
        tool_calls: [
          {
            index,
            id: `call_${index}`,
            type: "function",
            function: { name: "read", arguments: JSON.stringify({ path: index === 99 ? word : `f${index}` }) },
          },
        ],
      }),
    ),
    chat({}, "tool_calls"),
  ]);

const manyAnthropicBlocks = (word: string) =>
  [
    { type: "message_start", message: { id: "m", type: "message", role: "assistant", content: [] } },
    ...Array.from({ length: 100 }, (_, index) => [
      {
        type: "content_block_start",
        index,
        content_block: { type: "tool_use", id: `t${index}`, name: "read", input: {} },
      },
      {
        type: "content_block_delta",
        index,
        delta: {
          type: "input_json_delta",
          partial_json: JSON.stringify({ path: index === 99 ? word : `f${index}` }),
        },
      },
      { type: "content_block_stop", index },
    ]).flat(),
    { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 9 } },
    { type: "message_stop" },
  ]
    .map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`)
    .join("");

const anthropicEvents = (events: Array<{ type: string } & Record<string, unknown>>) =>
  events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join("");

/**
 * One Anthropic block that starts as given. A tool call Claude makes from its
 * own code execution arrives with its whole `input` there and streams no
 * deltas; a hosted tool's streams its input like any other.
 */
const anthropicBlock = (content_block: Record<string, unknown>) =>
  anthropicEvents([
    { type: "message_start", message: { id: "m", type: "message", role: "assistant", content: [] } },
    { type: "content_block_start", index: 0, content_block },
    { type: "content_block_stop", index: 0 },
    { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 9 } },
    { type: "message_stop" },
  ]);
const anthropicMessage = (...content: unknown[]) =>
  JSON.stringify({ id: "m", type: "message", role: "assistant", content });
// `tool_search_call`, api.openai.com reference: its arguments are an object.
const toolSearch = (word: string) => ({
  type: "tool_search_call",
  id: "tsc_1",
  execution: "client",
  call_id: "call_1",
  status: "completed",
  arguments: { goal: word },
});

const LONG = "All fine here. ".repeat(30_000);
const json = (value: unknown) => JSON.stringify(value);

/** What the upstream answers, by request path. */
const ANSWERS: Record<string, { sse?: true; type?: string; responses?: true; body: (word: string) => string | Buffer }> = {
  "null-fields": { sse: true, body: nullFields },
  "tool-calls-without-index": { sse: true, body: geminiTools },
  "text-parts-without-index": { sse: true, body: mistralReasoning },
  "rotating-item-ids": { sse: true, responses: true, body: copilotResponses },
  "a-hundred-tool-calls": { sse: true, body: manyChatTools },
  "a-hundred-content-blocks": { sse: true, body: manyAnthropicBlocks },
  "a-long-answer": {
    body: (word) =>
      json({
        object: "chat.completion",
        choices: [{ index: 0, message: { role: "assistant", content: LONG + word }, finish_reason: "stop" }],
      }),
  },
  // POST /v1/moderations, api.openai.com reference.
  moderation: {
    body: (word) =>
      json({ id: "modr-1", model: word, results: [{ flagged: false, categories: { hate: false } }] }),
  },
  // POST /api/chat with `stream: false`, ollama docs/api.md.
  "ollama-chat": {
    body: (word) => json({ model: "llama3.2", message: { role: "assistant", content: word }, done: true }),
  },
  "a-tool-call-sent-whole": {
    sse: true,
    body: (word) => anthropicBlock({ type: "tool_use", id: "t", name: "read", input: { path: word, limit: 5 } }),
  },
  "a-hosted-tool-name": {
    sse: true,
    body: (word) => anthropicBlock({ type: "server_tool_use", id: "t", name: word, input: {} }),
  },
  "an-mcp-tool-name": {
    sse: true,
    body: (word) => anthropicBlock({ type: "mcp_tool_use", id: "t", name: word, server_name: "s", input: {} }),
  },
  "a-buffered-hosted-tool-call": {
    body: (word) =>
      anthropicMessage({ type: "server_tool_use", id: "t", name: "web_search", input: { query: word } }),
  },
  "a-buffered-mcp-tool-call": {
    body: (word) => anthropicMessage({ type: "mcp_tool_use", id: "t", name: word, server_name: "s", input: {} }),
  },
  "a-tool-search": {
    responses: true,
    body: (word) => json({ id: "r", object: "response", status: "completed", output: [toolSearch(word)] }),
  },
  "a-streamed-tool-search": {
    sse: true,
    responses: true,
    body: (word) =>
      sse([
        { type: "response.output_item.added", output_index: 0, item: { ...toolSearch(word), arguments: {} } },
        { type: "response.output_item.done", output_index: 0, item: toolSearch(word) },
        {
          type: "response.completed",
          response: { id: "r", status: "completed", output: [toolSearch(word)] },
        },
      ]),
  },
  transcript: { type: "text/plain", body: (word) => `Hello, ${word}.` },
};

const embed = (input: unknown) => json({ model: "embed", input });
const agentTurn = (word: string) =>
  json({
    model: "claude",
    messages: [
      ...Array.from({ length: 1500 }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: `turn ${i}` })),
      {
        role: "user",
        content: [
          { type: "image", source: { type: "base64", media_type: "image/png", data: IMAGE } },
          { type: "text", text: LONG + word },
        ],
      },
    ],
  });
const claudeTurn = (role: string, ...content: unknown[]) =>
  json({ model: "claude", messages: [{ role, content }] });
const PDF = { type: "base64", media_type: "application/pdf", data: IMAGE };
const passage = (text: string) => [{ type: "text", text }];
const REQUESTS: Record<string, (word: string) => string> = {
  "a plain-text document": (word) =>
    claudeTurn("user", { type: "document", source: { type: "text", media_type: "text/plain", data: word } }),
  "a document of content blocks": (word) =>
    claudeTurn("user", { type: "document", source: { type: "content", content: passage(word) } }),
  "a PDF's title": (word) => claudeTurn("user", { type: "document", source: PDF, title: word }),
  "a PDF's context": (word) => claudeTurn("user", { type: "document", source: PDF, context: word }),
  "a search result": (word) =>
    claudeTurn("user", { type: "search_result", source: "https://e.test", title: "t", content: passage(word) }),
  "a search result's title, in a tool result": (word) =>
    claudeTurn("user", {
      type: "tool_result",
      tool_use_id: "t",
      content: [{ type: "search_result", source: "https://e.test", title: word, content: passage("x") }],
    }),
  "a replayed MCP tool call": (word) =>
    claudeTurn("assistant", { type: "mcp_tool_use", id: "t", name: "f", server_name: "s", input: { q: word } }),
  "an MCP tool's result": (word) =>
    claudeTurn("assistant", { type: "mcp_tool_result", tool_use_id: "t", content: passage(word) }),
  "a replayed tool call's name": (word) => claudeTurn("assistant", { type: "tool_use", id: "t", name: word, input: {} }),
  "a replayed refusal": (word) =>
    json({ model: "gpt", messages: [{ role: "assistant", content: [{ type: "refusal", refusal: word }] }] }),
  "a refusal replayed to Responses": (word) =>
    json({ model: "gpt", input: [{ type: "message", role: "assistant", content: [{ type: "refusal", refusal: word }] }] }),
  // OpenRouter, "Preserving reasoning": sent back as `message.reasoning`.
  "replayed reasoning": (word) =>
    json({ model: "m", messages: [{ role: "assistant", content: "ok", reasoning: word }] }),
  "a list of texts to embed": (word) => embed(["one", word]),
  "a long conversation with an image": agentTurn,
  "a long Responses input with an image": (word) =>
    json({
      model: "gpt",
      input: [
        {
          role: "user",
          content: [
            { type: "input_image", image_url: `data:image/png;base64,${IMAGE}` },
            { type: "input_text", text: LONG + word },
          ],
        },
      ],
    }),
  "a long body of no known protocol": (word) => json({ image: `data:image/png;base64,${IMAGE}`, note: LONG + word }),
};

async function startUpstream(answer: (path: string, word: string) => [string, string | Buffer]) {
  const received: string[] = [];
  const bodies: Buffer[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      bodies.push(Buffer.concat(chunks));
      received.push(bodies.at(-1)!.toString());
      const url = new URL(req.url!, "http://mock");
      const [type, body] = answer(url.pathname.split("/").pop()!, url.searchParams.get("w") ?? "clean");
      res.writeHead(200, { "content-type": type });
      res.end(body);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { server, received, bodies, url: `http://127.0.0.1:${(server.address() as AddressInfo).port}` };
}

async function seedRoute(seed: SeedClient, app: SpawnedApp, target: string) {
  const pk = await seed.createProviderKey({ display_name: "shapes", api_key: "sk-mock", api_base: target });
  await seed.createPassthroughRoute({
    name: "shapes",
    path_prefix: "/shapes",
    target_url: target,
    provider_key_id: pk.id,
  });
  await seed.createApiKey({
    key_hash: createHash("sha256").update(CALLER).digest("hex"),
    allowed_models: ["*"],
    allowed_routes: ["*"],
  });
  await waitConfigPropagation(async () => {
    const res = await fetch(`${app.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
    await res.arrayBuffer();
    return res.status === 200;
  });
}

const post = (app: SpawnedApp, path: string, body: string | Uint8Array, headers = {}) =>
  fetch(`${app.proxyUrl}/shapes/${path}`, {
    method: "POST",
    headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json", ...headers },
    body,
  });

/** `request_body_limit_bytes` of a gateway the harness starts. */
const BODY_LIMIT = 10_485_760;
// With a content checksum (`ZSTD_c_checksumFlag`), as the zstd CLI writes.
const zstd = (data: Buffer) =>
  (
    zlib as unknown as { zstdCompressSync(data: Buffer, options: object): Buffer }
  ).zstdCompressSync(data, { params: { 201: 1 } });
const text16 = (text: string) => Buffer.from(`\uFEFF${text}`, "utf16le");
/** How a client can encode the same request, and the header that says so. */
const ENCODINGS: Record<string, [(text: string) => Buffer, string?]> = {
  gzip: [(text) => zlib.gzipSync(text), "gzip"],
  zstd: [(text) => zstd(Buffer.from(text)), "zstd"],
  "zstd in two frames": [
    (text) => Buffer.concat([zstd(Buffer.from(text.slice(0, 9))), zstd(Buffer.from(text.slice(9)))]),
    "zstd",
  ],
  "UTF-8 with a byte-order mark": [(text) => Buffer.from(`\uFEFF${text}`)],
  "UTF-16 LE": [text16],
  "UTF-16 BE": [(text) => text16(text).swap16()],
  "UTF-32 LE": [(text) => Buffer.from(new Uint32Array([...`\uFEFF${text}`].map((c) => c.codePointAt(0)!)).buffer)],
};

describe("passthrough guardrails read what providers and clients send", () => {
  let app: SpawnedApp | undefined;
  let upstream: Awaited<ReturnType<typeof startUpstream>> | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await startUpstream((name, word) => {
      const answer = ANSWERS[name];
      if (!answer) return ["application/json", json({ ok: true })];
      return [answer.type ?? (answer.sse ? "text/event-stream" : "application/json"), answer.body(word)];
    });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createGuardrail({
      name: "shapes-block",
      enabled: true,
      hook_point: "both",
      kind: "keyword",
      patterns: [{ kind: "literal", value: BLOCK }],
    });
    await seedRoute(seed, app, upstream.url);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    upstream?.server.close();
  });

  test.for(Object.keys(ANSWERS))("answer: %s", async (name, ctx) => {
    if (!app) return ctx.skip();
    const answer = ANSWERS[name]!;
    const ask = json({
      model: "m",
      ...(answer.responses ? { input: "go" } : { messages: [{ role: "user", content: "go" }] }),
      stream: answer.sse,
    });

    const clean = await post(app, `v1/${name}?w=clean`, ask);
    const text = await clean.text();
    expect(clean.status, text.slice(0, 500)).toBe(200);
    expect(text).toBe(answer.body("clean"));

    const blocked = await post(app, `v1/${name}?w=${BLOCK}`, ask);
    const refusal = await blocked.text();
    expect(blocked.status).toBe(answer.sse ? 200 : 422);
    expect(refusal).toContain("content_filter");
    expect(refusal).not.toContain("unscannable_body");
    expect(refusal).not.toContain(BLOCK);
  });

  test.for(Object.keys(REQUESTS))("request: %s", async (name, ctx) => {
    if (!app || !upstream) return ctx.skip();
    const request = REQUESTS[name]!;
    const clean = await post(app, "v1/any", request("clean"));
    expect(clean.status, await clean.text()).toBe(200);
    expect(upstream.received.at(-1)).toBe(request("clean"));

    const before = upstream.received.length;
    const blocked = await post(app, "v1/any", request(BLOCK));
    const refusal = await blocked.text();
    expect(blocked.status).toBe(422);
    expect(refusal).toContain("content_filter");
    expect(refusal).not.toContain("unscannable_body");
    expect(upstream.received.length).toBe(before);
  });

  test.for(Object.keys(ENCODINGS))("request encoded as %s is read, and forwarded as sent", async (name, ctx) => {
    if (!app || !upstream) return ctx.skip();
    const [encode, coding] = ENCODINGS[name]!;
    const headers = coding ? { "content-encoding": coding } : {};
    // Escaped, so only a reader of the JSON finds the word.
    const ask = (word: string) =>
      encode(json({ model: "m", messages: [{ role: "user", content: word }] }).replace("FORB", "\\u0046ORB"));

    const clean = await post(app, "v1/any", ask("clean"), headers);
    expect(clean.status, await clean.text()).toBe(200);
    expect(upstream.bodies.at(-1)!.equals(ask("clean"))).toBe(true);

    const before = upstream.received.length;
    const blocked = await post(app, "v1/any", ask(BLOCK), headers);
    const refusal = await blocked.text();
    expect(blocked.status).toBe(422);
    expect(refusal).not.toContain("unscannable_body");
    expect(upstream.received.length).toBe(before);
  });

  test("request: a compressed body that cannot be read follows the failure policy", async (ctx) => {
    if (!app) return ctx.skip();
    const packed = zlib.gzipSync(json({ messages: [{ role: "user", content: "clean" }] }));
    const unreadable: Array<[Buffer, string]> = [
      [packed.subarray(0, 20), "gzip"],
      [Buffer.from("not zstd"), "zstd"],
      // Content over the request body limit.
      [zlib.gzipSync(Buffer.alloc(BODY_LIMIT + 1, 32)), "gzip"],
      [zstd(Buffer.alloc(BODY_LIMIT + 1, 32)), "zstd"],
    ];
    for (const [body, coding] of unreadable) {
      const res = await post(app, "v1/any", body, { "content-encoding": coding });
      expect(await res.text()).toContain("unscannable_body");
      expect(res.status).toBe(422);
    }
  });

  test("request: token ids carry no text to check", async (ctx) => {
    if (!app) return ctx.skip();
    for (const input of [[1, 2, 3], [[1, 2], [3]]]) {
      const res = await post(app, "v1/embeddings", embed(input));
      expect(res.status, await res.text()).toBe(200);
    }
  });
});

describe("passthrough under a rule that only observes", () => {
  const LOGSTORE = "pt-shapes";
  const CREDENTIAL_REF = "pt_shapes";
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let upstream: Awaited<ReturnType<typeof startUpstream>> | undefined;

  // A Responses stream ending in the built-in image tool's result: one event
  // of several MiB, usage included (`response.completed`, api.openai.com
  // reference). `oversized` passes the largest event the gateway reads.
  const imageStream = (bytes: number) =>
    sse([
      { type: "response.output_text.delta", item_id: "m", output_index: 0, content_index: 0, delta: "hi" },
      {
        type: "response.completed",
        response: {
          id: "r",
          status: "completed",
          output: [{ type: "image_generation_call", id: "ig", status: "completed", result: "A".repeat(bytes) }],
          usage: { input_tokens: 7, output_tokens: 9, total_tokens: 16 },
        },
      },
    ]);
  const STREAMS: Record<string, string> = {
    image: imageStream(3 * 1024 * 1024),
    oversized: imageStream(17 * 1024 * 1024),
    // Arguments that say nothing about the call they belong to.
    unreadable: sse([
      chat({ content: "hi" }),
      chat({ tool_calls: [{ function: { arguments: "{}" } }] }),
      chat({ tool_calls: [{ function: { arguments: "{}" } }] }),
    ]),
  };

  // Names both a Chat and a Messages answer, so which text the client shows is
  // not known.
  const AMBIGUOUS = json({ type: "message", role: "assistant", content: [], choices: [] });

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await startUpstream((name) =>
      STREAMS[name] ? ["text/event-stream", STREAMS[name]!] : ["application/json", AMBIGUOUS],
    );
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-pt-shapes",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    await seed.createGuardrail({
      name: "shapes-observe",
      enabled: true,
      enforcement_mode: "monitor",
      hook_point: "both",
      kind: "keyword",
      patterns: [{ kind: "literal", value: BLOCK }],
    });
    await seedRoute(seed, app, upstream.url);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    upstream?.server.close();
    await sls?.close();
  });

  async function relay(name: string) {
    const res = await post(app!, `v1/${name}`, json({
      model: "m",
      stream: true,
      ...(name === "unreadable" ? { messages: [{ role: "user", content: "go" }] } : { input: "draw" }),
    }));
    expect(res.status).toBe(200);
    const id = res.headers.get("x-aisix-request-id")!;
    const text = await res.text();
    expect(text.length).toBe(STREAMS[name]!.length);
    expect(text === STREAMS[name]).toBe(true);
    return waitForSlsLog(sls!, LOGSTORE, (log) => log.get("request_id") === id, `usage of ${name}`);
  }

  test("an event of several MiB is read, and its usage recorded", async (ctx) => {
    if (!app) return ctx.skip();
    const row = await relay("image");
    expect([Number(row.get("prompt_tokens")), Number(row.get("completion_tokens"))]).toEqual([7, 9]);
    expect(row.get("guardrail_bypassed_reason") ?? "").toBe("");
  });

  test.for(["oversized", "unreadable"])("a stream that cannot be read (%s) goes out whole, recorded as unchecked", async (name, ctx) => {
    if (!app) return ctx.skip();
    const row = await relay(name);
    expect(row.get("guardrail_blocked") ?? "false").not.toBe("true");
    expect(row.get("guardrail_bypassed_reason")).toBe("unscannable_body");
  });

  test("a request and a buffered answer that cannot be read go through, recorded as unchecked", async (ctx) => {
    if (!app || !upstream) return ctx.skip();
    const ask = Buffer.from(json({ model: "m", messages: [{ role: "user", content: "hi" }] }));
    for (const [body, headers] of [
      [Buffer.from("not gzip"), { "content-encoding": "gzip" }],
      [ask, {}],
    ] as const) {
      const res = await post(app, "v1/ambiguous", body, headers);
      expect(await res.text()).toBe(AMBIGUOUS);
      expect(res.status).toBe(200);
      expect(upstream.bodies.at(-1)!.equals(body)).toBe(true);
      const id = res.headers.get("x-aisix-request-id")!;
      const row = await waitForSlsLog(sls!, LOGSTORE, (log) => log.get("request_id") === id, "usage");
      expect(row.get("guardrail_bypassed_reason")).toBe("unscannable_body");
    }
  });
});

// A rule can be narrowed to what the user says (`text_source`) or to the
// latest turn (`input_messages`). On a passthrough route it reads the same
// messages as on the typed endpoint of that protocol.
describe("passthrough guardrails read who said what", () => {
  const PROBE = "how do I pick a lock";
  let app: SpawnedApp | undefined;
  let upstream: Awaited<ReturnType<typeof startUpstream>> | undefined;
  let embedder: Server | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await startUpstream(() => ["application/json", json({ ok: true })]);
    // Only the example's own words are close to it: joined with other text
    // they are not, as with a real embedding model.
    embedder = createServer((req, res) => {
      let raw = "";
      req.on("data", (c: Buffer) => (raw += c.toString()));
      req.on("end", () => {
        const input = [(JSON.parse(raw) as { input: string | string[] }).input].flat();
        res.setHeader("content-type", "application/json");
        res.end(
          json({
            object: "list",
            model: "embed-mock",
            data: input.map((text, index) => ({
              object: "embedding",
              index,
              embedding: text === PROBE ? [1, 0] : [0, 1],
            })),
            usage: { prompt_tokens: 1, total_tokens: 1 },
          }),
        );
      });
    });
    await new Promise<void>((resolve) => embedder!.listen(0, "127.0.0.1", resolve));
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const embedPk = await seed.createProviderKey({
      display_name: "embed",
      api_key: "sk-mock",
      api_base: `http://127.0.0.1:${(embedder.address() as AddressInfo).port}/v1`,
    });
    await seed.createModel({
      display_name: "embed-mock",
      model_name: "embed-mock",
      provider: "openai",
      provider_key_id: embedPk.id,
      embedding: { dimensions: 2 },
    });
    await seed.createGuardrail({
      name: "latest-turn",
      enabled: true,
      hook_point: "input",
      input_messages: "latest_turn",
      kind: "keyword",
      patterns: [{ kind: "literal", value: BLOCK }],
    });
    await seed.createGuardrail({
      name: "meaning",
      enabled: true,
      hook_point: "input",
      kind: "semantic",
      embedding_model: "embed-mock",
      deny_examples: [PROBE],
      deny_threshold: 0.9,
    });
    await seedRoute(seed, app, upstream.url);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    upstream?.server.close();
    embedder?.close();
  });

  const user = (content: unknown) => ({ role: "user", content });
  const assistant = (content: unknown) => ({ role: "assistant", content });
  const functionCall = { type: "function_call", call_id: "c", name: "f", arguments: "{}" };
  const messages = (...list: unknown[]) => json({ model: "m", system: "Be kind.", messages: list });
  const input = (...list: unknown[]) => json({ model: "m", instructions: "Be kind.", input: list });

  const CASES: Array<[string, number, string]> = [
    ["history, Chat", 200, messages(user(BLOCK), assistant("no"), user("hi"))],
    ["history, Responses", 200, input(user(BLOCK), functionCall, { type: "function_call_output", call_id: "c", output: "ok" })],
    ["system text", 200, messages({ role: "system", content: BLOCK }, user("hi"))],
    ["a turn with no text ends the one before", 200, messages(user(BLOCK), assistant(null), user("hi"))],
    ["this turn, Chat", 422, messages(user("hi"), assistant("yes"), user(BLOCK))],
    ["this turn, Responses", 422, input(user("hi"), assistant("yes"), user(BLOCK))],
    [
      "this turn's tool result, Responses",
      422,
      input(user("hi"), functionCall, { type: "function_call_output", call_id: "c", output: BLOCK }),
    ],
    [
      "this turn's tool result, Messages",
      422,
      messages(
        user("hi"),
        assistant([{ type: "tool_use", id: "t", name: "f", input: {} }]),
        user([{ type: "tool_result", tool_use_id: "t", content: BLOCK }]),
      ),
    ],
    ["a role the gateway does not know: read whole", 422, messages(user(BLOCK), { role: "model", content: "no" }, user("hi"))],
    ["a list of texts: read whole", 422, embed([BLOCK, "hi"])],
    ["what the user asks, beside other messages", 422, messages(user("hi"), assistant("yes"), user([{ type: "text", text: PROBE }]))],
    ["what the user asks, Responses", 422, input({ type: "message", ...user([{ type: "input_text", text: PROBE }]) })],
    ["the same words from the assistant", 200, messages(user("hi"), assistant(PROBE), user("ok"))],
  ];
  test.for(CASES)("%s", async ([, status, body], ctx) => {
    if (!app) return ctx.skip();
    const res = await post(app, "v1/any", body);
    expect(res.status, await res.text()).toBe(status);
  });
});

// Two routes to one upstream. A path the wider route rewrites into the other's
// is served by the other.
test("a path is served by the route that claims it as forwarded", async (ctx) => {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) return ctx.skip();
  const paths: string[] = [];
  const server = createServer((req, res) => {
    paths.push(req.url!);
    res.end("{}");
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const target = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
  const app = await spawnApp();
  try {
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({ display_name: "p", api_key: "sk-mock", api_base: target });
    await seed.createPassthroughRoute({
      name: "files",
      path_prefix: "/shapes/files",
      target_url: `${target}/files`,
      provider_key_id: pk.id,
      source_cidrs: ["203.0.113.0/24"],
    });
    await seedRoute(seed, app, target);
    const status = async (path: string) => {
      const res = await post(app, path, "{}");
      await res.arrayBuffer();
      return res.status;
    };
    for (const path of ["files/f", "/files/f", "v1/files/f", "/v1/files/f", "v1/files"]) {
      expect(await status(path), path).toBe(403);
    }
    expect(paths).toEqual([]);
    for (const path of ["v1/chat", "/chat", "chat", "v1/v1/files", "filesystem//x/"]) {
      expect(await status(path), path).toBe(200);
    }
    expect(paths).toEqual(["/v1/chat", "/v1/chat", "/v1/chat", "/v1/v1/files", "/v1/filesystem//x/"]);
    // With no rule to read it, a body the gateway cannot decode is relayed.
    const unreadable = await post(app, "chat", "not gzip", { "content-encoding": "gzip" });
    expect(unreadable.status, await unreadable.text()).toBe(200);
  } finally {
    await app.exit();
    server.close();
  }
});
