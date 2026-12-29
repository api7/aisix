import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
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

const LONG = "All fine here. ".repeat(30_000);
const json = (value: unknown) => JSON.stringify(value);

/** What the upstream answers, by request path. */
const ANSWERS: Record<string, { sse?: true; type?: string; body: (word: string) => string | Buffer }> = {
  "null-fields": { sse: true, body: nullFields },
  "tool-calls-without-index": { sse: true, body: geminiTools },
  "text-parts-without-index": { sse: true, body: mistralReasoning },
  "rotating-item-ids": { sse: true, body: copilotResponses },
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
const REQUESTS: Record<string, (word: string) => string> = {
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
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      received.push(Buffer.concat(chunks).toString());
      const url = new URL(req.url!, "http://mock");
      const [type, body] = answer(url.pathname.split("/").pop()!, url.searchParams.get("w") ?? "clean");
      res.writeHead(200, { "content-type": type });
      res.end(body);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { server, received, url: `http://127.0.0.1:${(server.address() as AddressInfo).port}` };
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

const post = (app: SpawnedApp, path: string, body: string) =>
  fetch(`${app.proxyUrl}/shapes/${path}`, {
    method: "POST",
    headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
    body,
  });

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
      ...(name === "rotating-item-ids" ? { input: "go" } : { messages: [{ role: "user", content: "go" }] }),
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

  test("request: token ids carry no text to check", async (ctx) => {
    if (!app) return ctx.skip();
    for (const input of [[1, 2, 3], [[1, 2], [3]]]) {
      const res = await post(app, "v1/embeddings", embed(input));
      expect(res.status, await res.text()).toBe(200);
    }
  });
});

describe("passthrough streams under a rule that only observes", () => {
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

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await startUpstream((name) => ["text/event-stream", STREAMS[name]!]);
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
      hook_point: "output",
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
});
