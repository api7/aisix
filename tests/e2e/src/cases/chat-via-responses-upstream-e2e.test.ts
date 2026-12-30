import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, ProxyClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";
import { startMockSls, waitForSlsLog, type MockSls } from "../harness/sls-mock.js";

// E2E: a provider key that turns Chat Completions off and serves the OpenAI
// Responses API takes chat traffic — `/v1/chat/completions` and
// `/v1/messages` through its chat translation — on `/responses`. So does an
// `azure-openai` key with `apis.chat_completions.enabled: false`, on Azure's
// v1 Responses API.
//
// Reasoning continues the way the upstream stores it: `store` and `include`
// go only as the caller set them; each `reasoning` output item comes back to
// the caller sealed (Chat: `thinking_blocks`, Messages: the thinking block's
// `signature`) and returns by its id, ahead of its function call, to the key
// that produced it — and to no other key.
//
// Responses API reference:
// https://platform.openai.com/docs/api-reference/responses/create

const CALLER = "chat-via-responses-caller";
const OPENAI_SECRET = "sk-responses-only";
const AZURE_SECRET = "az-resource-key";
const UPSTREAM_MODEL = "gpt-6-luna";
const SLS_LOGSTORE = "chat-via-responses";

const WEATHER_TOOL = {
  type: "function",
  function: { name: "list_files", description: "Lists files.", parameters: { type: "object", properties: {} } },
};
const ANTHROPIC_TOOL = { name: "list_files", description: "Lists files.", input_schema: { type: "object", properties: {} } };
const LOGPROBS = [{ token: "Hello", logprob: -0.1, bytes: [72, 101, 108, 108, 111],
  top_logprobs: [{ token: "Hello", logprob: -0.1, bytes: [72, 101, 108, 108, 111] }, { token: "Hi", logprob: -2.4, bytes: [72, 105] }] }];
// A message ahead of the one that cites a page, and a generated image.
const CITED = [
  { type: "message", id: "msg_a", role: "assistant", status: "completed", phase: "commentary",
    content: [{ type: "output_text", text: "Voici\u00a0: ", annotations: [] }] },
  { type: "image_generation_call", id: "ig_1", status: "completed", output_format: "webp", result: "UklGRg==" },
  { type: "message", id: "msg_b", role: "assistant", status: "completed", phase: "final_answer",
    content: [{ type: "output_text", text: "see example.com today", annotations: [
      { type: "url_citation", start_index: 4, end_index: 15, url: "https://example.com", title: "Example" }] }] },
];
const USAGE = {
  input_tokens: 20,
  input_tokens_details: { cached_tokens: 8 },
  output_tokens: 7,
  output_tokens_details: { reasoning_tokens: 3 },
  total_tokens: 27,
};

interface Received {
  resource: string;
  path: string;
  headers: IncomingMessage["headers"];
  body: any;
}

// Two upstreams answering Responses: an OpenAI-compatible one on
// `/oa/v1/responses` and an Azure resource on `/openai/v1/responses`. Each
// encrypts reasoning for itself and rejects another's ciphertext, as OpenAI
// and Azure do. A request carrying tools is answered with a function call, a
// request carrying its output with text; both open with a reasoning item.
class ResponsesUpstream {
  readonly received: Received[] = [];
  private seq = 0;
  // Reasoning item ids each resource minted; an id it never minted is a 404.
  private readonly stored = new Map<string, Set<string>>([["oa", new Set()], ["az", new Set()]]);
  private constructor(private readonly server: Server) {}

  static async start(): Promise<ResponsesUpstream> {
    let self: ResponsesUpstream | undefined;
    const server = createServer((req, res) => {
      void self!.handle(req).then(({ status, body, sse }) => {
        res.writeHead(status, { "content-type": sse ? "text/event-stream" : "application/json" });
        res.end(sse ?? JSON.stringify(body));
      }, (error: unknown) => {
        res.writeHead(500, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: `mock upstream failed: ${String(error)}` } }));
      });
    });
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    self = new ResponsesUpstream(server);
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    return self;
  }

  get baseUrl(): string {
    return `http://127.0.0.1:${(this.server.address() as AddressInfo).port}`;
  }

  close(): Promise<void> {
    return new Promise((r) => this.server.close(() => r()));
  }

  private async handle(req: IncomingMessage): Promise<{ status: number; body?: unknown; sse?: string }> {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const body = raw ? JSON.parse(raw) : {};
    const path = req.url ?? "";
    const resource = path === "/oa/v1/responses" ? "oa" : path === "/openai/v1/responses" ? "az" : "other";
    this.received.push({ resource, path, headers: req.headers, body });

    if (path === "/oa/v1/chat/completions") {
      return {
        status: 200,
        body: {
          id: "chatcmpl-1", object: "chat.completion", created: 0, model: body.model,
          choices: [{ index: 0, message: { role: "assistant", content: "From chat." }, finish_reason: "stop" }],
          usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
        },
      };
    }
    if (resource === "other") return { status: 404, body: { error: { message: "Unknown path." } } };
    const text = JSON.stringify(body.input);
    if (text.includes("rate limit me")) {
      return { status: 429, body: { error: { message: "Slow down.", type: "rate_limit_error", code: "rate_limit" } } };
    }
    if (typeof body.max_output_tokens === "number" && body.max_output_tokens < 16) {
      return {
        status: 400,
        body: { error: { message: "Invalid 'max_output_tokens': integer below minimum value. Expected a value >= 16.",
          type: "invalid_request_error", param: "max_output_tokens", code: "integer_below_min_value" } },
      };
    }
    if ((body.input ?? []).some((item: any) => item?.call_id?.length > 64)) {
      return {
        status: 400,
        body: { error: { message: "Invalid 'call_id': string too long. Expected a string with maximum length 64.",
          type: "invalid_request_error", param: "input", code: "string_above_max_length" } },
      };
    }
    if (typeof body.user === "string" && body.user.length > 64) {
      return {
        status: 400,
        body: { error: { message: "Invalid 'user': string too long. Expected a string with maximum length 64.",
          type: "invalid_request_error", param: "user", code: "string_above_max_length" } },
      };
    }
    for (const item of body.input ?? []) {
      if (item?.type !== "reasoning") continue;
      if (item.id !== undefined && !this.stored.get(resource)!.has(item.id)) {
        return {
          status: 404,
          body: { error: { message: `Item with id '${item.id}' not found.`, type: "invalid_request_error",
            param: "input", code: null } },
        };
      }
      if (item.encrypted_content !== undefined && !String(item.encrypted_content).startsWith(`enc:${resource}:`)) {
        return {
          status: 400,
          body: { error: { message: "The encrypted content could not be verified.", type: "invalid_request_error",
            code: "invalid_encrypted_content" } },
        };
      }
    }

    const n = ++this.seq;
    const answered = (body.input ?? []).some((item: any) => item?.type === "function_call_output");
    const reasoning = {
      type: "reasoning", id: `rs_${n}`,
      summary: text.includes("no summary") ? []
        : [{ type: "summary_text", text: answered ? "Read the listing." : "Need the listing." }],
      ...((body.include ?? []).includes("reasoning.encrypted_content") ? { encrypted_content: `enc:${resource}:${n}` } : {}),
    };
    this.stored.get(resource)!.add(reasoning.id);
    const call = {
      type: "function_call", id: `fc_${n}`, call_id: `call_${n}`, name: "list_files", arguments: "{}",
      status: "completed",
    };
    const withLogprobs = (body.include ?? []).includes("message.output_text.logprobs");
    const commentary = text.includes("think aloud");
    const message = {
      type: "message", id: `msg_${n}`, role: "assistant", status: "completed",
      ...(commentary ? { phase: "commentary" } : {}),
      content: [{ type: "output_text", text: answered ? "Two files." : "Hello there.", annotations: [],
        ...(withLogprobs ? { logprobs: LOGPROBS } : {}) }],
    };
    const output: any[] = text.includes("cite a page") ? CITED
      : text.includes("without reasoning") ? [message]
      : text.includes("think aloud and answer") ? [reasoning, message, ...(text.includes("around a call") ? [call] : []), {
        ...message, id: `msg_final_${n}`, phase: "final_answer",
        content: [{ type: "output_text", text: "All done.", annotations: [] }],
      }]
      : commentary ? [reasoning, message, call]
      : answered || !body.tools ? [reasoning, message] : [reasoning, call];
    const response = {
      id: `resp_${resource}_${n}`, object: "response", created_at: 0, status: "completed", model: body.model,
      output, usage: USAGE,
    };
    if (!body.stream) return { status: 200, body: response };

    const frames: Record<string, unknown>[] = [
      { type: "response.created", response: { ...response, status: "in_progress", output: [] } },
    ];
    output.forEach((item, output_index) => {
      if (item.type === "reasoning") {
        const [summary] = (item as typeof reasoning).summary;
        frames.push(
          { type: "response.output_item.added", output_index, item: { ...item, summary: [] } },
          ...(summary ? [
            { type: "response.reasoning_summary_part.added", output_index, item_id: item.id, summary_index: 0 },
            { type: "response.reasoning_summary_text.delta", output_index, item_id: item.id, summary_index: 0,
              delta: summary.text },
          ] : []),
          { type: "response.output_item.done", output_index, item },
        );
      } else if (item.type === "function_call") {
        frames.push(
          { type: "response.output_item.added", output_index, item: { ...item, arguments: "" } },
          { type: "response.function_call_arguments.delta", output_index, item_id: item.id, delta: "{}" },
          { type: "response.output_item.done", output_index, item },
        );
      } else if (item.type === "image_generation_call") {
        frames.push(
          { type: "response.output_item.added", output_index, item: { ...item, status: "in_progress", result: null } },
          { type: "response.output_item.done", output_index, item },
        );
      } else {
        frames.push(
          { type: "response.output_item.added", output_index, item: { ...item, content: [] } },
          { type: "response.output_text.delta", output_index, item_id: item.id, content_index: 0,
            delta: (item as typeof message).content[0].text, ...(withLogprobs ? { logprobs: LOGPROBS } : {}) },
          ...(item.content[0].annotations as any[]).map((annotation, annotation_index) => ({
            type: "response.output_text.annotation.added", output_index, item_id: item.id, content_index: 0,
            annotation_index, annotation,
          })),
          { type: "response.output_item.done", output_index, item },
        );
      }
    });
    if (text.includes("cut off mid-stream")) {
      // The body ends with no terminal event.
    } else if (text.includes("error event")) {
      frames.push({ type: "error", error: { type: "server_error", code: "overloaded", message: "The engine is overloaded." } });
    } else if (text.includes("fail mid-stream")) {
      frames.push({ type: "response.failed", response: { ...response, status: "failed", output: [],
        error: { code: "server_error", message: "The model failed." } } });
    } else {
      frames.push({ type: "response.completed", response });
    }
    return {
      status: 200,
      sse: frames.map((f) => `event: ${f.type}\ndata: ${JSON.stringify(f)}\n\n`).join(""),
    };
  }
}

function sseData(text: string): any[] {
  return text
    .split("\n")
    .filter((line) => line.startsWith("data: ") && line !== "data: [DONE]")
    .map((line) => JSON.parse(line.slice(6)));
}

// A Chat stream folded back into one assistant message.
function foldChat(frames: any[]) {
  let content = "";
  let reasoning = "";
  const calls: any[] = [];
  const thinking: any[] = [];
  let finish: string | undefined;
  let usage: any;
  for (const frame of frames) {
    if (frame.usage) usage = frame.usage;
    for (const choice of frame.choices ?? []) {
      const delta = choice.delta ?? {};
      content += delta.content ?? "";
      reasoning += delta.reasoning_content ?? "";
      for (const block of delta.thinking_blocks ?? []) thinking.push(block);
      for (const call of delta.tool_calls ?? []) {
        const slot = (calls[call.index] ??= { id: "", type: "function", function: { name: "", arguments: "" } });
        if (call.id) slot.id = call.id;
        if (call.function?.name) slot.function.name = call.function.name;
        slot.function.arguments += call.function?.arguments ?? "";
      }
      finish = choice.finish_reason ?? finish;
    }
  }
  return { content, reasoning, calls, thinking, finish, usage };
}

// A Messages stream folded back into its content blocks.
function foldMessages(text: string) {
  const blocks: any[] = [];
  let stop: string | undefined;
  for (const frame of sseData(text)) {
    if (frame.type === "content_block_start") blocks[frame.index] = structuredClone(frame.content_block);
    if (frame.type === "content_block_delta") {
      const block = blocks[frame.index];
      const d = frame.delta;
      if (d.type === "text_delta") block.text += d.text;
      if (d.type === "thinking_delta") block.thinking += d.thinking;
      if (d.type === "signature_delta") block.signature = (block.signature ?? "") + d.signature;
      if (d.type === "input_json_delta") block.partial = (block.partial ?? "") + d.partial_json;
    }
    if (frame.type === "message_delta") stop = frame.delta.stop_reason ?? stop;
  }
  for (const block of blocks) {
    if (block?.type === "tool_use" && block.partial !== undefined) {
      block.input = JSON.parse(block.partial || "{}");
      delete block.partial;
    }
  }
  return { content: blocks, stop };
}

const MODELS = {
  "oa-responses": { resource: "oa", path: "/oa/v1/responses" },
  "az-responses": { resource: "az", path: "/openai/v1/responses" },
} as const;
type ModelName = keyof typeof MODELS;

describe("chat on a key whose chat upstream is the Responses API", () => {
  let app: SpawnedApp | undefined;
  let upstream: ResponsesUpstream | undefined;
  let sls: MockSls | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await ResponsesUpstream.start();
    sls = await startMockSls();
    app = await spawnApp({ extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" } });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "chat-via-responses-sls", enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "aisix-e2e-obs", logstore: SLS_LOGSTORE, credential_ref: "mock", content_mode: "metadata_only",
    });

    const addModel = async (name: string, key: Record<string, unknown>) => {
      const pk = await seed.createProviderKey({ display_name: `${name}-pk`, ...key });
      await seed.createModel({
        display_name: name, provider: key.provider ?? "openai", model_name: UPSTREAM_MODEL, provider_key_id: pk.id,
        cooldown: { enabled: false },
      });
    };
    await addModel("oa-responses", {
      provider: "byo", api_key: OPENAI_SECRET, api_base: `${upstream.baseUrl}/oa/v1`,
      apis: { chat_completions: { enabled: false }, responses: {} },
    });
    await addModel("az-responses", {
      provider: "azure", adapter: "azure-openai", api_key: AZURE_SECRET, api_base: upstream.baseUrl,
      apis: { chat_completions: { enabled: false } },
    });
    await addModel("oa-plain", { provider: "byo", api_key: OPENAI_SECRET, api_base: `${upstream.baseUrl}/oa/v1` });
    await addModel("oa-no-responses", {
      provider: "byo", api_key: OPENAI_SECRET, api_base: `${upstream.baseUrl}/oa/v1`,
      apis: { chat_completions: { enabled: false } },
    });
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"] });
    const probe = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await sls?.close();
  });

  function post(path: string, body: object) {
    return fetch(app!.proxyUrl + path, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json", "anthropic-version": "2023-06-01" },
      body: JSON.stringify(body),
    });
  }

  async function sent(call: () => Promise<Response>) {
    const offset = upstream!.received.length;
    const response = await call();
    const text = await response.text();
    return { response, text, sent: upstream!.received.slice(offset) };
  }

  function expectAuth(model: ModelName, received: Received) {
    expect(received.path).toBe(MODELS[model].path);
    if (model === "az-responses") {
      expect(received.headers["api-key"]).toBe(AZURE_SECRET);
      expect(received.headers.authorization).toBeUndefined();
    } else {
      expect(received.headers.authorization).toBe(`Bearer ${OPENAI_SECRET}`);
    }
  }

  test("maps Chat parameters onto the Responses request and drops the ones it cannot carry", async (ctx) => {
    if (!app) return ctx.skip();
    const { response, text, sent: [received, ...rest] } = await sent(() => post("/v1/chat/completions", {
      model: "oa-responses",
      messages: [{ role: "system", content: "Be brief." }, { role: "user", content: "Say hello." }],
      max_completion_tokens: 64, temperature: 0.2, top_p: 0.9, reasoning_effort: "low", user: "u-1",
      metadata: { team: "a" }, parallel_tool_calls: false,
      response_format: { type: "json_schema", json_schema: { name: "greeting", schema: { type: "object" } } },
      stop: ["END"], n: 1, seed: 7, presence_penalty: 0.5, frequency_penalty: 0.5, logprobs: false,
      // Prompt fields of the Responses API, which a Chat request has none of.
      instructions: "Answer in French.", prompt: { id: "pmpt_1" }, input: "Say goodbye.",
    }));
    expect(response.status, text).toBe(200);
    expect(rest).toEqual([]);
    expectAuth("oa-responses", received);
    expect(received.body).toEqual({
      model: UPSTREAM_MODEL,
      input: [
        { type: "message", role: "system", content: "Be brief." },
        { type: "message", role: "user", content: "Say hello." },
      ],
      max_output_tokens: 64, temperature: 0.2, top_p: 0.9, reasoning: { effort: "low", summary: "auto" },
      text: { format: { type: "json_schema", name: "greeting", schema: { type: "object" } } },
      user: "u-1", metadata: { team: "a" }, parallel_tool_calls: false,
    });
    expect(received.body.store).toBeUndefined();
    expect(received.body.include).toBeUndefined();
    const body = JSON.parse(text);
    expect(body).toMatchObject({
      object: "chat.completion", model: "oa-responses",
      choices: [{ index: 0, finish_reason: "stop",
        message: { role: "assistant", content: "Hello there.", reasoning_content: "Need the listing." } }],
      usage: { prompt_tokens: 20, completion_tokens: 7, total_tokens: 27,
        prompt_tokens_details: { cached_tokens: 8 }, completion_tokens_details: { reasoning_tokens: 3 } },
    });
    expect(body.choices[0].message.thinking_blocks).toEqual([
      { type: "thinking", thinking: "Need the listing.", signature: expect.stringMatching(/^aisix_enc_v1:/) },
    ]);

    const event = await waitForSlsLog(sls!, SLS_LOGSTORE,
      // The file's first request on this model.
      (log) => log.get("requested_model") === "oa-responses",
      "the oa-responses chat usage event");
    expect(Object.fromEntries(["prompt_tokens", "completion_tokens", "cached_prompt_tokens", "reasoning_tokens"]
      .map((k) => [k, event.get(k)]))).toEqual({
      prompt_tokens: "20", completion_tokens: "7", cached_prompt_tokens: "8", reasoning_tokens: "3",
    });
  });

  test("replays a store: false turn's reasoning by id, with the encrypted content it asked for", async (ctx) => {
    if (!app) return ctx.skip();
    const ask = { role: "user", content: "What files are there?" };
    const first = await sent(() => post("/v1/chat/completions", {
      model: "oa-responses", messages: [ask], tools: [WEATHER_TOOL], store: false, include: ["reasoning.encrypted_content"],
    }));
    expect(first.response.status, first.text).toBe(200);
    expect(first.sent[0].body).toMatchObject({ store: false, include: ["reasoning.encrypted_content"] });
    const message = JSON.parse(first.text).choices[0].message;
    expect(message.thinking_blocks).toHaveLength(1);
    const second = await sent(() => post("/v1/chat/completions", {
      model: "oa-responses", tools: [WEATHER_TOOL], store: false, include: ["reasoning.encrypted_content"],
      messages: [
        ask,
        { role: "assistant", content: null, tool_calls: message.tool_calls, thinking_blocks: message.thinking_blocks },
        { role: "tool", tool_call_id: message.tool_calls[0].id, content: "a.txt" },
      ],
    }));
    expect(second.response.status, second.text).toBe(200);
    expect(second.sent[0].body.input[1]).toEqual({
      type: "reasoning", id: expect.stringMatching(/^rs_\d+$/),
      summary: [{ type: "summary_text", text: "Need the listing." }],
      encrypted_content: expect.stringMatching(/^enc:oa:/),
    });
  });

  for (const stream of [false, true]) {
    test(`maps Chat logprobs onto the Responses request and back with stream=${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      const { response, text, sent: [received] } = await sent(() => post("/v1/chat/completions", {
        model: "oa-responses", stream, messages: [{ role: "user", content: "Say hello." }], logprobs: true, top_logprobs: 2,
      }));
      expect(response.status, text).toBe(200);
      expect(received.body).toMatchObject({
        top_logprobs: 2, include: ["message.output_text.logprobs"],
      });
      expect(received.body.logprobs).toBeUndefined();
      const logprobs = stream
        ? sseData(text).flatMap((frame) => frame.choices?.flatMap((c: any) => c.logprobs?.content ?? []) ?? [])
        : JSON.parse(text).choices[0].logprobs.content;
      expect(logprobs).toEqual(LOGPROBS);
    });
  }

  for (const model of Object.keys(MODELS) as ModelName[]) {
    for (const stream of [false, true]) {
      test(`${model}: Chat with stream=${stream} restores the reasoning on the next turn`, async (ctx) => {
        if (!app) return ctx.skip();
        const ask = { role: "user", content: "What files are there?" };
        const first = await sent(() => post("/v1/chat/completions", {
          model, messages: [ask], tools: [WEATHER_TOOL], stream,
          ...(stream ? { stream_options: { include_usage: true } } : {}),
        }));
        expect(first.response.status, first.text).toBe(200);
        expect(first.sent).toHaveLength(1);
        expectAuth(model, first.sent[0]);
        expect(first.sent[0].body).toMatchObject({
          model: UPSTREAM_MODEL,
          tools: [{ type: "function", name: "list_files", description: "Lists files.", parameters: { type: "object", properties: {} },
            strict: false }],
          ...(stream ? { stream: true } : {}),
        });
        expect(first.sent[0].body.stream_options).toBeUndefined();

        const turn = stream ? foldChat(sseData(first.text)) : (() => {
          const m = JSON.parse(first.text).choices[0];
          return { content: m.message.content ?? "", reasoning: m.message.reasoning_content, calls: m.message.tool_calls,
            thinking: m.message.thinking_blocks, finish: m.finish_reason, usage: JSON.parse(first.text).usage };
        })();
        expect(turn.finish).toBe("tool_calls");
        expect(turn.reasoning).toBe("Need the listing.");
        expect(turn.calls).toEqual([
          { id: expect.stringMatching(/^call_/), type: "function", function: { name: "list_files", arguments: "{}" } },
        ]);
        expect(turn.thinking).toHaveLength(1);
        expect(turn.thinking[0]).toMatchObject({
          type: "thinking", thinking: "Need the listing.", signature: expect.stringMatching(/^aisix_enc_v1:/),
        });
        expect(turn.usage).toMatchObject({ prompt_tokens: 20, completion_tokens: 7,
          completion_tokens_details: { reasoning_tokens: 3 } });
        const { index: _index, ...thinkingBlock } = turn.thinking[0];

        const second = await sent(() => post("/v1/chat/completions", {
          model, stream, tools: [WEATHER_TOOL],
          messages: [
            ask,
            { role: "assistant", content: null, tool_calls: turn.calls, thinking_blocks: [thinkingBlock] },
            { role: "tool", tool_call_id: turn.calls[0].id, content: "a.txt b.txt" },
          ],
        }));
        expect(second.response.status, second.text).toBe(200);
        const input = second.sent[0].body.input;
        expect(input).toEqual([
          { type: "message", role: "user", content: "What files are there?" },
          { type: "reasoning", id: expect.stringMatching(/^rs_\d+$/), summary: [{ type: "summary_text", text: "Need the listing." }] },
          { type: "function_call", call_id: turn.calls[0].id, name: "list_files", arguments: "{}" },
          { type: "function_call_output", call_id: turn.calls[0].id, output: "a.txt b.txt" },
        ]);
        expect(second.sent[0].body.store).toBeUndefined();
        const answer = stream ? foldChat(sseData(second.text)).content : JSON.parse(second.text).choices[0].message.content;
        expect(answer).toBe("Two files.");
      });

      test(`${model}: Messages with stream=${stream} restores the reasoning on the next turn`, async (ctx) => {
        if (!app) return ctx.skip();
        const ask = { role: "user", content: "What files are there?" };
        const first = await sent(() => post("/v1/messages", {
          model, max_tokens: 256, messages: [ask], tools: [ANTHROPIC_TOOL], stream,
          stop_sequences: ["END"], top_k: 5, metadata: { user_id: "u-2" },
        }));
        expect(first.response.status, first.text).toBe(200);
        expectAuth(model, first.sent[0]);
        const body = first.sent[0].body;
        expect(body).toMatchObject({ max_output_tokens: 256, user: "u-2" });
        expect(body.store).toBeUndefined();
        expect(body.stop).toBeUndefined();
        expect(body.top_k).toBeUndefined();
        const turn = stream ? foldMessages(first.text) : (() => {
          const m = JSON.parse(first.text);
          return { content: m.content, stop: m.stop_reason };
        })();
        expect(turn.stop).toBe("tool_use");
        expect(turn.content).toEqual([
          { type: "thinking", thinking: "Need the listing.", signature: expect.stringMatching(/^aisix_enc_v1:/) },
          { type: "tool_use", id: expect.stringMatching(/^call_/), name: "list_files", input: {} },
        ]);
        const callId = turn.content[1].id;

        const second = await sent(() => post("/v1/messages", {
          model, max_tokens: 256, tools: [ANTHROPIC_TOOL], stream,
          messages: [
            ask,
            { role: "assistant", content: turn.content },
            { role: "user", content: [{ type: "tool_result", tool_use_id: callId, content: "a.txt b.txt" }] },
          ],
        }));
        expect(second.response.status, second.text).toBe(200);
        const input = second.sent[0].body.input;
        expect(input.map((item: any) => item.type)).toEqual(["message", "reasoning", "function_call", "function_call_output"]);
        expect(input[1]).toEqual({ type: "reasoning", id: expect.stringMatching(/^rs_/),
          summary: [{ type: "summary_text", text: "Need the listing." }] });
        expect(input[2]).toMatchObject({ call_id: callId, name: "list_files" });
        const answer = stream
          ? foldMessages(second.text).content.filter((b: any) => b.type === "text").map((b: any) => b.text).join("")
          : JSON.parse(second.text).content.filter((b: any) => b.type === "text").map((b: any) => b.text).join("");
        expect(answer).toBe("Two files.");
      });
    }
  }

  // The Responses API refuses a `user` longer than 64 characters, which
  // Chat Completions accepts and Claude Code's `metadata.user_id` exceeds.
  for (const path of ["/v1/chat/completions", "/v1/messages"]) {
    for (const stream of [false, true]) {
      test(`${path} with stream=${stream} hands an answer's phase back with its reasoning`, async (ctx) => {
        if (!app) return ctx.skip();
        const chat = path === "/v1/chat/completions";
        const turn = async (content: string, rewrite?: (text: string) => string) => {
          const ask = { role: "user", content };
          const first = await sent(() => post(path, {
            model: "oa-responses", messages: [ask], tools: [chat ? WEATHER_TOOL : ANTHROPIC_TOOL], stream, max_tokens: 64,
          }));
          expect(first.response.status, first.text).toBe(200);
          let state: any[];
          let assistant: any;
          if (chat) {
            const folded = stream ? foldChat(sseData(first.text)) : undefined;
            const message = folded
              ? { content: folded.content, tool_calls: folded.calls, thinking_blocks: folded.thinking }
              : JSON.parse(first.text).choices[0].message;
            state = message.thinking_blocks ?? [];
            const { content, tool_calls, thinking_blocks } = message;
            assistant = { role: "assistant", content, thinking_blocks, ...(tool_calls?.length ? { tool_calls } : {}) };
          } else {
            const blocks = stream ? foldMessages(first.text).content : JSON.parse(first.text).content;
            state = blocks.filter((b: any) => ["thinking", "redacted_thinking"].includes(b.type));
            assistant = { role: "assistant", content: blocks };
          }
          const blocks = chat ? [] : [...assistant.content];
          if (rewrite && chat) assistant.content = rewrite(assistant.content);
          if (rewrite && !chat) {
            assistant.content = blocks.map((b: any) => (b.type === "text" ? { ...b, text: rewrite(b.text) } : b));
          }
          const call = chat ? assistant.tool_calls?.[0] : assistant.content.find((b: any) => b.type === "tool_use");
          const answer = !call ? { role: "user", content: "Go on." }
            : chat ? { role: "tool", tool_call_id: call.id, content: "a.txt" }
            : { role: "user", content: [{ type: "tool_result", tool_use_id: call.id, content: "a.txt" }] };
          const second = await sent(() => post(path, {
            model: "oa-responses", messages: [ask, assistant, answer], tools: [chat ? WEATHER_TOOL : ANTHROPIC_TOOL],
            max_tokens: 64,
          }));
          expect(second.response.status, second.text).toBe(200);
          return { state, blocks, input: second.sent[0].body.input };
        };

        const kept = await turn("think aloud");
        expect(kept.state).toHaveLength(1);
        expect(kept.input.map((i: any) => i.type).slice(0, 4)).toEqual(["message", "reasoning", "message", "function_call"]);
        expect(kept.input[2]).toEqual({ type: "message", role: "assistant", content: "Hello there.", phase: "commentary" });

        // Each message of one answer gets its own phase, and a streamed
        // answer stays the last block a Messages client reads.
        for (const ask of ["think aloud and answer", "think aloud and answer around a call"]) {
          const both = await turn(ask);
          expect(both.input.slice(2, 4), ask).toEqual([
            { type: "message", role: "assistant", content: "Hello there.", phase: "commentary" },
            { type: "message", role: "assistant", content: "All done.", phase: "final_answer" },
          ]);
          if (!chat && stream) expect(both.blocks.at(-1).type, ask).toBe("text");
        }

        // Text rewritten since no longer divides where the messages did.
        const rewritten = await turn("think aloud and answer", (text) => text.replace("Hello there.", "Hi."));
        expect(rewritten.input.slice(2, -1)).toEqual([
          { type: "message", role: "assistant", content: "Hi.All done.", phase: "final_answer" },
        ]);

        // With no reasoning to carry, the phase alone adds no block.
        const bare = await turn("think aloud without reasoning");
        expect(bare.state).toEqual([]);
        expect(bare.input[1]).toEqual({ type: "message", role: "assistant", content: "Hello there." });
      });
    }
  }

  test("refuses tools and a response_format of the wrong shape naming the field", async (ctx) => {
    if (!app) return ctx.skip();
    const base = { model: "oa-responses", messages: [{ role: "user", content: "Say hello." }] };
    for (const [bad, named] of [
      [{ tools: { type: "function" } }, "tools must be an array"],
      [{ tools: ["list_files"] }, "tools[0] must be an object"],
      [{ tools: [WEATHER_TOOL, { type: "function" }] }, "tools[1].function is required"],
      [{ tools: [{ type: "function", function: { description: "x" } }] }, "tools[0].function.name is required"],
      [{ tools: [{ type: "function", function: { name: "f", parameters: "{}" } }] }, "tools[0].function.parameters must be an object"],
      [{ response_format: "json_object" }, "response_format must be an object"],
    ] as const) {
      const { response, text, sent: requests } = await sent(() => post("/v1/chat/completions", { ...base, ...bad }));
      expect(response.status, text).toBe(400);
      expect(JSON.parse(text).error.message).toContain(named);
      expect(requests).toEqual([]);
    }
    const nulls = await sent(() => post("/v1/chat/completions", { ...base, tools: null, response_format: null }));
    expect(nulls.response.status, nulls.text).toBe(200);
  });

  test("sends an output cap below the least the Responses API takes as that least", async (ctx) => {
    if (!app) return ctx.skip();
    for (const path of ["/v1/chat/completions", "/v1/messages"]) {
      for (const [asked, reached] of [[1, 16], [15, 16], [16, 16], [40, 40]]) {
        const { response, sent: [request] } = await sent(() => post(path, {
          model: "oa-responses", max_tokens: asked, messages: [{ role: "user", content: "hi" }],
        }));
        expect(response.status).toBe(200);
        expect(request.body.max_output_tokens).toBe(reached);
      }
    }
  });

  test("carries a past refusal, a cache breakpoint and long tool-call ids into the Responses input", async (ctx) => {
    if (!app) return ctx.skip();
    const longId = `functions.${"list_files_of_the_project_".repeat(4)}:0`;
    const { response, sent: [request] } = await sent(() => post("/v1/chat/completions", {
      model: "oa-responses",
      messages: [
        { role: "user", content: [{ type: "text", text: "a long prefix", prompt_cache_breakpoint: { mode: "explicit" } }] },
        { role: "assistant", content: null, refusal: "I cannot help with that." },
        { role: "user", content: "again" },
        { role: "assistant", content: [{ type: "refusal", refusal: "Still no." }] },
        { role: "user", content: "list the files" },
        { role: "assistant", content: null,
          tool_calls: [{ id: longId, type: "function", function: { name: "list_files", arguments: "{}" } }] },
        { role: "tool", tool_call_id: longId, content: "a.txt" },
      ],
      tools: [WEATHER_TOOL],
    }));
    expect(response.status).toBe(200);
    const input = request.body.input;
    expect(input[0].content).toEqual([
      { type: "input_text", text: "a long prefix", prompt_cache_breakpoint: { mode: "explicit" } },
    ]);
    expect(input[1]).toEqual({ type: "message", role: "assistant",
      content: [{ type: "refusal", refusal: "I cannot help with that." }] });
    expect(input[3].content).toEqual([{ type: "refusal", refusal: "Still no." }]);
    const [call, result] = input.slice(-2);
    expect(call.type).toBe("function_call");
    expect(call.call_id.length).toBeLessThanOrEqual(64);
    expect(result.call_id).toBe(call.call_id);
  });

  for (const stream of [false, true]) {
    test(`returns generated images and citations placed in the whole message with stream=${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      const res = await post("/v1/chat/completions", {
        model: "oa-responses", stream, messages: [{ role: "user", content: "cite a page" }],
      });
      expect(res.status).toBe(200);
      let content = "";
      const images: any[] = [];
      const annotations: any[] = [];
      const parts = stream
        ? sseData(await res.text()).flatMap((f) => (f.choices ?? []).map((c: any) => c.delta))
        : [((await res.json()) as any).choices[0].message];
      for (const part of parts) {
        content += part.content ?? "";
        images.push(...(part.images ?? []));
        annotations.push(...(part.annotations ?? []));
      }
      expect(images.map((i) => i.image_url.url)).toEqual(["data:image/webp;base64,UklGRg=="]);
      expect(annotations).toHaveLength(1);
      const { start_index, end_index, url } = annotations[0].url_citation;
      expect([...content].slice(start_index, end_index).join("")).toBe("example.com");
      expect(url).toBe("https://example.com");
    });
  }

  test("reports the reason an upstream error event nests", async (ctx) => {
    if (!app) return ctx.skip();
    for (const model of ["oa-responses", "az-responses"]) {
      const res = await post("/v1/chat/completions", {
        model, stream: true, messages: [{ role: "user", content: "error event" }],
      });
      expect(await res.text()).toContain("The engine is overloaded.");
    }
  });

  test("cuts a user identifier longer than the Responses API takes to its first 64 characters", async (ctx) => {
    if (!app) return ctx.skip();
    const long = `{"device_id":"${"d".repeat(64)}","session_id":"${"s".repeat(36)}"}`;
    const chat = await sent(() => post("/v1/chat/completions", {
      model: "oa-responses", user: long, messages: [{ role: "user", content: "Say hello." }],
    }));
    expect(chat.response.status, chat.text).toBe(200);
    expect(chat.sent[0].body.user).toBe(long.slice(0, 64));
    const messages = await sent(() => post("/v1/messages", {
      model: "az-responses", max_tokens: 64, metadata: { user_id: long },
      messages: [{ role: "user", content: "Say hello." }],
    }));
    expect(messages.response.status, messages.text).toBe(200);
    expect(messages.sent[0].body.user).toBe(long.slice(0, 64));
  });

  // A reasoning item without a summary has no readable text to sign, so its
  // state rides a `redacted_thinking` block. That block goes ahead of the
  // answer it preceded, as Claude orders a turn: a client that reads the
  // turn's last block as its answer (Claude Code's `-p`) otherwise prints
  // nothing.
  for (const model of Object.keys(MODELS) as ModelName[]) {
    for (const stream of [false, true]) {
      for (const tools of [false, true]) {
        test(`${model}: Messages with stream=${stream}, tools=${tools} puts unreadable reasoning ahead of the answer`, async (ctx) => {
          if (!app) return ctx.skip();
          const ask = { role: "user", content: "What files are there? (no summary)" };
          const first = await sent(() => post("/v1/messages", {
            model, max_tokens: 256, messages: [ask], stream, thinking: { type: "enabled", budget_tokens: 1024 },
            ...(tools ? { tools: [ANTHROPIC_TOOL] } : {}),
          }));
          expect(first.response.status, first.text).toBe(200);
          const turn = stream ? foldMessages(first.text) : (() => {
            const m = JSON.parse(first.text);
            return { content: m.content, stop: m.stop_reason };
          })();
          expect(turn.content).toEqual([
            { type: "redacted_thinking", data: expect.stringMatching(/^aisix_enc_v1:/) },
            tools
              ? { type: "tool_use", id: expect.stringMatching(/^call_/), name: "list_files", input: {} }
              : { type: "text", text: "Hello there." },
          ]);

          const second = await sent(() => post("/v1/messages", {
            model, max_tokens: 256, stream, ...(tools ? { tools: [ANTHROPIC_TOOL] } : {}),
            messages: [
              ask,
              { role: "assistant", content: turn.content },
              tools
                ? { role: "user", content: [{ type: "tool_result", tool_use_id: turn.content[1].id, content: "a.txt" }] }
                : { role: "user", content: "Thanks. (no summary)" },
            ],
          }));
          expect(second.response.status, second.text).toBe(200);
          const input = second.sent[0].body.input;
          expect(input.map((item: any) => item.type)).toEqual(
            ["message", "reasoning", tools ? "function_call" : "message", tools ? "function_call_output" : "message"],
          );
          expect(input[1]).toEqual({ type: "reasoning", id: expect.stringMatching(/^rs_/), summary: [] });
        });
      }
    }
  }

  for (const model of Object.keys(MODELS) as ModelName[]) {
    test(`${model}: the Gemini ingress reaches the Responses upstream`, async (ctx) => {
      if (!app) return ctx.skip();
      const { response, text, sent: [received] } = await sent(() =>
        fetch(`${app!.proxyUrl}/v1beta/models/${model}:generateContent`, {
          method: "POST",
          headers: { "content-type": "application/json", "x-goog-api-key": CALLER },
          body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: "Say hello." }] }] }),
        }));
      expect(response.status, text).toBe(200);
      expectAuth(model, received);
      expect(received.body.input).toEqual([
        { type: "message", role: "user", content: "Say hello." },
      ]);
      expect(JSON.parse(text)).toMatchObject({
        candidates: [{ content: { role: "model", parts: expect.arrayContaining([{ text: "Hello there." }]) } }],
      });
    });
  }

  test("sends reasoning only to the key that produced it", async (ctx) => {
    if (!app) return ctx.skip();
    const ask = { role: "user", content: "What files are there?" };
    const first = await sent(() => post("/v1/chat/completions", { model: "oa-responses", messages: [ask], tools: [WEATHER_TOOL] }));
    const message = JSON.parse(first.text).choices[0].message;
    const second = await sent(() => post("/v1/chat/completions", {
      model: "az-responses", tools: [WEATHER_TOOL],
      messages: [
        ask,
        { role: "assistant", content: null, tool_calls: message.tool_calls, thinking_blocks: message.thinking_blocks },
        { role: "tool", tool_call_id: message.tool_calls[0].id, content: "a.txt" },
      ],
    }));
    expect(second.response.status, second.text).toBe(200);
    expect(second.sent[0].path).toBe("/openai/v1/responses");
    expect(second.sent[0].body.input.map((item: any) => item.type)).toEqual(["message", "function_call", "function_call_output"]);
  });

  test("passes an upstream error through in each ingress's own envelope", async (ctx) => {
    if (!app) return ctx.skip();
    const ask = { role: "user", content: "rate limit me" };
    const chat = await post("/v1/chat/completions", { model: "oa-responses", messages: [ask] });
    expect(chat.status).toBe(429);
    expect(await chat.json()).toMatchObject({ error: { message: expect.stringContaining("Slow down.") } });
    const messages = await post("/v1/messages", { model: "az-responses", max_tokens: 32, messages: [ask] });
    expect(messages.status).toBe(429);
    expect(await messages.json()).toMatchObject({ type: "error", error: { message: expect.stringContaining("Slow down.") } });
  });

  test("ends a stream whose response failed with an error event", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await post("/v1/chat/completions", {
      model: "oa-responses", stream: true, messages: [{ role: "user", content: "fail mid-stream" }],
    });
    expect(response.status).toBe(200);
    const text = await response.text();
    expect(text).toContain("Hello there.");
    expect(text).toContain("event: error");
    expect(text).toContain("The model failed.");
    expect(text).not.toContain("data: [DONE]");
  });

  for (const path of ["/v1/chat/completions", "/v1/messages"]) {
    test(`reports a ${path} stream the upstream cut off as aborted`, async (ctx) => {
      if (!app) return ctx.skip();
      const response = await post(path, {
        model: "oa-responses", stream: true, max_tokens: 64, messages: [{ role: "user", content: "cut off mid-stream" }],
      });
      expect(response.status).toBe(200);
      const text = await response.text();
      expect(text).toContain("Hello there.");
      expect(text).toContain("event: error");
      expect(text).not.toContain("data: [DONE]");
      expect(text).not.toContain("event: message_stop");
    });
  }

  test("an allowed_tools choice without a legal mode or a tools list is refused naming the field", async (ctx) => {
    if (!app) return ctx.skip();
    for (const [allowed_tools, field] of [
      [{ tools: [WEATHER_TOOL] }, "tool_choice.allowed_tools.mode"],
      [{ mode: "any", tools: [WEATHER_TOOL] }, "tool_choice.allowed_tools.mode"],
      [{ mode: "auto" }, "tool_choice.allowed_tools.tools"],
    ] as const) {
      const refused = await sent(() => post("/v1/chat/completions", {
        model: "oa-responses",
        messages: [{ role: "user", content: "hi" }],
        tools: [WEATHER_TOOL],
        tool_choice: { type: "allowed_tools", allowed_tools },
      }));
      expect(refused.response.status, field).toBe(400);
      expect(JSON.parse(refused.text).error.message).toContain(field);
      expect(refused.sent).toEqual([]);
    }
  });

  test("keeps Chat Completions for a key that declares no APIs, and refuses a chat-off key without Responses", async (ctx) => {
    if (!app) return ctx.skip();
    const plain = await sent(() => post("/v1/chat/completions", { model: "oa-plain", messages: [{ role: "user", content: "hi" }] }));
    expect(plain.response.status).toBe(200);
    expect(plain.sent.map((r) => r.path)).toEqual(["/oa/v1/chat/completions"]);
    const none = await sent(() => post("/v1/chat/completions", { model: "oa-no-responses", messages: [{ role: "user", content: "hi" }] }));
    expect(none.response.status).toBe(503);
    expect(none.sent).toEqual([]);
  });
});
