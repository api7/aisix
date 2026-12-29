import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, SeedClient, metricDelta, scrapeMetrics, spawnApp, waitConfigPropagation, type SpawnedApp,
} from "../harness/index.js";

const CALLER = "chat-surfaces-caller";
const UPSTREAM_KEY = "chat-surfaces-upstream";
const UPSTREAM_MODEL = "ge-4-ca-c";
const GEMINI = `/v1/models/${UPSTREAM_MODEL}`;
const DEFAULT_CHAT = "/shared/v1/chat/completions";
const CUSTOM_CHAT = "/chat/v2/chat/completions";
const NATIVE_MESSAGES = "/native-messages/v1/messages";
const NATIVE_RESPONSES = "/native-responses/v1/responses";
const HEADROOM = "/headroom/v1/compress";
const CHAT = "/v1/chat/completions";
const MESSAGES = "/v1/messages";
const RESPONSES = "/v1/responses";
const ASK = { role: "user", content: "Say hello." };
const GEMINI_ANSWER = "Hello from Gemini.";
const CHAT_ANSWER = "Hello from Chat Completions.";
const GEMINI_USAGE = { promptTokenCount: 12, candidatesTokenCount: 5, totalTokenCount: 17 };
const OPENAI_USAGE = { prompt_tokens: 12, completion_tokens: 5, total_tokens: 17 };
const OPENAI_META = { id: "chatcmpl-1", model: UPSTREAM_MODEL, created: 1730000000 };

describe("the Provider Key Chat Completions surface", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  const seen: Array<{ url: string; auth?: string; geminiKey?: string | string[]; body: unknown }> = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    const server = createServer(async (req, res) => {
      const buffers: Buffer[] = [];
      for await (const buffer of req) buffers.push(buffer);
      const body = JSON.parse(Buffer.concat(buffers).toString("utf8"));
      const url = req.url ?? "";
      seen.push({ url, auth: req.headers.authorization, geminiKey: req.headers["x-goog-api-key"], body });
      const json = (status: number, value: object) => {
        res.writeHead(status, { "content-type": "application/json" });
        res.end(JSON.stringify(value));
      };
      const sse = (frames: object[], done = false) => {
        res.writeHead(200, { "content-type": "text/event-stream" });
        for (const frame of frames) res.write(`data: ${JSON.stringify(frame)}\n\n`);
        res.end(done ? "data: [DONE]\n\n" : "");
      };
      const prompt = body.contents?.[0]?.parts?.[0]?.text;
      const geminiText = { content: { role: "model", parts: [{ text: GEMINI_ANSWER }] }, index: 0 };
      const geminiStop = { finishReason: "STOP", index: 0 };
      switch (url) {
        case HEADROOM:
          if (prompt === "Compress this old context.") {
            const contents = structuredClone(body.contents);
            contents[0].parts[0].text = "Compressed context.";
            return json(200, { body: { contents }, wire_shape: "gemini", turn_id: "gemini-compression",
              obligations: [], tokens_before: 40, tokens_after: 18 });
          }
          return json(503, { error: { message: "Compression service unavailable." } });
        case GEMINI + ":generateContent":
          if (prompt === "trigger failover") {
            return json(503, { error: { code: 503, status: "UNAVAILABLE", message: "Try again." } });
          }
          if (prompt === "upstream quota exceeded") {
            return json(200, { error: { code: 429, status: "RESOURCE_EXHAUSTED", message: "Upstream quota exceeded." } });
          }
          if (prompt === "filtered prompt") {
            return json(200, { promptFeedback: { blockReason: "SAFETY" }, usageMetadata: { promptTokenCount: 12 } });
          }
          return json(200, { responseId: "gemini-1", candidates: [{ ...geminiText, ...geminiStop }],
            usageMetadata: GEMINI_USAGE });
        case GEMINI + ":streamGenerateContent?alt=sse":
          await new Promise((resolve) => setTimeout(resolve, 10));
          if (prompt === "truncate generation") {
            return sse([{ candidates: [geminiText] }, { usageMetadata: GEMINI_USAGE }]);
          }
          return sse([
            {},
            { responseId: "gemini-1", candidates: [geminiText] },
            { candidates: [geminiStop], usageMetadata: GEMINI_USAGE },
          ]);
        case DEFAULT_CHAT:
        case CUSTOM_CHAT:
          return body.stream
            ? sse([
                { ...OPENAI_META, object: "chat.completion.chunk", choices: [{ index: 0,
                  delta: { role: "assistant", content: CHAT_ANSWER }, finish_reason: null }] },
                { ...OPENAI_META, object: "chat.completion.chunk", choices: [{ index: 0,
                  delta: {}, finish_reason: "stop" }] },
              ], true)
            : json(200, { ...OPENAI_META, object: "chat.completion", choices: [{ index: 0,
                message: { role: "assistant", content: CHAT_ANSWER }, finish_reason: "stop" }],
              usage: OPENAI_USAGE });
        case "/shared/v1/embeddings":
          return json(200, { object: "list", model: UPSTREAM_MODEL,
            data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
            usage: { prompt_tokens: 2, total_tokens: 2 } });
        case NATIVE_MESSAGES:
          return json(200, { id: "msg_native", type: "message", role: "assistant", model: UPSTREAM_MODEL,
            content: [{ type: "text", text: "Native Messages." }], stop_reason: "end_turn",
            usage: { input_tokens: 5, output_tokens: 2 } });
        case NATIVE_RESPONSES:
          return json(200, { id: "resp_native", object: "response", created_at: 1730000000, status: "completed",
            model: UPSTREAM_MODEL, output: [{ id: "msg_native", type: "message", role: "assistant", status: "completed",
              content: [{ type: "output_text", text: "Native Responses.", annotations: [] }] }],
            usage: { input_tokens: 5, output_tokens: 2, total_tokens: 7 } });
        default:
          return json(404, { error: { message: "Unknown upstream path." } });
      }
    });
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    upstream = server;
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const gemini = { base: `${origin}/v1` };
    const disabled = { enabled: false, base: `${origin}/unused/v1` };
    const addModel = async (name: string, apis?: object, provider = "byo", adapter = "openai") => {
      const key = await seed.createProviderKey({
        display_name: name, provider, adapter, api_key: UPSTREAM_KEY, api_base: `${origin}/shared/v1`, apis,
      });
      return seed.createModel({
        display_name: name, provider, model_name: UPSTREAM_MODEL, provider_key_id: key.id,
        cooldown: { enabled: false },
      });
    };
    await addModel("legacy");
    await addModel("gemini-declared", { gemini });
    await addModel("empty-chat-base", { chat_completions: { base: "" }, gemini });
    await addModel("default-enabled-chat-base", { chat_completions: { base: `${origin}/chat/v2` } });
    await addModel("custom-chat-base", { chat_completions: { enabled: true, base: `${origin}/chat/v2` }, gemini }, "openai");
    await addModel("specialized-chat-base", { chat_completions: { base: `${origin}/chat/v2` } }, "openai", "vertex");
    await addModel("gemini-only", { chat_completions: disabled, gemini });
    await addModel("no-chat", { chat_completions: disabled });
    await addModel("all-native-except-chat", {
      chat_completions: disabled, messages: { base: `${origin}/native-messages` },
      responses: { base: `${origin}/native-responses/v1` },
    }, "deepseek");
    await seed.createModel({
      display_name: "chat-group",
      routing: { strategy: "failover", targets: [{ model: "gemini-only" }, { model: "custom-chat-base" }],
        retries: 0, max_fallbacks: 1 },
    });

    await seed.createModel({
      display_name: "compatible-only",
      routing: { strategy: "failover", max_fallbacks: 0,
        targets: [{ model: "no-chat" }, { model: "all-native-except-chat" }, { model: "gemini-only" }] },
    });
    for (const [name, fail_open] of [["closed", false], ["open", true]] as const) {
      const model = await addModel(`headroom-${name}`, { chat_completions: disabled, gemini });
      const rule = await seed.createGuardrail({
        name: `headroom-${name}`, kind: "headroom", enabled: true, hook_point: "input",
        api_base: `${origin}/headroom`, fail_open, timeout_ms: 2000,
      }, { attach: false });
      await seed.attachGuardrailToModel(rule.id, model.id);
    }

    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: [
        "legacy", "gemini-declared", "empty-chat-base", "default-enabled-chat-base", "custom-chat-base",
        "gemini-only", "no-chat", "all-native-except-chat", "chat-group",
        "compatible-only", "headroom-closed", "headroom-open", "specialized-chat-base",
      ],
    });
    const client = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await client.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    if (upstream) await new Promise<void>((resolve) => upstream!.close(() => resolve()));
  });

  function post(path: string, body: object) {
    return fetch(app!.proxyUrl + path, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  const userParts = [{ role: "user", parts: [{ text: ASK.content }] }];

  test("translates OpenAI Chat into native generation using the configured upstream model", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const safetySettings = [{ category: "HARM_CATEGORY_HARASSMENT", threshold: "BLOCK_NONE" }];
    // `labels` is Vertex AI's alone.
    const response = await post(CHAT, { model: "gemini-only", max_completion_tokens: 25, temperature: 0.4,
      messages: [{ role: "system", content: "Be brief." }, ASK], safetySettings, labels: { team: "a" } });
    expect(response.status).toBe(200);
    expect(await response.json()).toMatchObject({
      id: "gemini-1", object: "chat.completion", model: "gemini-only", usage: OPENAI_USAGE,
      choices: [{ index: 0, message: { role: "assistant", content: GEMINI_ANSWER }, finish_reason: "stop" }],
    });
    expect(seen.slice(offset)).toEqual([{
      url: GEMINI + ":generateContent", auth: undefined, geminiKey: UPSTREAM_KEY,
      body: { contents: userParts, systemInstruction: { role: "user", parts: [{ text: "Be brief." }] },
        generationConfig: { maxOutputTokens: 25, temperature: 0.4 }, safetySettings },
    }]);
  });

  test("renders a Gemini SSE stream as OpenAI role, text, finish and usage frames", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(CHAT, { model: "gemini-only", messages: [ASK], stream: true,
      stream_options: { include_usage: true } });
    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toContain("text/event-stream");
    const events = (await response.text()).split("\n").filter((line) => line.startsWith("data: "));
    expect(events.pop()).toBe("data: [DONE]");
    const frames = events.map((line) => JSON.parse(line.slice(6)));
    expect(frames[0]).toMatchObject({ object: "chat.completion.chunk", model: "gemini-only",
      choices: [{ index: 0, delta: { role: "assistant" } }] });
    expect(frames.flatMap((frame) => frame.choices.map((choice: { delta: { content?: string } }) => choice.delta.content)).join(""))
      .toBe(GEMINI_ANSWER);
    expect(frames.at(-2)).toMatchObject({ choices: [{ index: 0, finish_reason: "stop" }] });
    expect(frames.at(-1)).toMatchObject({ choices: [], usage: OPENAI_USAGE });
    expect(seen.slice(offset)).toEqual([{
      url: GEMINI + ":streamGenerateContent?alt=sse", auth: undefined, geminiKey: UPSTREAM_KEY,
      body: { contents: userParts },
    }]);
  });

  for (const [model, url] of [
    ["legacy", DEFAULT_CHAT], ["gemini-declared", DEFAULT_CHAT], ["empty-chat-base", DEFAULT_CHAT],
    ["default-enabled-chat-base", CUSTOM_CHAT], ["custom-chat-base", CUSTOM_CHAT],
    ["specialized-chat-base", CUSTOM_CHAT],
  ]) {
    test(`dispatches ${model} to ${url}`, async (ctx) => {
      if (!app) return ctx.skip();
      const offset = seen.length;
      const response = await post(CHAT, { model, messages: [ASK] });
      expect(response.status).toBe(200);
      expect(await response.json()).toMatchObject({ choices: [{ message: { content: CHAT_ANSWER } }] });
      expect(seen.slice(offset)).toMatchObject([{
        url, auth: `Bearer ${UPSTREAM_KEY}`, geminiKey: undefined, body: { model: UPSTREAM_MODEL, messages: [ASK] },
      }]);
    });
  }

  test("applies the Chat base to streaming Chat and leaves embeddings on the shared base", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const chat = await post(CHAT, { model: "custom-chat-base", messages: [ASK], stream: true });
    expect(chat.status).toBe(200);
    expect(await chat.text()).toContain(CHAT_ANSWER);
    const embedding = await post("/v1/embeddings", { model: "custom-chat-base", input: "hello" });
    expect(embedding.status).toBe(200);
    expect(await embedding.json()).toMatchObject({ data: [{ embedding: [0.1, 0.2] }] });
    expect(seen.slice(offset).map(({ url }) => url)).toEqual([CUSTOM_CHAT, "/shared/v1/embeddings"]);
  });

  for (const [path, params, expected] of [
    [MESSAGES, { messages: [ASK], max_tokens: 32 }, { content: [{ type: "text", text: GEMINI_ANSWER }] }],
    [RESPONSES, { input: ASK.content }, { output: [{ type: "message", content: [{ type: "output_text", text: GEMINI_ANSWER }] }] }],
  ] as const) {
    test(`bridges ${path} to Gemini when its native surface is absent`, async (ctx) => {
      if (!app) return ctx.skip();
      const offset = seen.length;
      const response = await post(path, { model: "gemini-only", ...params });
      expect(response.status).toBe(200);
      expect(await response.json()).toMatchObject(expected);
      expect(seen.slice(offset)).toMatchObject([{
        url: GEMINI + ":generateContent", auth: undefined, geminiKey: UPSTREAM_KEY,
        body: { contents: userParts },
      }]);
    });

    test(`streams ${path} from Gemini when its native surface is absent`, async (ctx) => {
      if (!app) return ctx.skip();
      const offset = seen.length;
      const response = await post(path, { model: "gemini-only", ...params, stream: true });
      expect(response.status).toBe(200);
      expect(response.headers.get("content-type")).toContain("text/event-stream");
      const stream = await response.text();
      expect(stream).toContain(GEMINI_ANSWER);
      expect(stream).toContain(path === MESSAGES ? "event: message_stop" : "event: response.completed");
      expect(seen.slice(offset)).toMatchObject([{
        url: GEMINI + ":streamGenerateContent?alt=sse", auth: undefined, geminiKey: UPSTREAM_KEY,
        body: { contents: userParts },
      }]);
    });
  }

  test("honors native Messages and Responses declarations with Chat disabled", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const messages = await post(MESSAGES, { model: "all-native-except-chat", messages: [ASK], max_tokens: 32 });
    expect(messages.status).toBe(200);
    expect(await messages.json()).toMatchObject({ content: [{ type: "text", text: "Native Messages." }] });
    const responses = await post(RESPONSES, { model: "all-native-except-chat", input: ASK.content });
    expect(responses.status).toBe(200);
    expect(await responses.json()).toMatchObject({ output: [{ content: [{ text: "Native Responses." }] }] });
    expect(seen.slice(offset).map(({ url }) => url)).toEqual([NATIVE_MESSAGES, NATIVE_RESPONSES]);
  });

  test("returns an unavailable provider response when Chat is disabled and Gemini is absent", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(CHAT, { model: "no-chat", messages: [ASK] });
    expect(response.status).toBe(503);
    expect(seen.slice(offset)).toEqual([]);
  });

  test("chooses the configured surface anew after the first group target fails", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(CHAT, { model: "chat-group", messages: [{ role: "user", content: "trigger failover" }] });
    expect(response.status).toBe(200);
    expect(await response.json()).toMatchObject({ choices: [{ message: { content: CHAT_ANSWER } }] });
    expect(seen.slice(offset)).toMatchObject([
      { url: GEMINI + ":generateContent", geminiKey: UPSTREAM_KEY, auth: undefined },
      { url: CUSTOM_CHAT, auth: `Bearer ${UPSTREAM_KEY}`, geminiKey: undefined },
    ]);
  });
  for (const [path, content, expectedUrl] of [
    // Chat disabled, Responses declared: chat goes to its Responses API.
    [CHAT, { messages: [ASK] }, NATIVE_RESPONSES],
    [MESSAGES, { messages: [ASK], max_tokens: 32 }, NATIVE_MESSAGES],
    [RESPONSES, { input: ASK.content }, NATIVE_RESPONSES],
  ] as const) {
    test(`keeps eligible ${path} targets in a group with zero fallbacks`, async (ctx) => {
      if (!app) return ctx.skip();
      const offset = seen.length;
      const response = await post(path, { model: "compatible-only", ...content });
      expect(response.status).toBe(200);
      await response.text();
      expect(seen.slice(offset).map(({ url }) => url)).toEqual([expectedUrl]);
    });
  }

  test("sends additional tools as ordinary tools to a target whose Chat fallback is its Responses API", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(RESPONSES, { model: "compatible-only", store: false, reasoning: { summary: "detailed" }, input: [
      { type: "additional_tools", role: "developer", tools: [
        { type: "function", name: "get_weather", parameters: { type: "object", properties: {} } },
      ] },
      { type: "message", role: "user", content: [{ type: "input_text", text: ASK.content }] },
    ] });
    expect(response.status).toBe(200);
    expect(await response.json()).toMatchObject({ output: [{ content: [{ text: "Native Responses." }] }] });
    const sent = seen.slice(offset);
    expect(sent.map(({ url }) => url)).toEqual([NATIVE_RESPONSES]);
    expect(sent[0].body).toMatchObject({
      input: [{ type: "message", role: "user", content: ASK.content }],
      tools: [{ type: "function", name: "get_weather", parameters: { type: "object", properties: {} } }],
      store: false,
      reasoning: { summary: "detailed" },
    });
  });

  test("keeps a Responses caller's store off a Chat Completions upstream", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(RESPONSES, { model: "legacy", store: false, input: [
      { type: "additional_tools", role: "developer", tools: [
        { type: "function", name: "get_weather", parameters: { type: "object", properties: {} } },
      ] },
      { type: "message", role: "user", content: [{ type: "input_text", text: ASK.content }] },
    ] });
    expect(response.status).toBe(200);
    const sent = seen.slice(offset);
    expect(sent.map(({ url }) => url)).toEqual([DEFAULT_CHAT]);
    expect(sent[0].body).not.toHaveProperty("store");
  });

  for (const stream of [false, true]) {
    test(`enforces a fail-closed compression policy for Gemini Chat with stream=${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      const offset = seen.length;
      const response = await post(CHAT, { model: "headroom-closed", stream,
        messages: [{ role: "user", content: "Old conversation." }, { role: "assistant", content: "OK." }, ASK] });
      expect(response.status).toBe(502);
      expect(await response.json()).toMatchObject({ error: { type: "headroom_error" } });
      // Only compressible history reaches Headroom; protected rows are stubs.
      expect(seen.slice(offset)).toMatchObject([{
        url: HEADROOM, body: { model: UPSTREAM_MODEL, contents: [
          { role: "user", parts: [{ text: "Old conversation." }] },
          { role: "model", parts: [{ text: "." }] },
          { role: "user", parts: [{ text: "." }] },
        ] },
      }]);
    });
  }

  test("allows Gemini Chat through a fail-open compression policy", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(CHAT, { model: "headroom-open",
      messages: [{ role: "user", content: "Old conversation." }, { role: "assistant", content: "OK." }, ASK] });
    expect(response.status).toBe(200);
    expect(await response.json()).toMatchObject({ choices: [{ message: { content: GEMINI_ANSWER } }] });
    expect(seen.slice(offset).map(({ url }) => url)).toEqual([HEADROOM, GEMINI + ":generateContent"]);
  });

  test("passes compressed Gemini history to the selected generation endpoint", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(CHAT, { model: "headroom-open",
      messages: [{ role: "user", content: "Compress this old context." }, { role: "assistant", content: "OK." }, ASK] });
    expect(response.status).toBe(200);
    expect(await response.json()).toMatchObject({ choices: [{ message: { content: GEMINI_ANSWER } }] });
    expect(seen.slice(offset)).toMatchObject([{
      url: HEADROOM, body: { model: UPSTREAM_MODEL },
    }, {
      url: GEMINI + ":generateContent", body: { contents: [
        { role: "user", parts: [{ text: "Compressed context." }] },
        { role: "model", parts: [{ text: "OK." }] },
        ...userParts,
      ] },
    }]);
  });

  test("rejects a request for audio output before Gemini dispatch", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(CHAT, { model: "gemini-only", messages: [ASK], modalities: ["text", "audio"],
      audio: { format: "wav", voice: "alloy" } });
    expect(response.status).toBe(501);
    expect(await response.json()).toMatchObject({ error: { type: "not_implemented" } });
    expect(seen.slice(offset)).toEqual([]);
  });

  for (const [path, inbound, params] of [
    [CHAT, "openai", { messages: [ASK] }],
    [MESSAGES, "anthropic", { messages: [ASK], max_tokens: 32 }],
    [RESPONSES, "openai", { input: ASK.content }],
  ] as const) {
    test(`labels ${path} requests, first-token latency and tokens with the dispatched protocol`, async (ctx) => {
      if (!app) return ctx.skip();
      const labels = { endpoint: path, model: "gemini-only", inbound_protocol: inbound };
      const actual = { ...labels, upstream_protocol: "gemini" };
      const before = await scrapeMetrics(app.metricsUrl);
      const response = await post(path, { model: "gemini-only", ...params, stream: true });
      expect(response.status).toBe(200);
      expect(await response.text()).toContain(GEMINI_ANSWER);
      let after = before;
      await waitConfigPropagation(async () => {
        after = await scrapeMetrics(app!.metricsUrl);
        return metricDelta(before, after, "aisix_llm_requests_total", labels) === 1;
      });
      expect(metricDelta(before, after, "aisix_llm_requests_total", actual)).toBe(1);
      expect(metricDelta(before, after, "aisix_llm_time_to_first_token_seconds_count",
        { ...actual, side: "upstream" })).toBe(1);
      expect(metricDelta(before, after, "aisix_llm_input_tokens_total", actual)).toBe(GEMINI_USAGE.promptTokenCount);
      expect(metricDelta(before, after, "aisix_llm_output_tokens_total", actual)).toBe(GEMINI_USAGE.candidatesTokenCount);
      expect(metricDelta(before, after, "aisix_llm_requests_total", { ...labels, upstream_protocol: "openai" })).toBe(0);
    });
  }

  test("surfaces a Gemini error envelope inside HTTP 200 and preserves prompt filtering", async (ctx) => {
    if (!app) return ctx.skip();
    const request = (content: string) => post(CHAT, { model: "gemini-only", messages: [{ role: "user", content }] });
    const quota = await request("upstream quota exceeded");
    expect(quota.status).toBe(429);
    expect(await quota.json()).toMatchObject({ error: { message: "Upstream quota exceeded." } });

    const filtered = await request("filtered prompt");
    expect(filtered.status).toBe(200);
    expect(await filtered.json()).toMatchObject({ choices: [{ finish_reason: "content_filter" }] });
  });

  test("reports a Gemini stream whose last choice never finished as aborted", async (ctx) => {
    if (!app) return ctx.skip();
    const response = await post(CHAT, { model: "gemini-only", stream: true,
      messages: [{ role: "user", content: "truncate generation" }], stream_options: { include_usage: true } });
    expect(response.status).toBe(200);
    const body = await response.text();
    expect(body).toContain(GEMINI_ANSWER);
    expect(body).toContain("event: error");
    expect(body).toContain('"type":"stream_aborted"');
    expect(body).not.toContain("data: [DONE]");
  });

  test("requests JSON output when the response format descriptor omits its schema", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(CHAT, { model: "gemini-only", messages: [ASK],
      response_format: { type: "json_schema", json_schema: { name: "answer" } } });
    expect(response.status).toBe(200);
    expect(seen.slice(offset)).toMatchObject([{
      url: GEMINI + ":generateContent", body: { generationConfig: { responseMimeType: "application/json" } },
    }]);
  });

  test("sends the structured-output schema verbatim for a deployment with an arbitrary upstream name", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const schema = { type: "object", properties: {
      optional_text: { type: ["string", "null"] }, value: { type: ["string", "integer"] },
      nullable_value: { type: ["string", "null", "integer"] }, nothing: { type: "null" },
    } };
    const response = await post(CHAT, { model: "gemini-only", messages: [ASK], response_format: { type: "json_schema",
      json_schema: { name: "answer", schema } } });
    expect(response.status).toBe(200);
    const sent = seen.slice(offset);
    expect(sent).toMatchObject([{
      url: GEMINI + ":generateContent",
      body: { generationConfig: { responseMimeType: "application/json", responseJsonSchema: schema } },
    }]);
    expect((sent[0] as any).body.generationConfig.responseJsonSchema).toEqual(schema);
    expect((sent[0] as any).body.generationConfig.responseSchema).toBeUndefined();
  });

  test("keeps optional tool calls restricted to the allowed function subset", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const response = await post(CHAT, { model: "gemini-only", messages: [ASK],
      tools: [{ type: "function", function: { name: "weather" } },
        { type: "function", function: { name: "calendar" } }],
      tool_choice: { type: "allowed_tools", allowed_tools: { mode: "auto", tools: [
        { type: "function", function: { name: "weather" } },
      ] } },
    });
    expect(response.status).toBe(200);
    expect(seen.slice(offset)).toEqual([{
      url: GEMINI + ":generateContent", auth: undefined, geminiKey: UPSTREAM_KEY,
      body: { contents: userParts, tools: [{ functionDeclarations: [{ name: "weather" }] }] },
    }]);
  });

  test("drops a custom entry from an optional allowed tool subset", async (ctx) => {
    if (!app) return ctx.skip();
    const offset = seen.length;
    const grammar = { type: "custom", custom: { name: "grammar" } };
    const response = await post(CHAT, { model: "gemini-only", messages: [ASK],
      tools: [{ type: "function", function: { name: "weather" } },
        { type: "function", function: { name: "calendar" } }, grammar],
      tool_choice: { type: "allowed_tools", allowed_tools: { mode: "auto", tools: [
        { type: "function", function: { name: "weather" } }, grammar,
      ] } },
    });
    expect(response.status).toBe(200);
    expect(seen.slice(offset)).toEqual([{
      url: GEMINI + ":generateContent", auth: undefined, geminiKey: UPSTREAM_KEY,
      body: { contents: userParts, tools: [{ functionDeclarations: [{ name: "weather" }] }] },
    }]);
  });

  test("applies a forced allowed tool subset by the same rules as an optional one", async (ctx) => {
    if (!app) return ctx.skip();
    const grammar = { type: "custom", custom: { name: "grammar" } };
    const tools = [{ type: "function", function: { name: "weather" } }, grammar];
    const required = (subset: object[]) => post(CHAT, { model: "gemini-only", messages: [ASK], tools,
      tool_choice: { type: "allowed_tools", allowed_tools: { mode: "required", tools: subset } } });

    let offset = seen.length;
    expect((await required([grammar])).status).toBe(200);
    expect(seen.slice(offset)).toEqual([{
      url: GEMINI + ":generateContent", auth: undefined, geminiKey: UPSTREAM_KEY, body: { contents: userParts },
    }]);

    const subset = (mode: string, allowed: object) => post(CHAT, { model: "gemini-only", messages: [ASK], tools,
      tool_choice: { type: "allowed_tools", allowed_tools: { mode, ...allowed } } });
    for (const mode of ["auto", "required"]) {
      for (const malformed of [{ type: "web_search" }, { type: "function", function: {} }]) {
        offset = seen.length;
        const response = await subset(mode, { tools: [{ type: "function", function: { name: "weather" } }, malformed] });
        expect(response.status, `${mode} ${JSON.stringify(malformed)}`).toBe(400);
        expect(seen.slice(offset)).toEqual([]);
      }
      offset = seen.length;
      expect((await subset(mode, {})).status, `${mode} without tools`).toBe(400);
      expect(seen.slice(offset)).toEqual([]);

      offset = seen.length;
      expect((await subset(mode, { tools: [] })).status, `${mode} empty`).toBe(200);
      expect(seen.slice(offset)).toEqual([{
        url: GEMINI + ":generateContent", auth: undefined, geminiKey: UPSTREAM_KEY, body: { contents: userParts },
      }]);
    }
  });
});
