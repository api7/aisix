import { createHash } from "node:crypto";
import { createServer, type Server, type ServerResponse } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";
import { MASKS, startMaskServices, type MaskServices } from "../harness/mask-services.js";

// E2E: `/v1/responses`, `/v1/messages` and `/v1/chat/completions` streams whose events carry
// what a plain text answer does not: an event of over 1 MiB, reasoning with
// no usage reported, one text repeated by several events, citations, an empty
// finish reason on every chunk, and an answer longer than a held response may
// be. Each upstream below is one alias's scripted reply.

const KEY = "sk-responses-stream-events-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const CREDENTIAL_REF = "mock";
const LOGSTORE = "responses-stream-events";
const EMAIL = "jane.doe@example.com";
const EMAIL_MASK = "[EMAIL_REDACTED]";

type Json = Record<string, any>;
type Reply = { frames: string[] } | { json: Json };

const named = (type: string, body: Json) => `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;
const data = (body: Json) => `data: ${JSON.stringify(body)}\n\n`;

const at = { item_id: "msg_1", output_index: 1, content_index: 0 };
const message = (text: string) => ({
  id: "msg_1", type: "message", role: "assistant", status: "completed",
  content: [{ type: "output_text", text, annotations: [] }],
});
const response = (status: string, output: Json[], extra: Json = {}) => ({
  id: "resp_1", object: "response", created_at: 1, status, model: "gpt-4o-mini", output, ...extra,
});
const USAGE = { usage: { input_tokens: 5, output_tokens: 777, total_tokens: 782 } };

/** A native answer whose text every aggregate event repeats. */
const nativeAnswer = (text: string, before: string[], extra: Json) => [
  named("response.created", { response: response("in_progress", []) }),
  ...before,
  named("response.output_item.added", { output_index: 1, item: { ...message(""), status: "in_progress", content: [] } }),
  named("response.output_text.delta", { ...at, delta: text.slice(0, 9) }),
  named("response.output_text.delta", { ...at, delta: text.slice(9) }),
  named("response.output_text.done", { ...at, text }),
  named("response.content_part.done", { ...at, part: message(text).content[0] }),
  named("response.output_item.done", { output_index: 1, item: message(text) }),
  named("response.completed", { response: response("completed", [message(text)], extra) }),
];

const REASONING = "Weighing the staffing numbers against the travel budget for each quarter in turn. ".repeat(20);
const reasoningEvents = [
  named("response.reasoning_summary_text.delta", { item_id: "rs_1", output_index: 0, summary_index: 0, delta: REASONING }),
];
const image = { id: "ig_1", type: "image_generation_call", status: "completed", result: "iVBO".repeat(400_000) };
const PICTURE = "Here is the picture.";

/** A Messages answer whose web search result is one event of over 1 MiB. */
const searchedMessage = [
  named("message_start", {
    message: { id: "msg_1", type: "message", role: "assistant", model: "m", content: [], stop_reason: null, usage: { input_tokens: 5, output_tokens: 1 } },
  }),
  named("content_block_start", {
    index: 0,
    content_block: {
      type: "web_search_tool_result", tool_use_id: "srvtoolu_1",
      content: [{ type: "web_search_result", url: "https://a.example", title: "A", encrypted_content: "iVBO".repeat(400_000) }],
    },
  }),
  named("content_block_stop", { index: 0 }),
  named("content_block_start", { index: 1, content_block: { type: "text", text: "" } }),
  named("content_block_delta", { index: 1, delta: { type: "text_delta", text: "Found it." } }),
  named("content_block_stop", { index: 1 }),
  named("message_delta", { delta: { stop_reason: "end_turn" }, usage: { output_tokens: 777 } }),
  named("message_stop", {}),
];

const chunk = (delta: Json, finish_reason: string | null = null, extra: Json = {}) =>
  data({ id: "chatcmpl-1", object: "chat.completion.chunk", created: 1, model: "m", choices: [{ index: 0, delta, finish_reason }], ...extra });
const CHAT_USAGE = { usage: { prompt_tokens: 5, completion_tokens: 20, total_tokens: 25 } };

const FIRST = "Paris is the capital.";
const SECOND = "Lyon is second.";
const cite = (start_index: number, end_index: number, url: string) => ({
  type: "url_citation", url_citation: { start_index, end_index, url, title: url },
});
const CITATIONS = [
  cite(0, 5, "https://a.example"),
  cite(FIRST.length, FIRST.length + 4, "https://b.example"),
];

const REPLIES: Record<string, Reply> = {
  "large-event": {
    frames: nativeAnswer(PICTURE, [named("response.output_item.done", { output_index: 0, item: image })], {
      ...USAGE, output: [image, message(PICTURE)],
    }),
  },
  "large-message-event": { frames: searchedMessage },
  "reasoning-no-usage": { frames: nativeAnswer("Hire two people.", reasoningEvents, {}) },
  "answer-no-usage": { frames: nativeAnswer("Hire two people.", [], {}) },
  repeated: { frames: nativeAnswer(`Write to ${EMAIL} today.`, [], USAGE) },
  "cited-stream": {
    frames: [
      chunk({ role: "assistant", content: FIRST }),
      chunk({ reasoning_content: "And the next one?" }),
      chunk({ content: SECOND, annotations: CITATIONS }),
      chunk({}, "stop", CHAT_USAGE),
      "data: [DONE]\n\n",
    ],
  },
  "cited-after-refusal": {
    frames: [
      chunk({ role: "assistant", refusal: "Not that one." }),
      chunk({ content: FIRST, annotations: [CITATIONS[0]] }),
      chunk({}, "stop", CHAT_USAGE),
      "data: [DONE]\n\n",
    ],
  },
  "cited-json": {
    json: {
      id: "chatcmpl-1", object: "chat.completion", created: 1, model: "m",
      choices: [{ index: 0, message: { role: "assistant", content: FIRST, annotations: [CITATIONS[0]] }, finish_reason: "stop" }],
      ...CHAT_USAGE,
    },
  },
  "empty-finish": {
    frames: [
      chunk({ role: "assistant", content: "" }, ""),
      chunk({ content: "one " }, ""),
      chunk({ content: "two " }, ""),
      chunk({ content: "three" }, ""),
      chunk({ content: "" }, "length", CHAT_USAGE),
      "data: [DONE]\n\n",
    ],
  },
  // Over the cap at once, then open until the test has read its answer.
  overflow: { frames: [chunk({ role: "assistant", content: "" }), ...Array.from({ length: 40 }, () => chunk({ content: "x".repeat(100) }))] },
};

const events = (raw: string): Json[] =>
  raw
    .split("\n\n")
    .map((f) => f.split("\n").find((l) => l.startsWith("data: "))?.slice(6))
    .filter((p): p is string => !!p && p !== "[DONE]")
    .map((p) => JSON.parse(p) as Json);

describe("events of a Responses or Chat stream beyond plain text", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let sls: MockSls | undefined;
  let services: MaskServices | undefined;
  let etcdReachable = false;
  const open: ServerResponse[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      let raw = "";
      req.on("data", (c: Buffer) => (raw += c.toString()));
      req.on("end", () => {
        const { model } = JSON.parse(raw) as { model: string };
        const reply = REPLIES[model]!;
        if ("json" in reply) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify(reply.json));
          return;
        }
        res.writeHead(200, { "content-type": "text/event-stream" });
        for (const f of reply.frames) res.write(f);
        if (model === "overflow") open.push(res);
        else res.end();
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const api_base = `http://127.0.0.1:${(upstream.address() as { port: number }).port}/v1`;
    sls = await startMockSls();
    services = await startMaskServices();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-responses-stream-events", enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "aisix-e2e-obs", logstore: LOGSTORE, credential_ref: CREDENTIAL_REF, content_mode: "metadata_only",
    });
    const native = await seed.createProviderKey({ display_name: "stream-events-native", api_key: "sk-mock", api_base });
    const chatOnly = await seed.createProviderKey({ display_name: "stream-events-chat", api_key: "sk-mock", api_base, apis: {} });

    const claude = await seed.createProviderKey({
      display_name: "stream-events-claude", provider: "anthropic", adapter: "anthropic", api_key: "sk-mock",
      api_base: api_base.replace(/\/v1$/, ""),
    });

    const row = { enabled: true, hook_point: "output" };
    const pii = { ...row, kind: "pii", detectors: [{ type: "email", action: "mask" }] };
    const window = await seed.createGuardrail(
      { name: "events-window", ...pii, window_size: 24, window_overlap_size: 4 }, { attach: false });
    const capped = await seed.createGuardrail(
      { name: "events-capped", ...pii, stream_processing_mode: "buffer_full", max_buffer_bytes: 1_000, on_buffer_exceeded: "fail_closed" },
      { attach: false });
    const remote = await seed.createGuardrail(
      { name: "events-remote", ...row, ...services.row("lakera"), stream_processing_mode: "buffer_full" }, { attach: false });

    const models: [string, string, { id: string }, string?][] = [
      ["large-event", "large-event", native, window.id],
      ["large-event-unguarded", "large-event", native],
      ["reasoning-no-usage", "reasoning-no-usage", native],
      ["answer-no-usage", "answer-no-usage", native],
      ["repeated", "repeated", native, remote.id],
      ["cited-stream", "cited-stream", chatOnly],
      ["cited-after-refusal", "cited-after-refusal", chatOnly],
      ["cited-json", "cited-json", chatOnly],
      ["empty-finish", "empty-finish", chatOnly],
      ["overflow", "overflow", chatOnly, capped.id],
    ];
    for (const [display_name, model_name, key, guard] of models) {
      const model = await seed.createModel({ display_name, provider: "openai", model_name, provider_key_id: key.id });
      if (guard) await seed.attachGuardrailToModel(guard, model.id);
    }
    const large = await seed.createModel({
      display_name: "large-message-event", provider: "anthropic", model_name: "large-message-event", provider_key_id: claude.id,
    });
    await seed.attachGuardrailToModel(window.id, large.id);
    // Seeded last: this key authenticating implies the whole seed set landed.
    await seed.createApiKey({ key_hash: sha256(KEY), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    for (const res of open) res.destroy();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
    await sls?.close();
    await services?.close();
  });

  const post = (path: string, body: Json) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${KEY}`, "content-type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(8_000),
    });
  const respond = (model: string, stream = true) => post("/v1/responses", { model, stream, input: "report" });
  const logged = (model: string) =>
    waitForSlsLog(sls!, LOGSTORE, (l) => l.get("requested_model") === model, model);

  test.concurrent.for(["large-event", "large-event-unguarded"])("%s: an event of over 1 MiB goes out and the usage after it is read", async (model, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await respond(model);
    expect(res.status).toBe(200);
    const ev = events(await res.text());
    expect(ev.map((e) => e.type)).not.toContain("error");
    expect(ev.find((e) => e.item?.type === "image_generation_call")?.item.result).toHaveLength(1_600_000);
    expect(ev.at(-1)?.type).toBe("response.completed");
    const row = await logged(model);
    expect(row.get("status_code")).toBe("200");
    expect(row.get("completion_tokens")).toBe("777");
  });

  test.concurrent("a Messages event of over 1 MiB goes out and the usage after it is read", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await post("/v1/messages", {
      model: "large-message-event", stream: true, max_tokens: 64, messages: [{ role: "user", content: "search" }],
    });
    expect(res.status).toBe(200);
    const ev = events(await res.text());
    expect(ev.map((e) => e.type)).not.toContain("error");
    expect(ev.find((e) => e.content_block?.type === "web_search_tool_result")?.content_block.content[0].encrypted_content).toHaveLength(1_600_000);
    expect(ev.at(-1)?.type).toBe("message_stop");
    expect((await logged("large-message-event")).get("completion_tokens")).toBe("777");
  });

  test.concurrent("a native stream without usage counts its reasoning in the estimate", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const tokens: Record<string, number> = {};
    for (const model of ["reasoning-no-usage", "answer-no-usage"]) {
      const res = await respond(model);
      expect(res.status).toBe(200);
      await res.text();
      tokens[model] = Number((await logged(model)).get("completion_tokens"));
    }
    expect(tokens["answer-no-usage"]).toBeGreaterThan(0);
    // 20 sentences of 13 or so words each.
    expect(tokens["reasoning-no-usage"]! - tokens["answer-no-usage"]!).toBeGreaterThan(200);
  });

  test("a text the events repeat is sent to the guardrail service once, and masked in each of them", async (ctx) => {
    if (!etcdReachable || !app || !services) return ctx.skip();
    const before = services.calls.length;
    const res = await respond("repeated");
    expect(res.status).toBe(200);
    const raw = await res.text();
    expect(raw).not.toContain(EMAIL);
    const masked = `Write to ${MASKS.lakera.mask} today.`;
    const ev = events(raw);
    expect(ev.filter((e) => e.type === "response.output_text.delta").map((e) => e.delta).join("")).toBe(masked);
    expect(ev.find((e) => e.type === "response.output_text.done")?.text).toBe(masked);
    expect(ev.find((e) => e.type === "response.content_part.done")?.part.text).toBe(masked);
    expect(ev.find((e) => e.type === "response.output_item.done")?.item.content[0].text).toBe(masked);
    expect(ev.at(-1)?.response.output[0].content[0].text).toBe(masked);
    const sent = services.calls.slice(before).flatMap((c) => c.texts).filter((t) => t.includes(EMAIL));
    expect(sent.join("\n").split(EMAIL)).toHaveLength(2);
  });

  test("a bridged stream carries each citation on the message whose text it cites", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await respond("cited-stream");
    expect(res.status).toBe(200);
    const ev = events(await res.text());
    const texts = ev.filter((e) => e.type === "response.output_text.done");
    expect(texts.map((e) => e.text)).toEqual([FIRST, SECOND]);
    // The first message had closed before its citation arrived, so only the
    // final output carries it; the second is cited from its own start.
    const annotation = { type: "url_citation", start_index: 0, end_index: 4, url: "https://b.example", title: "https://b.example" };
    const added = ev.filter((e) => e.type === "response.output_text.annotation.added");
    expect(added).toHaveLength(1);
    expect(added[0]).toMatchObject({
      item_id: texts[1]!.item_id, output_index: texts[1]!.output_index, content_index: 0, annotation_index: 0, annotation,
    });
    expect(ev.indexOf(added[0]!)).toBeLessThan(ev.indexOf(texts[1]!));
    const parts = ev.filter((e) => e.type === "response.content_part.done").map((e) => e.part.annotations);
    expect(parts).toEqual([[], [annotation]]);
    const output = (ev.at(-1)?.response.output as Json[]).filter((i) => i.type === "message");
    const late = { ...annotation, end_index: 5, url: "https://a.example", title: "https://a.example" };
    expect(output.map((i) => i.content[0].annotations)).toEqual([[late], [annotation]]);
  });

  test("a refusal before the answer does not move the answer's citations", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const ev = events(await (await respond("cited-after-refusal")).text());
    const output = ev.at(-1)?.response.output as Json[];
    expect(output.map((i) => i.content[0])).toMatchObject([
      { type: "refusal", refusal: "Not that one." },
      { type: "output_text", text: FIRST, annotations: [{ url: "https://a.example", start_index: 0, end_index: 5 }] },
    ]);
    expect(output[0]!.content[0]).not.toHaveProperty("annotations");
  });

  test("a bridged JSON answer carries its citations", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await respond("cited-json", false);
    expect(res.status).toBe(200);
    const { output } = (await res.json()) as { output: Json[] };
    expect(output.map((i) => i.type)).toEqual(["message"]);
    expect(output[0]!.content[0]).toEqual({
      type: "output_text", text: FIRST,
      annotations: [{ type: "url_citation", start_index: 0, end_index: 5, url: "https://a.example", title: "https://a.example" }],
    });
  });

  test("an empty finish reason does not end the answer", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const chat = await post("/v1/chat/completions", { model: "empty-finish", stream: true, messages: [{ role: "user", content: "count" }] });
    expect(chat.status).toBe(200);
    const choices = events(await chat.text()).flatMap((e) => e.choices as Json[]);
    expect(choices.map((c) => c.delta.content ?? "").join("")).toBe("one two three");
    expect(choices.map((c) => c.finish_reason).filter((r) => r !== null && r !== undefined)).toEqual(["length"]);

    const ev = events(await (await respond("empty-finish")).text());
    expect(ev.find((e) => e.type === "response.output_text.done")?.text).toBe("one two three");
    expect(ev.at(-1)).toMatchObject({ type: "response.incomplete" });
  });

  test("a held answer over its cap is refused while the upstream is still sending", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await respond("overflow");
    // Read to the end: the upstream never ends its response.
    const raw = await res.text();
    expect(raw).toContain("output_buffer_exceeded");
    expect(raw).not.toContain("xxx");
  });
});
