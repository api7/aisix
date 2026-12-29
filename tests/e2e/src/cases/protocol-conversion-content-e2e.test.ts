import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: what a conversation holds survives the conversion between protocols,
// in both directions.
//
// - The history: several text blocks of a user, system or tool turn become
//   one string with a line break between them; the text of `document`,
//   `search_result` and `compaction` blocks reaches a Chat upstream; an
//   assistant turn that says nothing is left out for Claude, whose API
//   refuses an empty text block, and one that only refused says so.
// - The answer: `/v1/messages` streams one content block at a time, a tool
//   call's arguments are never replaced by `{}`, and null optional fields do
//   not turn an answer into an error.
//
// One mock upstream answers by the model id it is sent.

const CALLER = "sk-protocol-conversion-content";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

type Json = Record<string, any>;

const toolCall = (index: number, id: string | undefined, name: string | undefined, args: unknown) => ({
  index,
  ...(id ? { id, type: "function" } : {}),
  function: { ...(name ? { name } : {}), arguments: args },
});

const chatReply = (message: Json, extra: Json = {}) => ({
  id: "chatcmpl-1",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "mock",
  choices: [{ index: 0, message: { role: "assistant", content: null, ...message }, finish_reason: "stop" }],
  usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
  ...extra,
});

const chatStream = (deltas: Json[]) =>
  [
    ...deltas.map((delta) => ({ choices: [{ index: 0, delta, finish_reason: null }] })),
    { choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] },
    { choices: [], usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 } },
  ].map((c) => `data: ${JSON.stringify({ id: "chatcmpl-1", object: "chat.completion.chunk", created: 1, model: "mock", ...c })}\n\n`);

const claudeReply = (usage: Json) => ({
  id: "msg_1",
  type: "message",
  role: "assistant",
  model: "claude",
  content: [{ type: "text", text: "ok" }],
  stop_reason: "end_turn",
  stop_sequence: null,
  usage: { input_tokens: 9, output_tokens: 3, ...usage },
});

const claudeStream = [
  { type: "message_start", message: { ...claudeReply({}), content: [], stop_reason: null } },
  { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "o" } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "k" } },
  { type: "content_block_stop", index: 0 },
  { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 3 } },
  { type: "message_stop" },
].map((f) => `event: ${f.type}\ndata: ${JSON.stringify(f)}\n\n`);

const callWith = (args: unknown) => chatReply({ tool_calls: [toolCall(0, "call_1", "run", args)] });

// [answer to a buffered request, frames of a streamed one]
const REPLIES: Record<string, { json?: unknown; frames?: string[] }> = {
  plain: { json: chatReply({ content: "ok" }) },
  mistral: { json: chatReply({ content: "ok" }) },
  claude: { json: claudeReply({}), frames: claudeStream },
  "claude-null-cache": { json: claudeReply({ cache_creation_input_tokens: null, cache_read_input_tokens: null }) },
  "null-id": { json: chatReply({ content: "ok" }, { id: null }) },
  "object-arguments": {
    json: callWith({ path: "a.txt" }),
    frames: chatStream([{ role: "assistant", tool_calls: [toolCall(0, "call_1", "run", { path: "a.txt" })] }]),
  },
  "cut-arguments": { json: callWith('{"paths": ["a.txt", "b.txt"') },
  "broken-arguments": { json: callWith('{"path": "a.t') },
  "parallel-tools": {
    frames: chatStream([
      { role: "assistant", content: "Let me look." },
      { tool_calls: [toolCall(0, "call_1", "read", "")] },
      { tool_calls: [toolCall(1, "call_2", "list", '{"dir":')] },
      { tool_calls: [toolCall(0, undefined, undefined, '{"path":"a.txt"}')] },
      { tool_calls: [toolCall(1, undefined, undefined, '"src"}')] },
    ]),
  },
};
const MODELS = Object.keys(REPLIES);

describe("conversation content survives protocol conversion", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  const received: Json[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Json;
        received.push(body);
        const reply = REPLIES[body.model]!;
        if (body.stream) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          for (const frame of reply.frames!) res.write(frame);
          return res.end();
        }
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify(reply.json));
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const base = `http://127.0.0.1:${addr.port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const model of MODELS) {
      const claude = model.startsWith("claude");
      const provider = claude ? "anthropic" : model === "mistral" ? "mistral" : "deepseek";
      const adapter = claude ? "anthropic" : "openai";
      const pk = await seed.createProviderKey({
        display_name: `pcc-${model}-pk`,
        provider,
        adapter,
        api_key: "sk-mock",
        api_base: claude ? base : `${base}/v1`,
      });
      await seed.createModel({ display_name: model, provider, model_name: model, provider_key_id: pk.id });
    }
    // Seeded last, so this key authenticating implies the whole seed set.
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.text();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  async function post(path: string, body: Json) {
    const before = received.length;
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ max_tokens: 64, ...body }),
    });
    const text = await res.text();
    return { status: res.status, text, sent: received.slice(before) };
  }

  const frames = (text: string): Json[] =>
    text
      .split("\n")
      .filter((l) => l.startsWith("data: ") && l !== "data: [DONE]")
      .map((l) => JSON.parse(l.slice(6)));

  test("text blocks, documents, search results and compaction summaries reach a Chat upstream", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const text = (t: string) => ({ type: "text", text: t });
    const document = { type: "document", title: "Q3", source: { type: "text", media_type: "text/plain", data: "Revenue 12" } };
    const search = { type: "search_result", source: "https://kb.example/1", title: "KB", content: [text("Rule 7")] };
    const res = await post("/v1/messages", {
      model: "plain",
      messages: [
        { role: "user", content: [text("total 12"), text("34 items")] },
        {
          role: "assistant",
          content: [
            { type: "compaction", content: "Earlier: chose plan B." },
            text("Reading "),
            text("it."),
            { type: "tool_use", id: "t1", name: "read", input: {} },
          ],
        },
        { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: [text("row 1"), document, search] }] },
        { role: "assistant", content: [text("Done.")] },
        { role: "user", content: [text("one")] },
      ],
    });
    expect(res.status, res.text).toBe(200);
    const messages = res.sent[0].messages as Json[];
    expect(messages[0]).toEqual({ role: "user", content: "total 12\n34 items" });
    expect(messages[1].content).toBe("Earlier: chose plan B.\nReading it.");
    expect(messages[2].role).toBe("tool");
    for (const part of ["row 1", "Q3", "Revenue 12", "KB", "Rule 7"]) {
      expect((messages[2].content as string).split("\n"), part).toContain(part);
    }
    expect(messages.at(-1)).toEqual({ role: "user", content: "one" });

    const responses = await post("/v1/responses", {
      model: "plain",
      input: [{ role: "user", content: [{ type: "input_text", text: "a" }, { type: "input_text", text: "b" }] }],
    });
    expect(responses.status, responses.text).toBe(200);
    expect(responses.sent[0].messages).toEqual([{ role: "user", content: "a\nb" }]);
  });

  test("an assistant turn that says nothing is left out for Claude, a refusal is its text", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const call = { id: "c1", type: "function", function: { name: "run", arguments: "{}" } };
    const res = await post("/v1/chat/completions", {
      model: "claude",
      messages: [
        { role: "user", content: "q1" },
        { role: "assistant", content: "" },
        { role: "user", content: "q2" },
        { role: "assistant", content: null, refusal: "I can't help with that." },
        { role: "user", content: "q3" },
        { role: "assistant", content: "\n\n", tool_calls: [call] },
        { role: "tool", tool_call_id: "c1", content: "done" },
      ],
    });
    expect(res.status, res.text).toBe(200);
    const messages = res.sent[0].messages as Json[];
    expect(messages.map((m) => m.role)).toEqual(["user", "assistant", "user", "assistant", "user"]);
    expect(messages[0].content.map((b: Json) => b.text)).toEqual(["q1", "q2"]);
    expect(messages[1].content).toEqual([{ type: "text", text: "I can't help with that." }]);
    expect(messages[3].content.map((b: Json) => b.type)).toEqual(["tool_use"]);
  });

  test("a message has one content: the gateway's own content_blocks name is not read from a request", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    for (const model of ["claude", "plain"]) {
      const res = await post("/v1/chat/completions", {
        model,
        messages: [{ role: "user", content: "real", content_blocks: [{ type: "text", text: "other" }] }],
      });
      expect(res.status, res.text).toBe(200);
      const sent = JSON.stringify(res.sent[0].messages);
      expect(sent).toContain("real");
      expect(sent).not.toContain("other");
      expect(sent).not.toContain("content_blocks");
    }
  });

  test("replayed reasoning_content is left out for Mistral and kept for other providers", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const messages = [
      { role: "user", content: "q1" },
      { role: "assistant", content: "a1", reasoning_content: "because" },
      { role: "user", content: "q2" },
    ];
    const mistral = await post("/v1/chat/completions", { model: "mistral", messages });
    expect(mistral.status, mistral.text).toBe(200);
    expect(mistral.sent[0].messages[1]).toEqual({ role: "assistant", content: "a1" });
    const other = await post("/v1/chat/completions", { model: "plain", messages });
    expect(other.sent[0].messages[1].reasoning_content).toBe("because");
  });

  test("a null id or a null cache count does not fail the answer", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    for (const model of ["null-id", "claude-null-cache"]) {
      const res = await post("/v1/chat/completions", { model, messages: [{ role: "user", content: "hi" }] });
      expect(res.status, res.text).toBe(200);
      const body = JSON.parse(res.text);
      expect(body.id).toBeTruthy();
      expect(body.choices[0].message.content).toBe("ok");
    }
  });

  test("a Claude stream names the assistant role once, on the first delta", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await post("/v1/chat/completions", {
      model: "claude",
      stream: true,
      messages: [{ role: "user", content: "hi" }],
    });
    const deltas = frames(res.text).flatMap((c) => c.choices.map((x: Json) => x.delta));
    expect(deltas[0].role).toBe("assistant");
    expect(deltas.filter((d) => d.role)).toHaveLength(1);
    expect(deltas.map((d) => d.content ?? "").join("")).toBe("ok");
  });

  test("streamed /v1/messages ends each content block before the next opens", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await post("/v1/messages", {
      model: "parallel-tools",
      stream: true,
      messages: [{ role: "user", content: "hi" }],
    });
    const blocks: { block: Json; body: string }[] = [];
    let open: number | undefined;
    for (const e of frames(res.text)) {
      if (e.type === "content_block_start") {
        expect(open, `block ${e.index} opened while ${open} was open`).toBeUndefined();
        expect(e.index).toBe(blocks.length);
        blocks.push({ block: e.content_block, body: "" });
        open = e.index;
      } else if (e.type === "content_block_delta") {
        expect(e.index).toBe(open);
        blocks[e.index].body += e.delta.text ?? e.delta.partial_json;
      } else if (e.type === "content_block_stop") {
        expect(e.index).toBe(open);
        open = undefined;
      }
    }
    expect(blocks.map((b) => [b.block.id ?? b.block.type, b.body])).toEqual([
      ["text", "Let me look."],
      ["call_1", '{"path":"a.txt"}'],
      ["call_2", '{"dir":"src"}'],
    ]);
  });

  test("tool arguments reach the client as sent, completed when cut short, or fail the request", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const messages = [{ role: "user", content: "hi" }];
    const input = async (model: string) => {
      const res = await post("/v1/messages", { model, messages });
      expect(res.status, res.text).toBe(200);
      return JSON.parse(res.text).content[0].input;
    };
    expect(await input("object-arguments")).toEqual({ path: "a.txt" });
    expect(await input("cut-arguments")).toEqual({ paths: ["a.txt", "b.txt"] });

    const broken = await post("/v1/messages", { model: "broken-arguments", messages });
    expect(broken.status, broken.text).toBe(502);
    expect(JSON.parse(broken.text).error.message).toContain("not valid JSON");
    // The upstream answered: asking again would bill a second answer.
    expect(broken.sent).toHaveLength(1);

    // Chat carries the arguments as text, an object spelled out as such.
    const chat = await post("/v1/chat/completions", { model: "object-arguments", messages });
    expect(JSON.parse(chat.text).choices[0].message.tool_calls[0].function.arguments).toBe('{"path":"a.txt"}');
    const streamed = await post("/v1/chat/completions", { model: "object-arguments", stream: true, messages });
    const deltas = frames(streamed.text).flatMap((c) => c.choices.flatMap((x: Json) => x.delta.tool_calls ?? []));
    expect(deltas[0].function.arguments).toBe('{"path":"a.txt"}');
  });
});
