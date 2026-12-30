import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  BLOCK_WORD,
  EtcdClient,
  MASKS,
  SeedClient,
  pickFreePort,
  spawnApp,
  startMaskServices,
  startMcpUpstream,
  waitConfigPropagation,
  type MaskServices,
  type McpUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: guardrails apply in priority order, whatever their kind. A mask is in
// place before the next rule reads the content, so a service behind it never
// receives the masked value; a block ends the chain, so nothing behind it is
// called; a monitor rule changes neither. One lane per API key.
//
// `openai_moderation` reads the content as one text, `lakera` as a text per
// message, `pii` and `keyword` run in the gateway: the four ways a rule can
// be asked.

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const EMAIL = "zoe.probe@example.com";
const PII = "[EMAIL_REDACTED]";
const TEXT = `write to ${EMAIL} today`;
const MASKED = TEXT.replace(EMAIL, PII);

const PII_ROW = { kind: "pii", detectors: [{ type: "email", action: "mask" }] };
/** Matches the email only while it is unmasked. */
const DOMAIN_ROW = { kind: "keyword", patterns: [{ kind: "literal", value: "probe@example" }] };

type Json = Record<string, unknown>;

/** Answers every upstream surface with `TEXT`, and `/v1/moderations`. */
async function startUpstream() {
  const sent: string[] = [];
  const moderated: string[] = [];
  const pieces = [TEXT.slice(0, 14), TEXT.slice(14, 22), TEXT.slice(22)];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      const path = req.url ?? "";
      const json = (value: unknown) => {
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(value));
      };
      if (path.endsWith("/moderations")) {
        moderated.push(raw);
        return json({ results: [{ flagged: false, categories: {}, category_scores: {} }] });
      }
      sent.push(raw);
      const stream = raw.includes('"stream":true');
      const sse = (frames: Json[], named: boolean, done = "") => {
        res.setHeader("content-type", "text/event-stream");
        for (const f of frames) res.write(`${named ? `event: ${f.type}\n` : ""}data: ${JSON.stringify(f)}\n\n`);
        res.end(done);
      };
      if (path.endsWith("/messages") && stream) {
        const message = { id: "msg", type: "message", role: "assistant", model: "m", content: [], usage: { input_tokens: 1, output_tokens: 1 } };
        return sse([
          { type: "message_start", message },
          { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
          ...pieces.map((text) => ({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text } })),
          { type: "content_block_stop", index: 0 },
          { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 1 } },
          { type: "message_stop" },
        ], true);
      }
      if (path.endsWith("/messages")) {
        return json({
          id: "msg", type: "message", role: "assistant", model: "m", content: [{ type: "text", text: TEXT }],
          stop_reason: "end_turn", usage: { input_tokens: 1, output_tokens: 1 },
        });
      }
      const output = [{ type: "message", id: "i", role: "assistant", status: "completed", content: [{ type: "output_text", text: TEXT, annotations: [] }] }];
      const response = { id: "resp", object: "response", status: "completed", model: "m", output, usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 } };
      if (path.endsWith("/responses") && stream) {
        return sse([
          { type: "response.created", response: { ...response, status: "in_progress", output: [] } },
          ...pieces.map((delta) => ({ type: "response.output_text.delta", item_id: "i", output_index: 0, content_index: 0, delta })),
          { type: "response.output_text.done", item_id: "i", output_index: 0, content_index: 0, text: TEXT },
          { type: "response.completed", response },
        ], true);
      }
      if (path.endsWith("/responses")) return json(response);
      const usage = { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 };
      if (path.endsWith("/chat/completions") && stream) {
        const chunk = (choice: Json) => ({ id: "c", object: "chat.completion.chunk", model: "m", choices: [{ index: 0, ...choice }] });
        return sse([...pieces.map((content) => chunk({ delta: { content } })), chunk({ delta: {}, finish_reason: "stop" })], false, "data: [DONE]\n\n");
      }
      if (path.endsWith("/chat/completions")) {
        return json({ id: "c", object: "chat.completion", model: "m", usage, choices: [{ index: 0, message: { role: "assistant", content: TEXT }, finish_reason: "stop" }] });
      }
      if (path.endsWith("/completions")) {
        return json({ id: "c", object: "text_completion", model: "m", usage, choices: [{ index: 0, text: TEXT, finish_reason: "stop" }] });
      }
      if (path.includes(":streamGenerateContent")) {
        return sse(pieces.map((text, i) => ({
          candidates: [{ index: 0, content: { role: "model", parts: [{ text }] }, ...(i === 2 ? { finishReason: "STOP" } : {}) }],
          usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
        })), false);
      }
      if (path.includes(":generateContent")) {
        return json({
          candidates: [{ index: 0, content: { role: "model", parts: [{ text: TEXT }] }, finishReason: "STOP" }],
          usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
        });
      }
      if (path.endsWith("/embeddings")) {
        return json({ object: "list", model: "m", data: [{ object: "embedding", index: 0, embedding: [0.5] }], usage: { prompt_tokens: 1, total_tokens: 1 } });
      }
      if (path.endsWith("/rerank")) return json({ results: [{ index: 0, relevance_score: 0.5 }] });
      if (path.endsWith("/audio/speech")) {
        res.setHeader("content-type", "audio/mpeg");
        return res.end("ID3");
      }
      if (path.endsWith("/audio/transcriptions")) return json({ text: TEXT });
      if (path.endsWith("/a2a")) {
        const message = { role: "agent", messageId: "m-1", parts: [{ kind: "text", text: TEXT }] };
        return json({ jsonrpc: "2.0", id: (JSON.parse(raw) as Json).id, result: { kind: "message", ...message } });
      }
      json({ created: 1, data: [{ b64_json: "AA==" }] });
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}`,
    sent,
    moderated,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

const form = (fields: Record<string, string>, file: string) =>
  Object.entries(fields)
    .map(([k, v]) => `--b\r\nContent-Disposition: form-data; name="${k}"\r\n\r\n${v}\r\n`)
    .join("") +
  `--b\r\nContent-Disposition: form-data; name="${file}"; filename="a.bin"\r\n\r\nBYTES\r\n--b--\r\n`;

interface Surface {
  path: string;
  body(text: string): Json | string;
  /** The gateway answers it without an upstream. */
  local?: boolean;
  /** The answer carries `TEXT`, which the output rules read. */
  answers?: boolean;
}

const user = (content: unknown) => [{ role: "user", content }];
const parts = (text: string) => ({ contents: [{ role: "user", parts: [{ text }] }] });
const SURFACES: Record<string, Surface> = {
  chat: { path: "/v1/chat/completions", answers: true, body: (t) => ({ model: "oai", messages: user(t) }) },
  "chat, streamed": { path: "/v1/chat/completions", answers: true, body: (t) => ({ model: "oai", stream: true, messages: user(t) }) },
  messages: { path: "/v1/messages", answers: true, body: (t) => ({ model: "claude", max_tokens: 9, messages: user(t) }) },
  "messages, streamed": { path: "/v1/messages", answers: true, body: (t) => ({ model: "claude", max_tokens: 9, stream: true, messages: user(t) }) },
  "messages over chat": { path: "/v1/messages", answers: true, body: (t) => ({ model: "oai", max_tokens: 9, messages: user(t) }) },
  "messages over chat, streamed": { path: "/v1/messages", answers: true, body: (t) => ({ model: "oai", max_tokens: 9, stream: true, messages: user(t) }) },
  count_tokens: { path: "/v1/messages/count_tokens", local: true, body: (t) => ({ model: "oai", messages: user(t) }) },
  responses: { path: "/v1/responses", answers: true, body: (t) => ({ model: "oai-native", input: t }) },
  "responses, streamed": { path: "/v1/responses", answers: true, body: (t) => ({ model: "oai-native", stream: true, input: t }) },
  "responses over chat": { path: "/v1/responses", answers: true, body: (t) => ({ model: "oai", input: t }) },
  "responses over chat, streamed": { path: "/v1/responses", answers: true, body: (t) => ({ model: "oai", stream: true, input: t }) },
  completions: { path: "/v1/completions", answers: true, body: (t) => ({ model: "oai", prompt: t }) },
  "gemini native": { path: "/v1beta/models/gem:generateContent", answers: true, body: parts },
  "gemini native, streamed": { path: "/v1beta/models/gem:streamGenerateContent?alt=sse", answers: true, body: parts },
  "gemini over chat": { path: "/v1beta/models/oai:generateContent", answers: true, body: parts },
  embeddings: { path: "/v1/embeddings", body: (t) => ({ model: "oai", input: ["clean", t] }) },
  rerank: { path: "/v1/rerank", body: (t) => ({ model: "co", query: t, documents: ["clean"] }) },
  images: { path: "/v1/images/generations", body: (t) => ({ model: "oai", prompt: t }) },
  "image edits": { path: "/v1/images/edits", body: (t) => form({ model: "oai", prompt: t }, "image") },
  speech: { path: "/v1/audio/speech", body: (t) => ({ model: "oai", voice: "alloy", input: t }) },
  transcriptions: { path: "/v1/audio/transcriptions", answers: true, body: (t) => form({ model: "oai", prompt: t }, "file") },
  mcp: {
    path: "/mcp",
    body: (t) => ({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "tools__echo", arguments: { text: t } } }),
  },
  a2a: {
    path: "/a2a/worker",
    answers: true,
    body: (t) => ({
      jsonrpc: "2.0", id: 1, method: "message/send",
      params: { message: { kind: "message", role: "user", messageId: "m", parts: [{ kind: "text", text: t }] } },
    }),
  },
};

describe("guardrails apply in priority order", () => {
  let app: SpawnedApp | undefined;
  let services: MaskServices | undefined;
  let mcp: McpUpstream | undefined;
  let upstream: Awaited<ReturnType<typeof startUpstream>> | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    services = await startMaskServices();
    upstream = await startUpstream();
    mcp = await startMcpUpstream("tools");
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const v1 = `${upstream.url}/v1`;
    const key = async (name: string, extra: Json) =>
      (await seed.createProviderKey({ display_name: name, api_key: "sk-mock", api_base: v1, ...extra })).id;
    const chatOnly = await key("po-chat", { apis: {} });
    const native = await key("po-native", {});
    const claude = await key("po-claude", { provider: "anthropic", adapter: "anthropic", api_base: upstream.url });
    const gemini = await key("po-gemini", { api_base: `${upstream.url}/v1beta`, apis: { gemini: {} } });
    for (const [display_name, provider, id] of [
      ["oai", "openai", chatOnly], ["oai-native", "openai", native], ["claude", "anthropic", claude],
      ["gem", "openai", gemini], ["co", "cohere", chatOnly],
    ] as const) {
      await seed.createModel({ display_name, provider, model_name: "m", provider_key_id: id });
    }
    await seed.createModel({ display_name: "panel", ensemble: { panel: [{ model: "oai" }, { model: "claude" }], judge: { model: "oai" } } });
    await seed.createPassthroughRoute({ name: "po", path_prefix: "/passthrough/po", target_url: v1, provider_key_id: native });
    await seed.update("mcp_servers", randomUUID(), { name: "tools", url: mcp.url, enabled: true });
    await seed.update("a2a_agents", randomUUID(), {
      name: "worker", url: `${upstream.url}/a2a`, protocol_version: "0.3", auth_type: "none", enabled: true,
    });
    const moderation = { kind: "openai_moderation", api_key: "mock", endpoint: v1 };
    const lakera = services.row("lakera");
    const blocks = { kind: "keyword", patterns: [{ kind: "literal", value: BLOCK_WORD }] };
    // Seeded lowest priority first, so the order asserted is not the order
    // the rows were written in.
    const lanes: Record<string, Json[]> = {
      "mask-first": [PII_ROW, DOMAIN_ROW, moderation, lakera],
      "mask-between": [moderation, PII_ROW, lakera],
      "service-mask-first": [lakera, moderation, PII_ROW, DOMAIN_ROW],
      "block-first": [blocks, moderation, lakera],
      "service-block-first": [lakera, moderation, blocks],
      "monitor-first": [{ ...PII_ROW, enforcement_mode: "monitor" }, { ...blocks, enforcement_mode: "monitor" }, moderation],
      "latest-turn": [PII_ROW, DOMAIN_ROW, moderation, lakera].map((row) => ({ ...row, hook_point: "input", input_messages: "latest_turn" })),
    };
    for (const [lane, rows] of Object.entries(lanes)) {
      const id = (await seed.createApiKey({
        key_hash: sha256(lane), allowed_models: ["*"], allowed_agents: ["*"], allowed_routes: ["*"], mcp_access: { allow: ["*"] },
      })).id;
      for (const [i, row] of [...rows.entries()].reverse()) {
        const g = await seed.createGuardrail(
          { name: `po-${lane}-${i}`, enabled: true, hook_point: "both", fail_open: false, ...row },
          { attach: false },
        );
        await seed.update("guardrail_attachments", randomUUID(), {
          guardrail_id: g.id, scope_type: "api_key", scope_id: id, priority: 90 - i * 10, enabled: true,
        });
      }
    }
    await seed.createApiKey({ key_hash: sha256("ready"), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: "Bearer ready" } });
      await res.text();
      return res.status === 200;
    });
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    await mcp?.close();
    await upstream?.close();
    await services?.close();
  });

  const call = async (lane: string, surface: Surface, text: string) => {
    const from = [upstream!.sent.length, upstream!.moderated.length, services!.calls.length] as const;
    const mcpFrom = mcp!.received.length;
    const body = surface.body(text);
    const res = await fetch(`${app!.proxyUrl}${surface.path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${lane}`,
        accept: "application/json, text/event-stream",
        "content-type": typeof body === "string" ? "multipart/form-data; boundary=b" : "application/json",
      },
      body: typeof body === "string" ? body : JSON.stringify(body),
    });
    const answer = await res.text();
    return {
      status: res.status,
      answer,
      bodies: upstream!.sent.slice(from[0]),
      sent: [...upstream!.sent.slice(from[0]), ...mcp!.received.slice(mcpFrom)].join("\n"),
      moderated: upstream!.moderated.slice(from[1]).map((raw) => (JSON.parse(raw) as { input: string }).input),
      guarded: services!.calls.slice(from[2]).map((c) => c.texts.join("\n")),
    };
  };
  /** The words of an answer, a stream's deltas joined. */
  const said = (answer: string) =>
    [...answer.matchAll(/"(?:content|text|delta)":\s*"((?:[^"\\]|\\.)*)"/g)].map((m) => m[1]).join("");

  describe.each(Object.entries(SURFACES))("%s", (_name, surface) => {
    /** One check of the request, one of the answer when it has text. */
    const checks = surface.answers || surface.path === "/mcp" ? 2 : 1;

    test("what a mask rule hides is hidden from every rule and service behind it", async (ctx) => {
      if (!app) return ctx.skip();
      const r = await call("mask-first", surface, TEXT);
      expect(r.status, r.answer).toBe(200);
      expect(r.moderated).toHaveLength(checks);
      expect(r.guarded).toHaveLength(checks);
      for (const seen of [...r.moderated, ...r.guarded]) expect(seen).toContain(MASKED);
      if (!surface.local) expect(r.sent).toContain(PII);
      expect(r.sent + r.answer).not.toContain(EMAIL);
      if (surface.answers) expect(said(r.answer)).toContain(MASKED);
    });

    test("a service ahead of the mask rule still reads the original", async (ctx) => {
      if (!app) return ctx.skip();
      const r = await call("mask-between", surface, TEXT);
      expect(r.status, r.answer).toBe(200);
      expect(r.moderated[0]).toContain(TEXT);
      expect(r.guarded[0]).toContain(MASKED);
      if (!surface.local) expect(r.sent).toContain(PII);
      expect(r.sent).not.toContain(EMAIL);
    });

    test("a service's own mask is in place for what follows it", async (ctx) => {
      if (!app) return ctx.skip();
      const r = await call("service-mask-first", surface, TEXT);
      expect(r.status, r.answer).toBe(200);
      expect(r.guarded[0]).toContain(TEXT);
      expect(r.moderated).toHaveLength(checks);
      for (const seen of r.moderated) expect(seen).toContain(TEXT.replace(EMAIL, MASKS.lakera.mask));
      if (!surface.local) expect(r.sent).toContain(MASKS.lakera.mask);
      expect(r.sent + r.answer).not.toContain(EMAIL);
    });

    test("nothing behind a block is asked", async (ctx) => {
      if (!app) return ctx.skip();
      const local = await call("block-first", surface, `${BLOCK_WORD} ${TEXT}`);
      expect(local.answer).toContain("po-block-first-0");
      expect([local.sent, local.moderated, local.guarded]).toEqual(["", [], []]);
      const remote = await call("service-block-first", surface, `${BLOCK_WORD} ${TEXT}`);
      expect(remote.answer).toContain("po-service-block-first-0");
      expect([remote.sent, remote.moderated]).toEqual(["", []]);
      expect(remote.guarded).toHaveLength(1);
    });

    test("a monitor rule changes nothing for what follows it", async (ctx) => {
      if (!app) return ctx.skip();
      const r = await call("monitor-first", surface, `${BLOCK_WORD} ${TEXT}`);
      expect(r.status, r.answer).toBe(200);
      expect(r.moderated[0]).toContain(`${BLOCK_WORD} ${TEXT}`);
      if (!surface.local) expect(r.sent).toContain(EMAIL);
    });
  });

  test("a rule reading the latest turn sees it masked, and only it", async (ctx) => {
    if (!app) return ctx.skip();
    const conversation = (last: string) => [
      { role: "user", content: `earlier ${EMAIL}` },
      { role: "assistant", content: "ok" },
      { role: "user", content: last },
    ];
    for (const [path, extra] of [["/v1/chat/completions", {}], ["/v1/messages", { max_tokens: 9 }], ["/v1/responses", {}]] as const) {
      const r = await call("latest-turn", {
        path,
        body: (t) => ({ model: "oai", ...extra, [path === "/v1/responses" ? "input" : "messages"]: conversation(t) }),
      }, TEXT);
      expect(r.status, r.answer).toBe(200);
      expect(r.moderated, path).toEqual([MASKED]);
      expect(r.guarded, path).toEqual([MASKED]);
      expect(r.sent).toContain(MASKED);
      expect(r.sent).toContain(`earlier ${EMAIL}`);
    }
  });

  test("an ensemble's members and judge get the masked request", async (ctx) => {
    if (!app) return ctx.skip();
    const r = await call("mask-first", { path: "/v1/chat/completions", body: (t) => ({ model: "panel", messages: user(t) }) }, TEXT);
    expect(r.status, r.answer).toBe(200);
    expect(r.moderated[0]).toContain(MASKED);
    // Two members, then the judge, whose first mention of it is the request.
    expect(r.bodies).toHaveLength(3);
    for (const body of r.bodies) {
      expect(body).toContain(MASKED);
      const answers = body.includes(TEXT) ? body.indexOf(TEXT) : body.length;
      expect(body.indexOf(MASKED)).toBeLessThan(answers);
    }
    expect(r.answer).not.toContain(EMAIL);
  });

  test("a passthrough body is not rewritten, and a block still ends the chain", async (ctx) => {
    if (!app) return ctx.skip();
    const raw: Surface = { path: "/passthrough/po/chat/completions", body: (t) => ({ model: "m", messages: user(t) }) };
    const passed = await call("mask-between", raw, TEXT);
    expect(passed.status, passed.answer).toBe(200);
    expect(passed.sent).toContain(TEXT);
    const blocked = await call("block-first", raw, `${BLOCK_WORD} ${TEXT}`);
    expect([blocked.sent, blocked.moderated, blocked.guarded]).toEqual(["", [], []]);
  });
});
