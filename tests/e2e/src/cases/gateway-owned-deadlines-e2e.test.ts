import { createHash } from "node:crypto";
import { createServer, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, ProxyClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// A request deadline that runs out while the upstream's 200 body is still being
// read is the same timeout as one that runs out before the head: 504, and the
// next target of a group is tried. A video job is the exception, since asking
// again would make a second one.
//
// On a stream the gateway converts, whatever the upstream sends after the first
// content (its heartbeats too) shows it is alive and restarts `stream_timeout`.

const CALLER = "gateway-owned-deadlines-caller";
const TIMEOUT_MS = 600;
const BEAT_MS = 200;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const usage = { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 };
const REPLIES: Record<string, unknown> = {
  "/v1/chat/completions": {
    id: "c", object: "chat.completion", created: 0, model: "m", usage,
    choices: [{ index: 0, message: { role: "assistant", content: "from backup" }, finish_reason: "stop" }],
  },
  "/v1/messages": {
    id: "msg", type: "message", role: "assistant", model: "m", stop_reason: "end_turn",
    content: [{ type: "text", text: "from backup" }], usage: { input_tokens: 3, output_tokens: 2 },
  },
  "/v1/responses": {
    id: "resp", object: "response", created_at: 0, status: "completed", model: "m",
    output: [{ type: "message", id: "o", role: "assistant", status: "completed",
      content: [{ type: "output_text", text: "from backup", annotations: [] }] }],
    usage: { input_tokens: 3, output_tokens: 2, total_tokens: 5 },
  },
  "/v1/embeddings": {
    object: "list", model: "from backup", data: [{ object: "embedding", index: 0, embedding: [1, 0] }], usage,
  },
};

const claudeEvent = (event: Record<string, unknown>) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;
const CLAUDE_START = claudeEvent({ type: "message_start", message: { id: "m", type: "message", role: "assistant",
  model: "m", content: [], usage: { input_tokens: 3, output_tokens: 0 } } })
  + claudeEvent({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } });
const claudeText = (text: string) =>
  claudeEvent({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text } });
const CLAUDE_END = claudeEvent({ type: "content_block_stop", index: 0 })
  + claudeEvent({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 2 } })
  + claudeEvent({ type: "message_stop" });

describe("deadlines the gateway runs on an upstream body", () => {
  let app: SpawnedApp | undefined;
  let server: Server | undefined;
  const received: string[] = [];

  async function answer(path: string, res: ServerResponse) {
    if (path.startsWith("/stall/")) {
      res.writeHead(200, { "content-type": "application/json", "content-length": "1000" });
      res.write("{");
      return;
    }
    if (path.startsWith("/beats/") || path.startsWith("/beats-first/")) {
      const beats = async () => {
        for (let i = 0; i < 8; i++) {
          await sleep(BEAT_MS);
          res.write(claudeEvent({ type: "ping" }));
        }
      };
      res.writeHead(200, { "content-type": "text/event-stream" });
      if (path.startsWith("/beats-first/")) {
        res.write(claudeEvent({ type: "ping" }));
        await beats();
      }
      res.write(CLAUDE_START + claudeText("first "));
      if (path.startsWith("/beats/")) await beats();
      res.end(claudeText("last") + CLAUDE_END);
      return;
    }
    const body = REPLIES[path.replace("/ok", "")];
    res.writeHead(body ? 200 : 404, { "content-type": "application/json" });
    res.end(JSON.stringify(body ?? {}));
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    server = createServer((req, res) => {
      const path = (req.url ?? "").split("?")[0];
      received.push(path);
      res.on("error", () => {});
      req.resume();
      req.on("end", () => void answer(path, res));
    });
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    await new Promise<void>((r) => server!.listen(0, "127.0.0.1", r));
    const origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [vendor, suffix] of [["openai", "/v1"], ["anthropic", ""]] as const) {
      for (const kind of ["stall", "ok", "beats", "beats-first"]) {
        const pk = await seed.createProviderKey({
          display_name: `${vendor}-${kind}-pk`, provider: vendor, adapter: vendor, api_key: "sk-mock",
          api_base: `${origin}/${kind}${suffix}`,
        });
        await seed.createModel({
          display_name: `${vendor}-${kind}`, provider: vendor, model_name: "m", provider_key_id: pk.id,
          ...(kind === "ok" ? {} : { timeout: TIMEOUT_MS, stream_timeout: TIMEOUT_MS }),
        });
      }
      await seed.createModel({
        display_name: `${vendor}-group`,
        routing: { strategy: "failover", targets: [{ model: `${vendor}-stall` }, { model: `${vendor}-ok` }] },
      });
    }
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"] });
    const probe = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    server?.closeAllConnections();
    server?.close();
  });

  function post(path: string, body: object) {
    return fetch(app!.proxyUrl + path, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json", "anthropic-version": "2023-06-01" },
      body: JSON.stringify(body),
    });
  }

  const messages = [{ role: "user", content: "hi" }];
  // Each endpoint with an upstream of its own protocol and, where it converts,
  // of the other one.
  for (const [path, vendor, body] of [
    ["/v1/chat/completions", "openai", { messages }],
    ["/v1/chat/completions", "anthropic", { messages, max_tokens: 9 }],
    ["/v1/messages", "anthropic", { messages, max_tokens: 9 }],
    ["/v1/messages", "openai", { messages, max_tokens: 9 }],
    ["/v1/responses", "openai", { input: "hi" }],
    ["/v1/responses", "anthropic", { input: "hi" }],
    ["/v1/embeddings", "openai", { input: "hi" }],
  ] as const) {
    test(`${path} on ${vendor}: a body that stops arriving is a timeout the group moves on from`, async (ctx) => {
      if (!app) return ctx.skip();
      const alone = await post(path, { model: `${vendor}-stall`, ...body });
      expect(alone.status, await alone.text()).toBe(504);
      const group = await post(path, { model: `${vendor}-group`, ...body });
      const text = await group.text();
      expect(group.status, text).toBe(200);
      if (path !== "/v1/embeddings") expect(text).toContain("from backup");
    });
  }

  test("a video job whose submit answer stops arriving is not asked for again", async (ctx) => {
    if (!app) return ctx.skip();
    const before = received.length;
    const res = await post("/v1/videos", { model: "openai-stall", prompt: "a cat" });
    await res.text();
    expect(res.status).toBe(502);
    expect(received.slice(before)).toEqual(["/stall/v1/videos"]);
  });

  for (const [path, body] of [
    ["/v1/chat/completions", { messages, max_tokens: 9 }],
    ["/v1/responses", { input: "hi" }],
  ] as const) {
    test(`${path}: heartbeats keep a converted stream open only once it has content`, async (ctx) => {
      if (!app) return ctx.skip();
      const kept = await (await post(path, { model: "anthropic-beats", stream: true, ...body })).text();
      expect(kept).toContain("last");
      const late = await post(path, { model: "anthropic-beats-first", stream: true, ...body });
      expect(late.status, await late.text()).toBe(504);
    });
  }
});
