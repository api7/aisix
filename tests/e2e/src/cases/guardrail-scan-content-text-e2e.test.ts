import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import OpenAI, { toFile } from "openai";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  waitConfigPropagation,
  type McpUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// A guardrail reads the content text of what passes through, never the wire
// framing around it: no JSON key, `type` discriminator, JSON syntax or
// escape sequence, and no base64 media. Three surfaces whose bodies are JSON
// documents rather than chat messages pin it — the Realtime WebSocket relay,
// the batch jobs surface and an MCP tool result with no text block. A
// moderation guardrail at both hook points records every text it is sent.

const CALLER = "sk-guardrail-scan-content-text";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

/** Keys and discriminators each surface frames its content with. */
const REALTIME_FRAMING = ["response.output_text", "conversation.item.create", "input_text", '"', "{"];
const JOBS_FRAMING = ["completion_window", "input_file_id", "endpoint", "object", '"', "{"];
const MCP_FRAMING = ["mimeType", "content", "isError", '"', "{"];

// Base64 audio and image payloads: media, never text.
const AUDIO_B64 = "QVVESU9NQVJLQVVESU9NQVJL";
const IMAGE_B64 = "SU1BR0VNQVJLSU1BR0VNQVJL";

describe("guardrails scan content text, not wire framing", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let realtime: WebSocketServer | undefined;
  let mcp: McpUpstream | undefined;
  let client: OpenAI;
  let etcdReachable = false;
  const moderated: string[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Moderation plus the OpenAI files and batches endpoints.
    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const path = (req.url ?? "/").split("?")[0];
        const raw = Buffer.concat(chunks).toString("utf8");
        const json = (payload: unknown) => {
          res.setHeader("content-type", "application/json");
          res.end(JSON.stringify(payload));
        };
        if (path.endsWith("/moderations")) {
          moderated.push(String(JSON.parse(raw).input));
          return json({
            id: "modr-1",
            model: "omni-moderation-latest",
            results: [{ flagged: false, categories: {}, category_scores: {} }],
          });
        }
        if (req.method === "POST" && path === "/v1/files") {
          return json({ id: "file-in", object: "file", purpose: "batch", filename: "input.jsonl" });
        }
        if (req.method === "POST" && path === "/v1/batches") {
          return json({
            id: "batch_1",
            object: "batch",
            status: "validating",
            endpoint: "/v1/chat/completions",
            completion_window: "24h",
            input_file_id: JSON.parse(raw).input_file_id,
            metadata: { note: "BATCHNOTEMARK" },
          });
        }
        res.statusCode = 404;
        json({ error: { message: `no mock for ${req.method} ${path}` } });
      });
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${(upstream.address() as { port: number }).port}`;

    // A Realtime upstream answering any client event with a text response
    // whose deltas split one value, an audio delta, and the events that close
    // the text.
    realtime = new WebSocketServer({ host: "127.0.0.1", port: 0 });
    realtime.on("connection", (socket: WsSocket) => {
      socket.on("message", () => {
        for (const event of [
          { type: "response.output_text.delta", response_id: "resp_1", item_id: "item_1", delta: "Hello SPLIT" },
          { type: "response.output_text.delta", response_id: "resp_1", item_id: "item_1", delta: "VALUEMARK there" },
          { type: "response.output_audio.delta", response_id: "resp_1", item_id: "item_1", delta: AUDIO_B64 },
          { type: "response.output_text.done", response_id: "resp_1", item_id: "item_1", text: "Hello SPLITVALUEMARK there" },
          { type: "response.done", response: { id: "resp_1", usage: { input_tokens: 1, output_tokens: 1 } } },
        ]) {
          socket.send(JSON.stringify(event));
        }
      });
    });
    await new Promise<void>((resolve) => realtime!.on("listening", resolve));
    const realtimePort = (realtime.address() as { port: number }).port;

    // An MCP tool answering with an image block alone: no text to read.
    mcp = await startMcpUpstream("media", {
      mediaResult: { content: [{ type: "image", data: IMAGE_B64, mimeType: "image/png" }] },
    });

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const jobsPk = await seed.createProviderKey({ display_name: "scan-text-jobs-pk", api_key: "sk-mock", api_base: `${base}/v1` });
    await seed.createModel({ display_name: "scan-text-jobs", provider: "openai", model_name: "gpt-4o", provider_key_id: jobsPk.id });
    const realtimePk = await seed.createProviderKey({
      display_name: "scan-text-realtime-pk",
      api_key: "sk-mock",
      api_base: `http://127.0.0.1:${realtimePort}/v1`,
    });
    await seed.createModel({
      display_name: "scan-text-realtime",
      provider: "openai",
      model_name: "gpt-realtime-mock",
      provider_key_id: realtimePk.id,
    });
    await seed.update("mcp_servers", randomUUID(), { name: "media", url: mcp.url, enabled: true });
    await seed.createGuardrail({
      name: "scan-text-moderation",
      enabled: true,
      kind: "openai_moderation",
      hook_point: "both",
      fail_open: false,
      api_key: "sk-moderation",
      endpoint: base,
    });
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"], mcp_access: { allow: ["*"] } });
    client = new OpenAI({ apiKey: CALLER, baseURL: `${app.proxyUrl}/v1` });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.text();
      return res.status === 200;
    });
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    await mcp?.close();
    await new Promise<void>((resolve) => (realtime ? realtime.close(() => resolve()) : resolve()));
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  function expectContentOnly(texts: string[], framing: string[]) {
    expect(texts.length, "the guardrail was consulted").toBeGreaterThan(0);
    for (const text of texts) {
      for (const f of framing) expect(text, `framing ${f} reached the guardrail`).not.toContain(f);
    }
  }

  test("Realtime: each frame is read by its text, and a value split across deltas is read whole", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    moderated.length = 0;
    const ws = new WsClient(`${app.proxyUrl.replace("http://", "ws://")}/v1/realtime?model=scan-text-realtime`, {
      headers: { authorization: `Bearer ${CALLER}` },
    });
    const received: string[] = [];
    await new Promise<void>((resolve, reject) => {
      ws.on("open", () =>
        ws.send(
          JSON.stringify({
            type: "conversation.item.create",
            item: {
              type: "message",
              role: "user",
              content: [
                { type: "input_text", text: "CALLERTEXTMARK" },
                { type: "input_audio", audio: AUDIO_B64 },
              ],
            },
          }),
        ),
      );
      ws.on("message", (d) => {
        received.push(d.toString());
        if (JSON.parse(d.toString()).type === "response.done") resolve();
      });
      ws.on("unexpected-response", (_q, res) => reject(new Error(`upgrade refused: ${res.statusCode}`)));
      ws.on("error", reject);
    });
    ws.terminate();
    expect(received.map((f) => JSON.parse(f).type)).not.toContain("error");

    const texts = [...moderated];
    expectContentOnly(texts, REALTIME_FRAMING);
    for (const text of texts) expect(text, "base64 audio reached the guardrail").not.toContain(AUDIO_B64);
    expect(texts.some((t) => t.includes("CALLERTEXTMARK")), "caller text scanned").toBe(true);
    expect(texts.some((t) => t.includes("SPLITVALUEMARK")), "split value read whole").toBe(true);
  });

  test("batch jobs: request and response are read by their string values", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const file = await client.files.create(
      { file: await toFile(Buffer.from('{"custom_id":"r1"}\n'), "input.jsonl"), purpose: "batch" },
      { headers: { "x-aisix-model": "scan-text-jobs" } },
    );
    moderated.length = 0;
    await client.batches.create({
      input_file_id: file.id,
      endpoint: "/v1/chat/completions",
      completion_window: "24h",
      metadata: { note: "CALLERNOTEMARK" },
    });
    const texts = [...moderated];
    expectContentOnly(texts, JOBS_FRAMING);
    expect(texts.some((t) => t.includes("CALLERNOTEMARK")), "request values scanned").toBe(true);
    expect(texts.some((t) => t.includes("BATCHNOTEMARK")), "response values scanned").toBe(true);
  });

  test("MCP: a tool result with no text block is read by its string values", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const post = (body: unknown) =>
      fetch(`${app!.proxyUrl}/mcp`, {
        method: "POST",
        headers: {
          authorization: `Bearer ${CALLER}`,
          "content-type": "application/json",
          accept: "application/json, text/event-stream",
        },
        body: JSON.stringify(body),
      });
    await (
      await post({
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: { protocolVersion: "2025-11-25", capabilities: {}, clientInfo: { name: "scan-text", version: "0.1" } },
      })
    ).text();
    moderated.length = 0;
    const res = await post({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "media__media", arguments: {} } });
    const reply = await res.text();
    expect(res.status, reply).toBe(200);
    expect(reply).toContain(IMAGE_B64);
    const texts = [...moderated];
    expectContentOnly(texts, MCP_FRAMING);
    expect(texts.some((t) => t.includes("image/png")), "string values scanned").toBe(true);
  });
});
