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

/** Ids the caller and the upstream name a session's events, items and calls by. */
const REALTIME_IDS = ["evt_4111", "item_4222", "call_4333", "resp_1", "item_1"];
/** Keys, discriminators and ids each surface frames its content with. */
const REALTIME_FRAMING = ["response.output_text", "conversation.item.create", "input_text", '"', "{", ...REALTIME_IDS];
const JOBS_FRAMING = ["completion_window", "input_file_id", "endpoint", "object", '"', "{"];
const MCP_FRAMING = ["mimeType", "content", "isError", '"', "{"];

// Base64 audio and image payloads: media, never text.
const AUDIO_B64 = "QVVESU9NQVJLQVVESU9NQVJL";
const IMAGE_B64 = "SU1BR0VNQVJLSU1BR0VNQVJL";
/** What an MCP result of media, a binary resource and a link carries: framing. */
const MCP_MEDIA_FRAMING = [IMAGE_B64, AUDIO_B64, "image/png", "audio/wav", "file:///", "linkedname", "resource_link", "user", "0.5"];
const FRAMING_KEYWORDS = ["image/png", "linkedname", "mimeType"];

describe("guardrails scan content text, not wire framing", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let realtime: WebSocketServer | undefined;
  let mcp: McpUpstream | undefined;
  let odd: McpUpstream | undefined;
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
        if (path === "/v1/chat/completions") {
          return json({
            id: "chatcmpl-1",
            object: "chat.completion",
            model: "gpt-4o",
            choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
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
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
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
          {
            type: "response.function_call_arguments.done",
            event_id: "evt_4111",
            response_id: "resp_1",
            item_id: "item_4222",
            call_id: "call_4333",
            arguments: "{}",
          },
          {
            type: "response.done",
            response: {
              id: "resp_1",
              output: [{ id: "item_4222", type: "function_call", call_id: "call_4333", name: "lookup", arguments: "{}" }],
              usage: { input_tokens: 1, output_tokens: 1 },
            },
          },
        ]) {
          socket.send(JSON.stringify(event));
        }
      });
    });
    await new Promise<void>((resolve) => realtime!.on("listening", resolve));
    const realtimePort = (realtime.address() as { port: number }).port;

    // An MCP tool answering with media, a binary resource and a link alone:
    // no text to read.
    mcp = await startMcpUpstream("media", {
      mediaResult: {
        content: [
          { type: "image", data: IMAGE_B64, mimeType: "image/png", annotations: { audience: ["user"], priority: 0.5 } },
          { type: "audio", data: AUDIO_B64, mimeType: "audio/wav" },
          { type: "resource", resource: { uri: "file:///blob.bin", mimeType: "application/octet-stream", blob: IMAGE_B64 } },
          { type: "resource_link", uri: "file:///linked.txt", name: "linkedname", mimeType: "text/plain", size: 7 },
        ],
      },
    });
    // One answering beside its image with numbers alone.
    odd = await startMcpUpstream("odd", {
      mediaResult: {
        content: [{ type: "image", data: IMAGE_B64, mimeType: "image/png" }],
        structuredContent: { count: 987654 },
      },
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
    await seed.update("mcp_servers", randomUUID(), { name: "odd", url: odd.url, enabled: true });
    // A keyword rule on what is framing alone: a result is never refused for it.
    await seed.createGuardrail({
      name: "scan-text-framing-keyword",
      enabled: true,
      kind: "keyword",
      hook_point: "output",
      patterns: FRAMING_KEYWORDS.map((value) => ({ kind: "literal", value })),
    });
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
    await odd?.close();
    await new Promise<void>((resolve) => (realtime ? realtime.close(() => resolve()) : resolve()));
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  function expectContentOnly(texts: string[], framing: string[]) {
    expect(texts.length, "the guardrail was consulted").toBeGreaterThan(0);
    for (const text of texts) {
      for (const f of framing) expect(text, `framing ${f} reached the guardrail`).not.toContain(f);
    }
  }

  test("chat: text written as content blocks is sent to the guardrail once", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const image = { type: "image_url" as const, image_url: { url: `data:image/png;base64,${IMAGE_B64}` } };
    const ask = async (content: OpenAI.ChatCompletionContentPart[]) => {
      moderated.length = 0;
      await client.chat.completions.create({ model: "scan-text-jobs", messages: [{ role: "user", content }] });
      return [...moderated];
    };
    expect(await ask([{ type: "text", text: "What is in this picture?" }, image])).toEqual(["What is in this picture?", "ok"]);
    expect(await ask([{ type: "text", text: "Compare these:" }, image, { type: "text", text: "and explain." }])).toEqual([
      "Compare these:\nand explain.",
      "ok",
    ]);
  });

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
            event_id: "evt_4111",
            previous_item_id: "item_4222",
            item: {
              id: "item_1",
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
    expect(texts, "a frame with nothing to read is not sent out").not.toContain("");
    expect(texts.some((t) => t.includes("CALLERTEXTMARK")), "caller text scanned").toBe(true);
    expect(texts.some((t) => t.includes("SPLITVALUEMARK")), "split value read whole").toBe(true);
  });

  /** Send one frame and collect what the guardrail read until the answer ends. */
  async function realtimeScan(frame: string): Promise<string[]> {
    moderated.length = 0;
    const ws = new WsClient(`${app!.proxyUrl.replace("http://", "ws://")}/v1/realtime?model=scan-text-realtime`, {
      headers: { authorization: `Bearer ${CALLER}` },
    });
    await new Promise<void>((resolve, reject) => {
      ws.on("open", () => ws.send(frame));
      ws.on("message", (d) => {
        if (JSON.parse(d.toString()).type === "response.done") resolve();
      });
      ws.on("error", reject);
    });
    ws.terminate();
    return [...moderated];
  }

  test("Realtime: caller metadata is read under any key, an id's included", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const texts = await realtimeScan(
      JSON.stringify({
        type: "response.create",
        event_id: "evt_4111",
        response: { metadata: { item_id: "METADATAMARK", id: "METADATAIDMARK" } },
      }),
    );
    expectContentOnly(texts, REALTIME_FRAMING);
    expect(texts.some((t) => t.includes("METADATAMARK") && t.includes("METADATAIDMARK"))).toBe(true);
  });

  test("Realtime: the text beside a large inline image is read decoded, the image is not", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const image = IMAGE_B64.repeat(12_000);
    const frame = JSON.stringify({
      type: "conversation.item.create",
      item: {
        type: "message",
        role: "user",
        content: [
          { type: "input_image", image_url: `data:image/png;base64,${image}` },
          { type: "input_text", text: "ESCAPED" },
        ],
      },
    }).replace("ESCAPED", "\\u7981\\u6b62\\u8bcd");
    expect(frame.length).toBeGreaterThan(256 * 1024);
    const texts = await realtimeScan(frame);
    expect(texts.some((t) => t.includes("禁止词"))).toBe(true);
    for (const text of texts) expect(text).not.toContain(IMAGE_B64);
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

  async function callTool(name: string): Promise<string> {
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
    const res = await post({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name, arguments: {} } });
    const reply = await res.text();
    expect(res.status, reply).toBe(200);
    return reply;
  }

  test("MCP: a tool result of media, binary resources and links has no text to read", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const reply = await callTool("media__media");
    expect(reply, "not refused").not.toContain("guardrail");
    expect(reply).toContain(IMAGE_B64);
    for (const text of moderated) {
      for (const f of MCP_MEDIA_FRAMING) expect(text, `framing ${f} reached the guardrail`).not.toContain(f);
    }
  });

  test("MCP: a tool result whose only content is numbers is read by them", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const reply = await callTool("odd__media");
    expect(reply, "not refused").not.toContain("guardrail");
    const texts = [...moderated];
    expectContentOnly(texts, [...MCP_FRAMING, ...MCP_MEDIA_FRAMING]);
    expect(texts.some((t) => t.includes("987654")), "number values scanned").toBe(true);
  });
});
