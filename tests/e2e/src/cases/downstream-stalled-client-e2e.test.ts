import { createHash } from "node:crypto";
import { once } from "node:events";
import { createServer, type Server, type ServerResponse } from "node:http";
import { connect as connectHttp2 } from "node:http2";
import { connect, type AddressInfo, type Socket } from "node:net";
import { setTimeout as sleep } from "node:timers/promises";
import { WebSocket, WebSocketServer } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { spawnApp, waitConfigPropagation, waitForLogLine, type SpawnedApp } from "../harness/index.js";

// E2E: clients that stop taking part in a request, over real sockets.
//
//   - A request body that stops arriving is answered 408 after
//     `downstream.request_body_stall_timeout_secs`; one that keeps arriving
//     slowly is served however long it takes.
//   - A response nobody reads is given up after
//     `downstream.write_stall_timeout_secs`, which ends the upstream call;
//     a slow reader and a silent upstream are not, on a Realtime session
//     as well.
//   - A request answered before its body was read keeps its connection: the
//     rest of the upload is taken.

const CALLER = "sk-stalled-client";
const STALL_S = 2;
const HEADERS = { authorization: `Bearer ${CALLER}`, "content-type": "application/json" };
const FLOOD_CHUNKS = 200;
// 64 MiB. By default, Linux lets the socket buffers on the way take up to 40 MiB.
const HUGE_CHUNKS = 1024;
const CHUNK_TEXT = "x".repeat(64 * 1024);

const sse = (content: string) =>
  `data: ${JSON.stringify({
    id: "c",
    object: "chat.completion.chunk",
    created: 1,
    model: "m",
    choices: [{ index: 0, delta: { content }, finish_reason: null }],
  })}\n\n`;

/** How long the last `flood` or `huge` had gone on when it wrote its latest part. */
let wroteForMs = 0;

/** `flood` and `huge` stream as fast as they are taken; `silent` pauses for twice the stall limit. */
async function answer(prompt: string, res: ServerResponse): Promise<void> {
  if (prompt === "plain") {
    res.writeHead(200, { "content-type": "application/json" }).end(
      JSON.stringify({
        id: "c",
        object: "chat.completion",
        created: 1,
        model: "m",
        choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );
    return;
  }
  res.writeHead(200, { "content-type": "text/event-stream" });
  if (prompt === "silent") {
    res.write(sse("before"));
    await sleep(STALL_S * 2_000);
    res.write(sse("after"));
  } else {
    const chunks = prompt === "huge" ? HUGE_CHUNKS : FLOOD_CHUNKS;
    const startedAt = Date.now();
    for (let i = 0; i < chunks && !res.destroyed; i++) {
      wroteForMs = Date.now() - startedAt;
      if (!res.write(sse(CHUNK_TEXT))) await Promise.race([once(res, "drain"), once(res, "close")]);
    }
  }
  res.end("data: [DONE]\n\n");
}

describe("downstream: a client that stops taking part", () => {
  let app: SpawnedApp;
  let upstream: Server;
  /** When each upstream call was cut before it finished. */
  const cutAt: number[] = [];

  beforeAll(async () => {
    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const body = JSON.parse(Buffer.concat(chunks).toString()) as { messages: Array<{ content: string }> };
        res.setMaxListeners(0);
        res.on("close", () => {
          if (!res.writableFinished) cutAt.push(Date.now());
        });
        void answer(body.messages[0].content, res).catch(() => {});
      });
    });
    // A Realtime upstream: speaks, says nothing for twice the stall limit,
    // and speaks again.
    new WebSocketServer({ server: upstream }).on("connection", async (ws) => {
      ws.send(JSON.stringify({ type: "session.created", session: { id: "s" } }));
      await sleep(STALL_S * 2_000);
      ws.send(JSON.stringify({ type: "response.output_text.delta", delta: "after" }));
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const port = (upstream.address() as AddressInfo).port;
    app = await spawnApp({
      extra: {
        downstream: { request_body_stall_timeout_secs: STALL_S, write_stall_timeout_secs: STALL_S },
      },
      resourcesFile: `
_format_version: "2"
provider_keys:
  - id: 00000000-0000-4000-8000-000000000001
    display_name: pk
    provider: openai
    adapter: openai
    api_key: sk-mock
    api_base: http://127.0.0.1:${port}/v1
models:
  - id: 00000000-0000-4000-8000-000000000002
    display_name: m
    provider: openai
    model_name: gpt-4o-mini
    provider_key_id: 00000000-0000-4000-8000-000000000001
api_keys:
  - id: 00000000-0000-4000-8000-000000000003
    key_hash: ${createHash("sha256").update(CALLER).digest("hex")}
    allow_all_models: true
`,
    });
  });

  afterAll(async () => {
    await app?.exit();
    upstream?.closeAllConnections();
    upstream?.close();
  });

  const chatBody = (prompt: string, stream = true) =>
    JSON.stringify({ model: "m", stream, messages: [{ role: "user", content: prompt }] });

  const head = (path: string, length: number, key = CALLER) =>
    `POST ${path} HTTP/1.1\r\nHost: e2e\r\nAuthorization: Bearer ${key}\r\n` +
    `Content-Type: application/json\r\nContent-Length: ${length}\r\n\r\n`;

  /** A connected socket, with everything it received and whether it has closed. */
  async function dial(): Promise<{ socket: Socket; received: () => string; closed: Promise<unknown> }> {
    const socket = connect(Number(new URL(app.proxyUrl).port), "127.0.0.1");
    let received = "";
    socket.on("data", (d: Buffer) => (received += d.toString("latin1")));
    socket.on("error", () => {});
    const closed = new Promise((resolve) => socket.once("close", resolve));
    await once(socket, "connect");
    return { socket, received: () => received, closed };
  }

  test("a request body that stops arriving is answered 408 on HTTP/1.1 and HTTP/2", async () => {
    const body = chatBody("plain", false);
    const { socket, received, closed } = await dial();
    const startedAt = Date.now();
    socket.write(head("/v1/chat/completions", body.length) + body.slice(0, 20));
    await closed;
    expect(Date.now() - startedAt).toBeGreaterThanOrEqual(STALL_S * 1000);
    expect(received()).toMatch(/^HTTP\/1\.1 408 /);
    expect(received().toLowerCase()).toContain("connection: close");
    expect(received()).toContain('"type":"invalid_request_error"');

    const session = connectHttp2(app.proxyUrl);
    try {
      const stream = session.request({ ":method": "POST", ":path": "/v1/chat/completions", ...HEADERS });
      stream.write(body.slice(0, 20));
      const [headers] = (await once(stream, "response")) as [Record<string, unknown>];
      expect(headers[":status"]).toBe(408);
      stream.close();
    } finally {
      session.destroy();
    }

    // One access-log line each, filed as the timeout.
    await fetch(`${app.proxyUrl}/after-the-stalls`);
    await waitForLogLine(app, (l) => l.includes("/after-the-stalls"), "the request after the stalls");
    const lines = app.output().split("\n").filter((l) => l.includes("proxy request completed") && l.includes("/v1/chat"));
    expect(lines.map((l) => /status_code=(\d+)/.exec(l)?.[1])).toEqual(["408", "408"]);
  }, 30_000);

  test("a request body that keeps arriving slowly is served", async () => {
    const body = chatBody("plain", false);
    const { socket, received } = await dial();
    socket.write(head("/v1/chat/completions", body.length));
    const step = Math.ceil(body.length / 6);
    for (let at = 0; at < body.length; at += step) {
      await sleep(STALL_S * 500);
      socket.write(body.slice(at, at + step));
    }
    await waitConfigPropagation(async () => received().includes("\r\n\r\n"));
    expect(received()).toMatch(/^HTTP\/1\.1 200 /);
    socket.destroy();
  }, 30_000);

  test("a response nobody reads ends its upstream call", async () => {
    // Not `flood`: the socket buffers can take all of it, and an upstream that
    // is done has no call left to cut.
    const body = chatBody("huge");
    const { socket } = await dial();
    socket.pause();
    const cuts = cutAt.length;
    const startedAt = Date.now();
    socket.write(head("/v1/chat/completions", body.length) + body);
    await waitConfigPropagation(async () => cutAt.length > cuts, 15_000);
    expect(cutAt[cuts] - startedAt).toBeGreaterThanOrEqual(STALL_S * 1000);
    // The gateway did not read on for a client that does not.
    expect(wroteForMs).toBeLessThan(STALL_S * 750);
    socket.destroy();

    // HTTP/2: the client keeps reading another stream on the connection.
    const session = connectHttp2(app.proxyUrl);
    try {
      const unread = session.request({ ":method": "POST", ":path": "/v1/chat/completions", ...HEADERS });
      unread.end(body);
      unread.on("error", () => {});
      await once(unread, "response");
      const before = cutAt.length;
      const silent = session.request({ ":method": "POST", ":path": "/v1/chat/completions", ...HEADERS });
      silent.end(chatBody("silent"));
      let text = "";
      silent.on("data", (d: Buffer) => (text += d.toString()));
      await once(silent, "end");
      expect(text).toContain("after");
      expect(text).toContain("[DONE]");
      await waitConfigPropagation(async () => cutAt.length > before, 15_000);
      expect(wroteForMs).toBeLessThan(STALL_S * 750);
    } finally {
      session.destroy();
    }
  }, 60_000);

  test("a slow reader and a silent upstream are not cut", async () => {
    const read = async (prompt: string, pauseMs: number) => {
      const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
        method: "POST",
        headers: HEADERS,
        body: chatBody(prompt),
      });
      let tail = "";
      let bytes = 0;
      for await (const chunk of res.body!) {
        bytes += chunk.length;
        tail = (tail + Buffer.from(chunk).toString("latin1")).slice(-64);
        if (pauseMs) await sleep(pauseMs);
      }
      return { tail, bytes };
    };
    const startedAt = Date.now();
    const [slow, silent] = await Promise.all([read("flood", 25), read("silent", 0)]);
    expect(silent.tail).toContain("[DONE]");
    expect(slow.tail).toContain("[DONE]");
    expect(slow.bytes).toBeGreaterThan(FLOOD_CHUNKS * CHUNK_TEXT.length);
    expect(Date.now() - startedAt).toBeGreaterThan(STALL_S * 1000);
  }, 60_000);

  test("an answer given before the body was read takes the rest and keeps the connection", async () => {
    const size = 5 * 1024 * 1024;
    for (const [path, key, status] of [
      ["/v1/chat/completions", "sk-wrong", 401],
      ["/no/such/path", CALLER, 404],
    ] as const) {
      const { socket, received } = await dial();
      let failed: Error | undefined;
      socket.on("error", (e) => (failed = e));
      socket.write(head(path, size, key));
      const piece = Buffer.alloc(size / 10, "x");
      for (let i = 0; i < 10; i++) {
        if (i === 5) {
          // Answered while half of the upload is still to come.
          await waitConfigPropagation(async () => received().includes("\r\n\r\n"));
        }
        if (!socket.write(piece)) await once(socket, "drain");
      }
      const answer = new RegExp(`HTTP/1\\.1 ${status} `, "g");
      socket.write(head(path, 2, key) + "{}");
      await waitConfigPropagation(async () => received().match(answer)?.length === 2);
      expect(failed, path).toBeUndefined();
      expect(received()).toMatch(new RegExp(`^HTTP/1\\.1 ${status} `));
      expect(received().toLowerCase()).not.toContain("connection: close");
      socket.destroy();
    }
  }, 30_000);

  test("an answer to a body that has arrived keeps the connection", async () => {
    const { socket, received } = await dial();
    for (let i = 1; i <= 3; i++) {
      socket.write(head("/v1/chat/completions", 200, "sk-wrong") + "x".repeat(200));
      await waitConfigPropagation(async () => received().split("HTTP/1.1 401 ").length === i + 1);
      await sleep(100);
    }
    expect(received().toLowerCase()).not.toContain("connection: close");
    socket.destroy();
  });

  test("a Realtime session whose upstream is silent stays connected", async () => {
    const ws = new WebSocket(`${app.proxyUrl.replace(/^http/, "ws")}/v1/realtime?model=m`, {
      headers: { authorization: `Bearer ${CALLER}` },
    });
    const events: string[] = [];
    let closed = false;
    ws.on("message", (data) => events.push((JSON.parse(data.toString()) as { type: string }).type));
    ws.on("close", () => (closed = true));
    await expect
      .poll(() => events, { timeout: STALL_S * 2_000 + 10_000 })
      .toEqual(["session.created", "response.output_text.delta"]);
    expect(closed).toBe(false);
    ws.close();
  }, 30_000);
});
