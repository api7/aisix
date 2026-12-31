import { execFileSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import http2 from "node:http2";
import { connect as tcpConnect, type AddressInfo, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { connect as tlsConnect } from "node:tls";
import OpenAI from "openai";
import { WebSocketServer } from "ws";
import { afterAll, afterEach, beforeAll, describe, expect, test } from "vitest";
import {
  completeLines,
  fileId,
  keyHash,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  sumMetric,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `proxy.max_connections_per_worker`, the client connections one worker
// holds open.
//
// A TCP connection counts once, however many requests it carries. As in NGINX,
// a new connection makes some of those close that have been idle longest, once
// no more than 1/16 of the limit is free: 1/8 of the idle ones, 1 at least and
// 32 at most. If none is idle and the limit is reached, requests on the new
// one get 503 with `Retry-After: 1`, in the error format of the API they
// called. What is in progress is never touched, and the health probes are
// always answered.

const KEY = "sk-connection-limit";
const MODEL = "connection-limit";
const LIMIT = 100;
/** With this many open, the next connection finds only 1/16 of them free. */
const NEARLY_FULL = 94;
/** Places beside the limit, for 503s and probes. */
const EXTRA = 256;
/** What the upstream says to the marker `long`. */
const LONG = "x".repeat(73_000);

/** Streams its first piece, and the rest once the caller's marker is let go. */
interface HoldingUpstream {
  port: number;
  /** Markers whose request has arrived. */
  arrived: Set<string>;
  letGo(marker: string): void;
  letAllGo(): void;
  close(): Promise<void>;
}

const chunk = (content: string, finish: string | null) =>
  `data: ${JSON.stringify({
    id: "mock",
    object: "chat.completion.chunk",
    created: 1,
    model: "mock",
    choices: [{ index: 0, delta: { role: "assistant", content }, finish_reason: finish }],
  })}\n\n`;

async function startHoldingUpstream(): Promise<HoldingUpstream> {
  const arrived = new Set<string>();
  const held = new Map<string, () => void>();
  const server: Server = createServer(async (req, res) => {
    res.on("error", () => {});
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(c as Buffer);
    const body = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
    const marker: string = body.messages?.[0]?.content ?? "";
    arrived.add(marker);
    if (!body.stream) {
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          id: "mock",
          object: "chat.completion",
          created: 1,
          model: "mock",
          choices: [
            {
              index: 0,
              message: { role: "assistant", content: marker === "long" ? LONG : "done" },
              finish_reason: "stop",
            },
          ],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        }),
      );
      return;
    }
    res.setHeader("content-type", "text/event-stream");
    res.write(chunk("first", null));
    await new Promise<void>((resolve) => held.set(marker, resolve));
    res.write(chunk(` last ${marker}`, "stop"));
    res.end("data: [DONE]\n\n");
  });
  server.keepAliveTimeout = 120_000;
  // The realtime mock says nothing by itself.
  new WebSocketServer({ server });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const letGo = (marker: string) => {
    held.get(marker)?.();
    held.delete(marker);
  };
  return {
    port: (server.address() as AddressInfo).port,
    arrived,
    letGo,
    letAllGo: () => [...held.keys()].forEach(letGo),
    close: async () => {
      server.closeAllConnections();
      await new Promise((resolve) => server.close(resolve));
    },
  };
}

function resources(upstreamPort: number): string {
  return `
_format_version: "2"
provider_keys:
  - id: ${fileId("pk")}
    display_name: connection-limit-pk
    provider: openai
    adapter: openai
    api_key: sk-mock
    api_base: http://127.0.0.1:${upstreamPort}/v1
models:
  - id: ${fileId("model")}
    display_name: ${MODEL}
    provider: openai
    model_name: mock
    provider_key_id: ${fileId("pk")}
api_keys:
  - id: ${fileId("key")}
    display_name: connection-limit-caller
    key_hash: ${keyHash(KEY)}
    allowed_models: ["${MODEL}"]
`;
}

const chatBody = (marker: string, stream: boolean, padding = 0) =>
  JSON.stringify({
    model: MODEL,
    stream,
    messages: [{ role: "user", content: marker }],
    ...(padding ? { metadata: { padding: "x".repeat(padding) } } : {}),
  });

function rawRequest(path: string, body: string, headers: Record<string, string> = {}): string {
  const all = {
    host: "127.0.0.1",
    authorization: `Bearer ${KEY}`,
    ...(body
      ? { "content-type": "application/json", "content-length": String(Buffer.byteLength(body)) }
      : {}),
    ...headers,
  };
  const head = Object.entries(all).map(([name, value]) => `${name}: ${value}\r\n`);
  return `${body ? "POST" : "GET"} ${path} HTTP/1.1\r\n${head.join("")}\r\n${body}`;
}

/** One client connection, and everything it has been sent. */
class Connection {
  received = "";
  /** The gateway has ended the connection. */
  ended = false;
  private constructor(readonly socket: Socket) {
    socket.on("data", (data: Buffer) => (this.received += data.toString("latin1")));
    socket.on("end", () => (this.ended = true));
    socket.on("close", () => (this.ended = true));
    socket.on("error", () => {});
  }

  static async open(url: string): Promise<Connection> {
    const { protocol, port } = new URL(url);
    const tcp = tcpConnect({ host: "127.0.0.1", port: Number(port), allowHalfOpen: true });
    const socket: Socket =
      protocol === "https:" ? tlsConnect({ socket: tcp, rejectUnauthorized: false }) : tcp;
    const connection = new Connection(socket);
    await new Promise<void>((resolve, reject) => {
      socket.once(protocol === "https:" ? "secureConnect" : "connect", () => resolve());
      socket.once("error", reject);
    });
    return connection;
  }

  /** Whether `pred` holds of what was received, within `timeoutMs`. */
  async got(pred: (received: string) => boolean, timeoutMs = 5_000): Promise<boolean> {
    return eventually(async () => pred(this.received), timeoutMs);
  }

  /** Send a request, and resolve with the answer once `complete` says it is.
   * A part of an answer is a failure. */
  async ask(request: string, complete: (answer: string) => boolean = whole): Promise<string> {
    this.received = "";
    this.socket.write(request);
    await this.got((received) => complete(received) || this.ended);
    if (!complete(this.received)) {
      const why = this.ended ? "the connection ended" : "time is up";
      throw new Error(`${why} without a complete answer: ${JSON.stringify(this.received)}`);
    }
    return this.received;
  }

  close() {
    this.socket.destroy();
  }
}

/** Whether an answer that is no stream has arrived completely. */
function whole(answer: string): boolean {
  const end = answer.indexOf("\r\n\r\n");
  if (end < 0) return false;
  const length = header(answer, "content-length");
  if (length === undefined) return answer.endsWith("\r\n0\r\n\r\n");
  return answer.length >= end + 4 + Number(length);
}

const status = (answer: string) => Number(/^HTTP\/1\.1 (\d{3})/.exec(answer)?.[1] ?? 0);
const header = (answer: string, name: string) =>
  new RegExp(`^${name}: *(.*?)\r$`, "im").exec(answer)?.[1];
/** The JSON of an answer, which is in one chunk if it is chunked. */
const body = (answer: string) => {
  const sent = answer.slice(answer.indexOf("\r\n\r\n") + 4);
  return JSON.parse(sent.slice(sent.indexOf("{"), sent.lastIndexOf("}") + 1));
};

async function eventually(pred: () => Promise<boolean>, timeoutMs = 5_000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (!(await pred())) {
    if (Date.now() >= deadline) return false;
    await new Promise((r) => setTimeout(r, 20));
  }
  return true;
}

const CONNECTIONS = "aisix_proxy_connections";
const OVER_LIMIT = "aisix_proxy_connections_over_limit_total";

describe("connection limit of a proxy worker", () => {
  let upstream: HoldingUpstream;
  let app: SpawnedApp;
  let httpUrl: string;
  let httpsUrl: string;
  let dir: string;
  const open: Array<{ close(): void }> = [];

  const connect = async (url = httpUrl) => {
    const connection = await Connection.open(url);
    open.push(connection);
    return connection;
  };
  const connections = async (state: string) =>
    sumMetric(await scrapeMetrics(app.metricsUrl), CONNECTIONS, { state });
  /** Start a stream over a connection of its own, and wait for its first piece. */
  const stream = async (marker: string) => {
    const connection = await connect();
    connection.socket.write(rawRequest("/v1/chat/completions", chatBody(marker, true)));
    expect(await connection.got((r) => r.includes("first")), `${marker}: ${connection.received}`).toBe(true);
    return connection;
  };
  /** Streams on `count` connections. Those near the limit come one by one:
   * a connection that has not sent its request yet makes room there too. */
  const fill = async (name: string, count = LIMIT) => {
    const marker = (_: unknown, i: number) => `${name}-${i}-end`;
    const markers = Array.from({ length: count }, marker);
    const others = (await connections("busy")) + (await connections("idle"));
    const atOnce = Math.max(NEARLY_FULL - others, 0);
    const streams = await Promise.all(markers.slice(0, atOnce).map(stream));
    for (const late of markers.slice(atOnce)) streams.push(await stream(late));
    return streams;
  };

  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), "aisix-connection-limit-e2e-"));
    const [cert_file, key_file] = [join(dir, "server.crt"), join(dir, "server.key")];
    execFileSync(
      "openssl",
      ["req", "-x509", "-newkey", "rsa:2048", "-keyout", key_file, "-out", cert_file, "-days", "1",
        "-nodes", "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"],
      { stdio: "ignore" },
    );
    upstream = await startHoldingUpstream();
    app = await spawnApp({
      resourcesFile: resources(upstream.port),
      proxyListeners: [{}, { tls: { cert_file, key_file } }],
      workers: 1,
      maxConnectionsPerWorker: LIMIT,
      logLevel: "info",
    });
    [httpUrl, httpsUrl] = app.proxyUrls;
  }, 60_000);

  afterEach(async () => {
    upstream.letAllGo();
    for (const connection of open.splice(0)) connection.close();
    // Nothing stays counted, whatever the case did.
    for (const state of ["busy", "idle"]) {
      expect(await eventually(async () => (await connections(state)) === 0), state).toBe(true);
    }
  }, 20_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    if (dir) await rm(dir, { recursive: true, force: true });
  });

  test("a connection beyond the limit gets 503, and the requests in progress are not touched", async () => {
    const streams = await fill("full");
    const before = await scrapeMetrics(app.metricsUrl);
    expect(sumMetric(before, CONNECTIONS, { state: "busy", worker: "0" })).toBe(LIMIT);
    expect(sumMetric(before, "aisix_proxy_connections_limit")).toBe(LIMIT);

    const started = Date.now();
    const chat = await (await connect()).ask(
      rawRequest("/v1/chat/completions", chatBody("refused-chat", false)),
    );
    expect(Date.now() - started).toBeLessThan(1_000);
    expect(status(chat)).toBe(503);
    expect(header(chat, "retry-after")).toBe("1");
    expect(header(chat, "connection")).toBe("close");
    expect(body(chat).error).toMatchObject({
      type: "overloaded_error",
      code: "connection_limit_exceeded",
    });
    expect(body(chat).error.message).toMatch(/connection limit/);
    expect(body(chat).error.message).not.toMatch(/127\.0\.0\.1|worker/);

    const messages = await (await connect(httpsUrl)).ask(
      rawRequest("/v1/messages", chatBody("refused-messages", false)),
    );
    expect(status(messages)).toBe(503);
    expect(header(messages, "retry-after")).toBe("1");
    expect(body(messages)).toMatchObject({ type: "error", error: { type: "overloaded_error" } });

    const gemini = await (await connect()).ask(
      rawRequest(`/v1beta/models/${MODEL}:generateContent`, chatBody("refused-gemini", false)),
    );
    expect(status(gemini)).toBe(503);
    expect(body(gemini).error).toMatchObject({ code: 503, status: "UNAVAILABLE" });

    // An official client sees an answer it knows, not a broken connection.
    const sdk = new OpenAI({ baseURL: `${httpUrl}/v1`, apiKey: KEY, maxRetries: 0 });
    const failure = await sdk.chat.completions
      .create({ model: MODEL, messages: [{ role: "user", content: "refused-sdk" }] })
      .then(
        () => undefined,
        (e: unknown) => e as InstanceType<typeof OpenAI.APIError>,
      );
    expect(failure).toBeInstanceOf(OpenAI.APIError);
    expect(failure!.status).toBe(503);
    expect(failure!.code).toBe("connection_limit_exceeded");

    // The refused requests are counted, and never reached the upstream.
    const after = await scrapeMetrics(app.metricsUrl);
    expect(metricDelta(before, after, OVER_LIMIT, { result: "refused_503", worker: "0" })).toBe(4);
    expect(metricDelta(before, after, OVER_LIMIT, (l) => l.result !== "refused_503")).toBe(0);
    expect(metricDelta(before, after, "aisix_proxy_requests_total", { status: "503" })).toBe(4);
    expect([...upstream.arrived].filter((marker) => marker.startsWith("refused"))).toEqual([]);

    // One that is done makes room for one.
    upstream.letGo("full-7-end");
    expect(await streams[7].got((r) => r.includes("[DONE]"))).toBe(true);
    const next = await (await connect()).ask(
      rawRequest("/v1/chat/completions", chatBody("served-after-all", false)),
    );
    expect(status(next)).toBe(200);

    upstream.letAllGo();
    for (const [i, connection] of streams.entries()) {
      expect(await connection.got((r) => r.includes(` last full-${i}-end`) && r.includes("[DONE]"))).toBe(true);
    }

    // The log says it once for all of them, and not request by request.
    const warning = "proxy.max_connections_per_worker connections are not enough";
    const line = await waitForLogLine(app, (l) => l.includes(warning), "the warning");
    expect(line).toMatch(/WARN/);
    expect(line).toMatch(/workers="?0"?/);
    expect(line).toMatch(new RegExp(`limit=${LIMIT}\\b`));
    const served = header(next, "x-aisix-request-id")!;
    await waitForLogLine(app, (l) => l.includes(served), "the served request's line");
    const refused = [chat, messages, gemini].map((answer) => header(answer, "x-aisix-request-id")!);
    expect(refused.every(Boolean)).toBe(true);
    expect(completeLines(app).filter((l) => refused.some((id) => l.includes(id)))).toEqual([]);
    expect(completeLines(app).filter((l) => l.includes(warning))).toHaveLength(1);
  }, 60_000);

  test("a client that retries gets its answer once there is room, and the 503 if there is none", async () => {
    await fill("retries");
    // As it comes, the official client tries two more times.
    const sdk = new OpenAI({ baseURL: `${httpUrl}/v1`, apiKey: KEY });
    const ask = (marker: string) =>
      sdk.chat.completions
        .create({ model: MODEL, messages: [{ role: "user", content: marker }] })
        .then(
          (answer) => ({ text: answer.choices[0].message.content, status: 200 }),
          (e: InstanceType<typeof OpenAI.APIError>) => ({ text: String(e.code), status: e.status }),
        );
    const refused = async (since: Awaited<ReturnType<typeof scrapeMetrics>>) =>
      metricDelta(since, await scrapeMetrics(app.metricsUrl), OVER_LIMIT, { result: "refused_503" });

    let before = await scrapeMetrics(app.metricsUrl);
    const started = Date.now();
    expect(await ask("never-free")).toEqual({ text: "connection_limit_exceeded", status: 503 });
    expect(await refused(before)).toBe(3);
    // It has waited as `Retry-After` says, twice.
    expect(Date.now() - started).toBeGreaterThanOrEqual(1_900);
    expect(upstream.arrived.has("never-free")).toBe(false);

    before = await scrapeMetrics(app.metricsUrl);
    const answer = ask("free-later");
    expect(await eventually(async () => (await refused(before)) === 1)).toBe(true);
    upstream.letGo("retries-0-end");
    expect(await answer).toEqual({ text: "done", status: 200 });
    expect(await refused(before)).toBe(1);
    // The others are as before.
    expect(await connections("busy")).toBe(LIMIT - 1);
  }, 60_000);

  test("health probes are answered while the worker is full, however many connections say nothing", async () => {
    await fill("probes");
    const before = await scrapeMetrics(app.metricsUrl);
    const silent: Connection[] = [];
    for (let i = 0; i < EXTRA + 40; i += 1) silent.push(await connect());
    for (const url of [httpUrl, httpsUrl]) {
      for (const path of ["/livez", "/readyz"]) {
        const answer = await (await connect(url)).ask(rawRequest(path, ""));
        expect(status(answer), `${url}${path}`).toBe(200);
      }
    }
    const after = await scrapeMetrics(app.metricsUrl);
    // The newest get the extra places, at the cost of the oldest.
    expect(
      metricDelta(before, after, OVER_LIMIT, { result: "closed_without_answer" }),
    ).toBeGreaterThanOrEqual(silent.length - EXTRA);
    expect(await eventually(async () => silent[0].ended)).toBe(true);
    expect(silent[silent.length - 1].ended).toBe(false);
    // A client that got no 503 is not counted as if it had.
    expect(metricDelta(before, after, OVER_LIMIT, { result: "refused_503" })).toBe(0);
    expect(metricDelta(before, after, "aisix_proxy_requests_total", { status: "503" })).toBe(0);
  }, 60_000);

  test.each(["http", "https"])("the %s connections that have been idle longest make room for a new one", async (scheme) => {
    const models = rawRequest("/v1/models", "");
    const idle: Connection[] = [];
    for (let i = 0; i < NEARLY_FULL; i += 1) {
      idle.push(await connect(scheme === "https" ? httpsUrl : httpUrl));
    }
    // Used in another order than they were opened in, so that age alone
    // does not pick the right ones.
    const order = [...idle.slice(40), ...idle.slice(0, 40)];
    for (const connection of order) expect(status(await connection.ask(models))).toBe(200);
    expect(await connections("idle")).toBe(NEARLY_FULL);
    const before = await scrapeMetrics(app.metricsUrl);

    const chat = rawRequest("/v1/chat/completions", chatBody("newcomer", false));
    // 1/8 of them, and after that there is room enough for the others.
    const closed = Math.floor(NEARLY_FULL / 8);
    for (let i = 0; i < closed; i += 1) expect(status(await (await connect()).ask(chat))).toBe(200);
    expect(await eventually(async () => order.slice(0, closed).every((c) => c.ended))).toBe(true);
    expect(order.slice(closed).filter((c) => c.ended)).toHaveLength(0);
    // The others are as good as before.
    expect(status(await order[closed].ask(models))).toBe(200);

    const after = await scrapeMetrics(app.metricsUrl);
    expect(metricDelta(before, after, OVER_LIMIT, { result: "idle_closed" })).toBe(closed);
    expect(metricDelta(before, after, OVER_LIMIT, (l) => l.result !== "idle_closed")).toBe(0);
  }, 60_000);

  test("a connection that sends no request makes room, one that is sending does not", async () => {
    const chat = (marker: string) => rawRequest("/v1/chat/completions", chatBody(marker, false));
    // Neither the head nor the body of these is complete.
    const sending = [await connect(), await connect()];
    const request = chat("slow-upload");
    const cuts = [10, request.indexOf("\r\n\r\n") + 10];
    sending.forEach((connection, i) => connection.socket.write(request.slice(0, cuts[i])));
    expect(await eventually(async () => (await connections("busy")) === 2)).toBe(true);
    const silent: Connection[] = [];
    // Half of them have done their TLS handshake.
    for (let i = 2; i < NEARLY_FULL; i += 1) silent.push(await connect(i % 2 ? httpsUrl : httpUrl));
    expect(await eventually(async () => (await connections("idle")) === silent.length)).toBe(true);
    // One for each connection at least, also for those without a request.
    expect(
      sumMetric(await scrapeMetrics(app.metricsUrl), "aisix_runtime_alive_tasks", { runtime: "tpc-0" }),
    ).toBeGreaterThanOrEqual(NEARLY_FULL);

    // More than there is room for, unless the silent ones give theirs up.
    const streams = await fill("crowd", LIMIT - 2);
    expect(await eventually(async () => silent.every((c) => c.ended))).toBe(true);
    expect(streams.filter((c) => c.ended)).toHaveLength(0);
    expect(status(await (await connect()).ask(chat("one-too-many")))).toBe(503);
    for (const [i, connection] of sending.entries()) {
      expect(connection.ended).toBe(false);
      expect(status(await connection.ask(request.slice(cuts[i])))).toBe(200);
    }
  }, 60_000);

  test("a WebSocket session holds its place until it is closed", async () => {
    await fill("ws", LIMIT - 1);
    const session = await connect();
    const upgraded = await session.ask(
      rawRequest(`/v1/realtime?model=${MODEL}`, "", {
        upgrade: "websocket",
        connection: "Upgrade",
        "sec-websocket-key": randomBytes(16).toString("base64"),
        "sec-websocket-version": "13",
      }),
      (answer) => answer.includes("\r\n\r\n"),
    );
    expect(status(upgraded)).toBe(101);
    expect(await connections("busy")).toBe(LIMIT);
    const chat = rawRequest("/v1/chat/completions", chatBody("beside-the-session", false));
    expect(status(await (await connect()).ask(chat))).toBe(503);
    expect(session.ended).toBe(false);

    session.close();
    expect(await eventually(async () => (await connections("busy")) === LIMIT - 1)).toBe(true);
    expect(status(await (await connect()).ask(chat))).toBe(200);
  }, 60_000);

  test("a request is refused at once, however long its body takes, and can be sent to its end", async () => {
    await fill("upload");
    const upload = rawRequest("/v1/chat/completions", chatBody("refused-upload", false, 100_000));
    await Promise.all(
      [httpUrl, httpsUrl].map(async (url) => {
        const uploading = await connect(url);
        expect(status(await uploading.ask(upload.slice(0, 30_000)))).toBe(503);
        let failure: Error | undefined;
        uploading.socket.on("error", (e) => (failure = e));
        // Longer than the 5 seconds that a silent client gets.
        for (let sent = 30_000; sent < upload.length; sent += 10_000) {
          await new Promise((r) => setTimeout(r, 1_000));
          uploading.socket.write(upload.slice(sent, sent + 10_000));
        }
        await new Promise((r) => setTimeout(r, 200));
        expect(failure).toBeUndefined();
      }),
    );
  }, 60_000);

  test("a large request is refused with an answer, not with a broken connection", async () => {
    await fill("large");
    const large = rawRequest("/v1/chat/completions", chatBody("large", false, 1_000_000));
    for (const url of [httpUrl, httpsUrl]) {
      const answers = await Promise.all(
        Array.from({ length: 50 }, async () => (await connect(url)).ask(large)),
      );
      expect(answers.map(status)).toEqual(answers.map(() => 503));
    }
  }, 60_000);
});

describe("connection limit and HTTP/2", () => {
  let upstream: HoldingUpstream;
  let app: SpawnedApp;
  const open: Array<{ close(): void }> = [];

  beforeAll(async () => {
    upstream = await startHoldingUpstream();
    app = await spawnApp({
      resourcesFile: resources(upstream.port),
      workers: 1,
      maxConnectionsPerWorker: 1,
    });
  }, 60_000);

  afterEach(() => {
    upstream.letAllGo();
    for (const connection of open.splice(0)) connection.close();
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  const connections = async (state: string) =>
    sumMetric(await scrapeMetrics(app.metricsUrl), CONNECTIONS, { state });

  /** One HTTP/2 connection with `room` for an answer that is not read yet, and
   * requests on it. */
  const http2Client = (room = 65_535) => {
    const session = http2.connect(app.proxyUrl, { settings: { initialWindowSize: room } });
    session.on("connect", () => session.setLocalWindowSize(1 << 20));
    session.on("error", () => {});
    const client = {
      goaway: false,
      closed: false,
      close: () => session.destroy(),
      request(marker: string, stream: boolean, reads = true) {
        const sent = session.request({
          ":method": "POST",
          ":path": "/v1/chat/completions",
          authorization: `Bearer ${KEY}`,
          "content-type": "application/json",
        });
        const answer = {
          status: 0,
          retryAfter: "",
          text: "",
          done: false,
          error: "",
          cancel: () => sent.close(http2.constants.NGHTTP2_CANCEL),
          read: () => sent.on("data", (data: Buffer) => (answer.text += data.toString("utf8"))),
        };
        sent.on("response", (headers) => {
          answer.status = Number(headers[":status"]);
          answer.retryAfter = String(headers["retry-after"] ?? "");
        });
        if (reads) answer.read();
        sent.on("end", () => (answer.done = true));
        sent.on("error", (e: Error) => (answer.error = e.message));
        sent.end(chatBody(marker, stream));
        return answer;
      },
    };
    session.on("goaway", () => (client.goaway = true));
    session.on("close", () => (client.closed = true));
    open.push(client);
    return client;
  };

  test("a hundred requests on one connection need no more than a limit of 1", async () => {
    const client = http2Client();
    const streams = Array.from({ length: 100 }, (_, i) => client.request(`h2-${i}-end`, true));
    expect(await eventually(async () => streams.every((s) => s.text.includes("first")))).toBe(true);
    expect(await connections("busy")).toBe(1);

    // Another TCP connection is one too many.
    const chat = rawRequest("/v1/chat/completions", chatBody("beside-http2", false));
    const beside = await Connection.open(app.proxyUrl);
    open.push(beside);
    expect(status(await beside.ask(chat))).toBe(503);

    // Requests may end, be given up and begin, and it still is one connection.
    for (const stream of streams.slice(0, 5)) stream.cancel();
    for (let i = 5; i < 10; i += 1) upstream.letGo(`h2-${i}-end`);
    expect(await eventually(async () => streams.slice(5, 10).every((s) => s.done))).toBe(true);
    const next = Array.from({ length: 5 }, (_, i) => client.request(`h2-next-${i}`, false));
    expect(await eventually(async () => next.every((s) => s.done))).toBe(true);
    expect(next.map((s) => s.status)).toEqual(next.map(() => 200));
    expect(await connections("busy")).toBe(1);

    upstream.letAllGo();
    expect(await eventually(async () => streams.slice(5).every((s) => s.done))).toBe(true);
    streams.slice(5).forEach((s, i) => {
      expect(s).toMatchObject({ status: 200, error: "" });
      expect(s.text).toContain(` last h2-${i + 5}-end`);
      expect(s.text).toContain("[DONE]");
    });
    expect(client.goaway).toBe(false);
    expect(await eventually(async () => (await connections("idle")) === 1)).toBe(true);
    expect(await connections("busy")).toBe(0);

    // Idle now, it makes room.
    const newcomer = await Connection.open(app.proxyUrl);
    open.push(newcomer);
    expect(status(await newcomer.ask(chat))).toBe(200);
    expect(await eventually(async () => client.goaway && client.closed)).toBe(true);
  }, 60_000);

  test("a connection is not idle while its client has no room for the end of an answer", async () => {
    const client = http2Client(69_631);
    const slow = client.request("long", false, false);
    expect(await eventually(async () => slow.status === 200)).toBe(true);
    const chat = rawRequest("/v1/chat/completions", chatBody("beside-slow", false));
    for (let i = 0; i < 3; i += 1) {
      await new Promise((r) => setTimeout(r, 200));
      const beside = await Connection.open(app.proxyUrl);
      open.push(beside);
      expect(status(await beside.ask(chat))).toBe(503);
    }
    expect([await connections("busy"), await connections("idle")]).toEqual([1, 0]);

    slow.read();
    expect(await eventually(async () => slow.done || client.closed)).toBe(true);
    expect(slow.error).toBe("");
    expect(JSON.parse(slow.text).choices[0].message.content).toBe(LONG);
    expect(client.goaway).toBe(false);
    expect(await eventually(async () => (await connections("idle")) === 1)).toBe(true);
  }, 60_000);

  test("every request on a connection beyond the limit gets 503, and then the connection ends", async () => {
    const busy = await Connection.open(app.proxyUrl);
    open.push(busy);
    busy.socket.write(rawRequest("/v1/chat/completions", chatBody("only-one-end", true)));
    expect(await busy.got((r) => r.includes("first"))).toBe(true);

    const client = http2Client();
    const refused = Array.from({ length: 3 }, (_, i) => client.request(`h2-refused-${i}`, i === 0));
    expect(await eventually(async () => refused.every((s) => s.done))).toBe(true);
    for (const answer of refused) {
      expect(answer).toMatchObject({ status: 503, retryAfter: "1", error: "" });
      expect(JSON.parse(answer.text).error.code).toBe("connection_limit_exceeded");
    }
    expect(await eventually(async () => client.goaway && client.closed)).toBe(true);
    expect([...upstream.arrived].filter((marker) => marker.startsWith("h2-refused"))).toEqual([]);

    upstream.letGo("only-one-end");
    expect(await busy.got((r) => r.includes("[DONE]"))).toBe(true);
  }, 60_000);
});

describe("connection limit and the open-file limit", () => {
  test("a warning at startup names both numbers when files run out first", async () => {
    const start = (hard: number) =>
      spawnApp({
        resourcesFile: resources(1),
        workers: 2,
        maxConnectionsPerWorker: 1_000,
        openFiles: { soft: hard, hard },
      });
    const warning = (app: SpawnedApp) =>
      completeLines(app).find((l) => l.includes("proxy.max_connections_per_worker"));

    // Two files a connection, for two workers, and the extra places.
    const needed = (2 * 1_000 + EXTRA) * 2;
    const short = await start(needed - 1);
    try {
      expect(warning(short)).toMatch(/WARN/);
      expect(warning(short)).toMatch(new RegExp(`needed=${needed}\\b.*limit=${needed - 1}\\b`));
    } finally {
      await short.exit();
    }
    const enough = await start(needed);
    try {
      expect(warning(enough)).toBeUndefined();
    } finally {
      await enough.exit();
    }
  }, 60_000);
});
