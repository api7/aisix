import { createHash } from "node:crypto";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: the /v1/realtime close handshake (RFC 6455 §5.5.1) in both
// directions. A client that closes gets a Close back instead of an
// abnormal 1006; an upstream that closes reaches the client with its
// code and reason, preceded by an `error` event unless the close was
// normal, and with 1011 where the upstream's code may not be sent on.
//
// A session that ends while a response is being produced first cancels it, for
// the usage that only its `response.done` reports. One whose API key is
// deleted, disabled or loses the model ends with an error event and 1008.

const CALLER = "sk-realtime-close-e2e";
const keyHash = (key: string) => createHash("sha256").update(key).digest("hex");

interface CloseUpstream {
  port: number;
  /** Close codes the upstream received from the gateway. */
  closesSeen: number[];
  /** What each session received, in order: event types, then `close`. */
  sessions: string[][];
  close(): Promise<void>;
}

/** Mock Realtime upstream: greets with `session.created`, then obeys
 * `test.close` / `test.close-empty` / `test.close-raw` / `test.drop` /
 * `test.echo` / `test.flood` control events. A `response.create` starts a response that says
 * the joined `say` and ends only when cancelled, or never if `endless`. */
async function startUpstream(): Promise<CloseUpstream> {
  const closesSeen: number[] = [];
  const sessions: string[][] = [];
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket) => {
    socket.send(JSON.stringify({ type: "session.created", session: {} }));
    const received: string[] = [];
    sessions.push(received);
    socket.on("close", (code) => {
      closesSeen.push(code);
      received.push("close");
    });
    let endless = false;
    socket.on("message", (data) => {
      const ev = JSON.parse(data.toString()) as {
        type: string;
        code?: number;
        reason?: string;
        say?: string[];
        endless?: boolean;
        response_id?: string;
      };
      received.push(ev.type);
      if (ev.type === "response.create") {
        endless = ev.endless ?? false;
        socket.send(JSON.stringify({ type: "response.created", response: { id: "resp_1", status: "in_progress" } }));
        socket.send(JSON.stringify({ type: "response.output_text.delta", response_id: "resp_1", delta: (ev.say ?? ["hello"]).join("") }));
      }
      if (ev.type === "response.cancel" && !endless) {
        setTimeout(() => {
          const usage = { input_tokens: 9, output_tokens: 4, total_tokens: 13 };
          socket.send(
            JSON.stringify({ type: "response.done", response: { id: ev.response_id, status: "cancelled", usage } }),
          );
        }, 100);
      }
      if (ev.type === "test.close") socket.close(ev.code, ev.reason);
      // A Close frame with no status code: reads as 1005, which is reserved.
      if (ev.type === "test.close-empty") socket.close();
      if (ev.type === "test.drop") socket.terminate();
      if (ev.type === "test.echo") socket.send(data.toString());
      // More than the sockets on the way to the client can buffer.
      if (ev.type === "test.flood") {
        for (let i = 0; i < 32; i += 1) socket.send(JSON.stringify({ type: "test.flood", pad: "x".repeat(1 << 20) }));
      }
      // A Close frame written byte by byte, for what `ws` refuses to send:
      // a code that may not be sent, or a control frame over 125 bytes.
      if (ev.type === "test.close-raw") {
        const payload = Buffer.concat([
          Buffer.from([ev.code! >> 8, ev.code! & 0xff]),
          Buffer.from(ev.reason ?? ""),
        ]);
        const header =
          payload.length < 126
            ? Buffer.from([0x88, payload.length])
            : Buffer.from([0x88, 126, payload.length >> 8, payload.length & 0xff]);
        (socket as unknown as { _socket: NodeJS.WritableStream })._socket.write(
          Buffer.concat([header, payload]),
        );
      }
    });
  });
  await new Promise<void>((resolve) => wss.on("listening", resolve));
  const addr = wss.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    port: addr.port,
    closesSeen,
    sessions,
    close: () =>
      new Promise<void>((resolve) => {
        for (const c of wss.clients) c.terminate();
        wss.close(() => resolve());
      }),
  };
}

interface Session {
  events: Array<{ type: string; error?: { type?: string; code?: string; message?: string } }>;
  closed: Promise<{ code: number; reason: string }>;
  requestId: string;
  ws: WsClient;
}

/** Open a session and resolve once the upstream's greeting has arrived. */
async function openSession(app: SpawnedApp, key = CALLER, model = "rt-close-model"): Promise<Session> {
  const ws = new WsClient(`${app.proxyUrl.replace("http://", "ws://")}/v1/realtime?model=${model}`, {
    headers: { authorization: `Bearer ${key}` },
  });
  let requestId = "";
  ws.on("upgrade", (res) => {
    requestId = String(res.headers["x-aisix-request-id"]);
  });
  const events: Session["events"] = [];
  const closed = new Promise<{ code: number; reason: string }>((resolve) =>
    ws.on("close", (code, reason) => resolve({ code, reason: reason.toString() })),
  );
  await new Promise<void>((resolve, reject) => {
    ws.on("message", (data) => {
      const ev = JSON.parse(data.toString());
      events.push(ev);
      if (ev.type === "session.created") resolve();
    });
    ws.on("error", reject);
  });
  return { events, closed, requestId, ws };
}

describe("/v1/realtime close handshake", () => {
  let app: SpawnedApp | undefined;
  let upstream: CloseUpstream | undefined;
  let otlp: MockOtlp | undefined;
  let seed: SeedClient;
  let pkId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await startUpstream();
    otlp = await startMockOtlp();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "rt-close-usage",
      kind: "otlp_http",
      endpoint: otlp.url,
    });
    const pk = await seed.createProviderKey({
      display_name: "rt-close-pk",
      api_key: "sk-upstream-realtime",
      api_base: `http://127.0.0.1:${upstream.port}/v1`,
    });
    pkId = pk.id;
    await seed.createModel({
      display_name: "rt-close-model",
      provider: "openai",
      model_name: "gpt-realtime-mock",
      provider_key_id: pk.id,
    });
    await seed.createModel({
      display_name: "rt-close-impatient",
      provider: "openai",
      model_name: "gpt-realtime-mock",
      provider_key_id: pk.id,
      stream_timeout: 1_000,
    });
    await seed.createGuardrail({
      name: "rt-close-guardrail",
      kind: "keyword",
      enabled: true,
      hook_point: "both",
      patterns: [{ kind: "literal", value: "forbidden-marker" }],
    });
    await seed.createApiKey({
      key_hash: keyHash(CALLER),
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await otlp?.close();
  });

  const ready = (ctx: { skip: () => void }) => {
    if (!app || !upstream) {
      ctx.skip();
      return false;
    }
    return true;
  };

  async function usage(requestId: string) {
    const attempt = () => otlp!.spans.find(({ attributes }) =>
      attributes["aisix.request_id"] === requestId &&
      attributes["aisix.is_final_attempt"] === true,
    );
    await waitConfigPropagation(async () => attempt() !== undefined);
    return attempt()!.attributes;
  }

  async function expectSuccessfulUsage(requestId: string) {
    const row = await usage(requestId);
    expect(row["http.response.status_code"]).toBe(200);
    expect(row["aisix.error_class"]).toBeUndefined();
    expect(row["aisix.error_message"]).toBeUndefined();
  }

  test("a client's close is answered, and passed on upstream", async (ctx) => {
    if (!ready(ctx)) return;
    const before = upstream!.closesSeen.length;
    const s = await openSession(app!);
    s.ws.close(1000, "client done");
    expect(await s.closed).toEqual({ code: 1000, reason: "client done" });
    await expect.poll(() => upstream!.closesSeen.length).toBe(before + 1);
    expect(upstream!.closesSeen[before]).toBe(1000);
  });

  test("a client's disconnect keeps the existing successful session accounting", async (ctx) => {
    if (!ready(ctx)) return;
    const before = upstream!.closesSeen.length;
    const s = await openSession(app!);
    s.ws.terminate();
    await s.closed;
    await expectSuccessfulUsage(s.requestId);
    await expect.poll(() => upstream!.closesSeen.length).toBe(before + 1);
  });

  test("a client close with a code that may not be sent reaches the upstream as 1011", async (ctx) => {
    if (!ready(ctx)) return;
    const before = upstream!.closesSeen.length;
    const s = await openSession(app!);
    // `ws` refuses to send 1004, so write the masked Close frame by hand
    // (an all-zero mask leaves the payload as is).
    const payload = Buffer.concat([Buffer.from([1004 >> 8, 1004 & 0xff]), Buffer.from("r1004")]);
    (s.ws as unknown as { _socket: NodeJS.WritableStream })._socket.write(
      Buffer.concat([Buffer.from([0x88, 0x80 | payload.length, 0, 0, 0, 0]), payload]),
    );
    // The client's own close is still answered rather than reset.
    expect((await s.closed).code).not.toBe(1006);
    await expect.poll(() => upstream!.closesSeen.length).toBe(before + 1);
    expect(upstream!.closesSeen[before]).toBe(1011);
  });

  const closeCleanly = async (s: Session) => {
    const before = upstream!.closesSeen.length;
    s.ws.close(1000, "client done");
    expect(await s.closed).toEqual({ code: 1000, reason: "client done" });
    await expect.poll(() => upstream!.closesSeen.length).toBe(before + 1);
  };

  // One `input_audio_buffer.append` may carry 15 MiB of audio, 20 MiB encoded.
  test("a 20 MiB frame passes both ways, and the session goes on", async (ctx) => {
    if (!ready(ctx)) return;
    const s = await openSession(app!);
    const audio = "A".repeat(20 * 1024 * 1024);
    for (const sent of [audio, "small", audio]) {
      const before = s.events.length;
      s.ws.send(JSON.stringify({ type: "test.echo", audio: sent }));
      await expect.poll(() => s.events.length, { timeout: 30_000 }).toBe(before + 1);
      expect((s.events[before] as { audio?: string }).audio === sent).toBe(true);
    }
    await closeCleanly(s);
  });

  /** Open a session and start a response in it. */
  async function responding(create: object = {}, key?: string) {
    const s = await openSession(app!, key);
    const received = upstream!.sessions.at(-1)!;
    s.ws.send(JSON.stringify({ type: "response.create", ...create }));
    await expect.poll(() => received.length).toBeGreaterThan(0);
    return { s, received };
  }

  const delta = (s: Session) =>
    expect.poll(() => s.events.some((e) => e.type === "response.output_text.delta")).toBe(true);

  // What ends the session, and the status its usage event reports.
  test.for([
    ["the client closes", 200, async (s: Session) => s.ws.close(1000)],
    ["the client disconnects", 200, async (s: Session) => s.ws.terminate()],
    [
      "a guardrail blocks the client",
      400,
      async (s: Session) => s.ws.send(JSON.stringify({ type: "response.create", say: ["forbidden-marker"] })),
    ],
  ] as const)("the usage of an unfinished response is counted when %s", async ([, status, end], ctx) => {
    if (!ready(ctx)) return;
    const { s, received } = await responding();
    await delta(s);
    await end(s);
    await s.closed;
    expect(await usage(s.requestId)).toMatchObject({
      "http.response.status_code": status,
      "gen_ai.usage.input_tokens": 9,
      "gen_ai.usage.output_tokens": 4,
    });
    await expect.poll(() => received).toEqual(["response.create", "response.cancel", "close"]);
  });

  test("the usage of a response a guardrail blocks is counted", async (ctx) => {
    if (!ready(ctx)) return;
    const { s, received } = await responding({ say: ["forbidden", "-marker"] });
    expect(await s.closed).toEqual({ code: 1011, reason: "content policy" });
    expect(await usage(s.requestId)).toMatchObject({
      "http.response.status_code": 400,
      "gen_ai.usage.input_tokens": 9,
      "gen_ai.usage.output_tokens": 4,
    });
    await expect.poll(() => received).toEqual(["response.create", "response.cancel", "close"]);
  });

  test("a response that never ends does not hold the session's end up", async (ctx) => {
    if (!ready(ctx)) return;
    const { s, received } = await responding({ endless: true });
    await delta(s);
    const started = Date.now();
    s.ws.close(1000);
    await s.closed;
    const row = await usage(s.requestId);
    expect(Date.now() - started).toBeLessThan(6_000);
    expect(row["http.response.status_code"]).toBe(200);
    expect(row["gen_ai.usage.input_tokens"] ?? 0).toBe(0);
    await expect.poll(() => received).toEqual(["response.create", "response.cancel", "close"]);
  });

  /** A key of its own that may use the model, and a wait for what it answers. */
  async function newKey(name: string) {
    const key = `sk-realtime-close-${name}`;
    const doc = { key_hash: keyHash(key), allowed_models: ["rt-close-model"] };
    const { id } = await seed.createApiKey(doc);
    const models = async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${key}` } });
      const body = (await res.json()) as { data?: { id: string }[] };
      return res.status === 200 ? (body.data ?? []).map((m) => m.id) : res.status;
    };
    await waitConfigPropagation(async () => (await models()) !== 401);
    return { key, id, doc, models };
  }

  const echoes = async (s: Session, text = "") => {
    const before = s.events.length;
    s.ws.send(JSON.stringify({ type: "test.echo", delta: text }));
    await expect.poll(() => s.events.length).toBe(before + 1);
    expect(s.events[before].type).toBe("test.echo");
  };

  test.for([
    { change: "deleted", status: 401, code: undefined, reason: "invalid API key" },
    { change: "disabled", status: 401, code: "api_key_disabled", reason: "API key has been disabled" },
    {
      change: "no longer allowed the model",
      status: 403,
      code: undefined,
      reason: 'API key is not allowed to use model "rt-close-model"',
    },
  ])("a session ends when its key is $change", async ({ change, status, code, reason }, ctx) => {
    if (!ready(ctx)) return;
    const { key, id, doc } = await newKey(change.replaceAll(" ", "-"));
    const { s, received } = await responding({}, key);
    await delta(s);
    if (change === "deleted") await seed.delete("api_keys", id);
    else if (change === "disabled") await seed.update("api_keys", id, { ...doc, disabled: true });
    else await seed.update("api_keys", id, { ...doc, allowed_models: ["another-model"] });

    expect(await s.closed).toEqual({ code: 1008, reason });
    const last = s.events.at(-1)!;
    expect(last).toMatchObject({ type: "error", error: { message: reason } });
    if (code) expect(last.error?.code).toBe(code);
    expect(await usage(s.requestId)).toMatchObject({
      "http.response.status_code": status,
      "aisix.error_message": reason,
      "gen_ai.usage.input_tokens": 9,
      "gen_ai.usage.output_tokens": 4,
    });
    await expect.poll(() => received).toEqual(["response.create", "response.cancel", "close"]);
  });

  test("a key that expires, or a guardrail that changes, leaves a session open", async (ctx) => {
    if (!ready(ctx)) return;
    const { key, id, doc, models } = await newKey("expiring");
    const s = await openSession(app!, key);
    await seed.update("api_keys", id, { ...doc, expires_at: new Date(Date.now() - 1000).toISOString() });
    await waitConfigPropagation(async () => (await models()) === 401);
    await echoes(s);
    await seed.createGuardrail({
      name: "rt-close-later",
      kind: "keyword",
      enabled: true,
      hook_point: "both",
      patterns: [{ kind: "literal", value: "later-marker" }],
    });
    const probe = await newKey("after-guardrail");
    expect(await probe.models()).toEqual(["rt-close-model"]);
    await echoes(s, "later-marker");
    await closeCleanly(s);
  });

  test("a model that is renamed leaves the session of a key granted it by id open", async (ctx) => {
    if (!ready(ctx)) return;
    const model = { provider: "openai", model_name: "gpt-realtime-mock", provider_key_id: pkId };
    const { id } = await seed.createModel({ ...model, display_name: "rt-close-old-name" });
    const key = "sk-realtime-close-by-id";
    await seed.createApiKey({ key_hash: keyHash(key), allowed_models: [], allowed_model_ids: [id] });
    const named = async (name: string) => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${key}` } });
      return (await res.text()).includes(name);
    };
    await waitConfigPropagation(() => named("rt-close-old-name"));
    const s = await openSession(app!, key, "rt-close-old-name");
    await seed.update("models", id, { ...model, display_name: "rt-close-new-name" });
    await waitConfigPropagation(() => named("rt-close-new-name"));
    await echoes(s);
    await closeCleanly(s);
  });

  test("a client that stops reading runs into the session's idle deadline", async (ctx) => {
    if (!ready(ctx)) return;
    const s = await openSession(app!, CALLER, "rt-close-impatient");
    const received = upstream!.sessions.at(-1)!;
    s.ws.pause();
    s.ws.send(JSON.stringify({ type: "test.flood" }));
    expect(await usage(s.requestId)).toMatchObject({
      "http.response.status_code": 504,
      "aisix.error_message": expect.stringContaining("the client read nothing"),
    });
    await expect.poll(() => received, { timeout: 5_000 }).toEqual(["test.flood", "close"]);
    s.ws.terminate();
  });

  test("a normal upstream close reaches the client as is, with no error event", async (ctx) => {
    if (!ready(ctx)) return;
    const before = upstream!.closesSeen.length;
    const s = await openSession(app!);
    s.ws.send(JSON.stringify({ type: "test.close", code: 1000, reason: "session over" }));
    expect(await s.closed).toEqual({ code: 1000, reason: "session over" });
    expect(s.events.filter((e) => e.type === "error")).toEqual([]);
    // The upstream's close is answered too, not left to a reset (1006).
    await expect.poll(() => upstream!.closesSeen.length).toBe(before + 1);
    expect(upstream!.closesSeen[before]).toBe(1000);
    await expectSuccessfulUsage(s.requestId);
  });

  test("an application close code reaches the client after an error event naming it", async (ctx) => {
    if (!ready(ctx)) return;
    const s = await openSession(app!);
    const reason = "quota exhausted\nretry later";
    s.ws.send(JSON.stringify({ type: "test.close", code: 4001, reason }));
    expect(await s.closed).toEqual({ code: 4001, reason });
    const errors = s.events.filter((e) => e.type === "error");
    expect(errors).toHaveLength(1);
    expect(errors[0].error?.type).toBe("server_error");
    expect(errors[0].error?.message).toContain("4001");
    expect(errors[0].error?.message).toContain(reason);
    expect(await usage(s.requestId)).toMatchObject({
      "http.response.status_code": 502,
      "aisix.error_class": "transport",
      "aisix.error_message": "transport error: upstream websocket closed with code 4001: quota exhaustedretry later",
    });
  });

  /** Trigger an upstream end and return the close and the one error event's message. */
  async function upstreamEnds(control: object) {
    const s = await openSession(app!);
    s.ws.send(JSON.stringify(control));
    const closed = await s.closed;
    const errors = s.events.filter((e) => e.type === "error");
    expect(errors).toHaveLength(1);
    expect(errors[0].error?.type).toBe("server_error");
    return { closed, message: errors[0].error?.message ?? "", requestId: s.requestId };
  }

  test("a close without a status code becomes 1011, without claiming a code", async (ctx) => {
    if (!ready(ctx)) return;
    const { closed, message, requestId } = await upstreamEnds({ type: "test.close-empty" });
    expect(closed).toEqual({ code: 1011, reason: "" });
    expect(message).toBe("upstream websocket closed without a status code");
    expect(await usage(requestId)).toMatchObject({
      "http.response.status_code": 502,
      "aisix.error_class": "transport",
      "aisix.error_message": `transport error: ${message}`,
    });
  });

  test("an upstream that drops the connection becomes 1011, without claiming a code", async (ctx) => {
    if (!ready(ctx)) return;
    const { closed, message } = await upstreamEnds({ type: "test.drop" });
    expect(closed).toEqual({ code: 1011, reason: "upstream error" });
    expect(message).toBe("upstream websocket communication failed");
    expect(message).not.toMatch(/code \d/);
  });

  // The gateway's WebSocket library replaces such a Close with its own
  // 1002 "Protocol violation" and drops the upstream's code.
  test.for([1004, 2999])(
    "an upstream close with code %i, which may not be sent, becomes 1011",
    async (code, ctx) => {
      if (!ready(ctx)) return;
      const { closed, message } = await upstreamEnds({
        type: "test.close-raw",
        code,
        reason: `r${code}`,
      });
      expect(closed).toEqual({ code: 1011, reason: "" });
      expect(message).toBe(
        'upstream websocket sent a close frame the gateway cannot relay: an invalid close code, or 1002 "Protocol violation"',
      );
    },
  );

  test("an upstream 1002 with its own reason is relayed as received", async (ctx) => {
    if (!ready(ctx)) return;
    const { closed, message } = await upstreamEnds({
      type: "test.close",
      code: 1002,
      reason: "bad frame",
    });
    expect(closed).toEqual({ code: 1002, reason: "bad frame" });
    expect(message).toBe("upstream websocket closed with code 1002: bad frame");
  });

  test("an oversized Close frame is a protocol error: 1011, naming the failure", async (ctx) => {
    if (!ready(ctx)) return;
    const { closed, message } = await upstreamEnds({
      type: "test.close-raw",
      code: 4003,
      reason: "x".repeat(140),
    });
    expect(closed).toEqual({ code: 1011, reason: "upstream error" });
    expect(message).toBe("upstream websocket communication failed");
    expect(message).not.toMatch(/code \d/);
  });
});
