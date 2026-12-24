import { createHash } from "node:crypto";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: a /v1/realtime session counts towards the caller's token limits while
// it runs. Every response in this file costs 12 tokens. The upstream answers
// `response.create` with a whole response, and starts one by itself when an
// audio buffer is committed, as server-side voice detection does.

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

type Event = Record<string, any>;

interface Upstream {
  port: number;
  /** Client events received, over all sessions. */
  events: Event[];
  close(): Promise<void>;
}

async function startUpstream(): Promise<Upstream> {
  const events: Event[] = [];
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  let n = 0;
  wss.on("connection", (socket: WsSocket) => {
    const send = (e: Event) => socket.send(JSON.stringify({ event_id: `up_${++n}`, ...e }));
    const done = (id: string, status: string) =>
      send({
        type: "response.done",
        response: { id, status, usage: { total_tokens: 12, input_tokens: 8, output_tokens: 4 } },
      });
    const start = (id: string) => {
      const item = { id: `item_${id}`, type: "message", role: "assistant" };
      send({ type: "response.created", response: { id, status: "in_progress" } });
      send({ type: "response.output_item.added", response_id: id, item });
      send({ type: "conversation.item.added", item });
      send({ type: "response.output_text.delta", response_id: id, item_id: item.id, delta: "hello" });
    };
    send({ type: "session.created", session: { id: "sess_1" } });
    socket.on("message", (data) => {
      const event = JSON.parse(data.toString()) as Event;
      events.push(event);
      if (event.type === "response.create") {
        const id = `resp_${++n}`;
        start(id);
        done(id, "completed");
      } else if (event.type === "input_audio_buffer.commit") {
        send({ type: "input_audio_buffer.committed", item_id: `user_${++n}` });
        start(`resp_vad_${++n}`);
      } else if (event.type === "response.cancel") {
        done(event.response_id, "cancelled");
        send({
          type: "error",
          error: { code: "response_cancel_not_active", message: "no active response", event_id: event.event_id },
        });
      } else if (event.type === "input_audio_buffer.append") {
        send({ type: "input_audio_buffer.speech_started", item_id: event.audio });
      }
    });
  });
  await new Promise<void>((resolve) => wss.on("listening", resolve));
  const addr = wss.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    port: addr.port,
    events,
    close: () => new Promise((resolve, reject) => wss.close((e) => (e ? reject(e) : resolve()))),
  };
}

class Session {
  readonly events: Event[] = [];
  private constructor(private readonly ws: WsClient) {
    ws.on("message", (d) => this.events.push(JSON.parse(d.toString()) as Event));
  }
  static async open(proxyUrl: string, key: string): Promise<Session> {
    const ws = new WsClient(`${proxyUrl.replace("http", "ws")}/v1/realtime?model=rt-tokens`, {
      headers: { authorization: `Bearer ${key}` },
    });
    const session = new Session(ws);
    await new Promise<void>((resolve, reject) => {
      ws.once("open", resolve);
      ws.once("error", reject);
    });
    await session.next("session.created");
    return session;
  }
  send(event: Event | string): void {
    this.ws.send(typeof event === "string" ? event : JSON.stringify(event));
  }
  /** Drop and return everything up to and including the next event of `type`. */
  async next(type: string): Promise<Event[]> {
    await expect.poll(() => this.events.some((e) => e.type === type), { timeout: 5_000 }).toBe(true);
    return this.events.splice(0, this.events.findIndex((e) => e.type === type) + 1);
  }
  /** Everything relayed before the upstream answers this audio frame. */
  async drain(marker: string): Promise<Event[]> {
    this.send({ type: "input_audio_buffer.append", audio: marker });
    const seen = await this.next("input_audio_buffer.speech_started");
    expect(seen.at(-1)!.item_id).toBe(marker);
    return seen.slice(0, -1);
  }
  async close(): Promise<void> {
    await new Promise<void>((resolve) => {
      this.ws.once("close", () => resolve());
      this.ws.close();
    });
  }
}

describe("realtime e2e: a session counts towards token limits while it runs", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let upstream: Upstream | undefined;
  let otlp: MockOtlp | undefined;
  let keys = 0;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await startUpstream();
    otlp = await startMockOtlp();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "rt-tokens-pk",
      api_key: "sk-mock",
      api_base: `http://127.0.0.1:${upstream.port}/v1`,
    });
    await seed.createModel({
      display_name: "rt-tokens",
      provider: "openai",
      model_name: "gpt-realtime-mock",
      provider_key_id: pk.id,
    });
    await seed.createObservabilityExporter({ name: "rt-tokens-otlp", kind: "otlp_http", endpoint: otlp.url });
    await seed.createRateLimitPolicy({
      name: "rt-team",
      scope: "team",
      scope_ref: "team-rt-tokens",
      window: "minute",
      max_tokens: 10,
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await otlp?.close();
  });

  const caller = async (fields: Record<string, unknown>, headroomSecs = 10): Promise<string> => {
    const plaintext = `sk-rt-tokens-${++keys}`;
    await seed!.createApiKey({ key_hash: sha256(plaintext), allowed_models: ["*"], ...fields });
    await waitConfigPropagation(
      async () => (await new ProxyClient(app!.proxyUrl, plaintext).listModels()).status === 200,
    );
    await awaitWindowHeadroom(headroomSecs);
    return plaintext;
  };

  const creates = () => upstream!.events.filter((e) => e.type === "response.create").length;

  test("a spent limit refuses the next response and the session recovers", { timeout: 120_000 }, async (ctx) => {
    if (!app) return ctx.skip();
    const key = await caller({ rate_limit: { tpm: 10 } });
    const session = await Session.open(app.proxyUrl, key);
    session.send({ type: "response.create" });
    await session.next("response.done");
    const forwarded = creates();

    session.send({ type: "response.create", event_id: "client-evt-7" });
    const error = (await session.next("error")).at(-1)!;
    expect(error.error.code).toBe("rate_limit_exceeded");
    expect(error.error.event_id).toBe("client-evt-7");

    // The tokens are charged while the session is still open.
    const other = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify({ model: "rt-tokens", messages: [{ role: "user", content: "hi" }] }),
    });
    expect(other.status).toBe(429);
    expect(error.error.message).toBe(((await other.json()) as Event).error.message);

    // The type is read as JSON, not matched as text.
    session.send('{"type":"response\\u002ecreate"}');
    await session.next("error");

    // Other events still flow, and nothing of the refused ones was sent.
    expect(await session.drain("still-open")).toEqual([]);
    expect(creates()).toBe(forwarded);

    await new Promise((r) => setTimeout(r, 60_500 - (Date.now() % 60_000)));
    session.send({ type: "response.create" });
    await session.next("response.done");
    expect(creates()).toBe(forwarded + 1);
    await session.close();
  });

  test("a response the upstream starts is cancelled and withheld", async (ctx) => {
    if (!app) return ctx.skip();
    const key = await caller({ team_id: "team-rt-tokens", user_id: "u" });
    const session = await Session.open(app.proxyUrl, key);
    session.send({ type: "input_audio_buffer.commit" });
    // Under the limit it is relayed as usual.
    expect((await session.next("response.output_text.delta")).map((e) => e.type)).toContain("response.created");
    session.send({ type: "response.create" });
    await session.next("response.done");

    session.send({ type: "input_audio_buffer.commit" });
    const seen = await session.next("error");
    expect(seen.map((e) => e.type)).toEqual(["input_audio_buffer.committed", "error"]);
    const { error } = seen.at(-1)!;
    expect(error.code).toBe("rate_limit_exceeded");
    expect(error.message).toContain("rt-team");
    expect(error.policy.name).toBe("rt-team");
    await expect.poll(() => upstream!.events.some((e) => e.type === "response.cancel")).toBe(true);
    const cancel = upstream!.events.find((e) => e.type === "response.cancel")!;
    expect(cancel.response_id).toMatch(/^resp_vad_/);
    expect(await session.drain("after-cancel")).toEqual([]);

    // The cancelled response reported 12 tokens too, and the session's usage
    // event keeps the whole total.
    await session.close();
    await expect
      .poll(() => otlp!.spans.some((s) => Number(s.attributes["gen_ai.usage.input_tokens"]) === 16), {
        timeout: 10_000,
      })
      .toBe(true);
  });

  test("a session under its limit is relayed unchanged and charged once", async (ctx) => {
    if (!app) return ctx.skip();
    // Two responses cost 24 of 30; a double charge would refuse the third.
    const key = await caller({ rate_limit: { tpm: 30 } });
    const session = await Session.open(app.proxyUrl, key);
    for (let i = 0; i < 2; i += 1) {
      session.send({ type: "response.create" });
      expect((await session.next("response.done")).map((e) => e.type)).toEqual([
        "response.created",
        "response.output_item.added",
        "conversation.item.added",
        "response.output_text.delta",
        "response.done",
      ]);
    }
    await session.close();

    // Nothing is charged again when the session ends.
    const next = await Session.open(app.proxyUrl, key);
    next.send({ type: "response.create" });
    await next.next("response.done");
    next.send({ type: "response.create" });
    await next.next("error");
    await next.close();
  });
});
