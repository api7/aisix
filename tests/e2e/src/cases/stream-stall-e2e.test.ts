import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  AdminClient,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// An upstream that answers 200 and then goes quiet past `stream_timeout`,
// on the endpoints that relay its events as they are. Quiet before the first
// event is a timeout the request can fail over from; quiet part-way through
// must not read as a complete answer.

const CALLER = "sk-stream-stall";

const frame = (data: Record<string, unknown>) => `event: ${data.type as string}\ndata: ${JSON.stringify(data)}\n\n`;
const ANTHROPIC = [
  frame({
    type: "message_start",
    message: {
      id: "msg_1", type: "message", role: "assistant", content: [], model: "m", stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  frame({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  frame({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "partial" } }),
];
const ANTHROPIC_END = [
  frame({ type: "content_block_stop", index: 0 }),
  frame({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 3 } }),
  frame({ type: "message_stop" }),
];
const RESPONSES = [
  frame({ type: "response.created", response: { id: "resp_1", object: "response", status: "in_progress", model: "m", output: [] } }),
  frame({ type: "response.output_text.delta", item_id: "msg_1", output_index: 0, content_index: 0, delta: "partial" }),
];
const RESPONSES_END = [
  frame({
    type: "response.completed",
    response: {
      id: "resp_1", object: "response", status: "completed", model: "m",
      output: [{ type: "message", id: "msg_1", role: "assistant", status: "completed", content: [{ type: "output_text", text: "partial", annotations: [] }] }],
      usage: { input_tokens: 5, output_tokens: 3, total_tokens: 8 },
    },
  }),
];
const TRANSCRIPT = [`data: ${JSON.stringify({ type: "transcript.text.delta", delta: "partial" })}\n\n`];
const TRANSCRIPT_END = [`data: ${JSON.stringify({ type: "transcript.text.done", text: "partial" })}\n\n`];

/** Answers by the model named in the body, then holds the connection open. */
async function startUpstream() {
  const calls: string[] = [];
  const server: Server = createServer((req, res) => {
    const parts: Buffer[] = [];
    req.on("data", (c: Buffer) => parts.push(c));
    req.on("end", () => {
      const mode = /(silent|partial|finished|serves)-\w+/.exec(Buffer.concat(parts).toString("latin1"))![1]!;
      calls.push(mode);
      if (req.url!.includes("/speech")) {
        res.writeHead(200, { "content-type": "audio/mpeg" });
        res.write("partial");
        return;
      }
      const [body, end] = req.url!.includes("/messages")
        ? [ANTHROPIC, ANTHROPIC_END]
        : req.url!.includes("/responses")
          ? [RESPONSES, RESPONSES_END]
          : [TRANSCRIPT, TRANSCRIPT_END];
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.flushHeaders();
      if (mode === "silent") return;
      res.write(body.join(""));
      if (mode === "partial") return;
      res.write(end.join(""));
      if (mode === "serves") res.end();
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    calls: (mode: string) => calls.filter((m) => m === mode).length,
    async close() {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

describe("a stream whose upstream goes quiet", () => {
  let app: SpawnedApp | undefined;
  let admin: AdminClient | undefined;
  let upstream: Awaited<ReturnType<typeof startUpstream>> | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await startUpstream();
    app = await spawnApp({ admin: false });
    admin = new AdminClient(app.adminUrl, app.adminKey, app.metricsUrl);
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const guardrail = await seed.createGuardrail(
      { name: "held", kind: "keyword", hook_point: "output", patterns: [{ kind: "literal", value: "never said" }] },
      { attach: false },
    );
    for (const provider of ["anthropic", "openai"]) {
      const pk = await seed.createProviderKey({
        display_name: `stall-${provider}`, provider, adapter: provider, api_key: "sk-mock",
        api_base: provider === "anthropic" ? upstream.url : `${upstream.url}/v1`,
      });
      const direct = (name: string, extra: Record<string, unknown> = {}) =>
        seed.createModel({
          display_name: `${name}-${provider}`, provider, model_name: `${name}-${provider}`,
          provider_key_id: pk.id, stream_timeout: 500, ...extra,
        });
      await direct("silent", { cooldown: { enabled: true, default_seconds: 120 } });
      await direct("silent", { display_name: `silent-first-${provider}` });
      await direct("partial");
      await direct("finished");
      await direct("serves");
      const held = await direct("partial", { display_name: `held-${provider}` });
      await seed.attachGuardrailToModel(guardrail.id, held.id);
      await seed.createModel({
        display_name: `group-${provider}`,
        routing: {
          strategy: "failover", retries: 0,
          targets: [{ model: `silent-first-${provider}` }, { model: `serves-${provider}` }],
        },
      });
    }
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  /** Read the stream until it ends (`cut: false`) or breaks off. */
  async function stream(endpoint: string, model: string) {
    const headers: Record<string, string> = { authorization: `Bearer ${CALLER}` };
    let body: FormData | string;
    if (endpoint === "audio/transcriptions") {
      body = new FormData();
      body.set("model", model);
      body.set("stream", "true");
      body.set("file", new Blob(["RIFF"], { type: "audio/wav" }), "a.wav");
    } else {
      headers["content-type"] = "application/json";
      body = JSON.stringify({
        model, stream: true,
        ...(endpoint === "messages"
          ? { max_tokens: 16, messages: [{ role: "user", content: "hi" }] }
          : { input: "hi" }),
      });
    }
    const res = await fetch(`${app!.proxyUrl}/v1/${endpoint}`, { method: "POST", headers, body });
    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let text = "";
    for (;;) {
      try {
        const { done, value } = await reader.read();
        if (done) return { status: res.status, text, cut: false };
        text += decoder.decode(value, { stream: true });
      } catch {
        return { status: res.status, text, cut: true };
      }
    }
  }

  const RELAYS = [["messages", "anthropic"], ["responses", "openai"]] as const;

  test.for(RELAYS)("before its first event is a timeout: %s", async ([endpoint, provider], ctx) => {
    if (!app) return ctx.skip();
    const { status, text } = await stream(endpoint, `silent-${provider}`);
    expect(status, text).toBe(504);
    const row = (await admin!.listModelStatuses()).find((r) => r.display_name === `silent-${provider}`);
    expect(row?.status).toBe("cooldown");
    expect(row?.status_reason).toContain("timeout");
  });

  test.for(RELAYS)("before its first event fails over: %s", async ([endpoint, provider], ctx) => {
    if (!app) return ctx.skip();
    const before = [upstream!.calls("silent"), upstream!.calls("serves")];
    const { status, text, cut } = await stream(endpoint, `group-${provider}`);
    expect(status, text).toBe(200);
    expect([upstream!.calls("silent"), upstream!.calls("serves")]).toEqual(before.map((n) => n + 1));
    expect(text).toContain("partial");
    expect(cut).toBe(false);
  });

  test.for([...RELAYS, ["audio/transcriptions", "openai"]] as const)(
    "part-way through breaks the answer off: %s",
    async ([endpoint, provider], ctx) => {
      if (!app) return ctx.skip();
      const live = await stream(endpoint, `partial-${provider}`);
      expect(live.status, live.text).toBe(200);
      expect(live.text).toContain("partial");
      expect(live.cut, live.text).toBe(true);

      // Held for a scan: what did arrive goes out ahead of the break, unless
      // the endpoint reads the whole answer before it commits to a status.
      const held = await stream(endpoint, `held-${provider}`);
      if (endpoint === "messages") {
        expect(held.text).toContain("partial");
        expect(held.cut, held.text).toBe(true);
      } else {
        expect(held.status, held.text).toBe(504);
      }
    },
  );

  test("part-way through a synthesized voice breaks the download off", async (ctx) => {
    if (!app) return ctx.skip();
    const { status, text, cut } = await stream("audio/speech", "partial-openai");
    expect(status, text).toBe(200);
    expect(text).toBe("partial");
    expect(cut).toBe(true);
  });

  test.for([...RELAYS, ["audio/transcriptions", "openai"]] as const)(
    "after a complete answer ends it as usual: %s",
    async ([endpoint, provider], ctx) => {
      if (!app) return ctx.skip();
      const { status, text, cut } = await stream(endpoint, `finished-${provider}`);
      expect(status, text).toBe(200);
      expect(text).toMatch(/message_stop|response\.completed|transcript\.text\.done/);
      expect(cut).toBe(false);
    },
  );
});
