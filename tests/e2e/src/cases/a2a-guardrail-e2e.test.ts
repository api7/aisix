import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// Guardrails on `/a2a/{agent}`: the caller's message on the input hook and the
// agent's answer, unary and streamed, on the output hook. A mask is written
// into what is sent on; a block is one JSON-RPC error, at HTTP 422 for a unary
// call and as the stream's last event for a streamed one.

const LOGSTORE = "a2a-guardrail";
const BLOCKED = "forbidden-codename";
const MASK = "[EMAIL_REDACTED]";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
type Json = Record<string, any>;

// One caller key per stream mode: the guardrails attach to the key.
const WINDOW = "sk-a2a-guard-window";
const BUFFER = "sk-a2a-guard-buffer";
const SCRIPTED = "sk-a2a-guard-scripted";

const text = (value: string) => ({ kind: "text", text: value });
const agentSays = (state: string, value: string) => ({
  status: { state, message: { role: "agent", parts: [text(value)] } },
});
const chunk = (value: string, more: Json = {}) => ({
  kind: "artifact-update",
  artifact: { artifactId: "report", parts: [text(value)] },
  ...more,
});
/** The same update as a 1.0 agent writes it. */
const v1Chunk = (value: string, more: Json = {}) => ({
  artifactUpdate: { artifact: { artifactId: "report", parts: [{ text: value }] }, ...more },
});

const TASK = {
  kind: "task",
  id: "t-1",
  ...agentSays("completed", "Mail status@corp.example"),
  artifacts: [{ artifactId: "report", parts: [text("Mail artifact@corp.example"), { kind: "data", data: { to: "data@corp.example" } }] }],
  history: [
    { role: "user", parts: [text("my own words")] },
    { role: "agent", parts: [text("Mail history@corp.example")] },
  ],
};

/** What the agent streams, picked by the first text of the message. */
const STREAMS: Record<string, Json[]> = {
  split: [
    { kind: "status-update", ...agentSays("working", "started") },
    chunk("Write to ali", { append: false, lastChunk: false }),
    { kind: "status-update", ...agentSays("working", "halfway") },
    chunk("ce@corp.exa", { append: true }),
    chunk("mple today", { append: true, lastChunk: true }),
    { kind: "status-update", final: true, ...agentSays("completed", "done") },
  ],
  "split-v1": [
    { statusUpdate: agentSays("TASK_STATE_WORKING", "started") },
    v1Chunk("Write to ali", { append: false, lastChunk: false }),
    { statusUpdate: agentSays("TASK_STATE_WORKING", "halfway") },
    v1Chunk("ce@corp.exa", { append: true }),
    v1Chunk("mple today", { append: true, lastChunk: true }),
    { statusUpdate: agentSays("TASK_STATE_COMPLETED", "done") },
  ],
  // An artifact delivered in one update with neither flag, on a stream the
  // agent then keeps open.
  plain: [
    chunk("Write to plain@corp.example"),
    { kind: "status-update", ...agentSays("working", "still going") },
  ],
  // A resubscribed stream opens with the task so far.
  snapshot: [
    { kind: "task", id: "t-1", status: { state: "working" }, artifacts: [{ artifactId: "report", parts: [text("Write to alice")] }] },
    chunk("@corp.example today", { append: true, lastChunk: true }),
    { kind: "status-update", final: true, ...agentSays("completed", "done") },
  ],
  "error-and-result": [
    { ...TASK, error: { code: 1, message: "partial" } },
  ],
  blocked: [
    { kind: "status-update", ...agentSays("working", "started") },
    chunk("the forbidden-", { append: false, lastChunk: false }),
    chunk("codename is out", { append: true, lastChunk: true }),
    { kind: "status-update", final: true, ...agentSays("completed", "done") },
  ],
};

describe("a2a guardrails", () => {
  let app: SpawnedApp | undefined;
  let agent: Server | undefined;
  let sls: MockSls | undefined;
  const received: string[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    agent = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const raw = Buffer.concat(chunks).toString("utf8");
        received.push(raw);
        const body = JSON.parse(raw) as Json;
        const script = body.params?.message?.parts?.[0]?.text ?? "";
        const envelope = (result: unknown) => JSON.stringify({ jsonrpc: "2.0", id: body.id, result });
        if (script === "hang") {
          // An artifact never finished, on a stream never closed.
          res.writeHead(200, { "content-type": "text/event-stream" });
          // One write, so whoever has read the first event has the second.
          res.write(`data: ${envelope({ kind: "status-update", ...agentSays("working", "started") })}\n\n` +
            `data: ${envelope(chunk("HELDWORDS and a good dozen more words that the agent had already written by then", { lastChunk: false }))}\n\n`);
          return;
        }
        const stream = body.method === "message/send" ? undefined : STREAMS[script];
        if (stream) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          for (const { error, ...event } of stream) {
            res.write(`data: ${error ? JSON.stringify({ jsonrpc: "2.0", id: body.id, error, result: event }) : envelope(event)}\n\n`);
          }
          return script === "plain" ? undefined : res.end();
        }
        res.writeHead(200, { "content-type": "application/json" });
        if (script === "error-and-result") {
          return res.end(JSON.stringify({ jsonrpc: "2.0", id: body.id, error: { code: 1, message: "partial" }, result: TASK }));
        }
        res.end(envelope(script === "block-me" ? { ...TASK, ...agentSays("completed", BLOCKED) } : TASK));
      });
    });
    agent.keepAliveTimeout = 120_000;
    agent.headersTimeout = 125_000;
    await new Promise<void>((resolve) => agent!.listen(0, "127.0.0.1", resolve));
    const { port } = agent.address() as { port: number };

    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: { SLS_CRED_A2AGUARD_AK_ID: "mock-akid", SLS_CRED_A2AGUARD_AK_SECRET: "mock-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: LOGSTORE, enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "a2a-e2e", logstore: LOGSTORE, credential_ref: "a2aguard", content_mode: "full",
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "worker", url: `http://127.0.0.1:${port}/a2a`, protocol_version: "0.3", auth_type: "none", enabled: true,
    });
    for (const [key, mode] of [[WINDOW, "window"], [BUFFER, "buffer_full"]] as const) {
      const row = await seed.createApiKey({ key_hash: sha256(key), allowed_models: ["*"], allowed_agents: ["*"] });
      const pii = await seed.createGuardrail(
        {
          name: `a2a-pii-${mode}`, enabled: true, kind: "pii", hook_point: "both",
          detectors: [{ type: "email", action: "mask" }], stream_processing_mode: mode,
        },
        { attach: false },
      );
      const keyword = await seed.createGuardrail(
        {
          name: `a2a-keyword-${mode}`, enabled: true, kind: "keyword", hook_point: "output",
          patterns: [{ kind: "literal", value: BLOCKED }],
        },
        { attach: false },
      );
      for (const g of [pii, keyword]) {
        await seed.update("guardrail_attachments", randomUUID(), {
          guardrail_id: g.id, scope_type: "api_key", scope_id: row.id, priority: 0, enabled: true,
        });
      }
    }
    const scripted = await seed.createApiKey({ key_hash: sha256(SCRIPTED), allowed_models: ["*"], allowed_agents: ["*"] });
    const byNumber = await seed.createGuardrail(
      {
        name: "a2a-custom-number", enabled: true, kind: "custom", hook_point: "input", timeout_ms: 5000,
        script: `export function checkInput(ctx) { return ctx.text.split("\\n").some((t) => t === "4711" || t === "account_ref") ? { action: "block" } : { action: "none" }; }`,
      },
      { attach: false },
    );
    await seed.update("guardrail_attachments", randomUUID(), {
      guardrail_id: byNumber.id, scope_type: "api_key", scope_id: scripted.id, priority: 0, enabled: true,
    });
    const last = "sk-a2a-guard-gate";
    await seed.createApiKey({ key_hash: sha256(last), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${last}` } });
      await res.text();
      return res.status === 200;
    });
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await sls?.close();
    await new Promise<void>((resolve) => (agent ? (agent.closeAllConnections(), agent.close(() => resolve())) : resolve()));
  });

  const post = async (key: string, body: string) => {
    const res = await fetch(`${app!.proxyUrl}/a2a/worker`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body,
    });
    return { status: res.status, requestId: res.headers.get("x-aisix-request-id")!, raw: await res.text() };
  };
  const send = (key: string, method: string, parts: unknown[]) =>
    post(key, JSON.stringify({ jsonrpc: "2.0", id: 7, method, params: { message: { role: "user", messageId: "m", parts } } }));
  const row = (id: string) => waitForSlsLog(sls!, LOGSTORE, (l) => l.get("request_id") === id, `request ${id}`);
  const events = (raw: string): Json[] =>
    raw.split("\n").filter((l) => l.startsWith("data:")).map((l) => JSON.parse(l.slice(5)));

  test("a caller's text and data parts are masked in what the agent receives", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await send(WINDOW, "message/send", [
      text("from caller@corp.example"),
      { kind: "data", data: { cc: ["boss@corp.example"], count: 3 } },
      { kind: "file", file: { bytes: "a2VwdA==" } },
    ]);
    expect(res.status, res.raw).toBe(200);
    expect(JSON.parse(received.at(-1)!).params.message.parts).toEqual([
      text(`from ${MASK}`),
      { kind: "data", data: { cc: [MASK], count: 3 } },
      { kind: "file", file: { bytes: "a2VwdA==" } },
    ]);
    // Two addresses in the message, four in the answer, all rewritten.
    const log = await row(res.requestId);
    expect(JSON.parse(log.get("redacted_entity_counts")!)).toEqual({ email: 6 });
    expect(log.get("guardrail_enforced_hits") ?? "").not.toContain("mask_unsupported");
  });

  test("a script reads the numbers and field names of a data part", async (ctx) => {
    if (!app) return ctx.skip();
    const sentBefore = received.length;
    for (const data of [{ n: 4711 }, { account_ref: "x" }]) {
      const refused = await send(SCRIPTED, "message/send", [text("hi"), { kind: "data", data }]);
      expect(refused.raw).toContain("a2a-custom-number");
    }
    expect(received).toHaveLength(sentBefore);
    const passed = await send(SCRIPTED, "message/send", [text("hi"), { kind: "data", data: { n: 12 } }]);
    expect(passed.raw).not.toContain("a2a-custom-number");
    expect(received).toHaveLength(sentBefore + 1);
  });

  test("a message no guardrail changed is forwarded as sent", async (ctx) => {
    if (!app) return ctx.skip();
    const body = `{"method":"message/send", "id":7,"jsonrpc":"2.0","params":{"message":{"parts":[{"text":"hi","kind":"text"}]}}}`;
    expect((await post(WINDOW, body)).status).toBe(200);
    expect(JSON.parse(received.at(-1)!)).toEqual(JSON.parse(body));
  });

  test("a unary answer is masked wherever the agent repeats a text", async (ctx) => {
    if (!app) return ctx.skip();
    for (const method of ["message/send", "tasks/get"]) {
      const res = await send(WINDOW, method, [text("go")]);
      const { result } = JSON.parse(res.raw);
      expect(res.raw, method).not.toContain("@corp.example");
      expect(result.status.message.parts[0].text).toBe(`Mail ${MASK}`);
      expect(result.artifacts[0].parts).toEqual([text(`Mail ${MASK}`), { kind: "data", data: { to: MASK } }]);
      expect(result.history[0].parts[0].text).toBe("my own words");
      expect(result.history[1].parts[0].text).toBe(`Mail ${MASK}`);
    }
  });

  test("a unary answer is judged by what it carries, under any method and beside an error", async (ctx) => {
    if (!app) return ctx.skip();
    for (const [method, script] of [["tasks/list", "go"], ["vendor/ask", "go"], ["message/send", "error-and-result"]]) {
      const res = await send(WINDOW, method, [text(script)]);
      expect(res.status, method).toBe(200);
      expect(JSON.parse(res.raw).result.status.message.parts[0].text, method).toBe(`Mail ${MASK}`);
      expect(res.raw, method).not.toContain("@corp.example");
    }
  });

  test("a blocked unary answer is a 422 in the JSON-RPC envelope", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await send(WINDOW, "message/send", [text("block-me")]);
    expect(res.status).toBe(422);
    expect(JSON.parse(res.raw)).toMatchObject({ jsonrpc: "2.0", id: 7, error: { message: expect.stringContaining("guardrail") } });
    expect(res.raw).not.toContain(BLOCKED);
    const log = await row(res.requestId);
    expect(log.get("status_code")).toBe("422");
  });

  for (const [mode, key] of [["window", WINDOW], ["buffer_full", BUFFER]] as const) {
    test(`${mode}: a value split over artifact chunks is masked, events keep their order`, async (ctx) => {
      if (!app) return ctx.skip();
      for (const script of ["split", "split-v1"]) {
        const res = await send(key, "message/stream", [text(script)]);
        expect(res.status).toBe(200);
        const got = events(res.raw).map((e) => e.result);
        expect(got, res.raw).toHaveLength(STREAMS[script].length);
        const kinds = (list: Json[]) => list.map((e) => (e.artifact ?? e.artifactUpdate ? "artifact" : "status"));
        expect(kinds(got)).toEqual(kinds(STREAMS[script]));
        const artifact = got
          .flatMap((e) => (e.artifact ?? e.artifactUpdate?.artifact)?.parts ?? [])
          .map((p: Json) => p.text)
          .join("");
        expect(artifact).toBe(`Write to ${MASK} today`);
        const log = await row(res.requestId);
        expect(log.get("status_code")).toBe("200");
        expect(JSON.stringify([...log])).not.toContain("ce@corp");
      }
    });

    test(`${mode}: an artifact sent in one plain update is judged at once and holds no progress up`, async (ctx) => {
      if (!app) return ctx.skip();
      const res = await fetch(`${app.proxyUrl}/a2a/worker`, {
        method: "POST",
        headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 7, method: "message/stream", params: { message: { role: "user", messageId: "m", parts: [text("plain")] } } }),
        signal: AbortSignal.timeout(10_000),
      });
      const reader = res.body!.getReader();
      let seen = "";
      while (!seen.includes("still going")) seen += Buffer.from((await reader.read()).value!).toString("utf8");
      await reader.cancel();
      expect(seen).toContain(`Write to ${MASK}`);
      expect(seen).not.toContain("plain@corp.example");
    });

    test(`${mode}: a chunk is read behind what the opening task carried`, async (ctx) => {
      if (!app) return ctx.skip();
      const res = await send(key, "tasks/resubscribe", [text("snapshot")]);
      expect(events(res.raw), res.raw).toHaveLength(3);
      expect(res.raw).not.toContain("corp.example");
      expect(res.raw).toContain(" today");
    });

    test(`${mode}: a caller that hangs up on held text is counted for it, and it is not captured`, async (ctx) => {
      if (!app) return ctx.skip();
      const abort = new AbortController();
      const res = await fetch(`${app.proxyUrl}/a2a/worker`, {
        method: "POST",
        headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 7, method: "message/stream", params: { message: { role: "user", messageId: "m", parts: [text("hang")] } } }),
        signal: abort.signal,
      });
      const id = res.headers.get("x-aisix-request-id")!;
      const reader = res.body!.getReader();
      let seen = "";
      while (!seen.includes("started")) seen += Buffer.from((await reader.read()).value!).toString("utf8");
      // The gateway has the held chunk already; let it take it up.
      await new Promise((r) => setTimeout(r, 300));
      expect(seen).not.toContain("HELDWORDS");
      abort.abort();
      const log = await row(id);
      expect(log.get("status_code")).toBe("499");
      // More than "started" alone, of text no guardrail had passed yet.
      expect(Number(log.get("completion_tokens"))).toBeGreaterThan(10);
      expect(JSON.stringify([...log])).not.toContain("HELDWORDS");
    });

    test(`${mode}: an error event that carries content is captured as the caller got it`, async (ctx) => {
      if (!app) return ctx.skip();
      const res = await send(key, "tasks/resubscribe", [text("error-and-result")]);
      expect(events(res.raw), res.raw).toHaveLength(1);
      expect(res.raw).not.toContain("corp.example");
      const log = await row(res.requestId);
      expect(JSON.stringify([...log])).toContain("partial");
      expect(JSON.stringify([...log])).not.toContain("corp.example");
    });

    test(`${mode}: a blocked artifact ends the stream with one error event`, async (ctx) => {
      if (!app) return ctx.skip();
      const res = await send(key, "message/stream", [text("blocked")]);
      const got = events(res.raw);
      expect(got, res.raw).toHaveLength(2);
      expect(got[0].result.status.message.parts[0].text).toBe("started");
      expect(got[1]).toMatchObject({ jsonrpc: "2.0", id: 7, error: { message: expect.stringContaining("guardrail") } });
      expect(res.raw).not.toContain("forbidden-");
      const log = await row(res.requestId);
      expect(log.get("status_code")).toBe("422");
    });
  }

  test("a body that is not a JSON object is an invalid request", async (ctx) => {
    if (!app) return ctx.skip();
    const before = received.length;
    for (const body of ["[]", `[{"jsonrpc":"2.0","id":1,"method":"message/send"}]`, `"x"`, "{"]) {
      const res = await post(WINDOW, body);
      expect(res.status, body).toBe(400);
      expect(JSON.parse(res.raw), body).toMatchObject({ jsonrpc: "2.0", id: null, error: { code: -32600 } });
    }
    expect(received.length, "the agent was not contacted").toBe(before);
  });
});
