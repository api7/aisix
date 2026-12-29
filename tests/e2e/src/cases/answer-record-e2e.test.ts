import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  scrapeMetrics,
  spawnApp,
  startMockSls,
  sumMetric,
  slsLogsFor,
  waitConfigPropagation,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: what the usage event of a `/v1/messages` or `/v1/responses` call says
// about the answer — the time the upstream took, the tokens, the model that
// answered and the exported text — on both the native relay and the
// translated one, when an output guardrail holds the answer back.

const sha256 = (value: string) => createHash("sha256").update(value).digest("hex");
const EMAIL = "jane.doe@example.com";
const TEXT = `Write to ${EMAIL} for the full report.`;
const VERSION = "m-2026-01-01";
const SLOW_MS = 600;
const LONG = "The quarterly report covers revenue and staffing. ".repeat(60);

type Ending = "whole" | "cut" | "empty" | "failed" | "call" | "unterminated";
type Protocol = "chat" | "messages" | "responses";

const sse = (value: object, event?: string) =>
  `${event ? `event: ${event}\n` : ""}data: ${JSON.stringify(value)}\n\n`;

function streamOf(protocol: Protocol, text: string, ending: Ending): string {
  if (ending === "empty") return "";
  if (protocol === "chat") {
    const chunk = (choices: object[], usage: object | null = null) =>
      sse({ id: "chatcmpl-ar", object: "chat.completion.chunk", model: VERSION, choices, usage });
    const body = chunk([{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }]);
    if (ending === "cut") return body;
    return (
      body +
      chunk([{ index: 0, delta: {}, finish_reason: "stop" }]) +
      chunk([], { prompt_tokens: 11, completion_tokens: 5, total_tokens: 16 }) +
      "data: [DONE]\n\n"
    );
  }
  if (protocol === "messages") {
    const frames: Record<string, unknown>[] = [
      {
        type: "message_start",
        message: {
          id: "msg_ar", type: "message", role: "assistant", model: VERSION, content: [], stop_reason: null,
          usage: { input_tokens: 11, output_tokens: 0, cache_read_input_tokens: 40 },
        },
      },
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text } },
    ];
    // The stream ends on the text, with no blank line after it.
    if (ending === "unterminated") return frames.map((f) => sse(f, String(f.type))).join("").trimEnd();
    if (ending !== "cut") {
      frames.push(
        { type: "content_block_stop", index: 0 },
        {
          type: "message_delta",
          delta: { stop_reason: "end_turn" },
          usage: { output_tokens: 12, output_tokens_details: { thinking_tokens: 7 } },
        },
        { type: "message_stop" },
      );
    }
    return frames.map((f) => sse(f, String(f.type))).join("");
  }
  const response = (status: string, output: object[], usage: object | null) => ({
    id: "resp_ar", object: "response", status, model: VERSION, output, usage,
  });
  const frames: Record<string, unknown>[] = [
    { type: "response.created", response: response("in_progress", [], null) },
    { type: "response.output_text.delta", item_id: "i", output_index: 0, content_index: 0, delta: text },
  ];
  // The text as a tool call's input.
  if (ending === "call") {
    const args = JSON.stringify({ note: text });
    const item = {
      type: "function_call", id: "f", call_id: "c", name: "send", arguments: args, status: "completed",
    };
    frames.splice(1);
    frames.push(
      { type: "response.output_item.added", output_index: 0, item: { ...item, arguments: "", status: "in_progress" } },
      { type: "response.function_call_arguments.delta", item_id: "f", output_index: 0, delta: args.slice(0, 20) },
      { type: "response.function_call_arguments.delta", item_id: "f", output_index: 0, delta: args.slice(20) },
      { type: "response.function_call_arguments.done", item_id: "f", output_index: 0, arguments: args },
      { type: "response.output_item.done", output_index: 0, item },
      {
        type: "response.completed",
        response: response("completed", [item], { input_tokens: 11, output_tokens: 5, total_tokens: 16 }),
      },
    );
  }
  if (ending === "failed") frames.push({ type: "response.failed", response: response("failed", [], null) });
  if (ending === "whole") {
    const item = {
      type: "message", id: "i", role: "assistant", status: "completed",
      content: [{ type: "output_text", text, annotations: [] }],
    };
    frames.push({
      type: "response.completed",
      response: response("completed", [item], { input_tokens: 11, output_tokens: 5, total_tokens: 16 }),
    });
  }
  return frames.map((f) => sse(f, String(f.type))).join("");
}

function jsonOf(protocol: Protocol, text: string): object {
  if (protocol === "chat") {
    return {
      id: "chatcmpl-ar", object: "chat.completion", created: 1, model: VERSION,
      choices: [{ index: 0, message: { role: "assistant", content: text }, finish_reason: "stop" }],
      usage: { prompt_tokens: 11, completion_tokens: 5, total_tokens: 16 },
    };
  }
  if (protocol === "messages") {
    return {
      id: "msg_ar", type: "message", role: "assistant", model: VERSION, stop_reason: "end_turn",
      content: [{ type: "text", text }],
      usage: {
        input_tokens: 11, output_tokens: 12, cache_read_input_tokens: 40,
        output_tokens_details: { thinking_tokens: 7 },
      },
    };
  }
  return {
    id: "resp_ar", object: "response", status: "completed", model: VERSION,
    output: [
      {
        type: "message", id: "i", role: "assistant", status: "completed",
        content: [{ type: "output_text", text, annotations: [] }],
      },
    ],
    usage: { input_tokens: 11, output_tokens: 5, total_tokens: 16 },
  };
}

/** The ways a call reaches its upstream: the API called and the one it lands on. */
const SURFACES = {
  "messages-native": { path: "/v1/messages", upstream: "messages" },
  "messages-translated": { path: "/v1/messages", upstream: "chat" },
  "responses-native": { path: "/v1/responses", upstream: "responses" },
  "responses-translated": { path: "/v1/responses", upstream: "chat" },
  chat: { path: "/v1/chat/completions", upstream: "chat" },
} as const;
type Surface = keyof typeof SURFACES;
const TRANSLATABLE = (Object.keys(SURFACES) as Surface[]).filter((s) => s !== "chat");

const requestOf = (surface: Surface, model: string, stream: boolean) => {
  if (SURFACES[surface].path === "/v1/responses") return { model, input: "hello", stream };
  return { model, max_tokens: 64, messages: [{ role: "user", content: "hello" }], stream };
};

const script = (url: string) => `
export async function checkOutput(ctx) {
  await fetch(${JSON.stringify(url)}, { method: "POST", body: ctx.text });
  return { action: "none" };
}
`;
const MASK_SCRIPT = `
export async function checkOutput(ctx) {
  return { action: "mask", segments: ctx.segments.map((s) => s.replaceAll(${JSON.stringify(EMAIL)}, "[SCRIPT]")) };
}
`;

describe("the usage event of an answer", () => {
  let reachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let seed: SeedClient;
  const servers: Server[] = [];
  let upstreamUrl = "";
  let caseNo = 0;
  const guards: Record<string, string> = {};
  const asked: string[] = [];

  const listen = async (reply: (path: string, res: ServerResponse, body: string) => void) => {
    const server = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => reply(req.url ?? "", res, Buffer.concat(chunks).toString()));
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    servers.push(server);
    return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    reachable = await etcd.ping();
    if (!reachable) return;
    sls = await startMockSls();
    // The provider key's base path names the ending and the text.
    upstreamUrl = await listen((path, res, body) => {
      const [, ending, text] = path.split("/") as [string, Ending, string];
      const protocol = path.endsWith("/chat/completions")
        ? "chat"
        : path.endsWith("/messages")
          ? "messages"
          : "responses";
      const answer = text === "long" ? LONG : TEXT;
      if (!JSON.parse(body).stream) {
        res.writeHead(200, { "content-type": "application/json" });
        return void res.end(JSON.stringify(jsonOf(protocol, answer)));
      }
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write(streamOf(protocol, answer, ending) || ": open\n\n");
      if (ending === "cut") return void setTimeout(() => res.destroy(), 150);
      res.end();
    });
    const slow = await listen((_path, res) => void setTimeout(() => res.end("ok"), SLOW_MS));
    const silent = await listen((_path, _res, body) => void asked.push(body));

    app = await spawnApp({
      extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" },
    });
    seed = new SeedClient(etcd, app.etcdPrefix);
    const exporter = {
      enabled: true, kind: "aliyun_sls", endpoint: sls.url, project: "aisix-e2e-obs", credential_ref: "mock",
    };
    await seed.createObservabilityExporter({ ...exporter, name: "ar-full", logstore: "full", content_mode: "full" });

    const hold = { enabled: true, hook_point: "output", stream_processing_mode: "buffer_full" };
    const pii = { kind: "pii", detectors: [{ type: "email", action: "mask" }] };
    const rows: Record<string, object> = {
      slow: { ...hold, kind: "custom", script: script(slow), timeout_ms: 10_000 },
      silent: { ...hold, kind: "custom", script: script(silent), timeout_ms: 60_000 },
      pii: { ...hold, ...pii },
      piiWindow: { enabled: true, hook_point: "output", ...pii },
      script: { ...hold, kind: "custom", script: MASK_SCRIPT, timeout_ms: 10_000 },
      capped: { ...hold, ...pii, max_buffer_bytes: 1024, on_buffer_exceeded: "fail_closed" },
      input: { enabled: true, hook_point: "input", ...pii },
      keyword: {
        enabled: true, hook_point: "input", kind: "keyword", patterns: [{ kind: "literal", value: "hello" }],
      },
    };
    for (const [name, row] of Object.entries(rows)) {
      guards[name] = (await seed.createGuardrail({ name: `ar-${name}`, ...row }, { attach: false })).id;
    }
    const gate = "sk-ar-gate";
    await seed.createApiKey({ key_hash: sha256(gate), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, gate);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    for (const server of servers) {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
    await sls?.close();
  });

  /** A model and a key of its own, the key bound to `guard`. */
  async function setUp(
    surface: Surface,
    opts: { guard?: string; ending?: Ending; text?: string; openaiAdapter?: boolean; ensemble?: boolean } = {},
  ) {
    const name = `ar-${++caseNo}`;
    const base = `${upstreamUrl}/${opts.ending ?? "whole"}/${opts.text ?? "short"}`;
    const native = SURFACES[surface].upstream === "messages";
    const anthropic = native && !opts.openaiAdapter;
    const pk = await seed.createProviderKey({
      display_name: `${name}-pk`,
      provider: anthropic ? "anthropic" : "openai",
      adapter: anthropic ? "anthropic" : "openai",
      api_key: "sk-mock",
      api_base: anthropic ? base : `${base}/v1`,
      ...(surface === "responses-native" || anthropic
        ? {}
        : { apis: native ? { messages: { base: `${base}/v1` } } : {} }),
    });
    await seed.createModel({
      display_name: name, provider: anthropic ? "anthropic" : "openai", model_name: "m",
      provider_key_id: pk.id, cooldown: { enabled: false },
    });
    if (opts.ensemble) {
      await seed.createModel({
        display_name: `${name}-ensemble`,
        ensemble: { panel: [{ model: name }], judge: { model: name }, min_responses: 1 },
      });
    }
    const token = `sk-${name}`;
    const key = await seed.createApiKey({ key_hash: sha256(token), allowed_models: ["*"] });
    if (opts.guard) {
      await seed.update("guardrail_attachments", randomUUID(), {
        guardrail_id: guards[opts.guard], scope_type: "api_key", scope_id: key.id, priority: 1,
      });
    }
    // Written last, so a key that authenticates has its guardrail bound.
    const ready = `sk-${name}-ready`;
    await seed.createApiKey({ key_hash: sha256(ready), allowed_models: ["*"] });
    const probe = new ProxyClient(app!.proxyUrl, ready);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
    const post = (body: object, signal?: AbortSignal, path: string = SURFACES[surface].path) =>
      fetch(`${app!.proxyUrl}${path}`, {
        method: "POST",
        headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
        body: JSON.stringify(body),
        signal,
      });
    const row = async () => {
      const rows = () => slsLogsFor(sls!, "full").filter((r) => r.get("api_key_id") === key.id);
      await waitConfigPropagation(async () => rows().length > 0);
      expect(rows()).toHaveLength(1);
      return rows()[0];
    };
    return { name, post, row };
  }

  for (const surface of Object.keys(SURFACES) as Surface[]) {
    for (const stream of [false, true]) {
      // Chat's own non-streaming path never counted the guardrail.
      if (surface === "chat" && !stream) continue;
      test.concurrent(`${surface}, stream ${stream}: the upstream latency leaves the output check out`, async (ctx) => {
        if (!reachable) return ctx.skip();
        const c = await setUp(surface, { guard: "slow" });
        const res = await c.post(requestOf(surface, c.name, stream));
        expect(res.status).toBe(200);
        await res.text();
        const row = await c.row();
        // The difference, not the upstream's own time: a busy runner delays the
        // mock's answer too.
        const latency = (side: string) => Number(row.get(`${side}_latency_ms`));
        expect(row.get("upstream_latency_ms")).toBeDefined();
        expect(latency("downstream") - latency("upstream")).toBeGreaterThanOrEqual(SLOW_MS - 50);
        expect(row.get("provider_model_version")).toBe(VERSION);
      });
    }
  }

  for (const surface of TRANSLATABLE) {
    test.concurrent(`${surface}: a caller that leaves while the answer is held received no output`, async (ctx) => {
      if (!reachable) return ctx.skip();
      const c = await setUp(surface, { guard: "silent" });
      const before = asked.length;
      const controller = new AbortController();
      const reading = c
        .post(requestOf(surface, c.name, true), controller.signal)
        .then((res) => res.text())
        .catch(() => "");
      // Each case asks once; wait for one more than there were.
      await waitConfigPropagation(async () => asked.length > before);
      await new Promise((resolve) => setTimeout(resolve, 500));
      controller.abort();
      await reading;
      const row = await c.row();
      expect(row.get("status_code")).toBe("499");
      expect(Number(row.get("completion_tokens") || 0)).toBe(0);
      expect(row.get("response") ?? "").not.toContain("jane");
      if (surface === "messages-native") expect([...row]).toEqual(expect.arrayContaining([["cache_read_tokens", "40"]]));
    });

    test.concurrent(`${surface}: one masked value is one hit`, async (ctx) => {
      if (!reachable) return ctx.skip();
      const c = await setUp(surface, { guard: "pii" });
      const res = await c.post(requestOf(surface, c.name, true));
      expect(await res.text()).not.toContain(EMAIL);
      const row = await c.row();
      expect(JSON.parse(row.get("guardrail_enforced_hits") || "null")).toMatchObject([{ counts: { email: 1 } }]);
      const exported = `${row.get("response")}${row.get("output_messages")}`;
      expect(exported).toContain("for the full report");
      expect(exported).not.toContain(EMAIL);
    });
  }

  for (const surface of Object.keys(SURFACES) as Surface[]) {
    for (const guard of ["pii", "script"]) {
      test.concurrent(`${surface}: an upstream cut off under a held ${guard} mask exports no original`, async (ctx) => {
        if (!reachable) return ctx.skip();
        const c = await setUp(surface, { guard, ending: "cut" });
        await c.post(requestOf(surface, c.name, true)).then((res) => res.text()).catch(() => "");
        const row = await c.row();
        expect(JSON.stringify([...row])).not.toContain(EMAIL);
        if (guard === "pii" && surface !== "responses-native") {
          expect(row.get("response")).toContain("for the full report");
        }
      });
    }
  }

  for (const openaiAdapter of [false, true]) {
    test.concurrent(`thinking tokens and the protocol of a Messages call, openai adapter ${openaiAdapter}`, async (ctx) => {
      if (!reachable) return ctx.skip();
      for (const stream of [false, true]) {
        const c = await setUp("messages-native", { openaiAdapter });
        const res = await c.post(requestOf("messages-native", c.name, stream));
        expect(res.status).toBe(200);
        await res.text();
        const row = await c.row();
        expect(row.get("reasoning_tokens")).toBe("7");
        expect(row.get("completion_tokens")).toBe("12");
        const samples = await scrapeMetrics(app!.metricsUrl);
        const events = (upstream_protocol: string) =>
          sumMetric(samples, "aisix_usage_events_emitted_total", { model: c.name, upstream_protocol });
        expect([events("anthropic"), events("openai")]).toEqual([1, 0]);
      }
    });
  }

  for (const guard of ["pii", "piiWindow"]) {
    test.concurrent(`responses-native: one value masked in a tool call is one hit, ${guard}`, async (ctx) => {
      if (!reachable) return ctx.skip();
      const c = await setUp("responses-native", { guard, ending: "call" });
      const res = await c.post(requestOf("responses-native", c.name, true));
      const body = await res.text();
      expect(body).toContain("response.completed");
      expect(body).not.toContain(EMAIL);
      const hits = JSON.parse((await c.row()).get("guardrail_enforced_hits") || "null");
      expect(hits).toMatchObject([{ counts: { email: 1 } }]);
    });
  }

  test.concurrent("a last frame without its blank line is exported once, masked", async (ctx) => {
    if (!reachable) return ctx.skip();
    const c = await setUp("messages-native", { guard: "piiWindow", ending: "unterminated" });
    const res = await c.post(requestOf("messages-native", c.name, true));
    expect(await res.text()).not.toContain(EMAIL);
    const row = JSON.stringify([...(await c.row())]);
    expect(row.split("for the full report")).toHaveLength(2);
    expect(row).not.toContain(EMAIL);
  });

  test.concurrent("an ensemble model is refused before a guardrail runs", async (ctx) => {
    if (!reachable) return ctx.skip();
    const c = await setUp("chat", { guard: "keyword", ensemble: true });
    const model = `${c.name}-ensemble`;
    for (const path of ["/v1/messages", "/v1/messages/count_tokens", "/v1/responses"]) {
      const surface = path === "/v1/responses" ? "responses-native" : "messages-native";
      const res = await c.post(requestOf(surface, model, false), undefined, path);
      expect([path, res.status]).toEqual([path, 400]);
      expect(await res.text()).toMatch(/ensemble/i);
    }
  });

  for (const path of ["/v1/messages", "/v1/messages/count_tokens"]) {
    test.concurrent(`${path}: a request no guardrail can read is exported masked`, async (ctx) => {
      if (!reachable) return ctx.skip();
      const c = await setUp("messages-native", { guard: "input" });
      const res = await c.post(
        { model: c.name, max_tokens: 8, messages: [{ role: 7, content: `write to ${EMAIL} soon` }] },
        undefined,
        path,
      );
      expect(res.status).toBeGreaterThanOrEqual(400);
      await res.text();
      const row = JSON.stringify([...(await c.row())]);
      expect(row).toContain("soon");
      expect(row).not.toContain(EMAIL);
    });
  }

  test.concurrent("a translated Messages stream with no answer ends in an error", async (ctx) => {
    if (!reachable) return ctx.skip();
    const c = await setUp("messages-translated", { ending: "empty" });
    const res = await c.post(requestOf("messages-translated", c.name, true));
    const body = await res.text();
    expect(body).toContain("event: error");
    expect(body).not.toContain("message_stop");
    expect((await c.row()).get("status_code")).toBe("502");
  });

  test.concurrent("a held Responses answer over the buffer limit keeps its tokens", async (ctx) => {
    if (!reachable) return ctx.skip();
    const c = await setUp("responses-native", { guard: "capped", text: "long" });
    const res = await c.post(requestOf("responses-native", c.name, true));
    expect(res.status).toBe(422);
    await res.text();
    const row = await c.row();
    expect(Number(row.get("completion_tokens"))).toBeGreaterThan(0);
    expect(Number(row.get("prompt_tokens"))).toBeGreaterThan(0);
  });

  test.concurrent("a failed response keeps the usage its upstream sent", async (ctx) => {
    if (!reachable) return ctx.skip();
    const c = await setUp("responses-native", { ending: "failed" });
    const res = await c.post(requestOf("responses-native", c.name, true));
    const failed = (await res.text())
      .split("\n")
      .filter((l) => l.startsWith("data: "))
      .map((l) => JSON.parse(l.slice(6)))
      .find((f) => f.type === "response.failed");
    expect(failed.response.usage).toBeNull();
    expect(Number((await c.row()).get("completion_tokens"))).toBeGreaterThan(0);
  });
});

describe("a stream a window guardrail stops, with no full-content export", () => {
  test("counts the text the guardrail held", async (ctx) => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return ctx.skip();
    const sls = await startMockSls();
    const server = createServer((req, res) => {
      req.resume();
      req.on("end", () => {
        res.writeHead(200, { "content-type": "text/event-stream" });
        // No usage arrives: the terminal event is never sent.
        res.end(streamOf("responses", `${"plain words ".repeat(20)}${EMAIL}`, "cut"));
      });
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const app = await spawnApp({
      extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" },
    });
    try {
      const seed = new SeedClient(etcd, app.etcdPrefix);
      await seed.createObservabilityExporter({
        name: "ar-meta", enabled: true, kind: "aliyun_sls", endpoint: sls.url, project: "aisix-e2e-obs",
        logstore: "meta", credential_ref: "mock", content_mode: "metadata_only",
      });
      await seed.createGuardrail({
        name: "ar-window", enabled: true, hook_point: "output", kind: "pii",
        detectors: [{ type: "email", action: "block" }],
      });
      const pk = await seed.createProviderKey({
        display_name: "ar-window-pk", api_key: "sk-mock",
        api_base: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
      });
      await seed.createModel({
        display_name: "ar-window", provider: "openai", model_name: "m", provider_key_id: pk.id,
      });
      const key = "sk-ar-window";
      await seed.createApiKey({ key_hash: sha256(key), allowed_models: ["*"] });
      const proxy = new ProxyClient(app.proxyUrl, key);
      await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
      const res = await fetch(`${app.proxyUrl}/v1/responses`, {
        method: "POST",
        headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
        body: JSON.stringify(requestOf("responses-native", "ar-window", true)),
      });
      expect(await res.text()).not.toContain("plain words");
      await waitConfigPropagation(async () => slsLogsFor(sls, "meta").length > 0);
      const [row] = slsLogsFor(sls, "meta");
      expect(row.get("guardrail_blocked")).toBe("true");
      expect(Number(row.get("completion_tokens"))).toBeGreaterThan(20);
    } finally {
      await app.exit();
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
      await sls.close();
    }
  });
});
