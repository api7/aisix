import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, ProxyClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// E2E: a custom tool call (`tools[].type: "custom"`) carries free-text
// `custom.input` instead of JSON `function.arguments`. Guardrails read it
// like a function call's arguments: an output guardrail scans and masks the
// input a model generated — streamed (window and buffer_full) and not — and
// an input guardrail scans and masks the input of a custom call replayed in
// the request history.
//
// A Chat client reaches custom calls through a provider key that serves the
// OpenAI Responses API instead of Chat Completions: the upstream answers with
// a `custom_tool_call` item, streamed as `response.custom_tool_call_input.delta`
// events (https://platform.openai.com/docs/api-reference/responses-streaming).

const CALLER = "sk-custom-tool-input-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const KEYWORD = "zebra-launch-code";
const EMAIL = "jane.doe@example.com";
const DENY_INPUT = `*** Begin Patch\n*** Add File: notes.txt\n+the ${KEYWORD} is here\n*** End Patch`;
const PII_INPUT = `*** Begin Patch\n*** Add File: notes.txt\n+write to ${EMAIL} today\n*** End Patch`;
const CLEAN_INPUT = "*** Begin Patch\n*** Add File: notes.txt\n+nothing to see\n*** End Patch";
const INPUTS: Record<string, string> = { deny: DENY_INPUT, pii: PII_INPUT, clean: CLEAN_INPUT };

const CUSTOM_TOOL = { type: "custom", custom: { name: "apply_patch", description: "Applies a patch." } };

// A Responses upstream that answers every request with one custom tool call,
// whose input the caller's last user message selects (`scenario:<name>`).
class ResponsesUpstream {
  readonly received: any[] = [];
  private constructor(private readonly server: Server) {}

  static async start(): Promise<ResponsesUpstream> {
    let self: ResponsesUpstream | undefined;
    const server = createServer((req, res) => void self!.handle(req, res));
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    self = new ResponsesUpstream(server);
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    return self;
  }

  get baseUrl(): string {
    return `http://127.0.0.1:${(this.server.address() as AddressInfo).port}`;
  }

  close(): Promise<void> {
    return new Promise((r) => this.server.close(() => r()));
  }

  private async handle(req: IncomingMessage, res: import("node:http").ServerResponse) {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const body = raw ? JSON.parse(raw) : {};
    this.received.push(body);
    if (req.url !== "/v1/responses") {
      res.writeHead(404, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "Unknown path." } }));
      return;
    }
    const scenario = /scenario:(\w+)/.exec(JSON.stringify(body.input))?.[1] ?? "clean";
    const input = INPUTS[scenario] ?? CLEAN_INPUT;
    const item = { id: "ctc_1", type: "custom_tool_call", status: "completed", call_id: "call_1", name: "apply_patch", input };
    const usage = { input_tokens: 12, output_tokens: 30, total_tokens: 42 };
    const response = (status: string, output: unknown[]) => ({
      id: "resp_1", object: "response", created_at: 1, status, model: body.model, output,
      ...(status === "completed" ? { usage } : {}),
    });
    if (!body.stream) {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify(response("completed", [item])));
      return;
    }
    let seq = 0;
    const ev = (type: string, data: Record<string, unknown>) =>
      `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: seq++, ...data })}\n\n`;
    const pieces = Array.from({ length: Math.ceil(input.length / 4) }, (_, i) => input.slice(i * 4, i * 4 + 4));
    res.writeHead(200, { "content-type": "text/event-stream" });
    for (const frame of [
      ev("response.created", { response: response("in_progress", []) }),
      ev("response.output_item.added", { output_index: 0, item: { ...item, status: "in_progress", input: "" } }),
      ...pieces.map((delta) => ev("response.custom_tool_call_input.delta", { item_id: "ctc_1", output_index: 0, delta })),
      ev("response.custom_tool_call_input.done", { item_id: "ctc_1", output_index: 0, input }),
      ev("response.output_item.done", { output_index: 0, item }),
      ev("response.completed", { response: response("completed", [item]) }),
    ]) {
      res.write(frame);
    }
    res.end();
  }
}

const OUTPUT_ROWS: Record<string, Record<string, unknown>> = {
  "ct-deny": { kind: "keyword", patterns: [{ kind: "literal", value: KEYWORD }] },
  "ct-deny-buffered": { kind: "pii", detectors: [{ type: "email", action: "block" }], stream_processing_mode: "buffer_full" },
  // The clean input and the call's name are past this cap.
  "ct-cap": { kind: "pii", detectors: [{ type: "email", action: "block" }], max_buffer_bytes: 40, on_buffer_exceeded: "fail_closed" },
  "ct-mask": { kind: "pii", detectors: [{ type: "email", action: "mask" }] },
  "ct-mask-buffered": { kind: "pii", detectors: [{ type: "email", action: "mask" }], stream_processing_mode: "buffer_full" },
};
const INPUT_ROWS: Record<string, Record<string, unknown>> = {
  "ct-in-deny": { kind: "keyword", patterns: [{ kind: "literal", value: KEYWORD }] },
  "ct-in-mask": { kind: "pii", detectors: [{ type: "email", action: "mask" }] },
};

type Ev = Record<string, any>;

/** The data payloads of an SSE body, `[DONE]` kept as a string. */
const sseData = (text: string) =>
  text
    .split(/\r?\n\r?\n/)
    .flatMap((frame) => frame.split(/\r?\n/).filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()))
    .filter((d) => d.length > 0)
    .map((d) => (d === "[DONE]" ? d : (JSON.parse(d) as Ev)));

/** The custom tool input a Chat client assembles from the streamed deltas. */
const assembledInput = (events: (Ev | string)[]) =>
  events
    .flatMap((e) => (typeof e === "string" ? [] : (e.choices?.[0]?.delta?.tool_calls ?? [])))
    .map((tc: Ev) => tc.custom?.input ?? "")
    .join("");

describe("guardrails read a custom tool call's input", () => {
  let app: SpawnedApp | undefined;
  let upstream: ResponsesUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await ResponsesUpstream.start();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "ct-responses-only",
      api_key: "sk-responses-only",
      api_base: `${upstream.baseUrl}/v1`,
      apis: { chat_completions: { enabled: false }, responses: {} },
    });
    for (const [alias, rows] of [
      ...Object.entries(OUTPUT_ROWS).map(([a, r]) => [a, { output: r }] as const),
      ...Object.entries(INPUT_ROWS).map(([a, r]) => [a, { input: r }] as const),
    ]) {
      const model = await seed.createModel({ display_name: alias, provider: "openai", model_name: "gpt-5", provider_key_id: pk.id });
      for (const [hook, row] of Object.entries(rows)) {
        const g = await seed.createGuardrail({ name: `${alias}-${hook}`, enabled: true, hook_point: hook, ...row }, { attach: false });
        await seed.attachGuardrailToModel(g.id, model.id);
      }
    }
    await seed.createApiKey({
      key_hash: hash(CALLER),
      allowed_models: [...Object.keys(OUTPUT_ROWS), ...Object.keys(INPUT_ROWS)],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  const chat = (model: string, body: Record<string, unknown>) =>
    fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model, tools: [CUSTOM_TOOL], ...body }),
    });
  const ask = (scenario: string) => [{ role: "user", content: `Patch the notes. scenario:${scenario}` }];

  test.for([
    ["ct-deny", "deny", KEYWORD],
    ["ct-deny-buffered", "pii", EMAIL],
  ])("%s: a blocked value in a streamed custom input ends the stream", async ([model, scenario, value], ctx) => {
    if (!app) return ctx.skip();
    const res = await chat(model!, { stream: true, messages: ask(scenario!) });
    expect(res.status).toBe(200);
    const events = sseData(await res.text());
    expect(assembledInput(events)).not.toContain(value);
    expect(events).not.toContain("[DONE]");
    expect(events.some((e) => typeof e !== "string" && e.error !== undefined)).toBe(true);
  });

  test("a streamed custom input counts toward the tool-call cap", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("ct-cap", { stream: true, messages: ask("clean") });
    expect(res.status).toBe(200);
    const events = sseData(await res.text());
    expect(assembledInput(events).length).toBeLessThan(CLEAN_INPUT.length);
    expect(events).not.toContain("[DONE]");
    expect(events.some((e) => typeof e !== "string" && e.error !== undefined)).toBe(true);
  });

  test.for(["ct-mask", "ct-mask-buffered"])("%s: an address in a streamed custom input is masked", async (model, ctx) => {
    if (!app) return ctx.skip();
    const res = await chat(model, { stream: true, messages: ask("pii") });
    expect(res.status).toBe(200);
    const events = sseData(await res.text());
    const input = assembledInput(events);
    expect(input).not.toContain(EMAIL);
    expect(input).toBe(PII_INPUT.replace(EMAIL, "[EMAIL_REDACTED]"));
    expect(events.at(-1)).toBe("[DONE]");
  });

  test("a denied keyword in a custom input is refused when not streamed", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("ct-deny", { messages: ask("deny") });
    const text = await res.text();
    expect(res.status).toBe(422);
    expect(JSON.parse(text).error?.type).toBe("content_filter");
    expect(text).not.toContain(KEYWORD);
  });

  test("an address in a custom input is masked when not streamed", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("ct-mask", { messages: ask("pii") });
    expect(res.status).toBe(200);
    const body = (await res.json()) as Ev;
    const call = body.choices[0].message.tool_calls[0];
    expect(call.type).toBe("custom");
    expect(call.custom.input).toBe(PII_INPUT.replace(EMAIL, "[EMAIL_REDACTED]"));
  });

  // The request replays an earlier custom call and its output.
  const replay = (input: string) => [
    { role: "user", content: "Patch the notes. scenario:clean" },
    { role: "assistant", content: null, tool_calls: [{ id: "call_0", type: "custom", custom: { name: "apply_patch", input } }] },
    { role: "tool", tool_call_id: "call_0", content: "Done." },
    { role: "user", content: "Again. scenario:clean" },
  ];

  test("a denied keyword in a replayed custom input refuses the request", async (ctx) => {
    if (!app || !upstream) return ctx.skip();
    const before = upstream.received.length;
    const res = await chat("ct-in-deny", { messages: replay(DENY_INPUT) });
    const text = await res.text();
    expect(res.status).toBe(422);
    expect(JSON.parse(text).error?.type).toBe("content_filter");
    expect(text).not.toContain(KEYWORD);
    expect(upstream.received.length).toBe(before);
  });

  test("an address in a replayed custom input reaches the upstream masked", async (ctx) => {
    if (!app || !upstream) return ctx.skip();
    const res = await chat("ct-in-mask", { messages: replay(PII_INPUT) });
    expect(res.status).toBe(200);
    await res.text();
    const sent = upstream.received.at(-1);
    const call = sent.input.find((item: Ev) => item.type === "custom_tool_call");
    expect(call.input).toBe(PII_INPUT.replace(EMAIL, "[EMAIL_REDACTED]"));
    expect(JSON.stringify(sent)).not.toContain(EMAIL);
  });
});
