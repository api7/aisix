import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// An output guardrail reads a tool call's arguments by their parsed values:
// each parameter name, string value (escapes decoded) and number, the
// arguments joined across stream frames first. On every relay, streamed and
// buffered:
//
// - a deny keyword that names a parameter still refuses the call;
// - a deny keyword matching a value the upstream sent `\u`-escaped refuses it;
// - a masked value goes out masked, in arguments that still parse, and an
//   integer wider than 64 bits beside it goes out as the upstream sent it.
//
// The native Gemini relay reads arguments streamed as `partialArgs` the same
// way: string pieces joined per `jsonPath`, the parameter names it selects.

const CALLER = "sk-tool-arguments-by-value";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const TOOL = "get_weather";
const EMAIL = "jane.doe@example.com";
const MASKED = "[EMAIL_REDACTED]";
const WIDE = "12345678901234567890123";

// Arguments as the upstream sends them, by scenario. `cjk` escapes 北京.
const ARGS: Record<string, string> = {
  param: '{"location":"Paris"}',
  cjk: '{"city":"\\u5317\\u4eac"}',
  mask: `{"to":"${EMAIL}","note":"\\u4f60\\u597d","order":${WIDE}}`,
};
// Each split in two inside a value (and inside an escape), as a stream
// carries it.
const split = (s: string) => {
  const at = s.indexOf(":") + 5;
  return [s.slice(0, at), s.slice(at)];
};

const GUARDRAILS: Record<string, Record<string, unknown>> = {
  param: { kind: "keyword", patterns: [{ kind: "literal", value: "location" }] },
  cjk: { kind: "keyword", patterns: [{ kind: "literal", value: "北京" }] },
  mask: { kind: "pii", detectors: [{ type: "email", action: "mask" }] },
};
const SCENARIOS = Object.keys(ARGS);

const sse = (events: unknown[]) => events.map((e) => `data: ${typeof e === "string" ? e : JSON.stringify(e)}\n\n`).join("");
const anthropicSse = (events: Array<Record<string, unknown>>) =>
  events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join("");

function chatReply(args: string, stream: boolean): string {
  if (!stream) {
    return JSON.stringify({
      id: "chatcmpl-1",
      object: "chat.completion",
      created: 1,
      model: "gpt-4o",
      choices: [
        {
          index: 0,
          message: { role: "assistant", content: null, tool_calls: [{ id: "call_1", type: "function", function: { name: TOOL, arguments: args } }] },
          finish_reason: "tool_calls",
        },
      ],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    });
  }
  const chunk = (delta: Record<string, unknown>, finish_reason: string | null = null) => ({
    id: "chatcmpl-1",
    object: "chat.completion.chunk",
    created: 1,
    model: "gpt-4o",
    choices: [{ index: 0, delta, finish_reason }],
  });
  return sse([
    chunk({ role: "assistant", content: null }),
    chunk({ tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: TOOL, arguments: "" } }] }),
    ...split(args).map((piece) => chunk({ tool_calls: [{ index: 0, function: { arguments: piece } }] })),
    chunk({}, "tool_calls"),
    "[DONE]",
  ]);
}

function messagesReply(args: string, stream: boolean): string {
  if (!stream) {
    return JSON.stringify({
      id: "msg_1",
      type: "message",
      role: "assistant",
      model: "claude-sonnet-4-5",
      content: [{ type: "tool_use", id: "toolu_1", name: TOOL, input: JSON.parse(args) }],
      stop_reason: "tool_use",
      usage: { input_tokens: 1, output_tokens: 1 },
    });
  }
  return anthropicSse([
    {
      type: "message_start",
      message: { id: "msg_1", type: "message", role: "assistant", model: "claude-sonnet-4-5", content: [], stop_reason: null, usage: { input_tokens: 1, output_tokens: 1 } },
    },
    { type: "content_block_start", index: 0, content_block: { type: "tool_use", id: "toolu_1", name: TOOL, input: {} } },
    ...split(args).map((partial_json) => ({ type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json } })),
    { type: "content_block_stop", index: 0 },
    { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 1 } },
    { type: "message_stop" },
  ]);
}

function responsesReply(args: string, stream: boolean): string {
  const item = { type: "function_call", id: "fc_1", call_id: "call_1", name: TOOL, arguments: args, status: "completed" };
  const response = { id: "resp_1", object: "response", status: "completed", model: "gpt-4o", output: [item], usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 } };
  if (!stream) return JSON.stringify(response);
  return sse([
    { type: "response.created", response: { ...response, status: "in_progress", output: [] } },
    { type: "response.output_item.added", output_index: 0, item: { ...item, arguments: "", status: "in_progress" } },
    ...split(args).map((delta) => ({ type: "response.function_call_arguments.delta", item_id: "fc_1", output_index: 0, delta })),
    { type: "response.function_call_arguments.done", item_id: "fc_1", output_index: 0, name: TOOL, arguments: args },
    { type: "response.output_item.done", output_index: 0, item },
    { type: "response.completed", response },
  ]);
}

// Gemini `partialArgs`, as Vertex AI streams a call's arguments: the call's
// name alone, the string's pieces, its closing empty piece, and a last frame
// without `willContinue`; the full live shape is in
// guardrail-vertex-partial-args-e2e.test.ts.
const PARTIAL: Record<string, { path: string; pieces: string[] }> = {
  param: { path: "$.location", pieces: ["Paris"] },
  cjk: { path: "$.city", pieces: ["北", "京"] },
  mask: { path: "$.to", pieces: ["jane.doe@exa", "mple.com"] },
};
function geminiReply(scenario: string): string {
  const { path, pieces } = PARTIAL[scenario]!;
  const frame = (part: Record<string, unknown>, last = false) => ({
    candidates: [{ index: 0, content: { role: "model", parts: [part] }, ...(last ? { finishReason: "STOP" } : {}) }],
    usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
    modelVersion: "gemini-3-pro-preview",
    responseId: "gemini-partial",
  });
  return sse([
    frame({ functionCall: { name: TOOL, id: "call-1", willContinue: true } }),
    ...pieces.map((stringValue) => frame({ functionCall: { partialArgs: [{ jsonPath: path, stringValue, willContinue: true }], willContinue: true } })),
    frame({ functionCall: { partialArgs: [{ jsonPath: path, stringValue: "" }] } }),
    frame({ text: "" }, true),
  ]);
}

interface Surface {
  name: string;
  upstream: "openai" | "anthropic" | "openai-chat-only" | "gemini";
  path: (model: string) => string;
  body: (model: string, stream: boolean) => Record<string, unknown>;
  /** The arguments the caller received, joined; `undefined` when none. */
  args: (body: string, stream: boolean) => string | undefined;
  /** Whether a stream ran to the protocol's own end. */
  ended: (body: string) => boolean;
  stream: boolean[];
}

const events = (body: string): Record<string, any>[] =>
  body
    .split("\n")
    .filter((l) => l.startsWith("data:"))
    .map((l) => l.slice(5).trim())
    .filter((l) => l && l !== "[DONE]")
    // Every frame the gateway sends must parse.
    .map((l) => JSON.parse(l));

const chatArgs = (body: string, stream: boolean) =>
  stream
    ? events(body).map((e) => e.choices?.[0]?.delta?.tool_calls?.[0]?.function?.arguments ?? "").join("")
    : JSON.parse(body).choices?.[0]?.message?.tool_calls?.[0]?.function?.arguments;
const messagesArgs = (body: string, stream: boolean) =>
  stream
    ? events(body).map((e) => (e.delta?.type === "input_json_delta" ? e.delta.partial_json : "")).join("")
    : JSON.stringify(JSON.parse(body).content?.find((b: any) => b.type === "tool_use")?.input);
const responsesArgs = (body: string, stream: boolean) =>
  stream
    ? events(body).map((e) => (e.type === "response.function_call_arguments.delta" ? e.delta : "")).join("")
    : JSON.parse(body).output?.find((i: any) => i.type === "function_call")?.arguments;

const SURFACES: Surface[] = [
  {
    name: "chat",
    upstream: "openai",
    path: () => "/v1/chat/completions",
    body: (model, stream) => ({ model, stream, messages: [{ role: "user", content: "weather?" }] }),
    args: chatArgs,
    ended: (body) => body.includes("data: [DONE]") && events(body).some((e) => e.choices?.[0]?.finish_reason === "tool_calls"),
    stream: [false, true],
  },
  {
    name: "messages",
    upstream: "anthropic",
    path: () => "/v1/messages",
    body: (model, stream) => ({ model, stream, max_tokens: 64, messages: [{ role: "user", content: "weather?" }] }),
    args: messagesArgs,
    ended: (body) => events(body).some((e) => e.type === "message_stop"),
    stream: [false, true],
  },
  {
    name: "messages-over-chat",
    upstream: "openai",
    path: () => "/v1/messages",
    body: (model, stream) => ({ model, stream, max_tokens: 64, messages: [{ role: "user", content: "weather?" }] }),
    args: messagesArgs,
    ended: (body) => events(body).some((e) => e.type === "message_stop"),
    stream: [false, true],
  },
  {
    name: "responses",
    upstream: "openai",
    path: () => "/v1/responses",
    body: (model, stream) => ({ model, stream, input: "weather?" }),
    args: responsesArgs,
    ended: (body) => events(body).some((e) => e.type === "response.completed"),
    stream: [false, true],
  },
  {
    name: "responses-over-chat",
    upstream: "openai-chat-only",
    path: () => "/v1/responses",
    body: (model, stream) => ({ model, stream, input: "weather?" }),
    args: responsesArgs,
    ended: (body) => events(body).some((e) => e.type === "response.completed"),
    stream: [false, true],
  },
];

// A refusal by the scenario's own guardrail: a 422 whose error names it on a
// buffered response, the protocol's error event naming it on a stream that
// already answered 200.
const refusedBy = (scenario: string) => `response blocked by content policy (guardrail 'args-${scenario}')`;
// The refusal's message, from an error marked as the content filter's: an
// OpenAI or Anthropic `error` typed or coded `content_filter`, a Responses
// `error` event so coded, Gemini's `INVALID_ARGUMENT`.
const refusal = (e: Record<string, any> | undefined) => {
  const err = e?.error;
  if (err && (err.type === "content_filter" || err.code === "content_filter" || (err.code === 422 && err.status === "INVALID_ARGUMENT"))) {
    return err.message;
  }
  return e?.type === "error" && e.code === "content_filter" ? e.message : undefined;
};
const blocked = (status: number, body: string, scenario: string) => {
  if (status === 422) {
    try {
      return refusal(JSON.parse(body)) === refusedBy(scenario);
    } catch {
      return false;
    }
  }
  return status === 200 && events(body).some((e) => refusal(e) === refusedBy(scenario));
};

describe("output guardrails read tool-call arguments by value", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // The scenario rides in the upstream model name.
    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const path = (req.url ?? "/").split("?")[0]!;
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
        const model = path.includes(":streamGenerateContent") ? path : String(body.model ?? "");
        const scenario = SCENARIOS.find((s) => model.includes(`scn-${s}`));
        const stream = body.stream === true || path.includes(":streamGenerateContent");
        let reply: string | undefined;
        if (scenario && path.includes(":streamGenerateContent")) reply = geminiReply(scenario);
        else if (scenario && path.endsWith("/chat/completions")) reply = chatReply(ARGS[scenario]!, stream);
        else if (scenario && path.endsWith("/messages")) reply = messagesReply(ARGS[scenario]!, stream);
        else if (scenario && path.endsWith("/responses")) reply = responsesReply(ARGS[scenario]!, stream);
        if (reply === undefined) {
          res.statusCode = 404;
          res.end("{}");
          return;
        }
        res.setHeader("content-type", stream ? "text/event-stream" : "application/json");
        res.end(reply);
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${(upstream.address() as { port: number }).port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const keys = {
      openai: await seed.createProviderKey({ display_name: "args-openai", api_key: "sk-mock", api_base: `${base}/v1` }),
      "openai-chat-only": await seed.createProviderKey({ display_name: "args-chat-only", api_key: "sk-mock", api_base: `${base}/v1`, apis: {} }),
      anthropic: await seed.createProviderKey({ display_name: "args-anthropic", provider: "anthropic", adapter: "anthropic", api_key: "sk-ant-mock", api_base: base }),
      gemini: await seed.createProviderKey({ display_name: "args-gemini", api_key: "sk-mock", api_base: `${base}/v1beta`, apis: { gemini: {} } }),
    };
    const models: string[] = [];
    for (const scenario of SCENARIOS) {
      const guardrail = await seed.createGuardrail(
        { name: `args-${scenario}`, enabled: true, hook_point: "output", ...GUARDRAILS[scenario] },
        { attach: false },
      );
      for (const upstreamKind of Object.keys(keys) as (keyof typeof keys)[]) {
        const alias = `args-${upstreamKind}-${scenario}`;
        const model = await seed.createModel({
          display_name: alias,
          provider: upstreamKind === "anthropic" ? "anthropic" : "openai",
          model_name: upstreamKind === "anthropic" ? `claude-scn-${scenario}` : `scn-${scenario}`,
          provider_key_id: keys[upstreamKind].id,
        });
        await seed.attachGuardrailToModel(guardrail.id, model.id);
        models.push(alias);
      }
    }
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: models });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      const body = await res.text();
      return res.status === 200 && models.every((m) => body.includes(m));
    });
  }, 120_000);

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  async function call(path: string, body: Record<string, unknown>) {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "x-api-key": CALLER, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    return { status: res.status, body: await res.text() };
  }

  for (const surface of SURFACES) {
    for (const stream of surface.stream) {
      const mode = stream ? "streamed" : "buffered";
      const model = (scenario: string) => `args-${surface.upstream}-${scenario}`;

      test(`${surface.name} (${mode}): a deny keyword naming a parameter refuses the call`, async (ctx) => {
        if (!etcdReachable || !app) return ctx.skip();
        const res = await call(surface.path(model("param")), surface.body(model("param"), stream));
        expect(blocked(res.status, res.body, "param"), res.body).toBe(true);
        expect(res.body).not.toContain("Paris");
      });

      test(`${surface.name} (${mode}): a deny keyword matches a value sent escaped`, async (ctx) => {
        if (!etcdReachable || !app) return ctx.skip();
        const res = await call(surface.path(model("cjk")), surface.body(model("cjk"), stream));
        expect(blocked(res.status, res.body, "cjk"), res.body).toBe(true);
        expect(res.body).not.toMatch(/\\u5317|北京/);
      });

      test(`${surface.name} (${mode}): a masked value goes out masked in arguments that parse`, async (ctx) => {
        if (!etcdReachable || !app) return ctx.skip();
        const res = await call(surface.path(model("mask")), surface.body(model("mask"), stream));
        expect(res.status, res.body).toBe(200);
        expect(blocked(res.status, res.body, "mask"), res.body).toBe(false);
        expect(res.body).not.toContain(EMAIL);
        const args = surface.args(res.body, stream) ?? "null";
        expect(JSON.parse(args)).toEqual({ to: MASKED, note: "你好", order: Number(WIDE) });
        // A buffered Messages `input` is an object: this test's upstream and
        // the conversion from Chat both parse it, which rounds an integer
        // this wide, guardrail or not.
        if (stream || surface.path("") !== "/v1/messages") expect(args).toContain(`"order":${WIDE}`);
        if (stream) {
          expect(surface.ended(res.body), res.body).toBe(true);
          expect(events(res.body).some((e) => e.error || e.type === "error"), res.body).toBe(false);
        }
      });
    }
  }

  // The native Gemini ingress relays the upstream's frames as they are; a
  // call's `partialArgs` are held, scanned and masked in those frames.
  const gemini = (scenario: string) => `/v1beta/models/args-gemini-${scenario}:streamGenerateContent?alt=sse`;
  const geminiBody = { contents: [{ role: "user", parts: [{ text: "weather?" }] }] };
  const partialStrings = (body: string, path: string) =>
    events(body)
      .flatMap((e) => e.candidates?.[0]?.content?.parts ?? [])
      .flatMap((p: any) => p.functionCall?.partialArgs ?? [])
      .filter((a: any) => a.jsonPath === path && typeof a.stringValue === "string")
      .map((a: any) => a.stringValue)
      .join("");

  test("gemini partialArgs: a deny keyword naming a parameter refuses the call", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await call(gemini("param"), geminiBody);
    expect(blocked(res.status, res.body, "param"), res.body).toBe(true);
    expect(res.body).not.toContain("Paris");
  });

  test("gemini partialArgs: a deny keyword matches a value streamed in pieces", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await call(gemini("cjk"), geminiBody);
    expect(blocked(res.status, res.body, "cjk"), res.body).toBe(true);
    expect(partialStrings(res.body, "$.city")).not.toBe("北京");
  });

  test("gemini partialArgs: a value streamed in pieces goes out masked", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await call(gemini("mask"), geminiBody);
    expect(res.status, res.body).toBe(200);
    expect(blocked(res.status, res.body, "mask"), res.body).toBe(false);
    expect(res.body).not.toContain("jane.doe@exa");
    expect(partialStrings(res.body, "$.to")).toBe(MASKED);
    // The call still reaches the caller whole: its name and its end.
    expect(res.body).toContain(TOOL);
    expect(res.body).toContain('"finishReason":"STOP"');
  });
});
