import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMcpUpstream,
  startMockSls,
  waitConfigPropagation,
  type McpUpstream,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// The guardrails that moderate a request or response text by text (here a
// `custom` script and `presidio`) read all of a tool call's arguments: string
// values, parameter names and numbers.
//
// On every relay, both directions, buffered and streamed (`window` and
// `buffer_full`), and on MCP tool calls:
//   - a block verdict on a number or on a parameter name refuses;
//   - a mask on a number is not applied, since a number cannot be rewritten:
//     the number goes out as it was, reported as mask_unsupported;
//   - a mask on a string value goes out masked, beside an intact number;
//   - a mask on the tool's name is not applied either, and reported the same;
//   - monitor mode reports the same outcomes as would_block / would_mask /
//     would_mask_unsupported, also for a stream too long for the gateway to keep a copy of.
//
// A Responses `custom` tool behind a chat upstream travels inside a wrapper
// object the caller never sees, so the wrapper's parameter name is not read.

const CALLER = "sk-segment-kinds-tool-arguments";
const TOOL = "lookup_order";
// Long enough not to turn up by chance in the ids and timestamps that the
// gateway puts into its answers.
const NUMBER = 471147114711;
const ARGS = JSON.stringify({ note: "ask jane\nnow", account_ref: NUMBER });
const MASKED_ARGS = { note: "ask [X]\nnow", account_ref: NUMBER };
const FILLER = "word ".repeat(60_000);
const LOGSTORE = "segment-kinds-events";

const script = (body: string) =>
  `const f = (ctx) => { ${body} }; export { f as checkInput, f as checkOutput };`;
const maskScript = (from: string, to: string) =>
  script(`return { action: "mask", segments: ctx.segments.map((s) => s.replaceAll(${JSON.stringify(from)}, ${JSON.stringify(to)})) };`);
const blockScript = (line: string) =>
  script(`return ctx.text.split("\\n").includes(${JSON.stringify(line)}) ? { action: "block" } : { action: "none" };`);

type Rule = "number" | "name" | "mask-number" | "mask-string" | "mask-tool";
const WRAPPER = blockScript("content");
const CUSTOM: Record<Rule, string> = {
  number: blockScript(String(NUMBER)),
  name: blockScript("account_ref"),
  "mask-number": maskScript(String(NUMBER), "#"),
  "mask-string": maskScript("jane", "[X]"),
  "mask-tool": maskScript(TOOL, "#"),
};
// What the mock analyzer finds, by entity type.
const ENTITIES: Record<string, string> = { NUM: String(NUMBER), REF: "account_ref", WHO: "jane", TOOL };
const PRESIDIO: Record<Rule, { type: string; action: string }> = {
  number: { type: "NUM", action: "block" },
  name: { type: "REF", action: "block" },
  "mask-number": { type: "NUM", action: "mask" },
  "mask-string": { type: "WHO", action: "mask" },
  "mask-tool": { type: "TOOL", action: "mask" },
};
const RULES = Object.keys(CUSTOM) as Rule[];
const REFUSES: Record<Rule, boolean> = { number: true, name: true, "mask-number": false, "mask-string": false, "mask-tool": false };

// Every guardrail row: `<kind>-<rule>-<variant>`.
interface Row {
  id: string;
  rule: Rule;
  hook: "input" | "output";
  monitor?: boolean;
  config: Record<string, unknown>;
}
const rows = (presidioUrl: string): Row[] =>
  RULES.flatMap((rule) => {
    const custom = { kind: "custom", timeout_ms: 5000, script: CUSTOM[rule] };
    const presidio = {
      kind: "presidio",
      analyzer_url: presidioUrl,
      anonymizer_url: presidioUrl,
      entities: [PRESIDIO[rule]],
      operator: "replace",
    };
    return [
      { id: `custom-${rule}-window`, rule, hook: "output", config: { ...custom, stream_processing_mode: "window" } },
      { id: `custom-${rule}-full`, rule, hook: "output", config: { ...custom, stream_processing_mode: "buffer_full" } },
      { id: `presidio-${rule}-full`, rule, hook: "output", config: presidio },
      { id: `custom-${rule}-input`, rule, hook: "input", config: custom },
      { id: `presidio-${rule}-input`, rule, hook: "input", config: presidio },
      { id: `custom-${rule}-monitor`, rule, hook: "output", monitor: true, config: custom },
      { id: `presidio-${rule}-monitor`, rule, hook: "output", monitor: true, config: presidio },
    ] satisfies Row[];
  });

// The conversation ends with the tool's answer, "ok".
const lastMessageRow: Row = {
  id: "custom-last-message-input",
  rule: "name",
  hook: "input",
  config: {
    kind: "custom",
    timeout_ms: 5000,
    script: script(`return ctx.messages[ctx.messages.length - 1].text === "ok" ? { action: "none" } : { action: "block" };`),
  },
};
const wrapperRows: Row[] = ["window", "buffer_full", "monitor"].map((mode) => ({
  id: `custom-wrapper-${mode}`,
  rule: "name",
  hook: "output",
  monitor: mode === "monitor",
  config: { kind: "custom", timeout_ms: 5000, script: WRAPPER, ...(mode === "monitor" ? {} : { stream_processing_mode: mode }) },
}));

const sse = (events: unknown[]) => events.map((e) => `data: ${typeof e === "string" ? e : JSON.stringify(e)}\n\n`).join("");
const pieces = [ARGS.slice(0, 13), ARGS.slice(13, -3), ARGS.slice(-3)];

function chatReply(stream: boolean, args = ARGS): string {
  const fn = { name: TOOL, arguments: args };
  const base = { id: "chatcmpl-1", created: 1, model: "gpt-4o" };
  if (!stream) {
    const message = { role: "assistant", content: null, tool_calls: [{ id: "call_1", type: "function", function: fn }] };
    return JSON.stringify({ ...base, object: "chat.completion", choices: [{ index: 0, message, finish_reason: "tool_calls" }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } });
  }
  const chunk = (delta: unknown, finish_reason: string | null = null) => ({ ...base, object: "chat.completion.chunk", choices: [{ index: 0, delta, finish_reason }] });
  return sse([
    chunk({ role: "assistant", tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: TOOL, arguments: "" } }] }),
    ...[args.slice(0, 13), args.slice(13, -3), args.slice(-3)].map((p) => chunk({ tool_calls: [{ index: 0, function: { arguments: p } }] })),
    chunk({}, "tool_calls"),
    "[DONE]",
  ]);
}

function messagesReply(stream: boolean, hosted: boolean, long: boolean): string {
  const message = { id: "msg_1", type: "message", role: "assistant", model: "claude-sonnet-4-5" };
  const block = { type: hosted ? "mcp_tool_use" : "tool_use", id: "toolu_1", name: TOOL };
  if (!stream) {
    return JSON.stringify({ ...message, content: [{ ...block, input: JSON.parse(ARGS) }], stop_reason: "tool_use", usage: { input_tokens: 1, output_tokens: 1 } });
  }
  return sse([
    { type: "message_start", message: { ...message, content: [], stop_reason: null, usage: { input_tokens: 1, output_tokens: 1 } } },
    ...(long
      ? [
          { type: "content_block_start", index: 1, content_block: { type: "text", text: "" } },
          { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: FILLER } },
          { type: "content_block_stop", index: 1 },
        ]
      : []),
    { type: "content_block_start", index: 0, content_block: { ...block, input: hosted ? JSON.parse(ARGS) : {} } },
    ...(hosted ? [] : pieces).map((partial_json) => ({ type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json } })),
    { type: "content_block_stop", index: 0 },
    { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 1 } },
    { type: "message_stop" },
  ]);
}

function responsesReply(stream: boolean, long: boolean): string {
  const item = { type: "function_call", id: "fc_1", call_id: "call_1", name: TOOL, arguments: ARGS, status: "completed" };
  const response = { id: "resp_1", object: "response", status: "completed", model: "gpt-4o", output: [item], usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 } };
  if (!stream) return JSON.stringify(response);
  return sse([
    { type: "response.created", response: { ...response, status: "in_progress", output: [] } },
    ...(long ? [{ type: "response.output_text.delta", item_id: "msg_1", output_index: 1, content_index: 0, delta: FILLER }] : []),
    { type: "response.output_item.added", output_index: 0, item: { ...item, arguments: "", status: "in_progress" } },
    ...pieces.map((delta) => ({ type: "response.function_call_arguments.delta", item_id: "fc_1", output_index: 0, delta })),
    { type: "response.function_call_arguments.done", item_id: "fc_1", output_index: 0, name: TOOL, arguments: ARGS },
    { type: "response.output_item.done", output_index: 0, item },
    { type: "response.completed", response },
  ]);
}

function geminiReply(stream: boolean, partial: boolean): string {
  const frame = (part: unknown, last = false) => ({
    candidates: [{ index: 0, content: { role: "model", parts: [part] }, ...(last ? { finishReason: "STOP" } : {}) }],
    usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
    modelVersion: "gemini-3-pro-preview",
  });
  if (!stream) return JSON.stringify(frame({ functionCall: { name: TOOL, args: JSON.parse(ARGS) } }, true));
  if (!partial) return sse([frame({ functionCall: { name: TOOL, args: JSON.parse(ARGS) } }), frame({ text: "" }, true)]);
  const args = (arg: unknown, willContinue = true) => frame({ functionCall: { partialArgs: [arg], ...(willContinue ? { willContinue } : {}) } });
  return sse([
    frame({ functionCall: { name: TOOL, willContinue: true } }),
    args({ jsonPath: "$.note", stringValue: "ask ja", willContinue: true }),
    args({ jsonPath: "$.note", stringValue: "ne\nnow", willContinue: true }),
    args({ jsonPath: "$.note", stringValue: "" }),
    args({ jsonPath: "$.account_ref", numberValue: NUMBER }),
    frame({ functionCall: {} }),
    frame({ text: "" }, true),
  ]);
}

const events = (body: string): Record<string, any>[] =>
  body
    .split("\n")
    .filter((l) => l.startsWith("data:"))
    .map((l) => l.slice(5).trim())
    .filter((l) => l && l !== "[DONE]")
    .map((l) => JSON.parse(l));

const hi = { role: "user", content: "hi" };
const openaiCall = { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: TOOL, arguments: ARGS } }] };
const chatHistory = [hi, openaiCall, { role: "tool", tool_call_id: "c1", content: "ok" }];
const messagesHistory = [
  hi,
  { role: "assistant", content: [{ type: "tool_use", id: "t1", name: TOOL, input: JSON.parse(ARGS) }] },
  { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "ok" }] },
];
const responsesHistory = [
  hi,
  { type: "function_call", call_id: "c1", name: TOOL, arguments: ARGS },
  { type: "function_call_output", call_id: "c1", output: "ok" },
];
const geminiHistory = [
  { role: "user", parts: [{ text: "hi" }] },
  { role: "model", parts: [{ functionCall: { name: TOOL, args: JSON.parse(ARGS) } }] },
  { role: "user", parts: [{ functionResponse: { name: TOOL, response: { result: "ok" } } }] },
];

interface Surface {
  name: string;
  upstream: "openai" | "chat-only" | "anthropic" | "gemini";
  path: (model: string, stream: boolean) => string;
  /** `history`: the conversation already carries the tool call. */
  body: (model: string, stream: boolean, history: boolean) => Record<string, unknown>;
  /** The arguments of the call the caller received. */
  args: (body: string, stream: boolean) => any;
  output: ("buffered" | "streamed")[];
}

const messagesArgs = (body: string, stream: boolean) =>
  stream
    ? JSON.parse(events(body).map((e) => e.delta?.partial_json ?? "").join(""))
    : JSON.parse(body).content.find((b: any) => b.type === "tool_use").input;
const responsesArgs = (body: string, stream: boolean) => {
  if (!stream) return JSON.parse(JSON.parse(body).output.find((i: any) => i.type === "function_call").arguments);
  const all = events(body);
  const args = JSON.parse(all.map((e) => (e.type === "response.function_call_arguments.delta" ? e.delta : "")).join(""));
  // The stream repeats the call whole three times.
  const repeats = all.flatMap((e) => {
    if (e.type === "response.function_call_arguments.done") return [e.arguments];
    if (e.type === "response.output_item.done") return [e.item.arguments];
    if (e.type === "response.completed") return e.response.output.map((i: any) => i.arguments);
    return [];
  });
  expect(repeats.map((r) => JSON.parse(r))).toEqual([args, args, args]);
  return args;
};
/** Every streamed piece of arguments in `body`, joined. */
const sentPieces = (body: string) =>
  events(body)
    .map((e) => e.choices?.[0]?.delta?.tool_calls?.[0]?.function?.arguments ?? e.delta?.partial_json ?? (typeof e.delta === "string" ? e.delta : ""))
    .join("");
const geminiParts = (body: string, stream: boolean) =>
  (stream ? events(body) : [JSON.parse(body)]).flatMap((e) => e.candidates?.[0]?.content?.parts ?? []);

const chat: Surface = {
  name: "chat",
  upstream: "openai",
  path: () => "/v1/chat/completions",
  body: (model, stream, history) => ({ model, stream, messages: history ? chatHistory : [hi] }),
  args: (body, stream) =>
    JSON.parse(
      stream
        ? events(body).map((e) => e.choices?.[0]?.delta?.tool_calls?.[0]?.function?.arguments ?? "").join("")
        : JSON.parse(body).choices[0].message.tool_calls[0].function.arguments,
    ),
  output: ["buffered", "streamed"],
};
const messages: Surface = {
  name: "messages",
  upstream: "anthropic",
  path: () => "/v1/messages",
  body: (model, stream, history) => ({ model, stream, max_tokens: 64, messages: history ? messagesHistory : [hi] }),
  args: messagesArgs,
  output: ["buffered", "streamed"],
};
const responses: Surface = {
  name: "responses",
  upstream: "openai",
  path: () => "/v1/responses",
  body: (model, stream, history) => ({ model, stream, input: history ? responsesHistory : "hi" }),
  args: responsesArgs,
  output: ["buffered", "streamed"],
};
const gemini: Surface = {
  name: "gemini",
  upstream: "gemini",
  path: (model, stream) => `/v1beta/models/${model}:${stream ? "streamGenerateContent?alt=sse" : "generateContent"}`,
  body: (_model, _stream, history) => ({ contents: history ? geminiHistory : geminiHistory.slice(0, 1) }),
  args: (body, stream) => geminiParts(body, stream).find((p) => p.functionCall).functionCall.args,
  output: ["buffered", "streamed"],
};
const SURFACES: Surface[] = [
  chat,
  messages,
  {
    // A hosted tool's call, its arguments whole in the event that opens it.
    ...messages,
    name: "messages-hosted",
    args: (body) => events(body).find((e) => e.type === "content_block_start")!.content_block.input,
    output: ["streamed"],
  },
  { ...messages, name: "messages-over-chat", upstream: "openai" },
  responses,
  { ...responses, name: "responses-over-chat", upstream: "chat-only" },
  gemini,
  {
    ...gemini,
    name: "gemini-partial",
    args: (body, stream) => {
      const out: Record<string, unknown> = {};
      for (const arg of geminiParts(body, stream).flatMap((p) => p.functionCall?.partialArgs ?? [])) {
        const key = arg.jsonPath.slice(2);
        out[key] = "numberValue" in arg ? arg.numberValue : `${out[key] ?? ""}${arg.stringValue}`;
      }
      return out;
    },
    output: ["streamed"],
  },
];
// Monitor only: past the copy of the frames kept for the end-of-stream check.
const LONG: Surface[] = [
  { ...messages, name: "messages-long", output: ["streamed"] },
  { ...responses, name: "responses-long", output: ["streamed"] },
];
const CUSTOM_TOOL: Surface = {
  ...responses,
  name: "responses-custom-tool",
  upstream: "chat-only",
  body: (model, stream) => ({ model, stream, input: "hi", tools: [{ type: "custom", name: TOOL }] }),
  args: (body, stream) =>
    (stream ? events(body).find((e) => e.type === "response.completed")!.response : JSON.parse(body)).output.find(
      (i: any) => i.type === "custom_tool_call",
    ).input,
};
// Input only: what counts a prompt screens it as the generating route does.
const COUNTING: Surface[] = [
  { ...messages, name: "messages-count", path: () => "/v1/messages/count_tokens" },
  { ...responses, name: "responses-count", path: () => "/v1/responses/input_tokens" },
  { ...gemini, name: "gemini-count", path: (model) => `/v1beta/models/${model}:countTokens` },
];

// Concurrent: every test has models of its own, and most wait for their usage
// events, which the gateway delivers once a second.
describe.concurrent("text-by-text guardrails read tool-call arguments", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let mcp: McpUpstream | undefined;
  let sls: MockSls | undefined;
  /** Request bodies the upstream received, by model name. */
  const sent = new Map<string, string>();
  const all = rows("");

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const path = (req.url ?? "/").split("?")[0]!;
        const raw = Buffer.concat(chunks).toString("utf8") || "{}";
        const body = JSON.parse(raw);
        res.setHeader("content-type", "application/json");
        if (path === "/analyze") {
          const [type] = body.entities as string[];
          const found = ENTITIES[type!]!;
          const start = String(body.text).indexOf(found);
          return res.end(JSON.stringify(start < 0 ? [] : [{ entity_type: type, start, end: start + found.length, score: 0.9 }]));
        }
        if (path === "/anonymize") {
          const [r] = body.analyzer_results;
          const text = `${body.text.slice(0, r.start)}[X]${body.text.slice(r.end)}`;
          return res.end(JSON.stringify({ text, items: [{ operator: "replace", entity_type: r.entity_type, start: r.start, end: r.start + 3, text: "[X]" }] }));
        }
        const model = String(body.model ?? path.match(/models\/([^:]+):/)?.[1]);
        sent.set(model, raw);
        if (path.endsWith("/count_tokens") || path.endsWith("/input_tokens")) return res.end(JSON.stringify({ object: "response.input_tokens", input_tokens: 3 }));
        if (path.endsWith(":countTokens")) return res.end(JSON.stringify({ totalTokens: 3 }));
        const stream = body.stream === true || path.includes(":streamGenerateContent");
        if (stream) res.setHeader("content-type", "text/event-stream");
        if (path.endsWith("/chat/completions")) return res.end(chatReply(stream, model.startsWith("responses-custom-tool") ? JSON.stringify({ content: "ask jane" }) : ARGS));
        if (path.endsWith("/messages")) return res.end(messagesReply(stream, model.startsWith("messages-hosted"), model.startsWith("messages-long")));
        if (path.endsWith("/responses")) return res.end(responsesReply(stream, model.startsWith("responses-long")));
        return res.end(geminiReply(stream, model.startsWith("gemini-partial")));
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${(upstream.address() as { port: number }).port}`;

    mcp = await startMcpUpstream("t", { structuredTool: true, numericTool: true });
    sls = await startMockSls();
    app = await spawnApp({ extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" } });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-segment-kinds",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: "mock",
      content_mode: "metadata_only",
    });
    const keys = {
      openai: await seed.createProviderKey({ display_name: "sk-openai", api_key: "sk-mock", api_base: `${base}/v1` }),
      "chat-only": await seed.createProviderKey({ display_name: "sk-chat-only", api_key: "sk-mock", api_base: `${base}/v1`, apis: {} }),
      anthropic: await seed.createProviderKey({ display_name: "sk-anthropic", provider: "anthropic", adapter: "anthropic", api_key: "sk-ant-mock", api_base: base }),
      gemini: await seed.createProviderKey({ display_name: "sk-gemini", api_key: "sk-mock", api_base: `${base}/v1beta`, apis: { gemini: {} } }),
    };
    for (const row of [...rows(base), ...wrapperRows, lastMessageRow]) {
      const guardrail = await seed.createGuardrail(
        { name: row.id, enabled: true, hook_point: row.hook, ...(row.monitor ? { enforcement_mode: "monitor" } : {}), ...row.config },
        { attach: false },
      );
      for (const surface of [...SURFACES, ...LONG, CUSTOM_TOOL, ...(row.hook === "input" ? COUNTING : [])]) {
        const alias = `${surface.name}.${row.id}`;
        const model = await seed.createModel({
          display_name: alias,
          provider: surface.upstream === "anthropic" ? "anthropic" : "openai",
          model_name: alias,
          provider_key_id: keys[surface.upstream].id,
        });
        await seed.attachGuardrailToModel(guardrail.id, model.id);
      }
      const serverId = randomUUID();
      await seed.update("mcp_servers", serverId, { name: row.id, url: mcp.url, enabled: true });
      await seed.update("guardrail_attachments", randomUUID(), { guardrail_id: guardrail.id, scope_type: "mcp_server", scope_id: serverId, priority: 100 });
    }
    // Seeded last: its key authenticating implies the whole seed is live.
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"], mcp_access: { allow: ["*"] } });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.text();
      return res.status === 200;
    });
  }, 120_000);

  afterAll(async () => {
    await app?.exit();
    await sls?.close();
    await mcp?.close();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  async function post(path: string, body: unknown) {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "x-api-key": CALLER,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
      },
      body: JSON.stringify(body),
    });
    return { status: res.status, body: await res.text() };
  }

  /** The usage events of `model`, once all `n` calls have reported. */
  async function logs(model: string, n: number) {
    const deadline = Date.now() + 10_000;
    for (;;) {
      const found = slsLogsFor(sls!, LOGSTORE).filter((log) => log.get("requested_model") === model);
      if (found.length >= n) return found;
      if (Date.now() > deadline) throw new Error(`${found.length} of ${n} usage events for ${model}`);
      await new Promise((r) => setTimeout(r, 100));
    }
  }
  const enforced = (log: Map<string, string>) =>
    (JSON.parse(log.get("guardrail_enforced_hits") || "[]") as Array<{ action: string }>).map((h) => h.action);
  const counts = (log: Map<string, string>) => JSON.parse(log.get("redacted_entity_counts") || "{}") as Record<string, number>;

  for (const row of [...wrapperRows, ...all.filter((r) => r.hook === "output" && r.rule === "mask-string")]) {
    test(`custom tool behind a chat upstream: ${row.id}`, async (ctx) => {
      if (!app) return ctx.skip();
      const model = `${CUSTOM_TOOL.name}.${row.id}`;
      const masks = row.rule === "mask-string";
      for (const mode of CUSTOM_TOOL.output) {
        const stream = mode === "streamed";
        const res = await post(CUSTOM_TOOL.path(model, stream), CUSTOM_TOOL.body(model, stream, false));
        expect(res.status, res.body).toBe(200);
        expect(CUSTOM_TOOL.args(res.body, stream), mode).toBe(masks && !row.monitor ? "ask [X]" : "ask jane");
      }
      for (const log of await logs(model, CUSTOM_TOOL.output.length)) {
        const hits = JSON.parse(log.get("guardrail_monitor_hits") || "[]") as Array<{ action: string }>;
        expect(hits.map((h) => h.action)).toEqual(masks && row.monitor ? ["would_mask"] : []);
      }
    });
  }

  for (const surface of [...SURFACES, ...LONG]) {
    for (const row of all.filter((r) => r.hook === "output" && !r.monitor && !LONG.includes(surface))) {
      const outcome = REFUSES[row.rule] ? "refuses the response" : row.rule === "mask-string" ? "masks the string only" : "changes nothing and says so";
      test(`${surface.name} output: ${row.id} ${outcome}`, async (ctx) => {
        if (!app) return ctx.skip();
        const model = `${surface.name}.${row.id}`;
        for (const mode of surface.output) {
          const stream = mode === "streamed";
          const res = await post(surface.path(model, stream), surface.body(model, stream, false));
          const refusal = `response blocked by content policy (guardrail '${row.id}')`;
          if (REFUSES[row.rule]) {
            // A relay that holds the whole stream may answer before it starts.
            expect(stream ? [200, 422] : [422], res.body).toContain(res.status);
            expect(res.body, mode).toContain(refusal);
            expect(res.body, mode).not.toContain(String(NUMBER));
            if (stream) expect(sentPieces(res.body)).not.toContain(String(NUMBER));
            continue;
          }
          expect(res.status, res.body).toBe(200);
          expect(res.body, mode).not.toContain("blocked by content policy");
          expect(res.body, mode).toContain(TOOL);
          expect(surface.args(res.body, stream), mode).toEqual(row.rule === "mask-string" ? MASKED_ARGS : JSON.parse(ARGS));
        }
        for (const log of await logs(model, surface.output.length)) {
          // A Responses stream repeats the arguments, and each is counted.
          const once = !(surface.name.startsWith("responses") && row.rule === "mask-string");
          const masked = Object.values(counts(log));
          if (once) expect(masked).toEqual(row.rule === "mask-string" ? [1] : []);
          else expect(masked).toHaveLength(1);
          if (REFUSES[row.rule]) continue;
          expect(enforced(log)).toEqual([row.rule === "mask-string" ? "masked" : "mask_unsupported"]);
        }
      });
    }

    for (const row of all.filter((r) => r.monitor)) {
      const observed = REFUSES[row.rule] ? "would_block" : row.rule === "mask-string" ? "would_mask" : "would_mask_unsupported";
      test(`${surface.name} output: ${row.id} reports ${observed}`, async (ctx) => {
        if (!app) return ctx.skip();
        const model = `${surface.name}.${row.id}`;
        for (const mode of surface.output) {
          const stream = mode === "streamed";
          const res = await post(surface.path(model, stream), surface.body(model, stream, false));
          expect(res.status, res.body).toBe(200);
          expect(surface.args(res.body, stream), mode).toEqual(JSON.parse(ARGS));
        }
        for (const log of await logs(model, surface.output.length)) {
          const hits = JSON.parse(log.get("guardrail_monitor_hits") || "[]") as Array<{ action: string; counts?: Record<string, number> }>;
          expect(hits.map((h) => h.action)).toEqual([observed]);
          expect(JSON.stringify(hits)).not.toContain(String(NUMBER));
        }
      });
    }
  }

  for (const surface of [...SURFACES.filter((s) => s.output.includes("buffered")), ...COUNTING]) {
    for (const row of all.filter((r) => r.hook === "input")) {
      test(`${surface.name} input: ${row.id} ${REFUSES[row.rule] ? "refuses the request" : "forwards it"}`, async (ctx) => {
        if (!app) return ctx.skip();
        const model = `${surface.name}.${row.id}`;
        const res = await post(surface.path(model, false), surface.body(model, false, true));
        if (REFUSES[row.rule]) {
          expect(res.status, res.body).toBe(422);
          expect(res.body).toContain(`request blocked by content policy (guardrail '${row.id}')`);
          expect(res.body).not.toContain(String(NUMBER));
          expect(sent.has(model)).toBe(false);
          return;
        }
        expect(res.status, res.body).toBe(200);
        // Counted by the gateway itself for this upstream.
        if (surface.name === "responses-count") return;
        const upstreamBody = sent.get(model)!;
        expect(upstreamBody).toContain(TOOL);
        expect(upstreamBody).toMatch(new RegExp(`account_ref\\\\?":${NUMBER}`));
        expect(upstreamBody.includes("jane")).toBe(row.rule !== "mask-string");
        expect(upstreamBody.includes("[X]")).toBe(row.rule === "mask-string");
      });
    }
  }

  for (const surface of SURFACES.filter((s) => s.output.includes("buffered"))) {
    test(`${surface.name} input: the last entry of ctx.messages is the latest message`, async (ctx) => {
      if (!app) return ctx.skip();
      const model = `${surface.name}.${lastMessageRow.id}`;
      const res = await post(surface.path(model, false), surface.body(model, false, true));
      expect(res.status, res.body).toBe(200);
    });
  }

  test("messages input: signed thinking in the history is not the last entry of ctx.messages", async (ctx) => {
    if (!app) return ctx.skip();
    const model = `messages.${lastMessageRow.id}`;
    const thinking = { type: "thinking", thinking: "a signed thought", signature: "c2ln" };
    const [user, assistant, result] = messagesHistory as Array<{ role: string; content: unknown }>;
    const history = [user, { role: "assistant", content: [thinking, ...(assistant!.content as unknown[])] }, result];
    const res = await post("/v1/messages", { ...messages.body(model, false, true), messages: history });
    expect(res.status, res.body).toBe(200);
  });

  const callTool = async (server: string, name: string, args: Record<string, unknown>) => {
    await post("/mcp", {
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: { protocolVersion: "2025-11-25", capabilities: {}, clientInfo: { name: "segment-kinds-e2e", version: "0.1" } },
    });
    const res = await post("/mcp", { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: `${server}__${name}`, arguments: args } });
    return JSON.parse(res.body).result as { isError?: boolean; content: Array<{ text?: string }>; structuredContent?: unknown };
  };

  for (const kind of ["custom", "presidio"]) {
    for (const rule of ["number", "name"] as Rule[]) {
      test(`mcp: ${kind}-${rule} refuses the tool call`, async (ctx) => {
        if (!app) return ctx.skip();
        const row = `${kind}-${rule}-input`;
        const refused = await callTool(row, "echo", { text: "hi", account_ref: NUMBER });
        expect(refused.isError).toBe(true);
        expect(refused.content[0]?.text).toContain(row);
        expect((await callTool(row, "echo", { text: "hi", other: 12 })).isError).toBeFalsy();
      });
    }

    test(`mcp: ${kind} masks a string argument beside a number`, async (ctx) => {
      if (!app) return ctx.skip();
      const masked = await callTool(`${kind}-mask-string-input`, "echo", { text: "ask jane", account_ref: NUMBER });
      expect(masked.isError).toBeFalsy();
      expect(masked.content[0]?.text).toBe("t:ask [X]");
    });

    test(`mcp: ${kind} releases a number it is to mask`, async (ctx) => {
      if (!app) return ctx.skip();
      const input = await callTool(`${kind}-mask-number-input`, "echo", { text: "hi", account_ref: NUMBER });
      expect(input.isError).toBeFalsy();
      expect(input.content[0]?.text).toBe("t:hi");
      const output = await callTool(`${kind}-mask-number-full`, "count", { n: NUMBER });
      expect(output.structuredContent).toEqual({ count: NUMBER });
    });

    test(`mcp: ${kind} refuses a result whose number it blocks`, async (ctx) => {
      if (!app) return ctx.skip();
      const row = `${kind}-number-full`;
      const refused = await callTool(row, "count", { n: NUMBER });
      expect(refused.isError).toBe(true);
      expect(refused.structuredContent).toBeUndefined();
      expect((await callTool(row, "count", { n: 12 })).structuredContent).toEqual({ count: 12 });
    });
  }
});
