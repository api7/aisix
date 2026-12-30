import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  decodedTextFor,
  EtcdClient,
  MASK_MARKER,
  ProxyClient,
  SeedClient,
  spawnApp,
  startAigMock,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  waitForToken,
  type AigMock,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: an output guardrail in its default `window` streaming mode releases a
// streamed response window by window on every streaming relay, not only on
// chat: /v1/messages (translated and native Anthropic), /v1/responses
// (verbatim and the Chat bridge), streamed transcriptions and an explicit
// passthrough route. Values split across frames are masked whole in the
// relay's own frames, a block ends the stream with the wire's error event,
// and reasoning goes out as it arrives.
//
// A gated upstream writes its first SSE write, then waits for the test to
// let it finish: whatever the caller has by then left the gateway before the
// upstream ended.

const CALLER = "sk-window-relays-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const FILLER = "The quarterly report covers revenue, staffing and the plan for the next year. ";
const EMAIL = "jane.doe@example.com";
const KEY = "sk-A1b2C3d4E5f6G7h8I9j0K1l2M3n4";
const JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyLW9uZSJ9.c2lnbmF0dXJlLXZhbHVlLWhlcmU";
const SECRET_TEXT = `${FILLER.repeat(3)}Contact ${EMAIL} for access. ${FILLER.repeat(2)}The key is ${KEY} today. ${FILLER.repeat(2)}`;
const MASKED_TEXT = SECRET_TEXT.replace(EMAIL, "[EMAIL_REDACTED]").replace(KEY, "[API_KEY_REDACTED]");
const CLEAN_TEXT = FILLER.repeat(12);
// Four times a 1,000-byte cap, with an address well past the first cap's worth.
const LONG_TEXT = `${FILLER.repeat(40)}Contact ${EMAIL} for access. ${FILLER.repeat(12)}`;
const BLOCK_TEXT = `${CLEAN_TEXT}Write to the address ${EMAIL} today. ${FILLER}`;
const MASKERS = { detectors: ["email", "api_key"].map((type) => ({ type, action: "mask" })) };
const BLOCKER = { detectors: [{ type: "email", action: "block" }], window_size: 24, window_overlap_size: 4 };

const pieces = (text: string, n: number) =>
  Array.from({ length: Math.ceil(text.length / n) }, (_, i) => text.slice(i * n, (i + 1) * n));

// --- upstream wires -------------------------------------------------------

const chatEvent = (delta: Record<string, unknown>, finish: string | null = null) =>
  `data: ${JSON.stringify({
    id: "chatcmpl-relays",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  })}\n\n`;
const chatFrames = (parts: string[], reasoning: string[] = []) => [
  chatEvent({ role: "assistant" }),
  ...reasoning.map((r) => chatEvent({ reasoning_content: r })),
  ...parts.map((content) => chatEvent({ content })),
  chatEvent({}, "stop"),
  `data: ${JSON.stringify({ id: "chatcmpl-relays", object: "chat.completion.chunk", model: "gpt-4o-mini", choices: [], usage: { prompt_tokens: 5, completion_tokens: 50, total_tokens: 55 } })}\n\n`,
  "data: [DONE]\n\n",
];

const anth = (type: string, body: Record<string, unknown>) =>
  `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;
const SIGNATURE = "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxDYmV2c2lnbmF0dXJl";
const anthropicFrames = (parts: string[], thinking: string[] = []) => {
  const text = thinking.length ? 1 : 0;
  return [
    anth("message_start", {
      message: { id: "msg_relays", type: "message", role: "assistant", content: [], model: "claude-3-5-haiku-20241022", stop_reason: null, usage: { input_tokens: 5, output_tokens: 1 } },
    }),
    ...(thinking.length
      ? [
          anth("content_block_start", { index: 0, content_block: { type: "thinking", thinking: "", signature: "" } }),
          ...thinking.map((t) => anth("content_block_delta", { index: 0, delta: { type: "thinking_delta", thinking: t } })),
          anth("content_block_delta", { index: 0, delta: { type: "signature_delta", signature: SIGNATURE } }),
          anth("content_block_stop", { index: 0 }),
        ]
      : []),
    anth("content_block_start", { index: text, content_block: { type: "text", text: "" } }),
    ...parts.map((t) => anth("content_block_delta", { index: text, delta: { type: "text_delta", text: t } })),
    anth("content_block_stop", { index: text }),
    anth("message_delta", { delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 50 } }),
    anth("message_stop", {}),
  ];
};

const responsesFrames = (parts: string[], reasoning: string[] = []) => {
  let seq = 0;
  const ev = (type: string, body: Record<string, unknown>) =>
    `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: seq++, ...body })}\n\n`;
  const full = parts.join("");
  const resp = (status: string, output: unknown[]) => ({
    id: "resp_relays", object: "response", created_at: 1, status, model: "gpt-4o-mini", output,
    ...(status === "completed" ? { usage: { input_tokens: 5, output_tokens: 50, total_tokens: 55 } } : {}),
  });
  const msgIndex = reasoning.length ? 1 : 0;
  const message = { id: "msg_1", type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text: full, annotations: [] }] };
  const rs = { id: "rs_1", type: "reasoning", summary: [{ type: "summary_text", text: reasoning.join("") }] };
  return [
    ev("response.created", { response: resp("in_progress", []) }),
    ...(reasoning.length
      ? [
          ev("response.output_item.added", { output_index: 0, item: { id: "rs_1", type: "reasoning", summary: [] } }),
          ...reasoning.map((delta) => ev("response.reasoning_summary_text.delta", { item_id: "rs_1", output_index: 0, summary_index: 0, delta })),
          ev("response.output_item.done", { output_index: 0, item: rs }),
        ]
      : []),
    ev("response.output_item.added", { output_index: msgIndex, item: { id: "msg_1", type: "message", role: "assistant", status: "in_progress", content: [] } }),
    ev("response.content_part.added", { item_id: "msg_1", output_index: msgIndex, content_index: 0, part: { type: "output_text", text: "", annotations: [] } }),
    ...parts.map((delta) => ev("response.output_text.delta", { item_id: "msg_1", output_index: msgIndex, content_index: 0, delta })),
    ev("response.output_text.done", { item_id: "msg_1", output_index: msgIndex, content_index: 0, text: full }),
    ev("response.content_part.done", { item_id: "msg_1", output_index: msgIndex, content_index: 0, part: { type: "output_text", text: full, annotations: [] } }),
    ev("response.output_item.done", { output_index: msgIndex, item: message }),
    ev("response.completed", { response: resp("completed", reasoning.length ? [rs, message] : [message]) }),
  ];
};

/** Two message items: the second one's text begins with a word the first
 * one's finished events carry as their status. */
const twoItemFrames = (first: string, second: string[]): string[] => {
  let seq = 0;
  const ev = (type: string, body: Record<string, unknown>) =>
    `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: seq++, ...body })}\n\n`;
  const message = (id: string, status: string, text?: string) => ({
    id,
    type: "message",
    role: "assistant",
    status,
    content: text === undefined ? [] : [{ type: "output_text", text, annotations: [] }],
  });
  const response = (status: string, output: unknown[]) => ({ id: "resp_two", object: "response", created_at: 1, status, model: "gpt-4o-mini", output });
  const item = (index: number, deltas: string[]) => {
    const id = `msg_${index}`;
    const at = { item_id: id, output_index: index, content_index: 0 };
    return [
      ev("response.output_item.added", { output_index: index, item: message(id, "in_progress") }),
      ...deltas.map((delta) => ev("response.output_text.delta", { ...at, delta })),
      ev("response.output_text.done", { ...at, text: deltas.join("") }),
      ev("response.output_item.done", { output_index: index, item: message(id, "completed", deltas.join("")) }),
    ];
  };
  return [
    ev("response.created", { response: response("in_progress", []) }),
    ...item(0, [first]),
    ...item(1, second),
    ev("response.completed", {
      response: response("completed", [message("msg_0", "completed", first), message("msg_1", "completed", second.join(""))]),
    }),
  ];
};

const geminiFrames = (parts: string[]) =>
  parts.map(
    (text, i) =>
      `data: ${JSON.stringify({
        candidates: [{ index: 0, content: { role: "model", parts: [{ text }] }, ...(i === parts.length - 1 ? { finishReason: "STOP" } : {}) }],
        usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 50, totalTokenCount: 55 },
        modelVersion: "gemini-upstream",
        responseId: "gemini-relays",
      })}\n\n`,
  );

const transcriptFrames = (parts: string[]) => [
  ...parts.map((delta) => `data: ${JSON.stringify({ type: "transcript.text.delta", delta })}\n\n`),
  `data: ${JSON.stringify({ type: "transcript.text.done", text: parts.join(""), usage: { type: "tokens", input_tokens: 5, output_tokens: 50, total_tokens: 55 } })}\n\n`,
];

// --- what the caller reads ------------------------------------------------

type Ev = Record<string, unknown>;
const parse = (events: string[]) =>
  events.filter((e) => e !== "[DONE]").flatMap((e) => {
    try {
      return [JSON.parse(e) as Ev];
    } catch {
      return [];
    }
  });
const at = (v: unknown, ...path: string[]) =>
  path.reduce<unknown>((o, k) => (o && typeof o === "object" ? (o as Ev)[k] : undefined), v);

/** Every tool-call argument delta the client received, in order, on any of
 * the Chat, Messages and Responses wires: the arguments of a stream that
 * carries one call. */
const deliveredArguments = (events: Ev[]) =>
  events
    .flatMap((e) => {
      const piece = (v: unknown) => {
        if (typeof v !== "string") throw new Error(`argument delta without a string: ${JSON.stringify(e)}`);
        return [v];
      };
      if (e.type === "response.function_call_arguments.delta") return piece(e.delta);
      if (e.type === "content_block_delta" && at(e, "delta", "type") === "input_json_delta") {
        return piece(at(e, "delta", "partial_json"));
      }
      const calls = at(e, "choices", "0", "delta", "tool_calls");
      if (!Array.isArray(calls)) return [];
      // A Chat call's first delta may carry its name and no arguments.
      return calls.flatMap((c) => {
        const args = at(c, "function", "arguments");
        return args === undefined ? [] : piece(args);
      });
    })
    .join("");

interface Relay {
  provider: "openai" | "anthropic";
  apis?: Record<string, Record<string, never>>;
  /** Appended to the upstream's base URL instead of `/v1`. */
  apiBase?: string;
  model?: string;
  route?: boolean;
  frames: (parts: string[], reasoning?: string[]) => string[];
  path: string | ((model: string) => string);
  body: (model: string) => RequestInit["body"];
  text: (events: Ev[]) => string;
  done: (events: Ev[]) => boolean;
  /** The wire's refusal event(s), checked on the events after the last text. */
  refusal: (events: Ev[]) => void;
}

const json = (body: Record<string, unknown>) => JSON.stringify(body);
const chatText = (ev: Ev[]) => ev.map((e) => at(e, "choices", "0", "delta", "content") ?? "").join("");
const anthropicText = (ev: Ev[]) =>
  ev.filter((e) => at(e, "delta", "type") === "text_delta").map((e) => at(e, "delta", "text") as string).join("");
const responsesText = (ev: Ev[]) =>
  ev.filter((e) => e.type === "response.output_text.delta").map((e) => e.delta as string).join("");
const anthropicRefusal = (ev: Ev[]) => {
  expect(ev.at(-1)?.type).toBe("error");
  expect(at(ev.at(-1), "error", "type")).toBe("invalid_request_error");
  expect(at(ev.at(-1), "error", "message")).toContain("guardrail");
};
const openAiRefusal = (ev: Ev[]) => expect(at(ev.at(-1), "error", "type")).toBe("content_filter");
const responsesRefusal = (ev: Ev[]) => {
  const [error, failed] = ev.slice(-2);
  expect(error?.type).toBe("error");
  expect(error?.code).toBe("content_filter");
  expect(failed?.type).toBe("response.failed");
  expect(at(failed, "response", "status")).toBe("failed");
  expect(at(failed, "response", "error", "code")).toBe("invalid_prompt");
  // Numbered on from the last event that went out.
  expect(failed?.sequence_number).toBe((error?.sequence_number as number) + 1);
};

const messagesBody = (model: string) => json({ model, max_tokens: 256, stream: true, messages: [{ role: "user", content: "report" }] });
const RELAYS: Record<string, Relay> = {
  "msg-tr": {
    provider: "openai",
    frames: chatFrames,
    path: "/v1/messages",
    body: messagesBody,
    text: anthropicText,
    done: (ev) => ev.some((e) => e.type === "message_stop"),
    refusal: anthropicRefusal,
  },
  "msg-nat": {
    provider: "anthropic",
    frames: anthropicFrames,
    path: "/v1/messages",
    body: messagesBody,
    text: anthropicText,
    done: (ev) => ev.some((e) => e.type === "message_stop"),
    refusal: anthropicRefusal,
  },
  "resp-nat": {
    provider: "openai",
    frames: responsesFrames,
    path: "/v1/responses",
    body: (model) => json({ model, stream: true, input: "report" }),
    text: responsesText,
    done: (ev) => ev.some((e) => e.type === "response.completed"),
    refusal: responsesRefusal,
  },
  "resp-br": {
    provider: "openai",
    // An OpenAI-compatible endpoint with no /v1/responses: the Chat bridge.
    apis: {},
    frames: chatFrames,
    path: "/v1/responses",
    body: (model) => json({ model, stream: true, input: "report" }),
    text: responsesText,
    done: (ev) => ev.some((e) => e.type === "response.completed"),
    refusal: responsesRefusal,
  },
  audio: {
    provider: "openai",
    frames: transcriptFrames,
    path: "/v1/audio/transcriptions",
    body: (model) => {
      const form = new FormData();
      form.set("model", model);
      form.set("stream", "true");
      form.set("file", new Blob([new Uint8Array([0x49, 0x44, 0x33])], { type: "audio/mpeg" }), "a.mp3");
      return form;
    },
    text: (ev) => ev.filter((e) => e.type === "transcript.text.delta").map((e) => e.delta as string).join(""),
    done: (ev) => ev.some((e) => e.type === "transcript.text.done"),
    refusal: openAiRefusal,
  },
  chat: {
    provider: "openai",
    frames: chatFrames,
    path: "/v1/chat/completions",
    body: (model) => json({ model, stream: true, messages: [{ role: "user", content: "report" }] }),
    text: chatText,
    done: (ev) => ev.some((e) => at(e, "choices", "0", "finish_reason") === "stop"),
    refusal: openAiRefusal,
  },
  // The native Gemini ingress, relayed to a Gemini upstream as is.
  gemini: {
    provider: "openai",
    apis: { gemini: {} },
    apiBase: "/v1beta",
    model: "gemini-upstream",
    frames: geminiFrames,
    path: (model) => `/v1beta/models/${model}:streamGenerateContent?alt=sse`,
    body: () => json({ contents: [{ role: "user", parts: [{ text: "report" }] }] }),
    text: (ev) => ev.map((e) => (at(e, "candidates", "0", "content", "parts", "0", "text") as string | undefined) ?? "").join(""),
    done: (ev) => ev.some((e) => at(e, "candidates", "0", "finishReason") === "STOP"),
    refusal: (ev) => expect(at(ev.at(-1), "error")).toBeDefined(),
  },
  route: {
    provider: "openai",
    route: true,
    frames: chatFrames,
    path: "/v1/chat/completions",
    body: (model) => json({ model, stream: true, messages: [{ role: "user", content: "report" }] }),
    text: chatText,
    done: () => false,
    refusal: openAiRefusal,
  },
  "route-resp": {
    provider: "openai",
    route: true,
    frames: responsesFrames,
    path: "/v1/responses",
    body: (model) => json({ model, stream: true, input: "report" }),
    text: responsesText,
    done: (ev) => ev.some((e) => e.type === "response.completed"),
    refusal: responsesRefusal,
  },
  // A route whose body has no known envelope: each frame is a bare JSON
  // string, scanned decoded and captured as its JSON source.
  "route-raw": {
    provider: "openai",
    route: true,
    frames: (parts) => parts.map((text) => `data: ${JSON.stringify(text)}\n\n`),
    path: "/generate",
    body: (model) => json({ query: "report", target: model, stream: true }),
    text: (ev) => ev.map((e) => (typeof e === "string" ? e : "")).join(""),
    done: () => false,
    refusal: openAiRefusal,
  },
};

/** Reads an SSE body as it arrives: the data events, and the raw text. */
class Reader {
  raw = "";
  done = false;
  private inflight: Promise<ReadableStreamReadResult<Uint8Array>> | undefined;
  private readonly decoder = new TextDecoder();
  constructor(private readonly reader: ReadableStreamDefaultReader<Uint8Array>) {}

  frames(): string[] {
    return this.raw.split("\n\n").slice(0, -1);
  }
  events(): Ev[] {
    return parse(
      this.frames()
        .map((f) => f.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trimStart()).join("\n"))
        .filter(Boolean),
    );
  }

  async until(pred: (r: Reader) => boolean, ms: number): Promise<boolean> {
    const deadline = Date.now() + ms;
    while (!pred(this)) {
      if (this.done) return false;
      const left = deadline - Date.now();
      if (left <= 0) return false;
      // A relay that forwards an upstream failure as is ends the body with
      // an error: that is its end.
      this.inflight ??= this.reader.read().catch(() => ({ done: true, value: undefined }) as const);
      let timer: NodeJS.Timeout | undefined;
      const next = await Promise.race([
        this.inflight,
        new Promise<"timeout">((r) => (timer = setTimeout(() => r("timeout"), left))),
      ]);
      clearTimeout(timer);
      if (next === "timeout") return false;
      this.inflight = undefined;
      if (next.done) this.done = true;
      else this.raw += this.decoder.decode(next.value, { stream: true });
    }
    return true;
  }

  async rest(): Promise<void> {
    await this.until(() => false, 15_000);
  }
}

function gate(): { wait: Promise<void>; open: () => void } {
  let open!: () => void;
  const wait = new Promise<void>((resolve) => (open = resolve));
  return { wait, open };
}

/** A mock Azure text moderation service that records what it was sent, and
 * rates a text carrying `flag` at the highest severity. */
async function startModeration(flag?: string): Promise<{ url: string; texts: string[]; close: () => Promise<void> }> {
  const texts: string[] = [];
  const server: Server = createServer((req, res) => {
    let body = "";
    req.on("data", (c: Buffer) => (body += c.toString("utf8")));
    req.on("end", () => {
      const text = (JSON.parse(body || "{}") as { text?: string }).text ?? "";
      texts.push(text);
      const severity = flag && text.includes(flag) ? 6 : 0;
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ categoriesAnalysis: [{ category: "Violence", severity }], blocklistsMatch: [] }));
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return { url: `http://127.0.0.1:${port}`, texts, close: () => new Promise<void>((r) => server.close(() => r())) };
}
const azure = (url: string, window: number, extra: Record<string, unknown> = {}) => ({
  kind: "azure_content_safety_text_moderation",
  endpoint: url,
  api_key: "azure-mock-key",
  window_size: window,
  window_overlap_size: 0,
  ...extra,
});

interface Case {
  relay: string;
  frames: string[];
  rows: ((url: string) => Record<string, unknown>)[];
  gated?: boolean;
  disconnect?: number;
  /** What the case's moderation services flag. */
  flag?: string;
}

/** Seed one model (or the passthrough route) per case on a fresh gateway. */
async function seedCases(
  cases: Record<string, Case>,
  opts: { extra?: Record<string, unknown>; env?: Record<string, string>; onSeed?: (seed: SeedClient) => Promise<void> } = {},
) {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) return undefined;
  const app = await spawnApp({
    ...(opts.extra ? { extra: opts.extra } : {}),
    ...(opts.env ? { extraEnv: opts.env } : {}),
  });
  const seed = new SeedClient(etcd, app.etcdPrefix);
  await opts.onSeed?.(seed);
  const upstreams: OpenAiUpstream[] = [];
  const services: Awaited<ReturnType<typeof startModeration>>[] = [];
  const gates: Record<string, ReturnType<typeof gate>> = {};
  const calls: Record<string, string[][]> = {};
  for (const [alias, c] of Object.entries(cases)) {
    const relay = RELAYS[c.relay]!;
    if (c.gated) gates[alias] = gate();
    const up = await startOpenAiUpstream({
      rawStreamFrames: c.frames,
      ...(c.gated ? { afterFirstEvent: gates[alias]!.wait } : {}),
      ...(c.disconnect ? { disconnectAfterEvents: c.disconnect, eventDelayMs: 10 } : {}),
    });
    upstreams.push(up);
    const pk = await seed.createProviderKey({
      display_name: `${alias}-pk`,
      api_key: "sk-mock",
      ...(relay.provider === "anthropic" ? { provider: "anthropic", adapter: "anthropic" } : {}),
      api_base: relay.provider === "anthropic" || relay.route ? up.baseUrl : `${up.baseUrl}${relay.apiBase ?? "/v1"}`,
      ...(relay.apis ? { apis: relay.apis } : {}),
    });
    const model = await seed.createModel({
      display_name: alias,
      provider: relay.provider,
      model_name: relay.model ?? (relay.provider === "anthropic" ? "claude-3-5-haiku-20241022" : "gpt-4o-mini"),
      provider_key_id: pk.id,
    });
    const route = relay.route
      ? await seed.createPassthroughRoute({
          name: `${alias}-route`,
          path_prefix: `/pt-window-${alias}`,
          target_url: up.baseUrl,
          provider_key_id: pk.id,
          protocol: "openai_chat",
        })
      : undefined;
    calls[alias] = [];
    for (const [i, row] of c.rows.entries()) {
      const service = await startModeration(c.flag);
      services.push(service);
      calls[alias]!.push(service.texts);
      const g = await seed.createGuardrail(
        { name: `${alias}-${i}`, enabled: true, hook_point: "output", ...row(service.url) },
        { attach: false },
      );
      if (route) await seed.attachGuardrailToRoute(g.id, route.id);
      else await seed.attachGuardrailToModel(g.id, model.id);
    }
  }
  await seed.createApiKey({ key_hash: hash(CALLER), allowed_models: Object.keys(cases), allowed_routes: ["*"] });
  const proxy = new ProxyClient(app.proxyUrl, CALLER);
  await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  return { app, upstreams, services, gates, calls };
}

const send = (app: SpawnedApp, alias: string, relay: Relay, prompt?: string) => {
  const body = relay.body(alias);
  const own = typeof relay.path === "string" ? relay.path : relay.path(alias);
  const path = relay.route ? `/pt-window-${alias}${own}` : own;
  const headers: Record<string, string> = { authorization: `Bearer ${CALLER}`, "x-api-key": CALLER };
  if (typeof body === "string") headers["content-type"] = "application/json";
  return fetch(`${app.proxyUrl}${path}`, {
    method: "POST",
    headers,
    body: prompt && typeof body === "string" ? body.replace('"report"', JSON.stringify(prompt)) : body,
  });
};

const pii = () => ({ kind: "pii", ...MASKERS });
const blocker = () => ({ kind: "pii", ...BLOCKER });
const WINDOWED = ["msg-tr", "msg-nat", "resp-nat", "resp-br", "audio"];
const ALL = [...WINDOWED, "route"];

describe("window mode on every streaming relay", () => {
  let env: Awaited<ReturnType<typeof seedCases>>;
  const cases: Record<string, Case> = {};
  for (const r of ALL) {
    const relay = RELAYS[r]!;
    // (a) clean prose, about 600 chars in the first write.
    const all = relay.frames(pieces(CLEAN_TEXT, 30));
    cases[`${r}-a`] = { relay: r, frames: [all.slice(0, 22).join(""), ...all.slice(22)], rows: [pii], gated: true };
    // (c) a block hit after several clean windows.
    cases[`${r}-c`] = { relay: r, frames: relay.frames(pieces(BLOCK_TEXT, 9)), rows: [blocker] };
  }
  for (const r of WINDOWED) {
    // (b) values split across frames and windows, masked whole.
    cases[`${r}-b`] = { relay: r, frames: RELAYS[r]!.frames(pieces(SECRET_TEXT, 7)), rows: [pii] };
    // What a pii window holds back is capped: an unbroken token past the cap.
    cases[`${r}-cap`] = {
      relay: r,
      frames: RELAYS[r]!.frames(pieces(`${FILLER.repeat(4)}${"t".repeat(3_000)} end. `, 50)),
      rows: [() => ({ ...pii(), max_buffer_bytes: 1_000, on_buffer_exceeded: "fail_closed" })],
    };
    // The cap bounds what is still held, not the whole response: prose four
    // times the cap streams through window by window, still masked.
    cases[`${r}-long`] = {
      relay: r,
      frames: RELAYS[r]!.frames(pieces(LONG_TEXT, 50)),
      rows: [() => ({ ...pii(), max_buffer_bytes: 1_000, on_buffer_exceeded: "fail_closed" })],
    };
  }
  // (d) 100 chars, short of a window: held, while the headers and a
  // heartbeat already went out.
  for (const r of ["resp-nat", "audio"]) {
    const all = RELAYS[r]!.frames(pieces(CLEAN_TEXT, 25));
    const head = r === "audio" ? 4 : 6;
    cases[`${r}-d`] = { relay: r, frames: [all.slice(0, head).join(""), ...all.slice(head)], rows: [pii], gated: true };
  }
  // (e) reasoning ahead of the answer.
  for (const r of ["msg-nat", "resp-nat"]) {
    const all = RELAYS[r]!.frames(pieces(CLEAN_TEXT, 30), ["Let me think. ", "The report is long. "]);
    const firstText = all.findIndex((f) => f.includes("text_delta") || f.includes("output_text.delta"));
    cases[`${r}-e`] = { relay: r, frames: [all.slice(0, firstText + 3).join(""), ...all.slice(firstText + 3)], rows: [pii], gated: true };
  }
  // (f) generated audio and an image, neither of which a guardrail reads,
  // then a sentence.
  const media = [
    chatEvent({ role: "assistant", content: null, audio: { id: "audio_1", transcript: "Hel" } }),
    ...["AAAA", "BBBB", "CCCC"].map((data) => chatEvent({ audio: { data } })),
    chatEvent({ images: [{ type: "image_url", image_url: { url: "data:image/png;base64,DDDD" } }] }),
  ];
  cases["chat-f"] = {
    relay: "chat",
    frames: [media.join(""), ...RELAYS.chat!.frames(pieces(CLEAN_TEXT, 30)).slice(1)],
    rows: [pii],
    gated: true,
  };
  // The same before a script, which may refuse a response for anything.
  cases["chat-f-script"] = {
    relay: "chat",
    frames: [...media, chatEvent({}, "stop"), "data: [DONE]\n\n"],
    rows: [() => ({ kind: "custom", script: `export function checkOutput() { return { action: "block", reason_code: "R" }; }` })],
  };
  const TWO_ITEMS = twoItemFrames("The report is ready. ", ["completed", " by the finance team. ", FILLER]);
  cases["resp-nat-two"] = { relay: "resp-nat", frames: TWO_ITEMS, rows: [(u) => azure(u, 24)] };
  // (g) a passthrough route: an Azure row on its own 1,000-char window and a
  // monitor-mode Azure row on a 10,000-char one.
  const LONG = FILLER.repeat(40).slice(0, 3_000);
  cases["route-g"] = {
    relay: "route",
    frames: RELAYS.route!.frames(pieces(LONG, 40)),
    rows: [(u) => azure(u, 1_000), (u) => azure(u, 10_000, { enforcement_mode: "monitor" })],
  };

  beforeAll(async () => {
    env = await seedCases(cases, { extra: { downstream: { sse_keepalive_interval_secs: 1 } } });
  }, 120_000);

  afterAll(async () => {
    if (!env) return;
    for (const g of Object.values(env.gates)) g.open();
    await env.app.exit();
    await Promise.all(env.upstreams.map((u) => u.close()));
    await Promise.all(env.services.map((s) => s.close()));
  });

  test.for(ALL)("(a) %s: content reaches the caller before the upstream finishes", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `${r}-a`, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    const early = await sse.until((s) => relay.text(s.events()).length >= 200, 10_000);
    expect(early, `before the upstream ended: ${sse.raw}`).toBe(true);
    expect(CLEAN_TEXT.startsWith(relay.text(sse.events()))).toBe(true);
    env.gates[`${r}-a`]!.open();
    await sse.rest();
    expect(relay.text(sse.events())).toBe(CLEAN_TEXT);
  });

  test.for(WINDOWED)("(b) %s: values split across frames and windows are masked whole", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `${r}-b`, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    const events = sse.events();
    expect(relay.done(events), sse.raw).toBe(true);
    expect(relay.text(events)).toBe(MASKED_TEXT);
    expect(sse.raw).not.toContain(EMAIL);
    expect(sse.raw).not.toContain(KEY.slice(4, 20));
    // Released window by window, not as one block.
    expect(events.filter((e) => relay.text([e]).length > 0).length).toBeGreaterThan(3);
  });

  // The native byte relays keep the upstream's bytes: every frame that
  // carries none of a masked value goes out unchanged.
  test.for(["msg-nat", "resp-nat"])("(b) %s: frames with no masked value are byte-identical", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const parts = pieces(SECRET_TEXT, 7);
    const upstream = relay.frames(parts).map((f) => f.replace(/\n\n$/, ""));
    const res = await send(env.app, `${r}-b`, relay);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    const wire = sse.frames().filter((f) => !f.startsWith(":"));
    expect(wire.length).toBe(upstream.length);
    const secrets = [EMAIL, KEY].map((v) => [SECRET_TEXT.indexOf(v), SECRET_TEXT.indexOf(v) + v.length]);
    let offset = 0;
    let deltas = 0;
    for (const [i, frame] of upstream.entries()) {
      const isDelta = frame.includes('"text_delta"') || frame.includes("output_text.delta");
      if (isDelta) {
        const [from, to] = [offset, offset + parts[deltas]!.length];
        offset = to;
        deltas++;
        if (secrets.some(([s, e]) => from < e! && to > s!)) continue;
        expect(wire[i]).toBe(frame);
      } else if (!frame.includes('"model"') && !frame.includes(EMAIL)) {
        expect(wire[i]).toBe(frame);
      }
    }
  });

  test.for(ALL)("(c) %s: a block mid-stream ends on the wire's error event", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `${r}-c`, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    const events = sse.events();
    const delivered = relay.text(events);
    // Clean text the windows before the hit released...
    expect(delivered.length, sse.raw).toBeGreaterThan(256);
    expect(`${CLEAN_TEXT}Write to the address `.startsWith(delivered)).toBe(true);
    // ...and nothing of the address or of the window that carried it.
    expect(sse.raw).not.toContain("jane");
    expect(sse.raw).not.toContain("today");
    relay.refusal(events);
    expect(relay.done(events)).toBe(false);
  });

  test.for(WINDOWED)("%s: what a window holds back is capped by max_buffer_bytes", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `${r}-cap`, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).toContain("output_buffer_exceeded");
    // The prose ahead of the token went out; the token, held, did not.
    expect(relay.text(sse.events()).length).toBeGreaterThan(0);
    expect(sse.raw).not.toContain("t".repeat(1_000));
    expect(relay.done(sse.events())).toBe(false);
  });

  test.for(WINDOWED)("%s: a response longer than max_buffer_bytes goes out whole when each window releases", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `${r}-long`, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).not.toContain("output_buffer_exceeded");
    expect(relay.text(sse.events())).toBe(LONG_TEXT.replace(EMAIL, "[EMAIL_REDACTED]"));
    expect(sse.raw).not.toContain(EMAIL);
    expect(relay.done(sse.events())).toBe(true);
  });

  test.for(["resp-nat", "audio"])("(d) %s: status, headers and a heartbeat before the upstream ends", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const started = Date.now();
    const res = await send(env.app, `${r}-d`, relay);
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toContain("text/event-stream");
    expect(Date.now() - started).toBeLessThan(3_000);
    const sse = new Reader(res.body!.getReader());
    // Text is held (short of a window) while the heartbeat keeps the
    // connection alive.
    expect(await sse.until((s) => /(^|\n\n):/.test(s.raw), 5_000), sse.raw).toBe(true);
    expect(relay.text(sse.events())).toBe("");
    env.gates[`${r}-d`]!.open();
    await sse.rest();
    expect(relay.text(sse.events())).toBe(CLEAN_TEXT);
  });

  test.for(["msg-nat", "resp-nat"])("(e) %s: reasoning reaches the caller before any window fills", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `${r}-e`, relay);
    const sse = new Reader(res.body!.getReader());
    const reasoning = (s: Reader) =>
      s.events().filter((e) => ["thinking_delta", "signature_delta"].includes(at(e, "delta", "type") as string) || e.type === "response.reasoning_summary_text.delta");
    expect(await sse.until((s) => reasoning(s).length >= 2, 5_000), sse.raw).toBe(true);
    // The answer's first 90 chars are with the gateway, held.
    expect(relay.text(sse.events())).toBe("");
    if (r === "msg-nat") {
      expect(await sse.until((s) => s.raw.includes("signature_delta"), 5_000)).toBe(true);
      expect(sse.raw).toContain(JSON.stringify(SIGNATURE));
    }
    env.gates[`${r}-e`]!.open();
    await sse.rest();
    expect(relay.text(sse.events())).toBe(CLEAN_TEXT);
  });

  test("(f) chat: generated audio and images reach the caller as they arrive", async (ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS.chat!;
    const res = await send(env.app, "chat-f", relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    const audio = (s: Reader) => s.events().map((e) => at(e, "choices", "0", "delta", "audio", "data") ?? "").join("");
    const early = await sse.until((s) => audio(s) === "AAAABBBBCCCC" && s.raw.includes("DDDD"), 5_000);
    expect(early, `before the upstream ended: ${sse.raw}`).toBe(true);
    env.gates["chat-f"]!.open();
    await sse.rest();
    expect(audio(sse)).toBe("AAAABBBBCCCC");
    expect(relay.text(sse.events())).toBe(CLEAN_TEXT);
    expect(relay.done(sse.events())).toBe(true);
  });

  test("(f) chat: generated audio and images wait for a script's verdict", async (ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, "chat-f-script", RELAYS.chat!);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).toContain("blocked by content policy");
    expect(sse.raw).not.toMatch(/AAAA|DDDD/);
  });

  test("resp-nat: text not yet sent changes nothing in an earlier item's finished events", async (ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, "resp-nat-two", RELAYS["resp-nat"]!);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    const finished = (all: Ev[]) => all.filter((e) => (e.type as string).endsWith(".done"));
    const sent = parse(TWO_ITEMS.map((f) => f.split("data: ")[1]!.trim()));
    expect(finished(sent)).toHaveLength(4);
    expect(finished(sse.events())).toEqual(finished(sent));
  });

  test("(g) a passthrough route calls each row at its own window cadence", async (ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS.route!;
    const res = await send(env.app, "route-g", relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(relay.text(sse.events())).toBe(LONG);
    const [enforcing, monitor] = env.calls["route-g"]!;
    // Once per 1,000-char window, and once at the end for the monitor row.
    expect(enforcing).toHaveLength(3);
    expect(enforcing!.join("")).toBe(LONG);
    expect(monitor).toEqual([LONG]);
  });
});

describe("window mode: the content capture of a stopped stream holds no masked value", () => {
  let env: Awaited<ReturnType<typeof seedCases>>;
  let sls: MockSls | undefined;
  const LOGSTORE = "window-relays-capture";
  const FLAT_LOGSTORE = "window-relays-capture-flat";
  const ROW = () => ({
    kind: "pii",
    detectors: [
      { type: "email", action: "mask" },
      { type: "jwt", action: "block" },
    ],
    window_size: 24,
    window_overlap_size: 4,
  });
  const text = (tail: string) => `${FILLER}Mail ${EMAIL} now. ${FILLER}${tail}`;
  const cases: Record<string, Case> = {};
  for (const r of WINDOWED) {
    const relay = RELAYS[r]!;
    cases[`${r}-block`] = { relay: r, frames: relay.frames(pieces(text(`The token ${JWT} ends it. ${FILLER}`), 7)), rows: [ROW] };
    const dropped = relay.frames(pieces(text(`Reach ${EMAIL}`), 7));
    cases[`${r}-error`] = { relay: r, frames: dropped, rows: [ROW], disconnect: dropped.length - 3 };
  }
  // The same row holding the whole response: nothing reaches the caller
  // before the stream stops, so the capture is the held text alone.
  const FULL_ROW = () => ({ ...ROW(), stream_processing_mode: "buffer_full" });
  for (const r of ["msg-nat", "msg-tr"]) {
    const relay = RELAYS[r]!;
    cases[`${r}-full-block`] = { relay: r, frames: relay.frames(pieces(text(`The token ${JWT} ends it. ${FILLER}`), 7)), rows: [FULL_ROW] };
    const dropped = relay.frames(pieces(text(`Reach ${EMAIL}`), 7));
    cases[`${r}-full-error`] = { relay: r, frames: dropped, rows: [FULL_ROW], disconnect: dropped.length - 3 };
    cases[`${r}-full-clean`] = { relay: r, frames: relay.frames(pieces(text("Done. "), 7)), rows: [FULL_ROW] };
  }
  // A block-only row, so the passthrough route (which cannot mask) refuses
  // on the token too; recorded, not captured.
  const BLOCK_ROW = () => ({ kind: "pii", detectors: [{ type: "jwt", action: "block" }], window_size: 24, window_overlap_size: 4 });
  for (const r of ["chat", "gemini", "route"]) {
    cases[`${r}-status`] = { relay: r, frames: RELAYS[r]!.frames(pieces(`${FILLER}The token ${JWT} ends it. ${FILLER}`, 7)), rows: [BLOCK_ROW] };
  }
  // A passthrough route forwards a mask rule's match unmasked, so the
  // address sits in the window the token refuses: that window is never
  // sent, and the capture holds what was.
  const ROUTE_ROW = () => ({ ...ROW(), window_size: 400, window_overlap_size: 8 });
  const routeText = pieces(`${FILLER.repeat(6)}Mail ${EMAIL} and the token ${JWT} now. ${FILLER.repeat(5)}`, 7);
  cases["route-refuse"] = { relay: "route", frames: RELAYS.route!.frames(routeText), rows: [ROUTE_ROW] };
  cases["route-full-refuse"] = { relay: "route", frames: RELAYS.route!.frames(routeText), rows: [() => ({ ...ROUTE_ROW(), stream_processing_mode: "buffer_full" })] };
  cases["route-raw-refuse"] = { relay: "route-raw", frames: RELAYS["route-raw"]!.frames(routeText), rows: [ROUTE_ROW] };
  // Tool-call arguments past a fail-open cap go out unscanned, on the
  // record. A block-only row holds no text tail, so only the arguments it
  // collects for its end-of-stream scan reach the cap.
  const ARGS = Array.from({ length: 12 }, (_, i) => `{"n${i}":"${"a".repeat(40)}"}`.slice(0, 50));
  const OPEN_ROW = (u: string) => azure(u, 1_000, { max_buffer_bytes: 200, on_buffer_exceeded: "fail_open" });
  const anthropicTool = [
    anth("content_block_start", { index: 1, content_block: { type: "tool_use", id: "toolu_1", name: "lookup", input: {} } }),
    ...ARGS.map((partial_json) => anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json } })),
    anth("content_block_stop", { index: 1 }),
  ];
  const nat = RELAYS["msg-nat"]!.frames(pieces(text("Done. "), 7));
  cases["msg-nat-toolopen"] = { relay: "msg-nat", frames: [...nat.slice(0, -2), ...anthropicTool, ...nat.slice(-2)], rows: [OPEN_ROW] };
  const responses = RELAYS["resp-nat"]!.frames(pieces(text("Done. "), 7));
  const respTool = [
    `event: response.output_item.added\ndata: ${JSON.stringify({ type: "response.output_item.added", output_index: 1, item: { id: "fc_1", type: "function_call", call_id: "call_1", name: "lookup", arguments: "" } })}\n\n`,
    ...ARGS.map(
      (delta) =>
        `event: response.function_call_arguments.delta\ndata: ${JSON.stringify({ type: "response.function_call_arguments.delta", item_id: "fc_1", output_index: 1, delta })}\n\n`,
    ),
  ];
  cases["resp-nat-toolopen"] = { relay: "resp-nat", frames: [...responses.slice(0, -1), ...respTool, ...responses.slice(-1)], rows: [OPEN_ROW] };
  // A value a script masked on a window, before an unbroken token pushes
  // what is held past a fail-open cap: the capture holds it masked too.
  const CAP_MARKER = "capmaskmarker";
  const CAP_SCRIPT = `
export async function checkOutput(ctx) {
  if (!ctx.segments.some((s) => s.includes(${JSON.stringify(CAP_MARKER)}))) return { action: "none" };
  return { action: "mask", segments: ctx.segments.map((s) => s.replaceAll(${JSON.stringify(CAP_MARKER)}, "[CUSTOM]")) };
}`;
  for (const r of ["resp-nat", "audio"]) {
    // The cap is crossed in the first write; the frames repeating the whole
    // text arrive after the release, the last one never terminated.
    const all = RELAYS[r]!.frames([...pieces(`${FILLER.repeat(2)}The account is ${CAP_MARKER} as on file. ${FILLER}`, 7), "t".repeat(1_500), " end."]);
    const cut = all.findIndex((f) => f.includes("t".repeat(1_500))) + 1;
    const after = all.slice(cut);
    after[after.length - 1] = after.at(-1)!.replace(/\n+$/, "");
    cases[`${r}-capopen`] = {
      relay: r,
      frames: [all.slice(0, cut).join(""), ...after],
      gated: true,
      rows: [
        () => ({
          kind: "custom",
          script: CAP_SCRIPT,
          timeout_ms: 5_000,
          window_size: 200,
          window_overlap_size: 100,
          max_buffer_bytes: 1_000,
          on_buffer_exceeded: "fail_open",
        }),
      ],
    };
  }

  // Held whole, the text has not been to the script that masks it when the
  // upstream fails.
  const UNMASKED = ["chat", "gemini"];
  for (const r of UNMASKED) {
    const all = RELAYS[r]!.frames(pieces(`The account is ${CAP_MARKER} as on file. ${FILLER.repeat(2)}`, 7));
    cases[`${r}-unmasked-error`] = {
      relay: r,
      frames: all,
      disconnect: all.length - 3,
      rows: [() => ({ kind: "custom", script: CAP_SCRIPT, timeout_ms: 5_000, stream_processing_mode: "buffer_full" })],
    };
  }

  // The relays that hold normalised chat chunks: the cap is crossed by the
  // token, and the capture follows the chunks as they go out.
  const CHUNK_CAPOPEN = ["chat", "msg-tr", "resp-br"];
  for (const r of CHUNK_CAPOPEN) {
    cases[`${r}-capopen`] = {
      relay: r,
      frames: RELAYS[r]!.frames([...pieces(`${FILLER.repeat(2)}The account is ${CAP_MARKER} as on file. ${FILLER}`, 7), "t".repeat(1_500), " end."]),
      rows: cases["resp-nat-capopen"]!.rows,
    };
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    env = await seedCases(cases, {
      env: { SLS_CRED_WRCAP_AK_ID: "mock-akid", SLS_CRED_WRCAP_AK_SECRET: "mock-secret" },
      onSeed: async (seed) => {
        await seed.createObservabilityExporter({
          name: "window-relays-capture",
          enabled: true,
          kind: "aliyun_sls",
          endpoint: sls!.url,
          project: "aisix-e2e-obs",
          logstore: LOGSTORE,
          credential_ref: "wrcap",
          content_mode: "full",
        });
        // Too small for the structured output, so the flat capture text is
        // what this one exports.
        await seed.createObservabilityExporter({
          name: "window-relays-capture-flat",
          enabled: true,
          kind: "aliyun_sls",
          endpoint: sls!.url,
          project: "aisix-e2e-obs",
          logstore: FLAT_LOGSTORE,
          credential_ref: "wrcap",
          content_mode: "full",
          content_max_bytes: 1_000,
        });
      },
    });
  }, 120_000);

  afterAll(async () => {
    await env?.app.exit();
    await Promise.all(env?.upstreams.map((u) => u.close()) ?? []);
    await Promise.all(env?.services.map((s) => s.close()) ?? []);
    await sls?.close();
  });

  test.for(["msg-nat-toolopen", "resp-nat-toolopen"])("%s: a fail-open cap on tool-call arguments is recorded as a bypass", async (alias, ctx) => {
    if (!env || !sls) return ctx.skip();
    const relay = RELAYS[cases[alias]!.relay]!;
    const res = await send(env.app, alias, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(relay.done(sse.events())).toBe(true);
    const log = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === alias, alias);
    expect(log.get("guardrail_bypassed_reason")).toBe("output_buffer_exceeded");
    expect(log.get("guardrail_blocked") ?? "false").toBe("false");
    // The tool name and arguments within the 200-byte cap are scanned; the
    // fragment that crosses it (the fourth), and every one after, is not.
    const scanned = env.calls[alias]![0]!;
    expect(scanned.some((t) => t.includes('"n2"')), JSON.stringify(scanned)).toBe(true);
    expect(scanned.some((t) => t.includes('"n3"')), JSON.stringify(scanned)).toBe(false);
  });

  test.for(["resp-nat-capopen", "audio-capopen"])("%s: past a fail-open cap the capture keeps the masks decided before it", async (alias, ctx) => {
    if (!env || !sls) return ctx.skip();
    const relay = RELAYS[cases[alias]!.relay]!;
    const prompt = `capture-${alias}-prompt-tok`;
    const from = sls.requests.length;
    const res = await send(env.app, alias, relay, prompt);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    expect(await sse.until((s) => relay.text(s.events()).includes("t".repeat(1_500)), 10_000), sse.raw).toBe(true);
    env.gates[alias]!.open();
    await sse.rest();
    // The final event arrives unterminated, as the upstream left it.
    expect(sse.raw.trimEnd().split("\n").at(-1)).toMatch(/"type":"(response\.completed|transcript\.text\.done)"/);
    expect(sse.raw).not.toContain(CAP_MARKER);
    for (const store of [LOGSTORE, FLAT_LOGSTORE]) {
      await waitForToken(sls, store, relay.body(alias) instanceof FormData ? alias : prompt, 20_000, from);
      const captured = decodedTextFor(sls, store, from);
      expect(captured, store).toContain("[CUSTOM]");
      expect(captured, store).not.toContain(CAP_MARKER);
      // The full capture runs past the release to the last word.
      if (store === LOGSTORE) expect(captured, store).toContain("t end.");
    }
  });

  test.for(CHUNK_CAPOPEN)("%s-capopen: past a fail-open cap the capture keeps the masks decided before it", async (r, ctx) => {
    if (!env || !sls) return ctx.skip();
    const alias = `${r}-capopen`;
    const relay = RELAYS[r]!;
    const prompt = `capture-${alias}-prompt-tok`;
    const from = sls.requests.length;
    const res = await send(env.app, alias, relay, prompt);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(relay.done(sse.events())).toBe(true);
    expect(sse.raw).not.toContain(CAP_MARKER);
    for (const store of [LOGSTORE, FLAT_LOGSTORE]) {
      await waitForToken(sls, store, prompt, 20_000, from);
      const captured = decodedTextFor(sls, store, from);
      expect(captured, store).toContain("[CUSTOM]");
      expect(captured, store).not.toContain(CAP_MARKER);
      if (store === LOGSTORE) expect(captured, store).toContain("t end.");
    }
  });

  // The caller already has the 200 head and reads the refusal in-stream; the
  // request is recorded as the 422 a refused non-streamed response gets.
  const REFUSED = [...WINDOWED.map((r) => `${r}-block`), "chat-status", "gemini-status", "route-status"];
  test.concurrent.for(REFUSED)("%s: a refused stream is recorded as a 422 guardrail block", async (alias, ctx) => {
    if (!env || !sls) return ctx.skip();
    const relay = RELAYS[cases[alias]!.relay]!;
    const res = await send(env.app, alias, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).not.toContain(JWT);
    expect(relay.done(sse.events())).toBe(false);
    const log = await waitForSlsLog(
      sls,
      LOGSTORE,
      (l) => l.get("requested_model") === alias || l.get("passthrough_route_name") === `${alias}-route`,
      alias,
    );
    expect(log.get("guardrail_blocked")).toBe("true");
    expect(log.get("error_class")).toBe("content_filter");
    expect(log.get("status_code")).toBe("422");
  });

  test.for(["route-refuse", "route-full-refuse", "route-raw-refuse"])("(f) %s: the capture holds what was sent and nothing of the refused text", async (alias, ctx) => {
    if (!env || !sls) return ctx.skip();
    const relay = RELAYS[cases[alias]!.relay]!;
    const prompt = `capture-${alias}-prompt-tok`;
    const from = sls.requests.length;
    const res = await send(env.app, alias, relay, prompt);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    relay.refusal(sse.events());
    const sent = relay.text(sse.events());
    expect(sent).not.toContain(EMAIL);
    await waitForToken(sls, LOGSTORE, prompt, 20_000, from);
    const captured = decodedTextFor(sls, LOGSTORE, from);
    expect(captured).not.toContain(EMAIL);
    expect(captured).not.toContain("[EMAIL_REDACTED]");
    expect(captured).not.toContain("and the token");
    // A raw frame goes out, and is captured, as its JSON source.
    expect(captured).toContain(alias === "route-raw-refuse" ? JSON.stringify(routeText[0]) : sent);
    if (alias === "route-full-refuse") expect(sent).toBe("");
    else expect(sent.length).toBeGreaterThan(0);
  });

  test.for(Object.keys(cases).filter((c) => c.includes("-full-") && !c.startsWith("route-")))("(f) buffer_full %s: the capture masks what an upstream error left held and leaves a refused answer out", async (alias, ctx) => {
    if (!env || !sls) return ctx.skip();
    const relay = RELAYS[cases[alias]!.relay]!;
    const prompt = `capture-${alias}-prompt-tok`;
    const from = sls.requests.length;
    const res = await send(env.app, alias, relay, prompt);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).not.toContain(EMAIL);
    expect(relay.done(sse.events())).toBe(alias.endsWith("-clean"));
    await waitForToken(sls, LOGSTORE, prompt, 20_000, from);
    const captured = decodedTextFor(sls, LOGSTORE, from);
    if (alias.endsWith("-block")) expect(captured).not.toContain("[EMAIL_REDACTED]");
    else expect(captured).toContain("[EMAIL_REDACTED]");
    expect(captured).not.toContain(EMAIL);
  });

  test.for(UNMASKED.map((r) => `${r}-unmasked-error`))("%s: text the script that masks it never read is not captured", async (alias, ctx) => {
    if (!env || !sls) return ctx.skip();
    const relay = RELAYS[cases[alias]!.relay]!;
    const prompt = `capture-${alias}-prompt-tok`;
    const from = sls.requests.length;
    const res = await send(env.app, alias, relay, prompt);
    expect(await res.text()).not.toContain(CAP_MARKER);
    await waitForToken(sls, LOGSTORE, prompt, 20_000, from);
    expect(decodedTextFor(sls, LOGSTORE, from)).not.toContain(CAP_MARKER);
  });

  test.for(Object.keys(cases).filter((c) => !c.endsWith("-unmasked-error") && !c.endsWith("-toolopen") && !c.endsWith("-capopen") && !c.endsWith("-status") && !c.includes("-full-") && !c.startsWith("route-")))("(f) %s", async (alias, ctx) => {
    if (!env || !sls) return ctx.skip();
    const relay = RELAYS[cases[alias]!.relay]!;
    const prompt = `capture-${alias}-prompt-tok`;
    const from = sls.requests.length;
    const res = await send(env.app, alias, relay, prompt);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).not.toContain(EMAIL);
    expect(sse.raw).toContain("[EMAIL_REDACTED]");
    if (relay.body(alias) instanceof FormData) {
      // The multipart prompt is not this request's; find it by its model.
      await waitForToken(sls, LOGSTORE, alias, 20_000, from);
    } else {
      await waitForToken(sls, LOGSTORE, prompt, 20_000, from);
    }
    const captured = decodedTextFor(sls, LOGSTORE, from);
    expect(captured).toContain("[EMAIL_REDACTED]");
    expect(captured).not.toContain(EMAIL);
    if (alias.endsWith("-block")) {
      // What a refusal withheld was never the caller's, so it is not captured.
      const flat = await waitForSlsLog(sls, FLAT_LOGSTORE, (l) => l.get("requested_model") === alias, alias);
      expect(flat.get("response") ?? flat.get("output_messages")).toBe(relay.text(sse.events()));
    }
  });
});

// The relays that forward the upstream's own frames (native /v1/messages,
// verbatim /v1/responses, streamed transcriptions) apply the cap and its
// fail-open release the way the chat-family relays do.
describe("window mode: frame relays cap and fail open like every other relay", () => {
  let env: Awaited<ReturnType<typeof seedCases>>;
  let sls: MockSls | undefined;
  const LOGSTORE = "window-relays-parity";
  const cases: Record<string, Case> = {};
  const FRAME_RELAYS = ["msg-nat", "resp-nat", "audio", "gemini"];
  // The relays that hold normalised chat chunks release past the cap the same way.
  const CHUNK_RELAYS = ["chat", "msg-tr", "resp-br"];
  const FLAG = "FORBIDDEN-PAYLOAD";
  const THOUGHT = pieces(FILLER.repeat(30), 60);
  const ANSWER = "Here is the report. ";

  // Reasoning held behind a short answer, ten times past a 200-byte cap.
  cases["msg-nat-reasoning"] = {
    relay: "msg-nat",
    frames: [
      anth("message_start", {
        message: { id: "msg_cap", type: "message", role: "assistant", content: [], model: "claude-3-5-haiku-20241022", stop_reason: null, usage: { input_tokens: 5, output_tokens: 1 } },
      }),
      anth("content_block_start", { index: 0, content_block: { type: "text", text: "" } }),
      anth("content_block_delta", { index: 0, delta: { type: "text_delta", text: ANSWER } }),
      anth("content_block_stop", { index: 0 }),
      anth("content_block_start", { index: 1, content_block: { type: "thinking", thinking: "", signature: "" } }),
      ...THOUGHT.map((thinking) => anth("content_block_delta", { index: 1, delta: { type: "thinking_delta", thinking } })),
      anth("content_block_delta", { index: 1, delta: { type: "signature_delta", signature: SIGNATURE } }),
      anth("content_block_stop", { index: 1 }),
      anth("message_delta", { delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 50 } }),
      anth("message_stop", {}),
    ],
    rows: [() => ({ ...pii(), max_buffer_bytes: 200, on_buffer_exceeded: "fail_closed" })],
  };
  {
    let seq = 0;
    const ev = (type: string, body: Record<string, unknown>) =>
      `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: seq++, ...body })}\n\n`;
    const message = { id: "msg_1", type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text: ANSWER, annotations: [] }] };
    const rs = { id: "rs_1", type: "reasoning", summary: [{ type: "summary_text", text: THOUGHT.join("") }] };
    cases["resp-nat-reasoning"] = {
      relay: "resp-nat",
      frames: [
        ev("response.created", { response: { id: "resp_cap", object: "response", created_at: 1, status: "in_progress", model: "gpt-4o-mini", output: [] } }),
        ev("response.output_item.added", { output_index: 0, item: { id: "msg_1", type: "message", role: "assistant", status: "in_progress", content: [] } }),
        ev("response.output_text.delta", { item_id: "msg_1", output_index: 0, content_index: 0, delta: ANSWER }),
        ev("response.output_item.done", { output_index: 0, item: message }),
        ev("response.output_item.added", { output_index: 1, item: { id: "rs_1", type: "reasoning", summary: [] } }),
        ...THOUGHT.map((delta) => ev("response.reasoning_summary_text.delta", { item_id: "rs_1", output_index: 1, summary_index: 0, delta })),
        ev("response.output_item.done", { output_index: 1, item: rs }),
        ev("response.completed", {
          response: { id: "resp_cap", object: "response", created_at: 1, status: "completed", model: "gpt-4o-mini", output: [message, rs], usage: { input_tokens: 5, output_tokens: 50, total_tokens: 55 } },
        }),
      ],
      rows: [() => ({ ...pii(), max_buffer_bytes: 200, on_buffer_exceeded: "fail_closed" })],
    };
  }

  // Reasoning under the cap, repeated whole by its `.done`, part and item
  // events: counted once, so the stream completes.
  {
    let seq = 0;
    const ev = (type: string, body: Record<string, unknown>) =>
      `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: seq++, ...body })}\n\n`;
    const brief = FILLER.repeat(2);
    const message = { id: "msg_1", type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text: ANSWER, annotations: [] }] };
    const rs = { id: "rs_1", type: "reasoning", summary: [{ type: "summary_text", text: brief }] };
    cases["resp-nat-reasoning-once"] = {
      relay: "resp-nat",
      frames: [
        ev("response.created", { response: { id: "resp_once", object: "response", created_at: 1, status: "in_progress", model: "gpt-4o-mini", output: [] } }),
        ev("response.output_item.added", { output_index: 0, item: { id: "msg_1", type: "message", role: "assistant", status: "in_progress", content: [] } }),
        ev("response.output_text.delta", { item_id: "msg_1", output_index: 0, content_index: 0, delta: ANSWER }),
        ev("response.output_item.done", { output_index: 0, item: message }),
        ev("response.output_item.added", { output_index: 1, item: { id: "rs_1", type: "reasoning", summary: [] } }),
        ev("response.reasoning_summary_part.added", { item_id: "rs_1", output_index: 1, summary_index: 0, part: { type: "summary_text", text: "" } }),
        ev("response.reasoning_summary_text.delta", { item_id: "rs_1", output_index: 1, summary_index: 0, delta: brief }),
        ev("response.reasoning_summary_text.done", { item_id: "rs_1", output_index: 1, summary_index: 0, text: brief }),
        ev("response.reasoning_summary_part.done", { item_id: "rs_1", output_index: 1, summary_index: 0, part: { type: "summary_text", text: brief } }),
        ev("response.output_item.done", { output_index: 1, item: rs }),
        ev("response.completed", {
          response: { id: "resp_once", object: "response", created_at: 1, status: "completed", model: "gpt-4o-mini", output: [message, rs], usage: { input_tokens: 5, output_tokens: 50, total_tokens: 55 } },
        }),
      ],
      rows: [() => ({ ...pii(), max_buffer_bytes: 200, on_buffer_exceeded: "fail_closed" })],
    };
  }

  const gem = (parts: Record<string, unknown>[], finish = false) =>
    `data: ${JSON.stringify({
      candidates: [{ index: 0, content: { role: "model", parts }, ...(finish ? { finishReason: "STOP" } : {}) }],
      usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 50, totalTokenCount: 55 },
      modelVersion: "gemini-upstream",
      responseId: "gemini-cap",
    })}\n\n`;
  cases["gemini-reasoning"] = {
    relay: "gemini",
    frames: [gem([{ text: ANSWER }]), ...THOUGHT.map((text) => gem([{ text, thought: true }])), gem([{ text: "Done." }], true)],
    rows: [() => ({ ...pii(), max_buffer_bytes: 200, on_buffer_exceeded: "fail_closed" })],
  };

  // A tool call whose arguments carry a flagged value inside a fail-open
  // 200-byte cap and run past it: a block-only row still scans what it
  // collected within the cap.
  const ARGS = [`{"q":"${FLAG}",`, ...Array.from({ length: 11 }, (_, i) => `"n${i}":"${"a".repeat(30)}",`), `"end":1}`];
  const OPEN_ROW = (u: string) => azure(u, 1_000, { max_buffer_bytes: 200, on_buffer_exceeded: "fail_open" });
  const nat = RELAYS["msg-nat"]!.frames([ANSWER]);
  cases["msg-nat-toolflag"] = {
    relay: "msg-nat",
    frames: [
      ...nat.slice(0, -2),
      anth("content_block_start", { index: 1, content_block: { type: "tool_use", id: "toolu_1", name: "lookup", input: {} } }),
      ...ARGS.map((partial_json) => anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json } })),
      anth("content_block_stop", { index: 1 }),
      ...nat.slice(-2),
    ],
    rows: [OPEN_ROW],
    flag: FLAG,
  };
  const responses = RELAYS["resp-nat"]!.frames([ANSWER]);
  cases["resp-nat-toolflag"] = {
    relay: "resp-nat",
    frames: [
      ...responses.slice(0, -1),
      `event: response.output_item.added\ndata: ${JSON.stringify({ type: "response.output_item.added", output_index: 1, item: { id: "fc_1", type: "function_call", call_id: "call_1", name: "lookup", arguments: "" } })}\n\n`,
      ...ARGS.map(
        (delta) =>
          `event: response.function_call_arguments.delta\ndata: ${JSON.stringify({ type: "response.function_call_arguments.delta", item_id: "fc_1", output_index: 1, delta })}\n\n`,
      ),
      ...responses.slice(-1),
    ],
    rows: [OPEN_ROW],
    flag: FLAG,
  };

  cases["gemini-toolflag"] = {
    relay: "gemini",
    frames: [
      gem([{ text: ANSWER }]),
      gem([{ functionCall: { name: "lookup", args: { q: FLAG } } }]),
      gem([{ functionCall: { name: "lookup", args: { pad: "a".repeat(300) } } }], true),
    ],
    rows: [OPEN_ROW],
    flag: FLAG,
  };

  // A value a script masked on a window, still held in that window's
  // overlap when an unbroken token pushes what is held past a fail-open cap.
  const MARKER = "custmaskmarker";
  const MASK_HEAD = `${FILLER.repeat(2)}The account is ${MARKER} as on file. ${FILLER}`;
  const MASKED_HEAD = MASK_HEAD.replace(MARKER, "[CUSTOM]");
  const TOKEN = "t".repeat(1_500);
  const MASK_SCRIPT = `
export async function checkOutput(ctx) {
  if (!ctx.segments.some((s) => s.includes(${JSON.stringify(MARKER)}))) return { action: "none" };
  return { action: "mask", segments: ctx.segments.map((s) => s.replaceAll(${JSON.stringify(MARKER)}, "[CUSTOM]")) };
}`;
  for (const r of [...FRAME_RELAYS, ...CHUNK_RELAYS]) {
    cases[`${r}-maskopen`] = {
      relay: r,
      frames: RELAYS[r]!.frames([...pieces(MASK_HEAD, 7), TOKEN, " end."]),
      rows: [
        () => ({
          kind: "custom",
          script: MASK_SCRIPT,
          timeout_ms: 5_000,
          stream_processing_mode: "window",
          window_size: 200,
          window_overlap_size: 100,
          max_buffer_bytes: 1_000,
          on_buffer_exceeded: "fail_open",
        }),
      ],
    };
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    env = await seedCases(cases, {
      env: { SLS_CRED_WRPAR_AK_ID: "mock-akid", SLS_CRED_WRPAR_AK_SECRET: "mock-secret" },
      onSeed: async (seed) => {
        await seed.createObservabilityExporter({
          name: "window-relays-parity",
          enabled: true,
          kind: "aliyun_sls",
          endpoint: sls!.url,
          project: "aisix-e2e-obs",
          logstore: LOGSTORE,
          credential_ref: "wrpar",
          content_mode: "metadata_only",
        });
      },
    });
  }, 120_000);

  afterAll(async () => {
    await env?.app.exit();
    await Promise.all(env?.upstreams.map((u) => u.close()) ?? []);
    await Promise.all(env?.services.map((s) => s.close()) ?? []);
    await sls?.close();
  });

  test.for(["msg-nat-reasoning", "resp-nat-reasoning", "gemini-reasoning"])("%s: held reasoning counts toward max_buffer_bytes", async (alias, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[cases[alias]!.relay]!;
    const res = await send(env.app, alias, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).toContain("output_buffer_exceeded");
    expect(relay.done(sse.events())).toBe(false);
  });

  test("resp-nat-reasoning-once: reasoning repeated by its snapshot events counts once", async (ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS["resp-nat"]!;
    const res = await send(env.app, "resp-nat-reasoning-once", relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).not.toContain("output_buffer_exceeded");
    expect(relay.done(sse.events())).toBe(true);
  });

  test.for(["msg-nat-toolflag", "resp-nat-toolflag", "gemini-toolflag"])("%s: past a fail-open cap, tool-call arguments within it are still scanned", async (alias, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[cases[alias]!.relay]!;
    const res = await send(env.app, alias, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).not.toContain(FLAG);
    relay.refusal(sse.events());
    expect(relay.done(sse.events())).toBe(false);
  });

  test.concurrent.for([...FRAME_RELAYS, ...CHUNK_RELAYS])("%s: a fail-open cap releases what is held with the masks already decided", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `${r}-maskopen`, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(relay.done(sse.events())).toBe(true);
    // Past the cap the rest goes out unscanned, but a value masked before
    // it stays masked, in the deltas and in any frame repeating the text.
    expect(relay.text(sse.events())).toBe(`${MASKED_HEAD}${TOKEN} end.`);
    expect(sse.raw).not.toContain(MARKER);
    // ...and the mask is on the request's record.
    const log = await waitForSlsLog(sls!, LOGSTORE, (l) => l.get("requested_model") === `${r}-maskopen`, r);
    expect(JSON.parse(log.get("redacted_entity_counts") ?? "{}")).toEqual({ custom: 1 });
  });
});

// An `aliyun_ai_guardrail` row in window mode on every streaming relay: the
// windows of one response share one Aliyun session, a text the service
// would refuse as blank is never sent, and the end-of-stream pass of a
// verbatim /v1/responses stream neither rescans the events that repeat the
// whole text nor counts their masks again.
describe("window mode: an Aliyun AI guardrail row on every streaming relay", () => {
  let env: Awaited<ReturnType<typeof seedCases>>;
  let aig: AigMock | undefined;
  let sls: MockSls | undefined;
  const LOGSTORE = "window-relays-aliyun";
  const aliyun = (window: number, overlap: number) => () => ({
    kind: "aliyun_ai_guardrail",
    region: "cn-shanghai",
    endpoint: aig!.baseUrl,
    access_key_id: "LTAI_E2E",
    access_key_secret: "e2e-secret",
    window_size: window,
    window_overlap_size: overlap,
  });
  const SESSION_RELAYS = ["msg-tr", "msg-nat", "resp-nat", "resp-br", "audio", "chat", "gemini", "route"];
  // The id each native wire's upstream gives its response.
  const UPSTREAM_ID: Record<string, string> = { "msg-nat": "msg_relays", "resp-nat": "resp_relays", gemini: "gemini-relays" };
  const cases: Record<string, Case> = {};
  for (const r of SESSION_RELAYS) {
    cases[`${r}-session`] = { relay: r, frames: RELAYS[r]!.frames(pieces(CLEAN_TEXT, 30)), rows: [aliyun(200, 20)] };
  }
  // 2,001 chars in one window, ending in a line break: split at the
  // service's 2,000-char limit, what is left is whitespace only.
  const BLANK_TAIL_TEXT = `${FILLER.repeat(30).slice(0, 1_998)}.\n\n`;
  cases["chat-blank"] = { relay: "chat", frames: RELAYS.chat!.frames([BLANK_TAIL_TEXT]), rows: [aliyun(2_000, 0)] };
  const MASK_TEXT = `${FILLER.repeat(2)}The account is ${MASK_MARKER} and mail ${EMAIL} today. ${FILLER.repeat(10)}`;
  cases["resp-nat-mask"] = { relay: "resp-nat", frames: RELAYS["resp-nat"]!.frames(pieces(MASK_TEXT, 30)), rows: [pii, aliyun(200, 20)] };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    aig = await startAigMock();
    sls = await startMockSls();
    env = await seedCases(cases, {
      env: { SLS_CRED_WRALI_AK_ID: "mock-akid", SLS_CRED_WRALI_AK_SECRET: "mock-secret" },
      onSeed: async (seed) => {
        await seed.createObservabilityExporter({
          name: "window-relays-aliyun",
          enabled: true,
          kind: "aliyun_sls",
          endpoint: sls!.url,
          project: "aisix-e2e-obs",
          logstore: LOGSTORE,
          credential_ref: "wrali",
          content_mode: "metadata_only",
        });
      },
    });
  }, 120_000);

  afterAll(async () => {
    await env?.app.exit();
    await Promise.all(env?.upstreams.map((u) => u.close()) ?? []);
    await Promise.all(env?.services.map((s) => s.close()) ?? []);
    await aig?.close();
    await sls?.close();
  });

  const run = async (alias: string) => {
    const relay = RELAYS[cases[alias]!.relay]!;
    const from = aig!.requests.length;
    const res = await send(env!.app, alias, relay);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    return { relay, sse, calls: aig!.requests.slice(from) };
  };

  test.for(SESSION_RELAYS)("%s: every window of one response carries one session id", async (r, ctx) => {
    if (!env || !aig) return ctx.skip();
    const { relay, sse, calls } = await run(`${r}-session`);
    expect(relay.text(sse.events())).toBe(CLEAN_TEXT);
    const windows = calls.filter((c) => c.sessionId !== undefined);
    expect(windows.length, JSON.stringify(calls.map((c) => c.sessionId))).toBeGreaterThan(1);
    const ids = new Set(windows.map((c) => c.sessionId));
    expect([...ids], "one session per response").toHaveLength(1);
    expect(windows.every((c) => c.chatId === c.sessionId)).toBe(true);
    if (UPSTREAM_ID[r]) expect([...ids][0]).toBe(UPSTREAM_ID[r]);
  });

  test("chat: a window whose split leaves only whitespace is not refused", async (ctx) => {
    if (!env || !aig) return ctx.skip();
    const { relay, sse, calls } = await run("chat-blank");
    expect(calls.some((c) => c.content.trim() === ""), "a blank text was sent").toBe(false);
    expect(relay.done(sse.events()), sse.raw).toBe(true);
    expect(relay.text(sse.events())).toBe(BLANK_TAIL_TEXT);
  });

  test("resp-nat: the end of the stream rescans nothing the windows read, and counts each mask once", async (ctx) => {
    if (!env || !aig || !sls) return ctx.skip();
    const { relay, sse, calls } = await run("resp-nat-mask");
    expect(relay.done(sse.events()), sse.raw).toBe(true);
    // Neither the deltas nor the events repeating the whole text leak.
    expect(sse.raw).not.toContain(MASK_MARKER);
    expect(sse.raw).not.toContain(EMAIL);
    const done = sse.events().find((e) => e.type === "response.output_text.done");
    expect(done?.text).toBe(relay.text(sse.events()));
    // Each window reads its share plus the overlap; nothing reads the whole
    // response again.
    const sent = calls.reduce((n, c) => n + c.content.length, 0);
    expect(sent, JSON.stringify(calls.map((c) => [c.sessionId, c.content.length]))).toBeLessThan(MASK_TEXT.length * 1.5);
    const log = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === "resp-nat-mask", "resp-nat-mask");
    const hits = JSON.parse(log.get("guardrail_enforced_hits") ?? "[]") as { guardrail_name: string; counts?: Record<string, number> }[];
    const counts = Object.fromEntries(hits.map((h) => [h.guardrail_name, h.counts]));
    expect(counts).toEqual({ "resp-nat-mask-0": { email: 1 }, "resp-nat-mask-1": { "1814": 1 } });
  });
});

describe("window mode reads each tool call apart, its arguments whole", () => {
  // Two calls: the first's arguments split inside a value, the second's
  // name right after them. Read as one run, the first name meets its
  // arguments and the second name meets the first's closing brace.
  const HEAD = '{"q":"SPLIT';
  const TAIL = 'VALUE"}';
  const chatTool = (calls: Record<string, unknown>[]) => chatEvent({ tool_calls: calls });
  const chatToolFrames = [
    chatEvent({ role: "assistant" }),
    chatTool([{ index: 0, id: "call_1", type: "function", function: { name: "do_foo", arguments: "" } }]),
    chatTool([{ index: 0, function: { arguments: HEAD } }]),
    chatTool([{ index: 0, function: { arguments: TAIL } }]),
    chatTool([{ index: 1, id: "call_2", type: "function", function: { name: "bar_x", arguments: "{}" } }]),
    chatEvent({}, "tool_calls"),
    "data: [DONE]\n\n",
  ];
  const nat = RELAYS["msg-nat"]!.frames([]);
  const msgNat = [
    nat[0]!,
    anth("content_block_start", { index: 0, content_block: { type: "tool_use", id: "toolu_1", name: "do_foo", input: {} } }),
    anth("content_block_delta", { index: 0, delta: { type: "input_json_delta", partial_json: HEAD } }),
    anth("content_block_delta", { index: 0, delta: { type: "input_json_delta", partial_json: TAIL } }),
    anth("content_block_stop", { index: 0 }),
    anth("content_block_start", { index: 1, content_block: { type: "tool_use", id: "toolu_2", name: "bar_x", input: {} } }),
    anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: "{}" } }),
    anth("content_block_stop", { index: 1 }),
    ...nat.slice(-2),
  ];
  const resp = RELAYS["resp-nat"]!.frames([]);
  const rev = (type: string, body: Record<string, unknown>) => `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;
  const respNat = [
    resp[0]!,
    rev("response.output_item.added", { output_index: 0, item: { id: "fc_1", type: "function_call", call_id: "call_1", name: "do_foo", arguments: "" } }),
    rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 0, delta: HEAD }),
    rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 0, delta: TAIL }),
    rev("response.output_item.added", { output_index: 1, item: { id: "fc_2", type: "function_call", call_id: "call_2", name: "bar_x", arguments: "" } }),
    rev("response.function_call_arguments.delta", { item_id: "fc_2", output_index: 1, delta: "{}" }),
    resp.at(-1)!,
  ];
  const gemini = `data: ${JSON.stringify({
    candidates: [
      {
        index: 0,
        content: { role: "model", parts: [{ functionCall: { name: "do_foo", args: {} } }, { functionCall: { name: "bar_x", args: {} } }] },
        finishReason: "STOP",
      },
    ],
    usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 5, totalTokenCount: 10 },
    modelVersion: "gemini-upstream",
    responseId: "gemini-tools",
  })}\n\n`;
  const ROW = (u: string) => azure(u, 1_000);
  const cases: Record<string, Case> = {
    "chat-tools": { relay: "chat", frames: chatToolFrames, rows: [ROW] },
    "msg-tr-tools": { relay: "msg-tr", frames: chatToolFrames, rows: [ROW] },
    "resp-br-tools": { relay: "resp-br", frames: chatToolFrames, rows: [ROW] },
    "msg-nat-tools": { relay: "msg-nat", frames: msgNat, rows: [ROW] },
    "resp-nat-tools": { relay: "resp-nat", frames: respNat, rows: [ROW] },
    "gemini-tools": { relay: "gemini", frames: [gemini], rows: [ROW] },
    "route-tools": { relay: "route", frames: chatToolFrames, rows: [ROW] },
  };
  // A passthrough route reads a call's arguments by value too: a value the
  // upstream sent `\u`-escaped (北京), and a parameter name it sent escaped
  // (`location`), split across frames, are flagged as decoded.
  const escapedArgs = (head: string, tail: string) => [
    chatEvent({ role: "assistant" }),
    chatTool([{ index: 0, id: "call_1", type: "function", function: { name: "do_foo", arguments: "" } }]),
    chatTool([{ index: 0, function: { arguments: head } }]),
    chatTool([{ index: 0, function: { arguments: tail } }]),
    chatEvent({}, "tool_calls"),
    "data: [DONE]\n\n",
  ];
  const flagged: Record<string, Case> = {
    "route-args-value": {
      relay: "route",
      frames: escapedArgs('{"city":"\\u5317', '\\u4eac"}'),
      rows: [ROW],
      flag: "北京",
    },
    "route-args-name": {
      relay: "route",
      frames: escapedArgs('{"loc\\u0061', 'tion":"Paris"}'),
      rows: [ROW],
      flag: "location",
    },
    // A client keeps the last of a duplicated key; each value is read.
    "route-args-dup": {
      relay: "route",
      frames: [
        chatEvent({ role: "assistant" }),
        chatTool([{ index: 0, id: "call_1", type: "function", function: { name: "do_foo", arguments: "" } }]),
        chatTool([{ index: 0, function: { arguments: "MARK" } }]).replace(
          '"arguments":"MARK"',
          `"arguments":${JSON.stringify('{"q":"clean"}')},"arguments":${JSON.stringify('{"q":"BLOCKME"}')}`,
        ),
        chatEvent({}, "tool_calls"),
        "data: [DONE]\n\n",
      ],
      rows: [ROW],
      flag: "BLOCKME",
    },
  };
  Object.assign(cases, flagged);
  // A Responses call's `.done` repeats the arguments its deltas carried:
  // they count once against the cap, which they fit once but not twice.
  const LONG_ARGS = JSON.stringify({ q: "v".repeat(300) });
  cases["route-resp-done"] = {
    relay: "route-resp",
    frames: [
      resp[0]!,
      rev("response.output_item.added", { output_index: 0, item: { id: "fc_1", type: "function_call", call_id: "call_1", name: "do_foo", arguments: "" } }),
      rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 0, delta: LONG_ARGS.slice(0, 100) }),
      rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 0, delta: LONG_ARGS.slice(100) }),
      rev("response.function_call_arguments.done", { item_id: "fc_1", output_index: 0, name: "do_foo", arguments: LONG_ARGS }),
      rev("response.output_item.added", { output_index: 1, item: { id: "fc_2", type: "function_call", call_id: "call_2", name: "bar_x", arguments: "" } }),
      resp.at(-1)!,
    ],
    rows: [(u: string) => azure(u, 1_000, { max_buffer_bytes: 500 })],
  };
  // Arguments count once only where they repeat the same call's exactly.
  const call = (index: number, args: string) => [
    chatTool([{ index, id: `call_${index}`, type: "function", function: { name: index ? "bar_x" : "do_foo", arguments: "" } }]),
    chatTool([{ index, function: { arguments: args } }]),
  ];
  const dupArgs = (first: string, last: string) =>
    chatTool([{ index: 0, function: { arguments: "MARK" } }]).replace('"arguments":"MARK"', `"arguments":${JSON.stringify(first)},"arguments":${JSON.stringify(last)}`);
  const PREFIX = `{"q":"${"v".repeat(294)}`;
  const capped: Record<string, Case> = {
    // A window releases the first call before the second arrives: only
    // the arguments kept for the windows reach the cap.
    "route-args-twins": {
      relay: "route",
      frames: [
        chatEvent({ role: "assistant" }),
        ...call(0, LONG_ARGS),
        chatEvent({ content: "t".repeat(120) }),
        ...call(1, LONG_ARGS),
        chatEvent({}, "tool_calls"),
        "data: [DONE]\n\n",
      ],
      rows: [(u: string) => azure(u, 100, { max_buffer_bytes: 500, on_buffer_exceeded: "fail_closed" })],
    },
    // A duplicated key's two values agree, then diverge: both count whole.
    "route-args-diverge": {
      relay: "route",
      frames: [
        chatEvent({ role: "assistant" }),
        chatTool([{ index: 0, id: "call_0", type: "function", function: { name: "do_foo", arguments: "" } }]),
        dupArgs(PREFIX, PREFIX),
        dupArgs(`${"a".repeat(88)}"}`, `${"b".repeat(88)}"}`),
        chatEvent({}, "tool_calls"),
        "data: [DONE]\n\n",
      ],
      rows: [(u: string) => azure(u, 1_000, { max_buffer_bytes: 500, on_buffer_exceeded: "fail_closed" })],
    },
    // A window releases the call, then text is held: the arguments kept
    // for the windows and the held text count together, past the cap
    // though neither is alone.
    "route-args-held-text": {
      relay: "route",
      frames: [
        chatEvent({ role: "assistant" }),
        ...call(0, LONG_ARGS),
        chatEvent({ content: "t".repeat(100) }),
        chatEvent({ content: "u".repeat(250) }),
        chatEvent({}, "tool_calls"),
        "data: [DONE]\n\n",
      ],
      rows: [(u: string) => azure(u, 100, { max_buffer_bytes: 500, on_buffer_exceeded: "fail_closed" })],
    },
  };
  Object.assign(cases, capped);
  let env: Awaited<ReturnType<typeof seedCases>>;

  beforeAll(async () => {
    env = await seedCases(cases);
  }, 120_000);

  afterAll(async () => {
    await env?.app.exit();
    await Promise.all(env?.upstreams.map((u) => u.close()) ?? []);
    await Promise.all(env?.services.map((s) => s.close()) ?? []);
  });

  test.for(Object.keys(flagged))("%s: refused before the arguments go out", async (alias, ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, alias, RELAYS.route!);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    RELAYS.route!.refusal(sse.events());
    expect(sse.raw).not.toMatch(/u5317|u0061|Paris|BLOCKME/);
  });

  test.for(Object.keys(capped))("%s: past max_buffer_bytes, refused", async (alias, ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, alias, RELAYS.route!);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).toContain("output_buffer_exceeded");
    // Refused, not completed: no call reaches its finish.
    expect(sse.events().some((e) => at(e, "choices", "0", "finish_reason") === "tool_calls"), sse.raw).toBe(false);
  });

  test.for(Object.keys(cases).filter((c) => !(c in flagged) && !(c in capped)))("%s", async (alias, ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, alias, RELAYS[cases[alias]!.relay]!);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    // The stream ran to its end and the caller received both calls.
    expect(sse.done, sse.raw).toBe(true);
    expect(sse.raw).toContain("do_foo");
    expect(sse.raw).toContain("bar_x");
    expect(sse.raw).not.toMatch(/content_filter|"type":"error"/);
    const scanned = env.calls[alias]![0]!;
    if (alias === "route-resp-done") {
      expect(scanned.some((t) => t.includes("v".repeat(300))), JSON.stringify(scanned)).toBe(true);
      return;
    }
    // A passthrough route scans each source carrier on its own.
    if (alias === "route-tools") expect(scanned, JSON.stringify(scanned)).toEqual(expect.arrayContaining(["do_foo", "bar_x", "q\nSPLITVALUE"]));
    else expect(scanned.some((t) => t.includes("do_foo") && t.includes("bar_x")), JSON.stringify(scanned)).toBe(true);
    for (const t of scanned) {
      expect(t, "a name read with its arguments").not.toMatch(/do_foo\{|bar_x\{/);
      expect(t, "a call read with the next one").not.toMatch(/\}bar_x/);
    }
    if (alias !== "gemini-tools") {
      expect(scanned.some((t) => t.includes("SPLITVALUE")), JSON.stringify(scanned)).toBe(true);
    }
  });
});

describe("window mode reads a streamed call only once its arguments are whole", () => {
  // Text arrives between two pieces of a call's arguments, so a window is
  // due while the call is still streaming. A scan then reads none of it:
  // no key, quote or brace of the partial document, and the events carrying
  // it wait until a scan has read the arguments whole.
  const HEAD = '{"q":"SPLIT';
  const TAIL = 'VALUE"}';
  const T1 = "t".repeat(40);
  const T2 = "u".repeat(40);
  const T3 = "w".repeat(40);
  const chatTool = (calls: Record<string, unknown>[]) => chatEvent({ tool_calls: calls });
  const chatFramesMid = [
    chatEvent({ role: "assistant" }),
    chatEvent({ content: T1 }),
    chatTool([{ index: 0, id: "call_1", type: "function", function: { name: "do_foo", arguments: "" } }]),
    chatTool([{ index: 0, function: { arguments: HEAD } }]),
    chatEvent({ content: T2 }),
    chatTool([{ index: 0, function: { arguments: TAIL } }]),
    chatEvent({ content: T3 }),
    chatEvent({}, "tool_calls"),
    "data: [DONE]\n\n",
  ];
  const nat = RELAYS["msg-nat"]!.frames([]);
  const msgNatMid = [
    nat[0]!,
    anth("content_block_start", { index: 0, content_block: { type: "text", text: "" } }),
    anth("content_block_delta", { index: 0, delta: { type: "text_delta", text: T1 } }),
    anth("content_block_start", { index: 1, content_block: { type: "tool_use", id: "toolu_1", name: "do_foo", input: {} } }),
    anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: HEAD } }),
    anth("content_block_delta", { index: 0, delta: { type: "text_delta", text: T2 } }),
    anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: TAIL } }),
    anth("content_block_delta", { index: 0, delta: { type: "text_delta", text: T3 } }),
    anth("content_block_stop", { index: 1 }),
    anth("content_block_stop", { index: 0 }),
    ...nat.slice(-2),
  ];
  const resp = RELAYS["resp-nat"]!.frames([]);
  const rev = (type: string, body: Record<string, unknown>) => `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;
  const text = (delta: string) => rev("response.output_text.delta", { item_id: "msg_1", output_index: 0, content_index: 0, delta });
  const respNatMid = [
    resp[0]!,
    rev("response.output_item.added", { output_index: 0, item: { id: "msg_1", type: "message", role: "assistant", status: "in_progress", content: [] } }),
    rev("response.content_part.added", { item_id: "msg_1", output_index: 0, content_index: 0, part: { type: "output_text", text: "", annotations: [] } }),
    text(T1),
    rev("response.output_item.added", { output_index: 1, item: { id: "fc_1", type: "function_call", call_id: "call_1", name: "do_foo", arguments: "" } }),
    rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 1, delta: HEAD }),
    text(T2),
    rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 1, delta: TAIL }),
    text(T3),
    resp.at(-1)!,
  ];
  const ROW = (u: string) => azure(u, 20);
  const FRAMES: Record<string, string[]> = {
    chat: chatFramesMid,
    "msg-tr": chatFramesMid,
    "resp-br": chatFramesMid,
    "msg-nat": msgNatMid,
    "resp-nat": respNatMid,
    route: chatFramesMid,
  };
  const relays = Object.keys(FRAMES);
  const cases: Record<string, Case> = {};
  for (const r of relays) {
    cases[`mid-${r}`] = { relay: r, frames: FRAMES[r]!, rows: [ROW] };
    // Flagged only whole: a scan that read the first piece alone would let
    // it out.
    cases[`mid-${r}-flag`] = { relay: r, frames: FRAMES[r]!, rows: [ROW], flag: "SPLITVALUE" };
  }
  let env: Awaited<ReturnType<typeof seedCases>>;

  beforeAll(async () => {
    env = await seedCases(cases);
  }, 120_000);

  afterAll(async () => {
    await env?.app.exit();
    await Promise.all(env?.upstreams.map((u) => u.close()) ?? []);
    await Promise.all(env?.services.map((s) => s.close()) ?? []);
  });

  test.for(relays)("%s: no window reads a partial argument document", async (r, ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, `mid-${r}`, RELAYS[r]!);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).toContain("do_foo");
    expect(sse.raw).not.toMatch(/content_filter|"type":"error"/);
    // The call goes out whole, and the stream runs to its end.
    expect(sse.raw).toContain("SPLIT");
    expect(sse.raw).toContain("VALUE");
    expect(sse.raw).toContain(T3);
    expect(sse.raw).toMatch(/\[DONE\]|message_stop|response\.completed/);
    const scanned = env.calls[`mid-${r}`]![0]!;
    // More than one scan: a window ran while the call was streaming.
    expect(scanned.length, JSON.stringify(scanned)).toBeGreaterThan(1);
    expect(scanned.some((t) => t.includes("SPLITVALUE")), JSON.stringify(scanned)).toBe(true);
    for (const t of scanned) expect(t, "JSON syntax of the arguments").not.toMatch(/[{}"]/);
  });

  test.for(relays)("%s: a value flagged only whole is refused before any of it goes out", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `mid-${r}-flag`, relay);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    relay.refusal(sse.events());
    expect(sse.raw).not.toContain("SPLIT");
  });
});

describe("window mode reads each diarized segment its deltas did not carry apart", () => {
  // Diarized segments repeat the deltas tagged with their id. Two whose
  // deltas carried other text are texts of their own: read on lines of
  // their own, never as one run. Segments streamed with no deltas are the
  // transcript, read as one text like deltas.
  const ev = (body: Record<string, unknown>) => `data: ${JSON.stringify(body)}\n\n`;
  const usage = { type: "tokens", input_tokens: 5, output_tokens: 5, total_tokens: 10 };
  const segment = (id: string, text: string) => ev({ type: "transcript.text.segment", id, speaker: id === "s0" ? "A" : "B", start: 0, end: 1, text });
  const unmatched = [
    ev({ type: "transcript.text.delta", delta: "one ", segment_id: "s0" }),
    segment("s0", "ALPHA"),
    ev({ type: "transcript.text.delta", delta: "two", segment_id: "s1" }),
    segment("s1", "BETA"),
    ev({ type: "transcript.text.done", text: "one two", usage }),
  ];
  const alone = [segment("s0", "GAMMA"), segment("s1", "DELTA"), ev({ type: "transcript.text.done", text: "GAMMADELTA", usage })];
  const ROW = (u: string) => azure(u, 1_000);
  const cases: Record<string, Case> = {
    "seg-unmatched": { relay: "audio", frames: unmatched, rows: [ROW] },
    "seg-alone": { relay: "audio", frames: alone, rows: [ROW] },
  };
  let env: Awaited<ReturnType<typeof seedCases>>;

  beforeAll(async () => {
    env = await seedCases(cases);
  }, 120_000);

  afterAll(async () => {
    await env?.app.exit();
    await Promise.all(env?.upstreams.map((u) => u.close()) ?? []);
    await Promise.all(env?.services.map((s) => s.close()) ?? []);
  });

  const scan = async (alias: string) => {
    const res = await send(env!.app, alias, RELAYS.audio!);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(RELAYS.audio!.done(sse.events()), sse.raw).toBe(true);
    return env!.calls[alias]![0]!;
  };

  test("segments the deltas did not carry are read apart", async (ctx) => {
    if (!env) return ctx.skip();
    const scanned = await scan("seg-unmatched");
    expect(scanned.some((t) => /(^|\n)ALPHA(\n|$)/.test(t)), JSON.stringify(scanned)).toBe(true);
    expect(scanned.some((t) => /(^|\n)BETA(\n|$)/.test(t)), JSON.stringify(scanned)).toBe(true);
    for (const t of scanned) expect(t).not.toContain("ALPHABETA");
  });

  test("segments streamed alone are read as one transcript", async (ctx) => {
    if (!env) return ctx.skip();
    const scanned = await scan("seg-alone");
    expect(scanned.some((t) => t.includes("GAMMADELTA")), JSON.stringify(scanned)).toBe(true);
  });
});

describe("window mode: past a fail-open cap on tool-call text, the rest still streams", () => {
  // A call's arguments outgrow the cap before they close: collecting stops,
  // and the call, cut off, never completes. What follows still goes out
  // window by window, before the upstream ends.
  // Two pieces: the first fits the cap, the second takes it past.
  const LONG = [`{"q":"${"v".repeat(300)}`, "v".repeat(300)];
  const T = "t".repeat(150);
  const chatTool = (calls: Record<string, unknown>[]) => chatEvent({ tool_calls: calls });
  const chatHead = [
    chatEvent({ role: "assistant" }),
    chatTool([{ index: 0, id: "call_1", type: "function", function: { name: "do_foo", arguments: "" } }]),
    ...LONG.map((a) => chatTool([{ index: 0, function: { arguments: a } }])),
    chatEvent({ content: T }),
  ];
  const chatTail = [chatTool([{ index: 0, function: { arguments: '"}' } }]), chatEvent({}, "tool_calls"), "data: [DONE]\n\n"];
  const nat = RELAYS["msg-nat"]!.frames([]);
  const msgHead = [
    nat[0]!,
    anth("content_block_start", { index: 0, content_block: { type: "text", text: "" } }),
    anth("content_block_start", { index: 1, content_block: { type: "tool_use", id: "toolu_1", name: "do_foo", input: {} } }),
    ...LONG.map((a) => anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: a } })),
    anth("content_block_delta", { index: 0, delta: { type: "text_delta", text: T } }),
  ];
  const msgTail = [
    anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: '"}' } }),
    anth("content_block_stop", { index: 1 }),
    anth("content_block_stop", { index: 0 }),
    ...nat.slice(-2),
  ];
  const resp = RELAYS["resp-nat"]!.frames([]);
  const rev = (type: string, body: Record<string, unknown>) => `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;
  const respHead = [
    resp[0]!,
    rev("response.output_item.added", { output_index: 0, item: { id: "msg_1", type: "message", role: "assistant", status: "in_progress", content: [] } }),
    rev("response.content_part.added", { item_id: "msg_1", output_index: 0, content_index: 0, part: { type: "output_text", text: "", annotations: [] } }),
    rev("response.output_item.added", { output_index: 1, item: { id: "fc_1", type: "function_call", call_id: "call_1", name: "do_foo", arguments: "" } }),
    ...LONG.map((a) => rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 1, delta: a })),
    rev("response.output_text.delta", { item_id: "msg_1", output_index: 0, content_index: 0, delta: T }),
  ];
  const respTail = [rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 1, delta: '"}' }), resp.at(-1)!];
  const ROW = (u: string) => azure(u, 100, { max_buffer_bytes: 500, on_buffer_exceeded: "fail_open" });
  const LATE_PIECE = "LATEPIECEMARK";
  const LATE: Record<string, string> = {
    chat: chatTool([{ index: 0, function: { arguments: LATE_PIECE } }]),
    "msg-nat": anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: LATE_PIECE } }),
    "resp-nat": rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 1, delta: LATE_PIECE }),
  };
  LATE["msg-tr"] = LATE.chat!;
  LATE["resp-br"] = LATE.chat!;
  const WIRES: Record<string, [string[], string[]]> = {
    chat: [chatHead, chatTail],
    "msg-tr": [chatHead, chatTail],
    "resp-br": [chatHead, chatTail],
    "msg-nat": [msgHead, msgTail],
    "resp-nat": [respHead, respTail],
  };
  const relays = Object.keys(WIRES);
  const cases: Record<string, Case> = {};
  for (const r of relays) {
    const [head, tail] = WIRES[r]!;
    cases[`overcap-${r}`] = { relay: r, frames: [head.join(""), ...tail], rows: [ROW], gated: true };
    // The call streams on past the cap with no text behind it.
    cases[`overcap-${r}-notext`] = { relay: r, frames: [[...head.slice(0, -1), LATE[r]!].join(""), ...tail], rows: [ROW], gated: true };
  }
  // On the native relays, a frame that is not JSON is dropped but its text
  // is scanned with the tool-call text: here it is what passes the cap.
  const UNSCANNABLE = `data: ${"x".repeat(300)}\n\n`;
  for (const [r, head, tail] of [
    ["msg-nat", msgHead, msgTail],
    ["resp-nat", respHead, respTail],
  ] as const) {
    cases[`overcap-${r}-unscannable`] = {
      relay: r,
      frames: [[...head.slice(0, -2), UNSCANNABLE].join(""), ...tail],
      rows: [ROW],
      gated: true,
    };
  }
  let env: Awaited<ReturnType<typeof seedCases>>;

  beforeAll(async () => {
    env = await seedCases(cases);
  }, 120_000);

  afterAll(async () => {
    if (!env) return;
    for (const g of Object.values(env.gates)) g.open();
    await env.app.exit();
    await Promise.all(env.upstreams.map((u) => u.close()));
    await Promise.all(env.services.map((s) => s.close()));
  });

  test.for(relays)("%s: with no text after it, the call goes out before the upstream ends", async (r, ctx) => {
    if (!env) return ctx.skip();
    const alias = `overcap-${r}-notext`;
    const res = await send(env.app, alias, RELAYS[r]!);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    const early = await sse.until((s) => deliveredArguments(s.events()) === [...LONG, LATE_PIECE].join(""), 5_000);
    env.gates[alias]!.open();
    expect(early, `before the upstream ended: ${sse.raw}`).toBe(true);
    await sse.rest();
  });

  test.for(["msg-nat", "resp-nat"])("%s: a cut by a frame that is not JSON lets the call out before the upstream ends", async (r, ctx) => {
    if (!env) return ctx.skip();
    const alias = `overcap-${r}-unscannable`;
    const res = await send(env.app, alias, RELAYS[r]!);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    const early = await sse.until((s) => deliveredArguments(s.events()) === LONG[0], 5_000);
    env.gates[alias]!.open();
    expect(early, `before the upstream ended: ${sse.raw}`).toBe(true);
    await sse.rest();
  });

  test.for(relays)("%s: the text after the call goes out before the upstream ends", async (r, ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, `overcap-${r}`, RELAYS[r]!);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    // A converted Messages stream writes the text once the call's block has
    // ended, which only the upstream's finish tells.
    const due = (s: Reader) => (r === "msg-tr" ? deliveredArguments(s.events()) === LONG.join("") : s.raw.includes(T));
    const early = await sse.until(due, 5_000);
    env.gates[`overcap-${r}`]!.open();
    expect(early, `before the upstream ended: ${sse.raw}`).toBe(true);
    await sse.rest();
    expect(sse.raw).toContain(T);
    expect(deliveredArguments(sse.events())).toBe([...LONG, '"}'].join(""));
  });
});

describe("window mode: what a call whose arguments never parse holds back counts against the cap", () => {
  // A call's arguments arrive twice under one call (two snapshots run
  // together), so they never parse while the response streams: everything
  // after the call stays held. Past max_buffer_bytes, a blocking-only window
  // refuses (fail_closed), or (fail_open) takes the call as read, lets its
  // arguments out unscanned on the record, and goes on scanning the text by
  // window.
  const BAD = ['{"q":"x"}', '{"q":"x"}'];
  const T = Array.from({ length: 6 }, (_, i) => `${"abcdefghij".repeat(12)}${i}`);
  const chatTool = (calls: Record<string, unknown>[]) => chatEvent({ tool_calls: calls });
  const chatHead = [
    chatEvent({ role: "assistant" }),
    chatTool([{ index: 0, id: "call_1", type: "function", function: { name: "do_foo", arguments: "" } }]),
    ...BAD.map((a) => chatTool([{ index: 0, function: { arguments: a } }])),
    ...T.map((t) => chatEvent({ content: t })),
  ];
  const chatTail = [chatEvent({}, "tool_calls"), "data: [DONE]\n\n"];
  const nat = RELAYS["msg-nat"]!.frames([]);
  const msgHead = [
    nat[0]!,
    anth("content_block_start", { index: 0, content_block: { type: "text", text: "" } }),
    anth("content_block_start", { index: 1, content_block: { type: "tool_use", id: "toolu_1", name: "do_foo", input: {} } }),
    ...BAD.map((a) => anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: a } })),
    ...T.map((t) => anth("content_block_delta", { index: 0, delta: { type: "text_delta", text: t } })),
  ];
  const msgTail = [anth("content_block_stop", { index: 1 }), anth("content_block_stop", { index: 0 }), ...nat.slice(-2)];
  const resp = RELAYS["resp-nat"]!.frames([]);
  const rev = (type: string, body: Record<string, unknown>) => `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;
  const respHead = [
    resp[0]!,
    rev("response.output_item.added", { output_index: 0, item: { id: "msg_1", type: "message", role: "assistant", status: "in_progress", content: [] } }),
    rev("response.content_part.added", { item_id: "msg_1", output_index: 0, content_index: 0, part: { type: "output_text", text: "", annotations: [] } }),
    rev("response.output_item.added", { output_index: 1, item: { id: "fc_1", type: "function_call", call_id: "call_1", name: "do_foo", arguments: "" } }),
    ...BAD.map((a) => rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 1, delta: a })),
    ...T.map((delta) => rev("response.output_text.delta", { item_id: "msg_1", output_index: 0, content_index: 0, delta })),
  ];
  const respTail = [resp.at(-1)!];
  const row = (onExceeded: string) => (u: string) => azure(u, 100, { max_buffer_bytes: 500, on_buffer_exceeded: onExceeded });
  const WIRES: Record<string, [string[], string[]]> = {
    chat: [chatHead, chatTail],
    "msg-tr": [chatHead, chatTail],
    "resp-br": [chatHead, chatTail],
    "msg-nat": [msgHead, msgTail],
    "resp-nat": [respHead, respTail],
  };
  const FLAG = "BADARGSFLAGGED";
  const TEXT: Record<string, (t: string) => string> = {
    chat: (t) => chatEvent({ content: t }),
    "msg-tr": (t) => chatEvent({ content: t }),
    "resp-br": (t) => chatEvent({ content: t }),
    "msg-nat": (t) => anth("content_block_delta", { index: 0, delta: { type: "text_delta", text: t } }),
    "resp-nat": (t) => rev("response.output_text.delta", { item_id: "msg_1", output_index: 0, content_index: 0, delta: t }),
  };
  // A call already whole but not yet scanned (no window was due) when a
  // second call's first piece trips the cap: it is scanned before the cut
  // releases anything.
  const WHOLE = `{"q":"${FLAG} ${"p".repeat(420)}"}`;
  const OPENING = '{"q":';
  const SHORT = "s".repeat(70);
  const WHOLE_FIRST: Record<string, string[]> = {
    chat: [
      chatEvent({ role: "assistant" }),
      chatTool([{ index: 0, id: "call_0", type: "function", function: { name: "do_foo", arguments: WHOLE } }]),
      chatEvent({ content: SHORT }),
      chatTool([{ index: 1, id: "call_1", type: "function", function: { name: "do_bar", arguments: OPENING } }]),
      ...chatTail,
    ],
    "msg-nat": [
      nat[0]!,
      anth("content_block_start", { index: 0, content_block: { type: "text", text: "" } }),
      anth("content_block_start", { index: 1, content_block: { type: "tool_use", id: "toolu_0", name: "do_foo", input: {} } }),
      anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: WHOLE } }),
      anth("content_block_stop", { index: 1 }),
      anth("content_block_delta", { index: 0, delta: { type: "text_delta", text: SHORT } }),
      anth("content_block_start", { index: 2, content_block: { type: "tool_use", id: "toolu_1", name: "do_bar", input: {} } }),
      anth("content_block_delta", { index: 2, delta: { type: "input_json_delta", partial_json: OPENING } }),
      anth("content_block_stop", { index: 2 }),
      anth("content_block_stop", { index: 0 }),
      ...nat.slice(-2),
    ],
    "resp-nat": [
      resp[0]!,
      rev("response.output_item.added", { output_index: 0, item: { id: "msg_1", type: "message", role: "assistant", status: "in_progress", content: [] } }),
      rev("response.content_part.added", { item_id: "msg_1", output_index: 0, content_index: 0, part: { type: "output_text", text: "", annotations: [] } }),
      rev("response.output_item.added", { output_index: 1, item: { id: "fc_0", type: "function_call", call_id: "call_0", name: "do_foo", arguments: "" } }),
      rev("response.function_call_arguments.delta", { item_id: "fc_0", output_index: 1, delta: WHOLE }),
      rev("response.output_text.delta", { item_id: "msg_1", output_index: 0, content_index: 0, delta: SHORT }),
      rev("response.output_item.added", { output_index: 2, item: { id: "fc_1", type: "function_call", call_id: "call_1", name: "do_bar", arguments: "" } }),
      rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 2, delta: OPENING }),
      ...respTail,
    ],
  };
  WHOLE_FIRST["msg-tr"] = WHOLE_FIRST.chat!;
  WHOLE_FIRST["resp-br"] = WHOLE_FIRST.chat!;
  const LATE_ARGS = Array.from({ length: 4 }, (_, i) => `"late${i}":"LATEARGSMARK${i}",`);
  const LATE: Record<string, string[]> = {
    chat: LATE_ARGS.map((a) => chatTool([{ index: 0, function: { arguments: a } }])),
    "msg-nat": LATE_ARGS.map((a) => anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: a } })),
    "resp-nat": LATE_ARGS.map((delta) => rev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 1, delta })),
  };
  LATE["msg-tr"] = LATE.chat!;
  LATE["resp-br"] = LATE.chat!;
  const relays = Object.keys(WIRES);
  const cases: Record<string, Case> = {};
  for (const r of relays) {
    const [head, tail] = WIRES[r]!;
    cases[`badargs-${r}-whole`] = { relay: r, frames: WHOLE_FIRST[r]!, rows: [row("fail_open")], flag: FLAG };
    cases[`badargs-${r}-closed`] = { relay: r, frames: [...head, ...tail], rows: [row("fail_closed")] };
    // After the cut, the call streams on with no text behind it.
    cases[`badargs-${r}-open`] = { relay: r, frames: [[...head, ...LATE[r]!].join(""), ...tail], rows: [row("fail_open")], gated: true };
    cases[`badargs-${r}-flag`] = {
      relay: r,
      frames: [...head, TEXT[r]!(`${"w".repeat(100)} then ${FLAG} in text after the cut. `), ...tail],
      rows: [row("fail_open")],
      flag: FLAG,
    };
  }
  let env: Awaited<ReturnType<typeof seedCases>>;
  let sls: MockSls | undefined;
  const LOGSTORE = "window-badargs";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    env = await seedCases(cases, {
      env: { SLS_CRED_BADARGS_AK_ID: "mock-akid", SLS_CRED_BADARGS_AK_SECRET: "mock-secret" },
      onSeed: async (seed) => {
        await seed.createObservabilityExporter({
          name: "window-badargs",
          enabled: true,
          kind: "aliyun_sls",
          endpoint: sls!.url,
          project: "aisix-e2e-obs",
          logstore: LOGSTORE,
          credential_ref: "badargs",
        });
      },
    });
  }, 120_000);

  afterAll(async () => {
    for (const g of Object.values(env?.gates ?? {})) g.open();
    await env?.app.exit();
    await Promise.all(env?.upstreams.map((u) => u.close()) ?? []);
    await Promise.all(env?.services.map((s) => s.close()) ?? []);
    await sls?.close();
  });

  test.for(relays)("%s: fail_closed refuses past the cap", async (r, ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, `badargs-${r}-closed`, RELAYS[r]!);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).toContain("output_buffer_exceeded");
    expect(sse.raw).not.toContain(T.at(-1)!);
  });

  test.concurrent.for(relays)("%s: fail_open lets the call out unscanned, on the record, and the text by window", async (r, ctx) => {
    if (!env || !sls) return ctx.skip();
    const alias = `badargs-${r}-open`;
    const res = await send(env.app, alias, RELAYS[r]!);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    // What windows scanned goes out before the upstream ends.
    // So does the rest of the call, though no text follows it. A converted
    // Messages stream writes the text once the call's block has ended.
    const ahead = r === "msg-tr" ? [] : T.slice(0, 4);
    const early = await sse.until(
      (s) => ahead.every((t) => s.raw.includes(t)) && s.raw.includes("LATEARGSMARK3"),
      5_000,
    );
    env.gates[alias]!.open();
    expect(early, `before the upstream ended: ${sse.raw}`).toBe(true);
    await sse.rest();
    expect(sse.raw).not.toMatch(/content_filter|"type":"error"/);
    for (const t of T) expect(sse.raw).toContain(t);
    expect(deliveredArguments(sse.events())).toBe([...BAD, ...LATE_ARGS].join(""));
    const scanned = env.calls[alias]![0]!.join("\n");
    for (const t of T) expect(scanned).toContain(t);
    const log = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === alias, alias);
    expect(log.get("guardrail_bypassed_reason")).toBe("output_buffer_exceeded");
    expect(log.get("guardrail_blocked") ?? "false").toBe("false");
  });

  test.for(relays)("%s: fail_open scans a call already whole before the cut releases it", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `badargs-${r}-whole`, relay);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).not.toContain(FLAG);
    relay.refusal(sse.events());
  });

  test.for(relays)("%s: fail_open still refuses flagged text after the cap", async (r, ctx) => {
    if (!env) return ctx.skip();
    const relay = RELAYS[r]!;
    const res = await send(env.app, `badargs-${r}-flag`, relay);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).not.toContain(FLAG);
    relay.refusal(sse.events());
  });
});

describe("window mode: only the held pieces of a still-streaming call are left to the tool-call text cap", () => {
  // `valid`: a 400-byte call streams with 150 bytes of text after its first
  // piece. Held text plus held arguments pass the 500-byte cap, but the
  // arguments are within the tool-call text cap and the text alone is not
  // over it: nothing is refused.
  // `reopened`: a 400-byte call parses whole and a window releases it, then
  // one more byte makes its arguments unparseable again, and 660 bytes of
  // text are held behind it. Only that byte is still held, so the text alone
  // passes the cap and the response is refused.
  const PIECES = ['{"q":"', "a".repeat(200), "b".repeat(188), '"}'];
  const WHOLE = `{"q":"${"c".repeat(392)}"}`;
  const TEXT = "t".repeat(150);
  const A = "u".repeat(120);
  const BEHIND = Array.from({ length: 6 }, (_, i) => `${"v".repeat(109)}${i}`);
  const chatArgs = (a: string) => chatEvent({ tool_calls: [{ index: 0, function: { arguments: a } }] });
  const chatOpen = chatEvent({ tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "do_foo", arguments: "" } }] });
  const chatEnd = [chatEvent({}, "tool_calls"), "data: [DONE]\n\n"];
  const nat = RELAYS["msg-nat"]!.frames([]);
  const anthArgs = (a: string) => anth("content_block_delta", { index: 1, delta: { type: "input_json_delta", partial_json: a } });
  const anthText = (t: string) => anth("content_block_delta", { index: 0, delta: { type: "text_delta", text: t } });
  const anthOpen = [
    nat[0]!,
    anth("content_block_start", { index: 0, content_block: { type: "text", text: "" } }),
    anth("content_block_start", { index: 1, content_block: { type: "tool_use", id: "toolu_1", name: "do_foo", input: {} } }),
  ];
  const anthEnd = [anth("content_block_stop", { index: 1 }), anth("content_block_stop", { index: 0 }), ...nat.slice(-2)];
  const WIRES: Record<string, { valid: string[]; reopened: string[] }> = {
    chat: {
      valid: [chatEvent({ role: "assistant" }), chatOpen, chatArgs(PIECES[0]!), chatEvent({ content: TEXT }), ...PIECES.slice(1).map(chatArgs), ...chatEnd],
      reopened: [chatEvent({ role: "assistant" }), chatOpen, chatArgs(WHOLE), chatEvent({ content: A }), chatArgs("x"), ...BEHIND.map((t) => chatEvent({ content: t })), ...chatEnd],
    },
    "msg-nat": {
      valid: [...anthOpen, anthArgs(PIECES[0]!), anthText(TEXT), ...PIECES.slice(1).map(anthArgs), ...anthEnd],
      reopened: [...anthOpen, anthArgs(WHOLE), anthText(A), anthArgs("x"), ...BEHIND.map(anthText), ...anthEnd],
    },
  };
  const row = (u: string) => azure(u, 100, { max_buffer_bytes: 500, on_buffer_exceeded: "fail_closed" });
  const relays = Object.keys(WIRES);
  const cases: Record<string, Case> = {};
  for (const r of relays) {
    cases[`heldargs-${r}-valid`] = { relay: r, frames: WIRES[r]!.valid, rows: [row] };
    cases[`heldargs-${r}-reopened`] = { relay: r, frames: WIRES[r]!.reopened, rows: [row] };
  }
  let env: Awaited<ReturnType<typeof seedCases>>;

  beforeAll(async () => {
    env = await seedCases(cases);
  }, 120_000);

  afterAll(async () => {
    if (!env) return;
    await env.app.exit();
    await Promise.all(env.upstreams.map((u) => u.close()));
    await Promise.all(env.services.map((s) => s.close()));
  });

  test.for(relays)("%s: held text and held arguments of a valid call are not summed", async (r, ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, `heldargs-${r}-valid`, RELAYS[r]!);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).not.toContain("output_buffer_exceeded");
    expect(sse.raw).toContain(TEXT);
    expect(deliveredArguments(sse.events())).toBe(PIECES.join(""));
  });

  test.for(relays)("%s: arguments already released are not left out of the cap", async (r, ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, `heldargs-${r}-reopened`, RELAYS[r]!);
    const sse = new Reader(res.body!.getReader());
    await sse.rest();
    expect(sse.raw).toContain("output_buffer_exceeded");
    expect(sse.raw).not.toContain(BEHIND.at(-1)!);
  });
});

describe("window mode: a long call streamed in small deltas is not refused below the tool-call text cap", () => {
  // An agent writing a whole file through a call: 50 KB of arguments in
  // two-character deltas, each inside the provider's full chunk framing.
  // On the passthrough route the frames held for the call run past the
  // raw-byte guard (128 times the cap); the typed relays measure a smaller
  // framing and show the whole call still arrives. The
  // call's own frames are bounded by the tool-call text cap, not by the
  // raw-byte guard.
  const BODY = "abcdefghij".repeat(5_000);
  const ARGS = `{"content":"${BODY}"}`;
  const deltas = (s: string) => Array.from({ length: Math.ceil(s.length / 2) }, (_, i) => s.slice(i * 2, i * 2 + 2));
  const created = 1_766_400_000;
  const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
    `data: ${JSON.stringify({
      id: "chatcmpl-CQ7kz2Yd1Gv0mT3pXr8aLb5nWfEh",
      object: "chat.completion.chunk",
      created,
      model: "gpt-4.1-2025-04-14",
      service_tier: "default",
      system_fingerprint: "fp_b3f1157249",
      choices: [{ index: 0, delta, logprobs: null, finish_reason: finish }],
      obfuscation: "Xy3kQ9",
    })}\n\n`;
  const chatWire = [
    chatChunk({ role: "assistant", content: null, refusal: null }),
    chatChunk({ tool_calls: [{ index: 0, id: "call_Z0aBcD1eFgH2iJkL3mNoP4qR", type: "function", function: { name: "write_file", arguments: "" } }] }),
    ...deltas(ARGS).map((a) => chatChunk({ tool_calls: [{ index: 0, function: { arguments: a } }] })),
    chatChunk({}, "tool_calls"),
    "data: [DONE]\n\n",
  ];
  let seq = 0;
  const rev = (type: string, body: Record<string, unknown>) =>
    `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: seq++, ...body })}\n\n`;
  const ITEM = "fc_68a1b2c3d4e5f60718293a4b5c6d7e8f0123456789abcdef";
  const resp = RELAYS["resp-nat"]!.frames([]);
  const respWire = [
    resp[0]!,
    rev("response.output_item.added", { output_index: 0, item: { id: ITEM, type: "function_call", status: "in_progress", call_id: "call_Z0aBcD1eFgH2iJkL3mNoP4qR", name: "write_file", arguments: "" } }),
    ...deltas(ARGS).map((delta) => rev("response.function_call_arguments.delta", { item_id: ITEM, output_index: 0, delta, obfuscation: "Q3xZ1kLm9pR2t" })),
    rev("response.function_call_arguments.done", { item_id: ITEM, output_index: 0, arguments: ARGS }),
    resp.at(-1)!,
  ];
  const row = (u: string) => azure(u, 100, { max_buffer_bytes: 55_000, on_buffer_exceeded: "fail_closed" });
  const WIRES: Record<string, string[]> = { chat: chatWire, route: chatWire, "resp-nat": respWire };
  const relays = Object.keys(WIRES);
  const cases: Record<string, Case> = {};
  for (const r of relays) cases[`longcall-${r}`] = { relay: r, frames: WIRES[r]!, rows: [row] };
  let env: Awaited<ReturnType<typeof seedCases>>;

  beforeAll(async () => {
    env = await seedCases(cases);
  }, 120_000);

  afterAll(async () => {
    if (!env) return;
    await env.app.exit();
    await Promise.all(env.upstreams.map((u) => u.close()));
    await Promise.all(env.services.map((s) => s.close()));
  });

  test.for(relays)("%s: the whole call goes out", { timeout: 60_000 }, async (r, ctx) => {
    if (!env) return ctx.skip();
    const res = await send(env.app, `longcall-${r}`, RELAYS[r]!);
    expect(res.status).toBe(200);
    const sse = new Reader(res.body!.getReader());
    await sse.until(() => false, 55_000);
    expect(sse.raw).not.toContain("output_buffer_exceeded");
    const got = deliveredArguments(sse.events());
    expect(got.length).toBe(ARGS.length);
    expect(got === ARGS).toBe(true);
    expect(sse.raw).toMatch(/\[DONE\]|response\.completed/);
  });
});
