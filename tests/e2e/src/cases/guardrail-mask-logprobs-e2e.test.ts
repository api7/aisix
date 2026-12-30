import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a value an output guardrail masks does not come back to the caller
// through the token log probabilities that describe it. A choice, part,
// chunk or frame whose text the guardrail rewrote loses its log
// probabilities (`null` where the wire's field is nullable, `[]` where it is
// an array); one it left alone keeps them. Each surface is driven twice: on
// a model with a masking `pii` row, and on the same upstream answer with no
// guardrail, where the value is in the log probabilities. The fields some
// upstreams repeat a choice's text in, `raw_output` and `token_ids`, follow
// the text the same way, and a streamed choice's `message` is left out.

const CALLER = "sk-mask-logprobs-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const EMAIL = "jane.doe@example.com";
const FILLER = "The quarterly report covers revenue, staffing and the plan for the next year. ";
const TEXT = `${FILLER}Mail ${EMAIL} now. ${FILLER}${FILLER}${FILLER}`;
const CLEAN = "Nothing to hide here.";
const MASKED_TOKEN = 471147;
// The text in pieces, one of them the whole address, each with its token.
const PIECES = [FILLER, "Mail ", EMAIL, " now. ", FILLER, FILLER, FILLER];

const chatToken = (token: string) => ({ token, logprob: -0.1, bytes: [...Buffer.from(token)], top_logprobs: [] });
const respToken = chatToken;
const audioToken = (token: string) => ({ token, logprob: -0.1, bytes: [...Buffer.from(token)] });

type Ev = Record<string, unknown>;
const sseEvents = (raw: string): Ev[] =>
  raw
    .split("\n\n")
    .map((f) => f.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trimStart()).join("\n"))
    .filter((d) => d && d !== "[DONE]")
    .flatMap((d) => {
      try {
        return [JSON.parse(d) as Ev];
      } catch {
        return [];
      }
    });
const at = (v: unknown, ...path: (string | number)[]) =>
  path.reduce<unknown>((o, k) => (o && typeof o === "object" ? (o as Record<string, unknown>)[k] : undefined), v);

// --- upstream answers -------------------------------------------------------

const chatBody = {
  id: "chatcmpl-lp",
  object: "chat.completion",
  model: "gpt-4o-mini",
  choices: [
    { index: 0, message: { role: "assistant", content: TEXT }, finish_reason: "stop", logprobs: { content: PIECES.map(chatToken), refusal: null }, raw_output: TEXT, token_ids: [MASKED_TOKEN] },
    { index: 1, message: { role: "assistant", content: CLEAN }, finish_reason: "stop", logprobs: { content: [chatToken(CLEAN)], refusal: null }, raw_output: CLEAN, token_ids: [7] },
  ],
  usage: { prompt_tokens: 5, completion_tokens: 40, total_tokens: 45 },
};
// The text the upstream made the answer out of says more than the answer.
const chatRawBody = {
  ...chatBody,
  choices: [{ index: 0, message: { role: "assistant", content: CLEAN }, finish_reason: "stop", raw_output: TEXT, token_ids: [MASKED_TOKEN] }, chatBody.choices[0]],
};
const chatChunk = (delta: Ev, logprobs: unknown, finish: string | null = null, extra: Ev = {}) =>
  `data: ${JSON.stringify({ id: "chatcmpl-lp", object: "chat.completion.chunk", model: "gpt-4o-mini", choices: [{ index: 0, delta, finish_reason: finish, logprobs, ...extra }] })}\n\n`;
// The address shares its chunk with text the first window releases only in
// part, so the rest of that chunk is held with the chunk's log probabilities.
const CHAT_PIECES = [FILLER, "Mail ", `${EMAIL} now. ${FILLER}${FILLER}`, ...Array<string>(12).fill(FILLER)];
const chatFrames = [
  chatChunk({ role: "assistant" }, null),
  // Each chunk's `message` repeats the answer so far.
  ...CHAT_PIECES.map((p, i) => chatChunk({ content: p }, { content: [chatToken(p)], refusal: null }, null, {
    message: { role: "assistant", content: CHAT_PIECES.slice(0, i + 1).join("") },
    ...(p.includes(EMAIL) ? { token_ids: [MASKED_TOKEN] } : {}),
  })),
  chatChunk({}, null, "stop"),
  "data: [DONE]\n\n",
];

// A tool call whose arguments carry the address, with its tokens in the
// choice's log probabilities.
const CALL_PIECES = ['{"to":"', EMAIL, '"}'];
const toolCall = (args: string) => ({ index: 0, id: "call_lp", type: "function", function: { name: "send_mail", arguments: args } });
const toolBody = {
  ...chatBody,
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: null, tool_calls: [{ ...toolCall(CALL_PIECES.join("")), index: undefined }] },
      finish_reason: "tool_calls",
      logprobs: { content: CALL_PIECES.map(chatToken), refusal: null },
    },
    chatBody.choices[1],
  ],
};
const toolFrames = [
  chatChunk({ role: "assistant" }, null),
  ...CALL_PIECES.map((p) => chatChunk({ tool_calls: [toolCall(p)] }, { content: [chatToken(p)], refusal: null })),
  chatChunk({}, null, "tool_calls"),
  "data: [DONE]\n\n",
];

const completionsBody = {
  id: "cmpl-lp",
  object: "text_completion",
  model: "gpt-3.5-turbo-instruct",
  choices: [
    { index: 0, text: TEXT, finish_reason: "stop", logprobs: { tokens: PIECES, token_logprobs: PIECES.map(() => -0.1), top_logprobs: PIECES.map((p) => ({ [p]: -0.1 })), text_offset: [0] }, raw_output: TEXT, token_ids: [MASKED_TOKEN] },
    { index: 1, text: CLEAN, finish_reason: "stop", logprobs: { tokens: [CLEAN], token_logprobs: [-0.1], top_logprobs: [{ [CLEAN]: -0.1 }], text_offset: [0] }, raw_output: CLEAN, token_ids: [7] },
  ],
  usage: { prompt_tokens: 5, completion_tokens: 40, total_tokens: 45 },
};

const completionsRawBody = {
  ...completionsBody,
  choices: [{ index: 0, text: CLEAN, finish_reason: "stop", raw_output: TEXT, token_ids: [MASKED_TOKEN] }, completionsBody.choices[0]],
};

const message = (text: string, tokens: string[]) => ({
  id: "msg_lp",
  type: "message",
  role: "assistant",
  status: "completed",
  content: [{ type: "output_text", text, annotations: [], logprobs: tokens.map(respToken) }],
});
const responsesBody = {
  id: "resp_lp",
  object: "response",
  created_at: 1,
  status: "completed",
  model: "gpt-4o-mini",
  output: [message(TEXT, PIECES)],
  usage: { input_tokens: 5, output_tokens: 40, total_tokens: 45 },
};
const responsesFrames = (() => {
  let seq = 0;
  const ev = (type: string, body: Ev) => `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: seq++, ...body })}\n\n`;
  const part = { type: "output_text", text: TEXT, annotations: [], logprobs: PIECES.map(respToken) };
  return [
    ev("response.created", { response: { ...responsesBody, status: "in_progress", output: [] } }),
    ev("response.output_item.added", { output_index: 0, item: { id: "msg_lp", type: "message", role: "assistant", status: "in_progress", content: [] } }),
    ev("response.content_part.added", { item_id: "msg_lp", output_index: 0, content_index: 0, part: { type: "output_text", text: "", annotations: [], logprobs: [] } }),
    ...PIECES.map((delta) => ev("response.output_text.delta", { item_id: "msg_lp", output_index: 0, content_index: 0, delta, logprobs: [respToken(delta)] })),
    ev("response.output_text.done", { item_id: "msg_lp", output_index: 0, content_index: 0, text: TEXT, logprobs: PIECES.map(respToken) }),
    ev("response.content_part.done", { item_id: "msg_lp", output_index: 0, content_index: 0, part }),
    ev("response.output_item.done", { output_index: 0, item: message(TEXT, PIECES) }),
    ev("response.completed", { response: responsesBody }),
  ];
})();

const transcriptBody = { text: TEXT, logprobs: PIECES.map(audioToken), usage: { type: "tokens", input_tokens: 5, output_tokens: 40, total_tokens: 45 } };
const transcriptFrames = [
  ...PIECES.map((delta) => `data: ${JSON.stringify({ type: "transcript.text.delta", delta, logprobs: [audioToken(delta)] })}\n\n`),
  `data: ${JSON.stringify({ type: "transcript.text.done", ...transcriptBody })}\n\n`,
];

const geminiCandidate = (text: string, tokens: string[], last: boolean) => ({
  index: 0,
  content: { role: "model", parts: [{ text }] },
  logprobsResult: { chosenCandidates: tokens.map((token) => ({ token, logProbability: -0.1 })), topCandidates: [] },
  ...(last ? { finishReason: "STOP" } : {}),
});
const geminiFrame = (text: string, tokens: string[], last: boolean) => ({
  candidates: [geminiCandidate(text, tokens, last)],
  usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 40, totalTokenCount: 45 },
  modelVersion: "gemini-upstream",
  responseId: "gemini-lp",
});
const geminiBody = geminiFrame(TEXT, PIECES, true);
const geminiFrames = PIECES.map((p, i) => `data: ${JSON.stringify(geminiFrame(p, [p], i === PIECES.length - 1))}\n\n`);

// --- surfaces -----------------------------------------------------------------

interface Surface {
  upstream: Parameters<typeof startOpenAiUpstream>[0];
  gemini?: boolean;
  modelName?: string;
  send: (app: SpawnedApp, model: string) => Promise<Response>;
  /** The log probabilities the caller received that describe the masked text. */
  masked: (raw: string) => unknown[];
  /** What a rewrite leaves in their place. */
  empty: unknown;
  /** Log probabilities the caller received for text nothing rewrote. */
  kept?: (raw: string) => unknown[];
}

const post = (app: SpawnedApp, path: string, body: unknown) =>
  fetch(`${app.proxyUrl}${path}`, {
    method: "POST",
    headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
    body: JSON.stringify(body),
  });
const transcribe = (app: SpawnedApp, model: string, stream: boolean) => {
  const form = new FormData();
  form.set("model", model);
  form.set("response_format", "json");
  form.append("include[]", "logprobs");
  if (stream) form.set("stream", "true");
  form.set("file", new Blob([new Uint8Array([0x49, 0x44, 0x33])], { type: "audio/mpeg" }), "a.mp3");
  return fetch(`${app.proxyUrl}/v1/audio/transcriptions`, { method: "POST", headers: { authorization: `Bearer ${CALLER}` }, body: form });
};
const chatReq = (model: string, stream: boolean) => ({ model, stream, logprobs: true, n: stream ? 1 : 2, messages: [{ role: "user", content: "report" }] });
const json = (raw: string) => JSON.parse(raw) as Ev;
// The deltas that carry the address, or carry its mask or nothing once the
// guardrail rewrote them.
const streamedWithout = (pick: (e: Ev) => [string | undefined, unknown]) => (raw: string) =>
  sseEvents(raw)
    .map(pick)
    .filter(([text]) => text !== undefined && (text.includes(EMAIL) || text.includes("[EMAIL_REDACTED]") || text === ""))
    .map(([, lp]) => lp);

const SURFACES: Record<string, Surface> = {
  "chat": {
    upstream: { nonStreamBody: chatBody },
    send: (app, m) => post(app, "/v1/chat/completions", chatReq(m, false)),
    masked: (raw) => [at(json(raw), "choices", 0, "logprobs")],
    empty: null,
    kept: (raw) => [at(json(raw), "choices", 1)],
  },
  "chat-raw-output": {
    upstream: { nonStreamBody: chatRawBody },
    send: (app, m) => post(app, "/v1/chat/completions", chatReq(m, false)),
    masked: (raw) => [at(json(raw), "choices", 0, "raw_output"), at(json(raw), "choices", 0, "token_ids")],
    empty: undefined,
  },
  "chat-stream": {
    upstream: { rawStreamFrames: chatFrames },
    send: (app, m) => post(app, "/v1/chat/completions", chatReq(m, true)),
    masked: streamedWithout((e) => [at(e, "choices", 0, "delta", "content") as string | undefined, at(e, "choices", 0, "logprobs")]),
    empty: null,
    kept: (raw) =>
      sseEvents(raw)
        .filter((e) => at(e, "choices", 0, "delta", "content") === FILLER)
        .map((e) => at(e, "choices", 0, "logprobs")),
  },
  "chat-tool-call": {
    upstream: { nonStreamBody: toolBody },
    send: (app, m) => post(app, "/v1/chat/completions", chatReq(m, false)),
    masked: (raw) => [at(json(raw), "choices", 0, "logprobs")],
    empty: null,
    kept: (raw) => [at(json(raw), "choices", 1, "logprobs")],
  },
  "chat-tool-call-stream": {
    upstream: { rawStreamFrames: toolFrames },
    send: (app, m) => post(app, "/v1/chat/completions", chatReq(m, true)),
    masked: (raw) => sseEvents(raw).map((e) => at(e, "choices", 0, "logprobs")),
    empty: null,
  },
  "completions": {
    upstream: { nonStreamBody: completionsBody },
    modelName: "gpt-3.5-turbo-instruct",
    send: (app, m) => post(app, "/v1/completions", { model: m, prompt: "report", logprobs: 1, n: 2 }),
    masked: (raw) => [at(json(raw), "choices", 0, "logprobs")],
    empty: null,
    kept: (raw) => [at(json(raw), "choices", 1)],
  },
  "completions-raw-output": {
    upstream: { nonStreamBody: completionsRawBody },
    modelName: "gpt-3.5-turbo-instruct",
    send: (app, m) => post(app, "/v1/completions", { model: m, prompt: "report", n: 2 }),
    masked: (raw) => [at(json(raw), "choices", 0, "raw_output"), at(json(raw), "choices", 0, "token_ids")],
    empty: undefined,
  },
  "responses": {
    upstream: { nonStreamBody: responsesBody },
    send: (app, m) => post(app, "/v1/responses", { model: m, input: "report", include: ["message.output_text.logprobs"] }),
    masked: (raw) => [at(json(raw), "output", 0, "content", 0, "logprobs")],
    empty: [],
  },
  "responses-stream": {
    upstream: { rawStreamFrames: responsesFrames },
    send: (app, m) => post(app, "/v1/responses", { model: m, input: "report", stream: true, include: ["message.output_text.logprobs"] }),
    masked: (raw) => {
      const ev = sseEvents(raw);
      const deltas = streamedWithout((e) => [e.type === "response.output_text.delta" ? (e.delta as string) : undefined, e.logprobs])(raw);
      const done = ev.find((e) => e.type === "response.output_text.done");
      const part = ev.find((e) => e.type === "response.content_part.done");
      const item = ev.find((e) => e.type === "response.output_item.done");
      const completed = ev.find((e) => e.type === "response.completed");
      return [
        ...deltas,
        done?.logprobs,
        at(part, "part", "logprobs"),
        at(item, "item", "content", 0, "logprobs"),
        at(completed, "response", "output", 0, "content", 0, "logprobs"),
      ];
    },
    empty: [],
  },
  "transcription": {
    upstream: { nonStreamBody: transcriptBody },
    send: (app, m) => transcribe(app, m, false),
    masked: (raw) => [json(raw).logprobs],
    empty: [],
  },
  "transcription-stream": {
    upstream: { rawStreamFrames: transcriptFrames },
    send: (app, m) => transcribe(app, m, true),
    masked: (raw) => {
      const deltas = streamedWithout((e) => [e.type === "transcript.text.delta" ? (e.delta as string) : undefined, e.logprobs])(raw);
      const done = sseEvents(raw).find((e) => e.type === "transcript.text.done");
      return [...deltas, done?.logprobs];
    },
    empty: [],
  },
  "gemini": {
    upstream: { nonStreamBody: geminiBody },
    gemini: true,
    send: (app, m) => post(app, `/v1beta/models/${m}:generateContent`, { contents: [{ role: "user", parts: [{ text: "report" }] }] }),
    masked: (raw) => [at(json(raw), "candidates", 0, "logprobsResult")],
    empty: undefined,
  },
  "gemini-stream": {
    upstream: { rawStreamFrames: geminiFrames },
    gemini: true,
    send: (app, m) =>
      post(app, `/v1beta/models/${m}:streamGenerateContent?alt=sse`, { contents: [{ role: "user", parts: [{ text: "report" }] }] }),
    masked: streamedWithout((e) => [at(e, "candidates", 0, "content", "parts", 0, "text") as string | undefined, at(e, "candidates", 0, "logprobsResult")]),
    empty: undefined,
  },
};

describe("a masked value does not come back through logprobs", () => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const mask = await seed.createGuardrail(
      { name: "lp-mask", enabled: true, kind: "pii", hook_point: "output", detectors: [{ type: "email", action: "mask" }] },
      { attach: false },
    );
    const models: string[] = [];
    for (const [name, s] of Object.entries(SURFACES)) {
      for (const guarded of [true, false]) {
        const alias = `lp-${name}-${guarded ? "masked" : "plain"}`;
        const up = await startOpenAiUpstream(s.upstream);
        upstreams.push(up);
        const pk = await seed.createProviderKey({
          display_name: `${alias}-pk`,
          api_key: "sk-mock",
          api_base: s.gemini ? `${up.baseUrl}/v1beta` : `${up.baseUrl}/v1`,
          ...(s.gemini ? { apis: { gemini: {} } } : {}),
        });
        const model = await seed.createModel({
          display_name: alias,
          provider: "openai",
          model_name: s.gemini ? "gemini-upstream" : (s.modelName ?? "gpt-4o-mini"),
          provider_key_id: pk.id,
        });
        if (guarded) await seed.attachGuardrailToModel(mask.id, model.id);
        models.push(alias);
      }
    }
    await seed.createApiKey({ key_hash: hash(CALLER), allowed_models: models });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 120_000);

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  test.for(Object.keys(SURFACES))("%s", async (name, ctx) => {
    if (!app) return ctx.skip();
    const s = SURFACES[name]!;

    const plain = await s.send(app, `lp-${name}-plain`);
    const plainRaw = await plain.text();
    expect(plain.status, plainRaw).toBe(200);
    // Without the guardrail the address reads in the log probabilities.
    expect(JSON.stringify(s.masked(plainRaw)), plainRaw).toContain(EMAIL);

    const res = await s.send(app, `lp-${name}-masked`);
    const raw = await res.text();
    expect(res.status, raw).toBe(200);
    expect(raw).toContain("[EMAIL_REDACTED]");
    expect(raw).not.toContain(EMAIL);
    expect(raw).not.toContain(String(MASKED_TOKEN));
    const masked = s.masked(raw);
    expect(masked.length, raw).toBeGreaterThan(0);
    // A nullable field may be left out where nothing was there to drop.
    for (const lp of masked) expect(s.empty === null ? (lp ?? null) : lp, raw).toEqual(s.empty);
    // Log probabilities of text the guardrail left alone are kept.
    const kept = s.kept?.(raw) ?? [];
    if (s.kept) expect(kept.length, raw).toBeGreaterThan(0);
    for (const lp of kept) expect(lp, raw).toEqual(s.kept!(plainRaw)[0]);
  });
});
