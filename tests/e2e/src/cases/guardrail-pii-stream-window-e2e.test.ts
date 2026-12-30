import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  decodedTextFor,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForToken,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a `kind: pii` OUTPUT guardrail in its default `window` streaming mode
// releases a streamed response window by window instead of holding it until
// the model finishes, and still masks (or blocks on) a value split across
// chunks and windows as a whole — on /v1/chat/completions and on the native
// Gemini streamGenerateContent passthrough, whose frames are the upstream's
// own with the masks spliced in. `stream_processing_mode: buffer_full` keeps
// the whole-response hold.
//
// Each streaming upstream writes its first SSE write (several events), then
// waits for the test to let it finish: whatever the caller has received by
// then left the gateway before the upstream ended.

const CALLER = "sk-pii-stream-window-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const FILLER = "The quarterly report covers revenue, staffing and the plan for the next year. ";
const EMAIL = "jane.doe@example.com";
const KEY = "sk-A1b2C3d4E5f6G7h8I9j0K1l2M3n4";
const JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyLW9uZSJ9.c2lnbmF0dXJlLXZhbHVlLWhlcmU";
const PEM =
  "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0Z3VS5JJcds3xfn\nTW9yZSBrZXkgbWF0ZXJpYWw=\n-----END RSA PRIVATE KEY-----";
const CARD = "4111 1111 1111 1111";

const SECRETS: [string, string][] = [
  [EMAIL, "[EMAIL_REDACTED]"],
  [KEY, "[API_KEY_REDACTED]"],
  [JWT, "[JWT_REDACTED]"],
  [PEM, "[PRIVATE_KEY_REDACTED]"],
  [CARD, "[BANK_CARD_REDACTED]"],
];
const sentence = (secrets: string[]) =>
  FILLER.repeat(3) +
  `Contact ${secrets[0]} for access. ` +
  FILLER.repeat(2) +
  `The key is ${secrets[1]} and the token ${secrets[2]}. ` +
  FILLER.repeat(2) +
  `Here is the key:\n${secrets[3]}\n` +
  FILLER +
  `Card ${secrets[4]} expires soon. ` +
  FILLER.repeat(2);
const SECRET_TEXT = sentence(SECRETS.map(([v]) => v));
const MASKED_TEXT = sentence(SECRETS.map(([, m]) => m));
const CLEAN_TEXT = FILLER.repeat(12);
const MASKERS_ROW = {
  detectors: ["email", "api_key", "jwt", "private_key", "bank_card"].map((type) => ({ type, action: "mask" })),
};

/** `text` in pieces of `n` chars, so values split across chunk boundaries. */
const pieces = (text: string, n: number) => Array.from({ length: Math.ceil(text.length / n) }, (_, i) => text.slice(i * n, (i + 1) * n));

const chatEvent = (delta: Record<string, unknown>, finish: string | null = null, index = 0) =>
  `data: ${JSON.stringify({
    id: "chatcmpl-pii-window",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index, delta, finish_reason: finish }],
  })}\n\n`;
const toolDelta = (args: string, first = false) =>
  chatEvent({
    tool_calls: [
      {
        index: 0,
        ...(first ? { id: "call_1", type: "function" } : {}),
        function: { ...(first ? { name: "notify" } : {}), arguments: args },
      },
    ],
  });
/** Chat SSE writes: the first `head` pieces in the first write, then one per piece. */
const chatWrites = (text: string, n: number, head: number) => {
  const events = pieces(text, n).map((content) => chatEvent({ content }));
  return [
    chatEvent({ role: "assistant" }) + events.slice(0, head).join(""),
    ...events.slice(head),
    chatEvent({}, "stop"),
    "data: [DONE]\n\n",
  ];
};

const geminiEvent = (text: string, last = false) =>
  `data: ${JSON.stringify({
    candidates: [
      {
        index: 0,
        content: { role: "model", parts: [{ text }] },
        ...(last ? { finishReason: "STOP" } : {}),
      },
    ],
    usageMetadata: { promptTokenCount: 4, candidatesTokenCount: 40, totalTokenCount: 44 },
    modelVersion: "gemini-upstream",
    responseId: "gemini-pii-window",
  })}\n\n`;
const geminiWrites = (text: string, n: number, head: number) => {
  const all = pieces(text, n);
  const events = all.map((t, i) => geminiEvent(t, i === all.length - 1));
  return [events.slice(0, head).join(""), ...events.slice(head)];
};

const INTRO = "Let me look that up.";
/** An answer of two text blocks: a short one, then `text` in the first write too. */
const anthropicWrites = (text: string) => {
  const event = (type: string, body: Record<string, unknown>) => `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;
  const block = (index: number, text: string) =>
    event("content_block_start", { index, content_block: { type: "text", text: "" } }) +
    pieces(text, 30)
      .map((t) => event("content_block_delta", { index, delta: { type: "text_delta", text: t } }))
      .join("");
  return [
    event("message_start", {
      message: { id: "msg_1", type: "message", role: "assistant", model: "claude", content: [], usage: { input_tokens: 1, output_tokens: 1 } },
    }) +
      block(0, INTRO) +
      event("content_block_stop", { index: 0 }) +
      block(1, text),
    event("content_block_stop", { index: 1 }) +
      event("message_delta", { delta: { stop_reason: "end_turn" }, usage: { output_tokens: 9 } }) +
      event("message_stop", {}),
  ];
};
/** The same as two message items of a Responses stream. */
const responsesWrites = (text: string) => {
  const event = (type: string, body: Record<string, unknown>) => `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;
  const at = (n: number) => ({ item_id: `msg_${n}`, output_index: n, content_index: 0 });
  const deltas = (n: number, text: string) =>
    pieces(text, 30)
      .map((delta) => event("response.output_text.delta", { ...at(n), delta }))
      .join("");
  const response = { id: "resp_1", object: "response", model: "gpt-4o-mini", output: [] };
  return [
    event("response.created", { response }) +
      deltas(0, INTRO) +
      event("response.output_text.done", { ...at(0), text: INTRO }) +
      deltas(1, text),
    event("response.output_text.done", { ...at(1), text }) +
      event("response.completed", { response: { ...response, status: "completed", usage: { input_tokens: 1, output_tokens: 9, total_tokens: 10 } } }),
  ];
};

/** A gate an upstream waits on after its first write. */
function gate(): { wait: Promise<void>; open: () => void } {
  let open!: () => void;
  const wait = new Promise<void>((resolve) => (open = resolve));
  return { wait, open };
}

/** Reads an SSE body event by event. */
class SseReader {
  private buf = "";
  private readonly decoder = new TextDecoder();
  readonly events: string[] = [];
  done = false;
  constructor(private readonly reader: ReadableStreamDefaultReader<Uint8Array>) {}

  /** A read the last timeout left pending; the next call awaits it first. */
  private inflight: Promise<ReadableStreamReadResult<Uint8Array>> | undefined;

  /** Read until `pred` holds over the events so far, the body ends, or `ms` pass. */
  async until(pred: (events: string[]) => boolean, ms: number): Promise<boolean> {
    const deadline = Date.now() + ms;
    while (!pred(this.events)) {
      if (this.done) return false;
      const left = deadline - Date.now();
      if (left <= 0) return false;
      this.inflight ??= this.reader.read();
      let timer: NodeJS.Timeout | undefined;
      const next = await Promise.race([
        this.inflight,
        new Promise<"timeout">((r) => (timer = setTimeout(() => r("timeout"), left))),
      ]);
      clearTimeout(timer);
      if (next === "timeout") return false;
      this.inflight = undefined;
      this.feed(next);
    }
    return true;
  }

  private feed(next: ReadableStreamReadResult<Uint8Array>) {
    if (next.done) {
      this.done = true;
      return;
    }
    this.buf += this.decoder.decode(next.value, { stream: true });
    let i: number;
    while ((i = this.buf.indexOf("\n\n")) >= 0) {
      const frame = this.buf.slice(0, i);
      this.buf = this.buf.slice(i + 2);
      const data = frame
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart())
        .join("\n");
      if (data) this.events.push(data);
    }
  }
}

const chatText = (events: string[]) =>
  events
    .filter((e) => e !== "[DONE]")
    .map((e) => JSON.parse(e) as { choices?: { delta?: { content?: string } }[] })
    .map((e) => e.choices?.[0]?.delta?.content ?? "")
    .join("");

const geminiText = (events: string[]) =>
  events
    .map((e) => JSON.parse(e) as { candidates?: { content?: { parts?: { text?: string }[] } }[] })
    .flatMap((e) => e.candidates?.[0]?.content?.parts ?? [])
    .map((p) => p.text ?? "")
    .join("");

describe("pii guardrail window mode releases a streamed response as it scans clean", () => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];
  const gates: Record<string, ReturnType<typeof gate>> = {};

  // model alias → [upstream writes, guardrail config, gemini-native?]
  const MASKERS = {
    detectors: ["email", "api_key", "jwt", "private_key", "bank_card"].map((type) => ({ type, action: "mask" })),
  };
  const cases: Record<string, { writes: string[]; guard: Record<string, unknown>; gemini?: boolean; anthropic?: boolean; gated?: boolean }> = {
    // (a) default window, clean prose: content before the upstream ends.
    "pw-first": { writes: chatWrites(CLEAN_TEXT, 30, 20), guard: MASKERS, gated: true },
    // (b) default window and a small one: every value masked whole.
    "pw-mask-default": { writes: chatWrites(SECRET_TEXT, 7, 1000), guard: MASKERS },
    "pw-mask-small": {
      writes: chatWrites(SECRET_TEXT, 7, 1000),
      guard: { ...MASKERS, window_size: 24, window_overlap_size: 4 },
    },
    // (c) a block rule hit after several clean windows.
    // The address's first half closes a chunk that fills a window on its own.
    "pw-block": {
      writes: [
        chatWrites(CLEAN_TEXT, 9, 1000)[0]!,
        chatEvent({ content: "Write to the address jane.doe@exa" }),
        chatEvent({ content: `mple.com today. ${FILLER}` }),
        chatEvent({}, "stop"),
        "data: [DONE]\n\n",
      ],
      // Small windows, so a window boundary falls inside the address.
      guard: { detectors: [{ type: "email", action: "block" }], window_size: 24, window_overlap_size: 4 },
    },
    // (d) buffer_full holds the whole response.
    "pw-buffer-full": {
      writes: chatWrites(CLEAN_TEXT, 30, 20),
      guard: { ...MASKERS, stream_processing_mode: "buffer_full" },
      gated: true,
    },
    // What window mode holds is capped: an unbroken token past the cap.
    "pw-cap": {
      writes: chatWrites(`${FILLER.repeat(4)}${"t".repeat(3_000)} end. `, 50, 1000),
      guard: { ...MASKERS, max_buffer_bytes: 1_000, on_buffer_exceeded: "fail_closed" },
    },
    // Tool-call arguments after windows of prose: masked whole.
    "pw-tool": {
      writes: [
        chatWrites(CLEAN_TEXT, 30, 1000)[0]!,
        toolDelta('{"to":"jane.d', true),
        toolDelta("oe@exam"),
        toolDelta('ple.com"}'),
        // Prose after the call fills more windows while the call is open.
        ...pieces(FILLER.repeat(5), 30).map((content) => chatEvent({ content })),
        chatEvent({}, "tool_calls"),
        "data: [DONE]\n\n",
      ],
      guard: MASKERS,
    },
    // Two choices interleaved, each with a value split across its chunks.
    "pw-choices": {
      writes: [
        chatEvent({ role: "assistant" }) +
          pieces(SECRET_TEXT, 7)
            .flatMap((content) => [0, 1].map((i) => chatEvent({ content }, null, i)))
            .join(""),
        chatEvent({}, "stop", 0) + chatEvent({}, "stop", 1),
        "data: [DONE]\n\n",
      ],
      guard: { ...MASKERS, window_size: 24, window_overlap_size: 4 },
    },
    // Text that ended is not held for what could follow it.
    "pw-ended-choice": {
      writes: [
        pieces(INTRO, 30).map((content) => chatEvent({ content })).join("") +
          chatEvent({}, "stop") +
          pieces(CLEAN_TEXT, 30).map((content) => chatEvent({ content }, null, 1)).join(""),
        chatEvent({}, "stop", 1),
        "data: [DONE]\n\n",
      ],
      guard: MASKERS,
      gated: true,
    },
    "pw-ended-block": { writes: anthropicWrites(CLEAN_TEXT), guard: MASKERS, anthropic: true, gated: true },
    "pw-ended-item": { writes: responsesWrites(CLEAN_TEXT), guard: MASKERS, gated: true },
    // Some upstreams put an empty list of calls on every delta.
    "pw-no-calls": {
      writes: [
        pieces(CLEAN_TEXT, 30).map((content) => chatEvent({ content, tool_calls: [] })).join(""),
        chatEvent({}, "stop"),
        "data: [DONE]\n\n",
      ],
      guard: MASKERS,
      gated: true,
    },
    // An order number whose first digits read as a phone number, cut there by
    // a chunk that fills a window.
    "pw-long-number": {
      writes: [
        chatEvent({ content: `${FILLER}Order 13812345678` }) + chatEvent({ content: `90123 is on its way. ${FILLER}` }),
        chatEvent({}, "stop"),
        "data: [DONE]\n\n",
      ],
      guard: { detectors: [{ type: "china_mobile", action: "block" }], window_size: 64, window_overlap_size: 8 },
    },
    // (e) native Gemini: early release, and masked whole in the native frames.
    "pw-gemini": { writes: geminiWrites(SECRET_TEXT, 11, 60), guard: MASKERS, gemini: true, gated: true },
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [alias, c] of Object.entries(cases)) {
      if (c.gated) gates[alias] = gate();
      const up = await startOpenAiUpstream({
        rawStreamFrames: c.writes,
        ...(c.gated ? { afterFirstEvent: gates[alias]!.wait } : {}),
      });
      upstreams.push(up);
      const pk = await seed.createProviderKey({
        display_name: `${alias}-pk`,
        api_key: "sk-mock",
        api_base: c.gemini ? `${up.baseUrl}/v1beta` : c.anthropic ? up.baseUrl : `${up.baseUrl}/v1`,
        ...(c.gemini ? { apis: { gemini: {} } } : {}),
      });
      const model = await seed.createModel({
        display_name: alias,
        provider: c.anthropic ? "anthropic" : "openai",
        model_name: c.gemini ? "gemini-upstream" : "gpt-4o-mini",
        provider_key_id: pk.id,
      });
      // No `stream_processing_mode` unless the case sets one: the default.
      const g = await seed.createGuardrail(
        { name: `${alias}-pii`, enabled: true, kind: "pii", hook_point: "output", ...c.guard },
        { attach: false },
      );
      await seed.attachGuardrailToModel(g.id, model.id);
    }
    await seed.createApiKey({ key_hash: hash(CALLER), allowed_models: Object.keys(cases) });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    for (const g of Object.values(gates)) g.open();
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  const chat = (model: string) =>
    fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model, messages: [{ role: "user", content: "report" }], stream: true }),
    });
  const gemini = (model: string) =>
    fetch(`${app!.proxyUrl}/v1beta/models/${model}:streamGenerateContent?alt=sse`, {
      method: "POST",
      headers: { "x-aisix-api-key": CALLER, "content-type": "application/json" },
      body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: "report" }] }] }),
    });

  test("(a) content reaches the caller before the upstream finishes", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pw-first");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    // The first write carries 600 chars; the upstream then waits.
    const early = await sse.until((ev) => chatText(ev).length >= 200, 10_000);
    expect(early, `content before the upstream ended: ${JSON.stringify(chatText(sse.events))}`).toBe(true);
    expect(CLEAN_TEXT.startsWith(chatText(sse.events))).toBe(true);
    gates["pw-first"]!.open();
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    expect(chatText(sse.events)).toBe(CLEAN_TEXT);
  });

  test.for(["pw-mask-default", "pw-mask-small"])(
    "(b) %s: values split across chunks and windows are masked whole",
    async (model, ctx) => {
      if (!app) return ctx.skip();
      const res = await chat(model);
      expect(res.status).toBe(200);
      const sse = new SseReader(res.body!.getReader());
      expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
      expect(chatText(sse.events)).toBe(MASKED_TEXT);
      // Released window by window, not as one block.
      const withText = sse.events.filter((e) => e !== "[DONE]" && chatText([e]).length > 0);
      expect(withText.length).toBeGreaterThan(3);
    },
  );

  test("(c) a block hit mid-stream: earlier clean windows, then the error frame", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pw-block");
    expect(res.status).toBe(200);
    const wire = await res.text();
    const events = wire
      .split("\n\n")
      .map((f) => f.replace(/^data: ?/, ""))
      .filter(Boolean);
    const errorAt = events.findIndex((e) => e.includes('"error"'));
    expect(errorAt, wire).toBeGreaterThan(0);
    const delivered = chatText(events.slice(0, errorAt));
    // Clean text the windows before the hit released...
    expect(delivered.length).toBeGreaterThan(256);
    expect(`${CLEAN_TEXT}Write to the address `.startsWith(delivered)).toBe(true);
    // ...and nothing of the address, or of the window that carried it.
    expect(wire).not.toContain("jane");
    expect(wire).not.toContain("today");
    expect(events.slice(errorAt + 1)).toEqual([]);
    expect(wire).not.toContain("[DONE]");
  });

  const post = (path: string, body: Record<string, unknown>) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json", "anthropic-version": "2023-06-01" },
      body: JSON.stringify({ stream: true, ...body }),
    });
  const messages = [{ role: "user", content: "report" }];
  const allText = (events: string[]) =>
    events
      .filter((e) => e !== "[DONE]")
      .map((e) => JSON.parse(e) as { type?: string; delta?: string | { text?: string }; choices?: { delta?: { content?: string } }[] })
      .map((e) => e.choices?.[0]?.delta?.content ?? (typeof e.delta === "string" ? e.delta : e.delta?.text) ?? "")
      .join("");
  const LAST = (events: string[]) => events.some((e) => e === "[DONE]" || /"type":"(message_stop|response\.completed)"/.test(e));

  test.for([
    ["the first of two choices", "pw-ended-choice", "/v1/chat/completions", { messages, n: 2 }, INTRO + CLEAN_TEXT],
    ["the first of two content blocks", "pw-ended-block", "/v1/messages", { messages, max_tokens: 99 }, INTRO + CLEAN_TEXT],
    ["the first of two output items", "pw-ended-item", "/v1/responses", { input: "report" }, INTRO + CLEAN_TEXT],
    ["a delta with no tool call in its list", "pw-no-calls", "/v1/chat/completions", { messages }, CLEAN_TEXT],
  ] as const)("%s does not hold back what follows it", async ([_what, model, path, body, text], ctx) => {
    if (!app) return ctx.skip();
    const res = await post(path, { model, ...body });
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    const early = await sse.until((ev) => allText(ev).length >= 200, 10_000);
    gates[model]!.open();
    expect(early, `text before the upstream ended: ${JSON.stringify(allText(sse.events))}`).toBe(true);
    expect(await sse.until(LAST, 10_000)).toBe(true);
    expect(allText(sse.events)).toBe(text);
  });

  test("a number a window cuts is judged once it is whole", async (ctx) => {
    if (!app) return ctx.skip();
    const body = await (await chat("pw-long-number")).text();
    expect(body).not.toContain("blocked by content policy");
    expect(body).toContain("on its way");
  });

  test("(d) buffer_full holds the whole response until the upstream ends", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pw-buffer-full");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    // 600 chars are with the gateway; none of it may come out yet.
    expect(await sse.until((ev) => chatText(ev).length > 0, 1_500)).toBe(false);
    gates["pw-buffer-full"]!.open();
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    expect(chatText(sse.events)).toBe(CLEAN_TEXT);
  });

  test("tool-call arguments split across deltas are masked whole", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pw-tool");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    const args = sse.events
      .filter((e) => e !== "[DONE]")
      .map((e) => JSON.parse(e) as { choices?: { delta?: { tool_calls?: { function?: { arguments?: string } }[] } }[] })
      .flatMap((e) => e.choices?.[0]?.delta?.tool_calls ?? [])
      .map((t) => t.function?.arguments ?? "")
      .join("");
    expect(args).toBe('{"to":"[EMAIL_REDACTED]"}');
    expect(chatText(sse.events)).toBe(CLEAN_TEXT + FILLER.repeat(5));
  });

  test("each choice of a multi-choice stream is masked whole", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pw-choices");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    const byChoice = (i: number) =>
      sse.events
        .filter((e) => e !== "[DONE]")
        .map((e) => JSON.parse(e) as { choices?: { index: number; delta?: { content?: string } }[] })
        .flatMap((e) => e.choices ?? [])
        .filter((c) => c.index === i)
        .map((c) => c.delta?.content ?? "")
        .join("");
    expect(byChoice(0)).toBe(MASKED_TEXT);
    expect(byChoice(1)).toBe(MASKED_TEXT);
  });

  test("the held text is capped by max_buffer_bytes", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pw-cap");
    expect(res.status).toBe(200);
    const wire = await res.text();
    expect(wire).toContain("output_buffer_exceeded");
    // The prose ahead of the token went out; the token, held, did not.
    expect(wire).toContain("staffing");
    expect(wire).not.toContain("tttttttttt");
    expect(wire).not.toContain("[DONE]");
  });

  test("(e) native Gemini stream: early release, values masked whole in the native frames", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await gemini("pw-gemini");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    // The first write carries the first 660 chars (through the key).
    const early = await sse.until((ev) => geminiText(ev).length >= 200, 10_000);
    expect(early, `content before the upstream ended: ${JSON.stringify(geminiText(sse.events))}`).toBe(true);
    expect(MASKED_TEXT.startsWith(geminiText(sse.events))).toBe(true);
    gates["pw-gemini"]!.open();
    await sse.until(() => false, 10_000);
    expect(sse.done).toBe(true);
    expect(geminiText(sse.events)).toBe(MASKED_TEXT);
    // Each frame is a native frame: candidates with text parts, index 0.
    for (const e of sse.events) {
      const frame = JSON.parse(e) as { candidates?: { index?: number }[] };
      for (const c of frame.candidates ?? []) expect(c.index ?? 0).toBe(0);
    }
    const last = JSON.parse(sse.events.at(-1)!) as { candidates: { finishReason?: string }[] };
    expect(last.candidates[0]!.finishReason).toBe("STOP");
    expect(sse.events.filter((e) => e.includes('"finishReason"'))).toHaveLength(1);
  });
});

describe("pii guardrail window mode: the content capture matches what the client saw", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  const upstreams: OpenAiUpstream[] = [];
  const LOGSTORE = "pii-window-capture";
  const MASKERS = {
    detectors: [
      { type: "email", action: "mask" },
      { type: "api_key", action: "mask" },
      { type: "jwt", action: "block" },
    ],
    window_size: 24,
    window_overlap_size: 4,
  };
  // An address masked in the window that also holds a key's first 24 chars
  // (closing a chunk that fills a window on its own); the stream ends clean,
  // or on a block rule.
  const writes = (tail: string) => [
    chatEvent({ role: "assistant" }) +
      pieces(`${FILLER}Mail ${EMAIL} now.`, 7)
        .map((content) => chatEvent({ content }))
        .join(""),
    chatEvent({ content: `The key is ${KEY.slice(0, 24)}` }),
    ...pieces(`${KEY.slice(24)} done. ${FILLER}${tail}`, 7).map((content) => chatEvent({ content })),
    chatEvent({}, "stop"),
    "data: [DONE]\n\n",
  ];
  // An upstream that drops the connection after `disconnect` frames, while
  // an address at the end of the text is still held.
  const dropped = writes(`Reach ${EMAIL}`);
  const BUFFER_FULL = { stream_processing_mode: "buffer_full" };
  const cases: Record<string, { frames: string[]; guard?: Record<string, unknown>; disconnect?: number }> = {
    "pc-clean": { frames: writes("") },
    "pc-block": { frames: writes(`The token ${JWT} ends it. ${FILLER}`) },
    "pc-error": { frames: dropped, disconnect: dropped.length - 2 },
    "pc-buffer-block": { frames: writes(`The token ${JWT} ends it. ${FILLER}`), guard: BUFFER_FULL },
    "pc-buffer-error": { frames: dropped, guard: BUFFER_FULL, disconnect: dropped.length - 2 },
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: { SLS_CRED_PCAP_AK_ID: "mock-akid", SLS_CRED_PCAP_AK_SECRET: "mock-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "pii-window-capture",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: "pcap",
      content_mode: "full",
    });
    for (const [alias, c] of Object.entries(cases)) {
      const up = await startOpenAiUpstream({
        rawStreamFrames: c.frames,
        // Paced, so the frames before the drop reach the gateway first.
        ...(c.disconnect ? { disconnectAfterEvents: c.disconnect, eventDelayMs: 10 } : {}),
      });
      upstreams.push(up);
      const pk = await seed.createProviderKey({ display_name: `${alias}-pk`, api_key: "sk-mock", api_base: `${up.baseUrl}/v1` });
      const model = await seed.createModel({
        display_name: alias,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });
      const g = await seed.createGuardrail(
        { name: `${alias}-pii`, enabled: true, kind: "pii", hook_point: "output", ...MASKERS, ...c.guard },
        { attach: false },
      );
      await seed.attachGuardrailToModel(g.id, model.id);
    }
    await seed.createApiKey({ key_hash: hash(CALLER), allowed_models: Object.keys(cases) });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
    await sls?.close();
  });

  test.for(Object.keys(cases))("%s: the exported capture carries no value the wire masked", async (model, ctx) => {
    if (!app || !sls) return ctx.skip();
    const prompt = `capture-${model}-prompt-tok`;
    const from = sls.requests.length;
    const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model, messages: [{ role: "user", content: prompt }], stream: true }),
    });
    expect(res.status).toBe(200);
    const wire = await res.text();
    expect(wire).not.toContain(EMAIL);
    if (model === "pc-clean") {
      expect(wire).toContain("[DONE]");
    } else {
      expect(wire).toContain('"error"');
      expect(wire).not.toContain("[DONE]");
    }
    // A window stream released its first windows, masked, before it ended.
    if (!model.startsWith("pc-buffer")) expect(wire).toContain("[EMAIL_REDACTED]");
    await waitForToken(sls, LOGSTORE, prompt, 20_000, from);
    const captured = decodedTextFor(sls, LOGSTORE, from);
    // What went out as the client saw it, then, on an upstream error, the
    // text still held, masked. A refused answer that never went out is not
    // captured.
    if (model === "pc-buffer-block") {
      expect(captured).not.toContain("_REDACTED]");
    } else {
      expect(captured).toContain("[EMAIL_REDACTED]");
      expect(captured).toContain("[API_KEY_REDACTED] done.");
    }
    expect(captured).not.toContain(EMAIL);
    expect(captured).not.toContain(KEY.slice(24));
    if (model.endsWith("-error")) expect(captured).toContain("Reach [EMAIL_REDACTED]");
    // Nothing reached the client masked, so the request records no mask:
    // masking the export is not a guardrail action.
    if (model.startsWith("pc-buffer")) expect(captured).not.toContain('"action":"masked"');
  });
});

/** A mock moderation service: Azure `text:analyze` and Aliyun
 * `TextModerationPlus`, recording each call's text. Azure flags text that
 * carries `FLAGGED`; everything else is clean. */
const FLAGGED = "wndmemberflaggedphrase";
async function startModeration(): Promise<{ url: string; texts: string[]; close: () => Promise<void> }> {
  const texts: string[] = [];
  const server: Server = createServer((req, res) => {
    let body = "";
    req.on("data", (c: Buffer) => (body += c.toString("utf8")));
    req.on("end", () => {
      res.setHeader("content-type", "application/json");
      if (req.url?.includes("text:analyze")) {
        texts.push((JSON.parse(body || "{}") as { text?: string }).text ?? "");
        const severity = body.includes(FLAGGED) ? 6 : 0;
        res.end(JSON.stringify({ categoriesAnalysis: [{ category: "Violence", severity }], blocklistsMatch: [] }));
        return;
      }
      const sp = JSON.parse(new URLSearchParams(body).get("ServiceParameters") ?? "{}") as { content?: string };
      texts.push(sp.content ?? "");
      res.end(JSON.stringify({ Code: 200, Data: { RiskLevel: "none", Result: [{ Label: "nonLabel" }] }, RequestId: "mock" }));
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    texts,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

describe("window members of one chain each scan on their own window", () => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];
  const services: Awaited<ReturnType<typeof startModeration>>[] = [];
  const gates: Record<string, ReturnType<typeof gate>> = {};
  const calls: Record<string, Record<string, string[]>> = {};

  // 3,200 chars with an address in it, in 40-char pieces.
  const MIXED_TEXT = `${FILLER.repeat(20)}Contact ${EMAIL} now. ${FILLER.repeat(40)}`.slice(0, 3_200);
  const MIXED_MASKED = MIXED_TEXT.replace(EMAIL, "[EMAIL_REDACTED]");
  // 12,480 chars, in 40-char pieces.
  const LONG_TEXT = FILLER.repeat(200).slice(0, 12_480);
  const azure = (url: string, window: number) => ({
    kind: "azure_content_safety_text_moderation",
    endpoint: url,
    api_key: "azure-mock-key",
    window_size: window,
    window_overlap_size: 0,
  });
  const aliyun = (url: string, window: number) => ({
    kind: "aliyun_text_moderation",
    region: "cn-shanghai",
    endpoint: url,
    access_key_id: "LTAI_E2E",
    access_key_secret: "e2e-secret",
    risk_level_threshold: "high",
    window_size: window,
    window_overlap_size: 0,
  });
  const reasoning = (text: string) => chatEvent({ reasoning_content: text });

  // model alias → [upstream writes, row builders by member name, gated?]
  const cases: Record<
    string,
    { writes: string[]; rows: Record<string, (url: string) => Record<string, unknown>>; gated?: boolean }
  > = {
    // pii (256) + Azure (1,000): the first write is under Azure's window.
    "pm-wait": {
      writes: chatWrites(MIXED_TEXT, 40, 20),
      rows: { pii: () => ({ kind: "pii", ...MASKERS_ROW }), azure: (u) => azure(u, 1_000) },
      gated: true,
    },
    // The same chain, the first write past Azure's window.
    "pm-early": {
      writes: chatWrites(MIXED_TEXT, 40, 30),
      rows: { pii: () => ({ kind: "pii", ...MASKERS_ROW }), azure: (u) => azure(u, 1_000) },
      gated: true,
    },
    // pii + a monitor-mode Azure row with a window larger than the stream.
    "pm-monitor": {
      writes: chatWrites(MIXED_TEXT, 40, 30),
      rows: {
        pii: () => ({ kind: "pii", ...MASKERS_ROW }),
        azure: (u) => ({ ...azure(u, 10_000), enforcement_mode: "monitor" }),
      },
      gated: true,
    },
    // Aliyun (2,000) + Azure (10,000).
    "pm-two-remote": {
      writes: chatWrites(LONG_TEXT, 40, 1_000),
      rows: { aliyun: (u) => aliyun(u, 2_000), azure: (u) => azure(u, 10_000) },
    },
    // Aliyun (200) + Azure (1,000): a tool call Azure flags arrives after
    // Azure's first window, then only Aliyun's windows fill before the end.
    "pm-tool": {
      writes: [
        chatEvent({ role: "assistant" }) +
          pieces(LONG_TEXT.slice(0, 1_000), 40)
            .map((content) => chatEvent({ content }))
            .join(""),
        toolDelta(`{"note":"${FLAGGED}"}`, true),
        ...pieces(LONG_TEXT.slice(1_000, 1_400), 40).map((content) => chatEvent({ content })),
        chatEvent({}, "tool_calls"),
        "data: [DONE]\n\n",
      ],
      rows: { aliyun: (u) => aliyun(u, 200), azure: (u) => azure(u, 1_000) },
    },
    // A reasoning model: reasoning, a short answer start, more reasoning.
    "pm-reasoning": {
      writes: [
        chatEvent({ role: "assistant" }) +
          ["Let me think. ", "The report is long. ", "Summarise it. "].map(reasoning).join("") +
          chatEvent({ content: "The report " }) +
          reasoning("Then the detail."),
        ...pieces(CLEAN_TEXT, 30).map((content) => chatEvent({ content })),
        chatEvent({}, "stop"),
        "data: [DONE]\n\n",
      ],
      rows: { pii: () => ({ kind: "pii", ...MASKERS_ROW }) },
      gated: true,
    },
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [alias, c] of Object.entries(cases)) {
      if (c.gated) gates[alias] = gate();
      const up = await startOpenAiUpstream({
        rawStreamFrames: c.writes,
        ...(c.gated ? { afterFirstEvent: gates[alias]!.wait } : {}),
      });
      upstreams.push(up);
      const pk = await seed.createProviderKey({ display_name: `${alias}-pk`, api_key: "sk-mock", api_base: `${up.baseUrl}/v1` });
      const model = await seed.createModel({
        display_name: alias,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });
      calls[alias] = {};
      for (const [member, row] of Object.entries(c.rows)) {
        const service = await startModeration();
        services.push(service);
        calls[alias]![member] = service.texts;
        const g = await seed.createGuardrail(
          { name: `${alias}-${member}`, enabled: true, hook_point: "output", ...row(service.url) },
          { attach: false },
        );
        await seed.attachGuardrailToModel(g.id, model.id);
      }
    }
    await seed.createApiKey({ key_hash: hash(CALLER), allowed_models: Object.keys(cases) });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    for (const g of Object.values(gates)) g.open();
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
    await Promise.all(services.map((s) => s.close()));
  });

  const chat = (model: string) =>
    fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model, messages: [{ role: "user", content: "report" }], stream: true }),
    });

  test("pii + Azure: nothing goes out until Azure's own window scans clean", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pm-wait");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    // 800 chars are with the gateway: past pii's window, short of Azure's.
    expect(await sse.until((ev) => chatText(ev).length > 0, 1_500)).toBe(false);
    expect(calls["pm-wait"]!.azure).toHaveLength(0);
    gates["pm-wait"]!.open();
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    expect(chatText(sse.events)).toBe(MIXED_MASKED);
    // Azure is called once per its own 1,000-char window, not per pii's 256.
    expect(calls["pm-wait"]!.azure).toHaveLength(Math.ceil(MIXED_TEXT.length / 1_000));
    expect(calls["pm-wait"]!.azure!.join("")).toBe(MIXED_TEXT);
  });

  test("pii + Azure: text goes out once Azure's window scans clean, before the upstream ends", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pm-early");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    // 1,200 chars are with the gateway: Azure's first window is full.
    expect(await sse.until((ev) => chatText(ev).length >= 200, 10_000)).toBe(true);
    // No further than Azure scanned.
    expect(chatText(sse.events).length).toBeLessThanOrEqual(1_000);
    expect(MIXED_MASKED.startsWith(chatText(sse.events))).toBe(true);
    gates["pm-early"]!.open();
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    expect(chatText(sse.events)).toBe(MIXED_MASKED);
    expect(calls["pm-early"]!.azure).toHaveLength(Math.ceil(MIXED_TEXT.length / 1_000));
  });

  test("a monitor-mode row does not hold text back", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pm-monitor");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    // pii's windows release while the monitor row's 10,000-char window is far
    // from full.
    expect(await sse.until((ev) => chatText(ev).length >= 200, 10_000)).toBe(true);
    gates["pm-monitor"]!.open();
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    expect(chatText(sse.events)).toBe(MIXED_MASKED);
    // It observed the whole response on its own 10,000-char window: once,
    // at the end, not once per pii window.
    expect(calls["pm-monitor"]!.azure).toHaveLength(1);
    expect(calls["pm-monitor"]!.azure![0]).toBe(MIXED_TEXT);
  });

  test("Aliyun (2,000) + Azure (10,000): each called at its own cadence", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pm-two-remote");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    expect(chatText(sse.events)).toBe(LONG_TEXT);
    const { aliyun: aliyunCalls, azure: azureCalls } = calls["pm-two-remote"]!;
    expect(aliyunCalls).toHaveLength(Math.ceil(LONG_TEXT.length / 2_000));
    expect(azureCalls).toHaveLength(Math.ceil(LONG_TEXT.length / 10_000));
    expect(aliyunCalls!.join("")).toBe(LONG_TEXT);
    expect(azureCalls!.join("")).toBe(LONG_TEXT);
  });

  test("a tool call goes out only after every member has scanned its arguments", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pm-tool");
    expect(res.status).toBe(200);
    const wire = await res.text();
    // Azure's first window went out; the call it flags at the end never did.
    const events = wire
      .split("\n\n")
      .map((f) => f.replace(/^data: ?/, ""))
      .filter((e) => e.startsWith("{") && !e.includes('"error"'));
    expect(chatText(events).startsWith(LONG_TEXT.slice(0, 1_000))).toBe(true);
    expect(wire).not.toContain(FLAGGED);
    expect(wire).toContain('"error"');
    expect(wire).not.toContain("[DONE]");
  });

  test("reasoning deltas reach the caller before any content window fills", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await chat("pm-reasoning");
    expect(res.status).toBe(200);
    const sse = new SseReader(res.body!.getReader());
    const reasoningText = (events: string[]) =>
      events
        .filter((e) => e !== "[DONE]")
        .map((e) => JSON.parse(e) as { choices?: { delta?: { reasoning_content?: string } }[] })
        .map((e) => e.choices?.[0]?.delta?.reasoning_content ?? "")
        .join("");
    const ahead = "Let me think. The report is long. Summarise it. ";
    expect(await sse.until((ev) => reasoningText(ev) === ahead, 10_000), JSON.stringify(sse.events)).toBe(true);
    // The answer has started but fills no window: it, and the reasoning
    // after it, are still held.
    expect(await sse.until((ev) => chatText(ev).length > 0 || reasoningText(ev) !== ahead, 1_000)).toBe(false);
    gates["pm-reasoning"]!.open();
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    expect(chatText(sse.events)).toBe(`The report ${CLEAN_TEXT}`);
    expect(reasoningText(sse.events)).toBe(`${ahead}Then the detail.`);
    // The reasoning held behind the answer's start follows it.
    const firstContent = sse.events.findIndex((e) => e !== "[DONE]" && chatText([e]).length > 0);
    const lateReasoning = sse.events.findIndex((e) => e.includes("Then the detail."));
    expect(firstContent).toBeLessThan(lateReasoning);
  });
});
