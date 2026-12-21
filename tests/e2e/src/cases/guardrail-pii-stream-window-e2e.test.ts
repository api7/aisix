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

// E2E: a `kind: pii` OUTPUT guardrail in its default `window` streaming mode
// releases a streamed response window by window instead of holding it until
// the model finishes, and still masks (or blocks on) a value split across
// chunks and windows as a whole — on /v1/chat/completions and on the native
// Gemini streamGenerateContent passthrough, whose frames are re-rendered from
// the upstream's own candidates. `stream_processing_mode: buffer_full` keeps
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
  const cases: Record<string, { writes: string[]; guard: Record<string, unknown>; gemini?: boolean; gated?: boolean }> = {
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
        api_base: c.gemini ? `${up.baseUrl}/v1beta` : `${up.baseUrl}/v1`,
        ...(c.gemini ? { apis: { gemini: {} } } : {}),
      });
      const model = await seed.createModel({
        display_name: alias,
        provider: "openai",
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
