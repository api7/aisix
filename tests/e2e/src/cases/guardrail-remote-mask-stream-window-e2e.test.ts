import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  BARE_MASK_MARKER,
  EtcdClient,
  MASK_MARKER,
  ProxyClient,
  SeedClient,
  spawnApp,
  startAigMock,
  startOpenAiUpstream,
  waitConfigPropagation,
  type AigMock,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: an `aliyun_ai_guardrail` or `custom` OUTPUT guardrail in `window`
// streaming mode that answers `mask` on a window of a streamed chat response
// gets its rewrite in place of the original, and the stream goes on: the
// client receives the masked text, never the original, and no error frame.
// A value split across the guardrail's window boundary is masked whole (its
// overlap covers the value), a `pii` row beside it masks too, and a mask that
// comes back with nothing to rewrite with refuses the stream instead of
// releasing the original.
//
// The Aliyun service is the mock green-cip endpoint: it answers `mask` with
// `Ext.Desensitization` (the submitted content, marker replaced) for text
// carrying MASK_MARKER, and `mask` without one for BARE_MASK_MARKER.

const CALLER = "sk-remote-mask-window-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const FILLER = "The quarterly report covers revenue, staffing and plans. ";
const CUSTOM_MARKER = "custmaskmarker";
const EMAIL = "jane.doe@example.com";

const chatEvent = (delta: Record<string, unknown>, finish: string | null = null) =>
  `data: ${JSON.stringify({
    id: "chatcmpl-remote-mask",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  })}\n\n`;
const pieces = (text: string, n: number) =>
  Array.from({ length: Math.ceil(text.length / n) }, (_, i) => text.slice(i * n, (i + 1) * n));
/** Chat SSE writes: the first `head` pieces of `text` in the first write, then one per piece. */
const chatWrites = (text: string, n: number, head: number) => {
  const events = pieces(text, n).map((content) => chatEvent({ content }));
  return [
    chatEvent({ role: "assistant" }) + events.slice(0, head).join(""),
    ...events.slice(head),
    chatEvent({}, "stop"),
    "data: [DONE]\n\n",
  ];
};

function gate(): { wait: Promise<void>; open: () => void } {
  let open!: () => void;
  const wait = new Promise<void>((resolve) => (open = resolve));
  return { wait, open };
}

/** The `data:` payloads of an SSE body read so far. */
class SseReader {
  private buf = "";
  private readonly decoder = new TextDecoder();
  private inflight: Promise<ReadableStreamReadResult<Uint8Array>> | undefined;
  readonly events: string[] = [];
  done = false;
  constructor(private readonly reader: ReadableStreamDefaultReader<Uint8Array>) {}

  /** Read until `pred` holds, the body ends, or `ms` pass. */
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
      if (next.done) {
        this.done = true;
        continue;
      }
      this.buf += this.decoder.decode(next.value, { stream: true });
      let i: number;
      while ((i = this.buf.indexOf("\n\n")) >= 0) {
        const data = this.buf
          .slice(0, i)
          .split("\n")
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).trimStart())
          .join("\n");
        this.buf = this.buf.slice(i + 2);
        if (data) this.events.push(data);
      }
    }
    return true;
  }
}

const chatText = (events: string[]) =>
  events
    .filter((e) => e !== "[DONE]")
    .map((e) => JSON.parse(e) as { choices?: { delta?: { content?: string } }[] })
    .map((e) => e.choices?.[0]?.delta?.content ?? "")
    .join("");
const errorFrames = (events: string[]) =>
  events.filter((e) => e !== "[DONE]" && (JSON.parse(e) as { error?: unknown }).error !== undefined);

// Masks CUSTOM_MARKER in every segment it is given.
const CUSTOM_SCRIPT = `
export async function checkOutput(ctx) {
  if (!ctx.segments.some((s) => s.includes(${JSON.stringify(CUSTOM_MARKER)}))) return { action: "none" };
  return { action: "mask", segments: ctx.segments.map((s) => s.replaceAll(${JSON.stringify(CUSTOM_MARKER)}, "[CUSTOM]")) };
}
`;

describe("a remote guardrail's mid-stream mask is written into the streamed response", () => {
  let app: SpawnedApp | undefined;
  let aig: AigMock | undefined;
  const upstreams: OpenAiUpstream[] = [];
  const gates: Record<string, ReturnType<typeof gate>> = {};

  const AIG_TEXT = `${FILLER}The account is ${MASK_MARKER} as on file. ${FILLER.repeat(4)}`;
  const CUSTOM_TEXT = `${FILLER}The account is ${CUSTOM_MARKER} as on file. ${FILLER.repeat(4)}`;
  // The marker starts at char 35: the window of 40 chars ends inside it.
  const STRADDLE_TEXT = `${"x".repeat(34)} ${MASK_MARKER} ${FILLER.repeat(3)}`;
  const CHAIN_TEXT = `${FILLER}Write to ${EMAIL} about ${MASK_MARKER} today. ${FILLER.repeat(3)}`;
  const BARE_TEXT = `${FILLER.repeat(2)}The account is ${BARE_MASK_MARKER} as on file. ${FILLER.repeat(2)}`;

  const aliyunRow = (name: string) => ({
    name,
    enabled: true,
    kind: "aliyun_ai_guardrail",
    hook_point: "output",
    region: "cn-shanghai",
    endpoint: aig!.baseUrl,
    access_key_id: "LTAI_E2E",
    access_key_secret: "e2e-secret",
    stream_processing_mode: "window",
    window_size: 40,
    window_overlap_size: 16,
  });
  // model alias → [upstream writes, guardrail rows, gated?]
  const cases = (): Record<string, { writes: string[]; rows: Record<string, unknown>[]; gated?: boolean }> => ({
    // (a) the first write fills several windows; the upstream then waits.
    "rm-aliyun": { writes: chatWrites(AIG_TEXT, 9, 20), rows: [aliyunRow("rm-aliyun-g")], gated: true },
    // (b) the same for a script that masks.
    "rm-custom": {
      writes: chatWrites(CUSTOM_TEXT, 9, 20),
      rows: [
        {
          name: "rm-custom-g",
          enabled: true,
          kind: "custom",
          hook_point: "output",
          script: CUSTOM_SCRIPT,
          timeout_ms: 5000,
          stream_processing_mode: "window",
          window_size: 40,
          window_overlap_size: 16,
        },
      ],
      gated: true,
    },
    // (c) the value straddles the guardrail's window boundary.
    "rm-straddle": { writes: chatWrites(STRADDLE_TEXT, 7, 1000), rows: [aliyunRow("rm-straddle-g")] },
    // (d) pii and Aliyun on one model.
    "rm-chain": {
      writes: chatWrites(CHAIN_TEXT, 9, 1000),
      rows: [
        {
          name: "rm-chain-pii",
          enabled: true,
          kind: "pii",
          hook_point: "output",
          detectors: [{ type: "email", action: "mask" }],
        },
        aliyunRow("rm-chain-aliyun"),
      ],
    },
    // (e) `mask` with nothing to rewrite with.
    "rm-bare": { writes: chatWrites(BARE_TEXT, 9, 1000), rows: [aliyunRow("rm-bare-g")] },
  });

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    aig = await startAigMock();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const all = cases();
    for (const [alias, c] of Object.entries(all)) {
      if (c.gated) gates[alias] = gate();
      const up = await startOpenAiUpstream({
        rawStreamFrames: c.writes,
        ...(c.gated ? { afterFirstEvent: gates[alias]!.wait } : {}),
      });
      upstreams.push(up);
      const pk = await seed.createProviderKey({
        display_name: `${alias}-pk`,
        api_key: "sk-mock",
        api_base: `${up.baseUrl}/v1`,
      });
      const model = await seed.createModel({
        display_name: alias,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });
      for (const [i, row] of c.rows.entries()) {
        const g = await seed.createGuardrail(row, { attach: false });
        await seed.attachGuardrailToModel(g.id, model.id, 100 + i);
      }
    }
    await seed.createApiKey({ key_hash: hash(CALLER), allowed_models: Object.keys(all) });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    for (const g of Object.values(gates)) g.open();
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
    await aig?.close();
  });

  const chat = async (model: string) => {
    const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model, messages: [{ role: "user", content: "report" }], stream: true }),
    });
    expect(res.status).toBe(200);
    return new SseReader(res.body!.getReader());
  };

  const masksMidStream = async (alias: string, text: string, marker: string, masked: string) => {
    const sse = await chat(alias);
    // The masked value reaches the client while the upstream still waits.
    const early = await sse.until((ev) => chatText(ev).includes(masked), 10_000);
    expect(early, `masked text before the upstream ended: ${JSON.stringify(chatText(sse.events))}`).toBe(true);
    expect(chatText(sse.events)).not.toContain(marker);
    gates[alias]!.open();
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    expect(errorFrames(sse.events)).toEqual([]);
    expect(chatText(sse.events)).toBe(text.replaceAll(marker, masked));
  };

  test("(a) an Aliyun AI Guardrail mask mid-stream reaches the client masked and the stream completes", async (ctx) => {
    if (!app) return ctx.skip();
    await masksMidStream("rm-aliyun", AIG_TEXT, MASK_MARKER, "[MASKED]");
    // The windows of the response were sent under its stable session id.
    const sessions = aig!.requests.filter((r) => r.content.includes(MASK_MARKER)).map((r) => r.sessionId);
    expect(sessions).toContain("chatcmpl-remote-mask");
  });

  test("(b) a custom script's mask mid-stream reaches the client masked and the stream completes", async (ctx) => {
    if (!app) return ctx.skip();
    await masksMidStream("rm-custom", CUSTOM_TEXT, CUSTOM_MARKER, "[CUSTOM]");
  });

  test("(c) a value split across the guardrail's window boundary is masked whole", async (ctx) => {
    if (!app) return ctx.skip();
    const before = aig!.requests.length;
    const sse = await chat("rm-straddle");
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    // A window did end inside the value.
    const windows = aig!.requests.slice(before).map((r) => r.content);
    expect(windows.some((w) => w.includes(MASK_MARKER.slice(0, 5)) && !w.includes(MASK_MARKER))).toBe(true);
    expect(errorFrames(sse.events)).toEqual([]);
    expect(chatText(sse.events)).toBe(STRADDLE_TEXT.replaceAll(MASK_MARKER, "[MASKED]"));
  });

  test("(d) a pii row and an Aliyun row on one model both mask", async (ctx) => {
    if (!app) return ctx.skip();
    const sse = await chat("rm-chain");
    expect(await sse.until((ev) => ev.includes("[DONE]"), 10_000)).toBe(true);
    expect(errorFrames(sse.events)).toEqual([]);
    expect(chatText(sse.events)).toBe(
      CHAIN_TEXT.replaceAll(MASK_MARKER, "[MASKED]").replaceAll(EMAIL, "[EMAIL_REDACTED]"),
    );
  });

  test("(e) a mask with nothing to rewrite with refuses the stream instead of releasing the value", async (ctx) => {
    if (!app) return ctx.skip();
    const sse = await chat("rm-bare");
    await sse.until(() => false, 10_000);
    expect(sse.done).toBe(true);
    const sent = chatText(sse.events);
    expect(sent).not.toContain(BARE_MASK_MARKER);
    // Earlier clean windows went out, then the refusal.
    expect(BARE_TEXT.startsWith(sent)).toBe(true);
    expect(sent.length).toBeGreaterThan(0);
    const errors = errorFrames(sse.events).map((e) => JSON.parse(e) as { error: { type?: string } });
    expect(errors.map((e) => e.error.type)).toEqual(["content_filter"]);
    expect(sse.events).not.toContain("[DONE]");
  });
});
