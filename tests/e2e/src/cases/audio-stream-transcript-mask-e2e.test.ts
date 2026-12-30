import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  decodedTextFor,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a streamed transcription masked by an output PII row, under both
// stream processing modes: `window` (released window by window) and
// `buffer_full` (held whole, then masked).
//
// A stream carries its transcript in several frames: text deltas (a value
// can be split across two of them), and the terminal
// `transcript.text.done` repeating the whole text. A diarized stream
// (`gpt-4o-transcribe-diarize`, `response_format: diarized_json`) tags each
// delta with its segment and adds a `transcript.text.segment` event
// repeating each finished segment with its speaker and timing. The email the
// row masks must reach the caller masked in every frame, be counted once,
// and be captured masked.
//
// An upstream that streams the segments alone (no deltas), one whose
// segments trim the whitespace their deltas carry, one that sends a segment
// again with different text, and one whose `done` text differs from its
// deltas are held to the same rule. So is an OpenAI-compatible server that
// streams the transcript as chat-style chunks (`transcription.chunk`, each
// piece in `choices[].delta.content`), ending on a usage-only chunk and
// `[DONE]`.

const KEY = "sk-audio-stream-transcript-mask-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aisix-e2e-obs";
const LOGSTORE = "audio-stream-transcript-mask";

const EMAIL = "diarize-probe@example.com";
const MASKED = "[EMAIL_REDACTED]";

const USAGE = { type: "tokens", input_tokens: 12, output_tokens: 34, total_tokens: 46 };

interface Segment {
  id: string;
  speaker: string;
  // The segment's text, as the deltas that stream it.
  deltas: string[];
}

const SEGMENTS: Segment[] = [
  { id: "seg_0", speaker: "A", deltas: ["Hello, this is ", "the support line. "] },
  { id: "seg_1", speaker: "B", deltas: ["Please write to ", "diarize-probe@exa", "mple.com today. "] },
  { id: "seg_2", speaker: "A", deltas: ["Thanks, I will ", "do that right away."] },
];
const segText = (s: Segment) => s.deltas.join("");
const WHOLE = SEGMENTS.map(segText).join("");

const frame = (e: object) => `data: ${JSON.stringify(e)}\n\n`;
const segmentEvent = (s: Segment, i: number) => ({
  type: "transcript.text.segment",
  id: s.id,
  speaker: s.speaker,
  start: i,
  end: i + 1,
  text: segText(s),
});
const doneEvent = { type: "transcript.text.done", text: WHOLE, usage: USAGE };

// The documented shape: each segment's deltas, then the segment, then done.
const DIARIZED = [
  ...SEGMENTS.flatMap((s, i) => [
    ...s.deltas.map((delta) => frame({ type: "transcript.text.delta", delta, segment_id: s.id })),
    frame(segmentEvent(s, i)),
  ]),
  frame(doneEvent),
];
const SEGMENTS_ONLY = [...SEGMENTS.map((s, i) => frame(segmentEvent(s, i))), frame(doneEvent)];

// Deltas that open each segment with a space; the segments trim it.
const SPACED = SEGMENTS.map((s) => ({ ...s, deltas: [` ${s.deltas[0]}`, ...s.deltas.slice(1)] }));
const TRIMMED = [
  ...SPACED.flatMap((s, i) => [
    ...s.deltas.map((delta) => frame({ type: "transcript.text.delta", delta, segment_id: s.id })),
    frame({ ...segmentEvent(s, i), text: segText(s).trim() }),
  ]),
  frame({ ...doneEvent, text: SPACED.map(segText).join("") }),
];

// A segment the upstream sends again with text its deltas never carried.
const RESENT = [
  frame({ type: "transcript.text.delta", delta: "Please write to me.", segment_id: "seg_0" }),
  frame({ type: "transcript.text.segment", id: "seg_0", speaker: "A", start: 0, end: 1, text: "Please write to me." }),
  frame({ type: "transcript.text.segment", id: "seg_0", speaker: "A", start: 0, end: 1, text: `Please write to ${EMAIL}.` }),
  frame({ ...doneEvent, text: "Please write to me." }),
];

// A plain (not diarized) stream splitting the email across two deltas.
const SPLIT = [
  frame({ type: "transcript.text.delta", delta: "Please write to diarize-probe@exa" }),
  frame({ type: "transcript.text.delta", delta: "mple.com today." }),
  frame({ ...doneEvent, text: `Please write to ${EMAIL} today.` }),
];

// A `done` carrying text its deltas never did.
const DONE_DIFFERS = [
  frame({ type: "transcript.text.delta", delta: "Please write to me." }),
  frame({ ...doneEvent, text: `Please write to ${EMAIL}.` }),
];

// A `done` trimming the whitespace around its deltas' text.
const DONE_TRIMMED = [
  frame({ type: "transcript.text.delta", delta: " Please write to diarize-probe@exa" }),
  frame({ type: "transcript.text.delta", delta: "mple.com today. " }),
  frame({ ...doneEvent, text: `Please write to ${EMAIL} today.` }),
];

// Chat-style chunks splitting the email across two of them.
const chunkEvent = (content: string) => ({
  id: "trsc-1",
  object: "transcription.chunk",
  created: 1,
  model: "chunk-transcriber",
  choices: [{ delta: { content }, finish_reason: null, stop_reason: null }],
});
const CHUNKS = [
  frame(chunkEvent("Please write to diarize-probe@exa")),
  frame(chunkEvent("mple.com today.")),
  frame({
    id: "trsc-1",
    object: "transcription.chunk",
    created: 1,
    model: "chunk-transcriber",
    choices: [],
    usage: { prompt_tokens: 12, completion_tokens: 34, total_tokens: 46 },
  }),
  "data: [DONE]\n\n",
];

// Mistral's events: a delta carries its text in `text`, and the deltas are
// repeated by the segments (which have no id) and by `transcription.done`.
const MISTRAL = [
  frame({ type: "transcription.language", audio_language: "en" }),
  frame({ type: "transcription.text.delta", text: "Please write to diarize-probe@exa" }),
  frame({ type: "transcription.text.delta", text: "mple.com today." }),
  frame({ type: "transcription.segment", text: `Please write to ${EMAIL} today.`, start: 0, end: 2, speaker_id: null }),
  frame({
    type: "transcription.done",
    model: "voxtral-mini-latest",
    text: `Please write to ${EMAIL} today.`,
    language: "en",
    segments: [{ type: "transcription_segment", text: `Please write to ${EMAIL} today.`, start: 0, end: 2 }],
    usage: { prompt_tokens: 12, completion_tokens: 34, total_tokens: 46, prompt_audio_seconds: 2 },
  }),
];

const STREAMS: Record<string, string[]> = {
  "voxtral-mini-latest": MISTRAL,
  "chunk-transcriber": CHUNKS,
  "split-email-transcriber": SPLIT,
  "done-differs-transcriber": DONE_DIFFERS,
  "done-trimmed-transcriber": DONE_TRIMMED,
  "gpt-4o-transcribe-diarize": DIARIZED,
  "segments-only-transcriber": SEGMENTS_ONLY,
  "trimmed-segment-transcriber": TRIMMED,
  "resent-segment-transcriber": RESENT,
};

async function startAudioUpstream(): Promise<{ url: string; close(): Promise<void> }> {
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const form = Buffer.concat(chunks).toString("latin1");
      const model = /name="model"\r\n\r\n([^\r]*)\r\n/.exec(form)?.[1] ?? "";
      const stream = STREAMS[model.replace("cut:", "")];
      if (req.url?.startsWith("/v1/audio/transcriptions") && stream) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        void (async () => {
          // `cut:` drops the connection before the last event.
          for (const f of model.startsWith("cut:") ? stream.slice(0, -1) : stream) {
            res.write(f);
            await new Promise((r) => setTimeout(r, 5));
          }
          if (model.startsWith("cut:")) {
            setTimeout(() => res.destroy(), 200);
            return;
          }
          res.end();
        })();
        return;
      }
      res.writeHead(404, { "content-type": "application/json" });
      res.end("{}");
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = (server.address() as { port: number }).port;
  return {
    url: `http://127.0.0.1:${port}/v1`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

type Event = Record<string, unknown>;
const events = (body: string): Event[] =>
  body
    .split("\n\n")
    .map((f) => f.split("\n").find((l) => l.startsWith("data: "))?.slice(6))
    .filter((p): p is string => !!p && p !== "[DONE]")
    .map((p) => JSON.parse(p) as Event);

// What this script masks, only running it tells.
const SCRIPT_MASK = `export function checkOutput(ctx) {
  return { action: "mask", segments: ctx.segments.map((t) => t.replaceAll("${EMAIL}", "[CUSTOM]")) };
}`;

const MODES = {
  window: { window_size: 24, window_overlap_size: 4 },
  buffer_full: { stream_processing_mode: "buffer_full" },
} as const;
type Mode = keyof typeof MODES;
const BASES = {
  "audio-diarized": "gpt-4o-transcribe-diarize",
  "audio-segments-only": "segments-only-transcriber",
  "audio-trimmed-segment": "trimmed-segment-transcriber",
  "audio-resent-segment": "resent-segment-transcriber",
  "audio-split-email": "split-email-transcriber",
  "audio-done-differs": "done-differs-transcriber",
  "audio-done-trimmed": "done-trimmed-transcriber",
  "audio-chunks": "chunk-transcriber",
  "audio-mistral": "voxtral-mini-latest",
} as const;
type Base = keyof typeof BASES;
const MODE_NAMES = Object.keys(MODES) as Mode[];
const each = (...bases: Base[]): [string, Mode][] =>
  bases.flatMap((b) => MODE_NAMES.map((m): [string, Mode] => [`${b}-${m}`, m]));

describe("a streamed transcription under an output PII mask row", () => {
  let app: SpawnedApp | undefined;
  let upstream: Awaited<ReturnType<typeof startAudioUpstream>> | undefined;
  let sls: MockSls | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startAudioUpstream();
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });

    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-audio-stream-transcript-mask",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "full",
    });

    const pk = await seed.createProviderKey({
      display_name: "audio-stream-transcript-mask-up",
      api_key: "sk-mock-upstream",
      api_base: upstream.url,
    });
    for (const mode of MODE_NAMES) {
      const guard = await seed.createGuardrail(
        {
          name: `audio-transcript-mask-pii-${mode}`,
          enabled: true,
          hook_point: "output",
          kind: "pii",
          detectors: [{ type: "email", action: "mask" }],
          ...MODES[mode],
        },
        { attach: false },
      );
      for (const [base, upstreamModel] of Object.entries(BASES)) {
        const model = await seed.createModel({
          display_name: `${base}-${mode}`,
          provider: "openai",
          model_name: upstreamModel,
          provider_key_id: pk.id,
        });
        await seed.attachGuardrailToModel(guard.id, model.id);
      }
    }

    const scripted = await seed.createGuardrail(
      {
        name: "audio-transcript-mask-script",
        enabled: true,
        hook_point: "output",
        kind: "custom",
        output_fail_open: false,
        timeout_ms: 5000,
        window_size: 4000,
        script: SCRIPT_MASK,
      },
      { attach: false },
    );
    for (const [name, upstreamModel] of [
      ["audio-script", "split-email-transcriber"],
      ["audio-script-cut", "cut:split-email-transcriber"],
    ]) {
      const model = await seed.createModel({
        display_name: name, provider: "openai", model_name: upstreamModel, provider_key_id: pk.id,
      });
      await seed.attachGuardrailToModel(scripted.id, model.id);
    }

    // Seeded last: this key authenticating implies the whole seed set landed.
    await seed.createApiKey({ key_hash: sha256(KEY), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await sls?.close();
  });

  const transcribe = (model: string): Promise<Response> =>
    fetch(`${app!.proxyUrl}/v1/audio/transcriptions`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${KEY}`,
        "content-type": "multipart/form-data; boundary=b",
      },
      body:
        `--b\r\nContent-Disposition: form-data; name="model"\r\n\r\n${model}\r\n` +
        `--b\r\nContent-Disposition: form-data; name="stream"\r\n\r\ntrue\r\n` +
        `--b\r\nContent-Disposition: form-data; name="response_format"\r\n\r\ndiarized_json\r\n` +
        `--b\r\nContent-Disposition: form-data; name="file"; filename="a.mp3"\r\n` +
        `Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n`,
    });

  const maskedSegment = segText(SEGMENTS[1]!).replace(EMAIL, MASKED);

  test.for(each("audio-diarized", "audio-segments-only"))(
    "%s: the email is masked in every carrier, counted once and captured masked",
    async ([model], ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const from = sls.requests.length;

      const res = await transcribe(model);
      expect(res.status).toBe(200);
      const body = await res.text();
      expect(body, "no carrier reaches the caller unmasked").not.toContain(EMAIL);
      expect(body).not.toContain("diarize-probe@exa");

      const ev = events(body);
      const segments = ev.filter((e) => e.type === "transcript.text.segment");
      expect(segments.map((s) => [s.id, s.speaker])).toEqual(SEGMENTS.map((s) => [s.id, s.speaker]));
      expect(segments[0]!.text).toBe(segText(SEGMENTS[0]!));
      expect(segments[1]!.text).toBe(maskedSegment);
      expect(segments[2]!.text).toBe(segText(SEGMENTS[2]!));

      const deltas = ev.filter((e) => e.type === "transcript.text.delta").map((e) => e.delta as string);
      const done = ev.find((e) => e.type === "transcript.text.done");
      expect(done?.text).toBe(WHOLE.replace(EMAIL, MASKED));
      if (model.startsWith("audio-diarized-")) {
        expect(deltas.join("")).toBe(WHOLE.replace(EMAIL, MASKED));
      } else {
        expect(deltas).toEqual([]);
      }

      const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === model, model);
      expect(row.get("status_code")).toBe("200");
      expect(JSON.parse(row.get("redacted_entity_counts") ?? "{}")).toEqual({ email: 1 });
      const captured = decodedTextFor(sls, LOGSTORE, from);
      expect(captured).toContain(MASKED);
      expect(captured).not.toContain(EMAIL);
    },
  );

  test.for(each("audio-trimmed-segment"))(
    "%s: a segment trimming its deltas' whitespace is their repeat: masked, counted once",
    async ([model], ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const from = sls.requests.length;

      const res = await transcribe(model);
      expect(res.status).toBe(200);
      const body = await res.text();
      expect(body).not.toContain(EMAIL);
      const ev = events(body);
      const segments = ev.filter((e) => e.type === "transcript.text.segment");
      expect(segments.map((s) => s.text)).toEqual(SPACED.map((s) => segText(s).trim().replace(EMAIL, MASKED)));
      const deltas = ev.filter((e) => e.type === "transcript.text.delta").map((e) => e.delta as string);
      expect(deltas.join("")).toBe(SPACED.map(segText).join("").replace(EMAIL, MASKED));

      const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === model, model);
      expect(JSON.parse(row.get("redacted_entity_counts") ?? "{}")).toEqual({ email: 1 });
      const captured = decodedTextFor(sls, LOGSTORE, from);
      expect(captured).toContain(MASKED);
      expect(captured).not.toContain(EMAIL);
  },
  );

  test.for(each("audio-resent-segment"))(
    "%s: a segment sent again with new text is scanned: the email in it is masked",
    async ([model], ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();

      const res = await transcribe(model);
      expect(res.status).toBe(200);
      const body = await res.text();
      expect(body).not.toContain(EMAIL);
      const segments = events(body).filter((e) => e.type === "transcript.text.segment");
      expect(segments.map((s) => s.text)).toEqual(["Please write to me.", `Please write to ${MASKED}.`]);

      const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === model, model);
      expect(JSON.parse(row.get("redacted_entity_counts") ?? "{}")).toEqual({ email: 1 });
  },
  );

  test.for(each("audio-split-email"))(
    "%s: an email split across two deltas is masked in the deltas and in done, counted once",
    async ([model], ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const from = sls.requests.length;

      const res = await transcribe(model);
      expect(res.status).toBe(200);
      const body = await res.text();
      expect(body).not.toContain("diarize-probe@exa");
      const ev = events(body);
      const deltas = ev.filter((e) => e.type === "transcript.text.delta").map((e) => e.delta as string);
      expect(deltas.join("")).toBe(`Please write to ${MASKED} today.`);
      expect(ev.find((e) => e.type === "transcript.text.done")?.text).toBe(`Please write to ${MASKED} today.`);

      const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === model, model);
      expect(row.get("status_code")).toBe("200");
      expect(JSON.parse(row.get("redacted_entity_counts") ?? "{}")).toEqual({ email: 1 });
      const captured = decodedTextFor(sls, LOGSTORE, from);
      expect(captured).toContain(MASKED);
      expect(captured).not.toContain("diarize-probe@exa");
    },
  );

  test.for(each("audio-done-differs", "audio-done-trimmed"))(
    "%s: a done whose text is not its deltas' text never goes out unmasked",
    async ([model], ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();

      const res = await transcribe(model);
      expect(res.status).toBe(200);
      const body = await res.text();
      expect(body).not.toContain(EMAIL);
      const done = events(body).find((e) => e.type === "transcript.text.done");
      expect(done?.text).toBe(
        model.startsWith("audio-done-differs-") ? `Please write to ${MASKED}.` : `Please write to ${MASKED} today.`,
      );

      const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === model, model);
      expect(JSON.parse(row.get("redacted_entity_counts") ?? "{}")).toEqual({ email: 1 });
    },
  );

  test.concurrent.for([
    { model: "audio-script", cut: false, status: "200", captured: "Please write to [CUSTOM] today." },
    { model: "audio-script-cut", cut: true, status: "502", captured: "" },
  ])("$model: a transcript is captured only once a script masked it", async ({ model, cut, status, captured }, ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await transcribe(model);
    let body = "";
    const aborted = await (async () => {
      const decoder = new TextDecoder();
      for await (const chunk of res.body!) body += decoder.decode(chunk, { stream: true });
    })().then(() => false, () => true);
    expect(aborted, body).toBe(cut);
    expect(body).not.toContain(EMAIL);
    if (!cut) expect(events(body).find((e) => e.type === "transcript.text.done")?.text).toBe(captured);
    const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === model, model);
    expect(row.get("status_code")).toBe(status);
    expect(row.get("response") ?? "").toBe(captured);
  });

  test.for(each("audio-mistral"))(
    "%s: the email is masked in every one of Mistral's events",
    async ([model], ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const from = sls.requests.length;
      const res = await transcribe(model);
      const body = await res.text();
      expect(res.status, body).toBe(200);
      const masked = `Please write to ${MASKED} today.`;
      const ev = events(body);
      expect(ev.filter((e) => e.type === "transcription.text.delta").map((e) => e.text).join("")).toBe(masked);
      expect(ev.filter((e) => e.type === "transcription.segment").map((e) => e.text)).toEqual([masked]);
      const done = ev.find((e) => e.type === "transcription.done") as { text: string; segments: { text: string }[] };
      expect(done.text).toBe(masked);
      expect(done.segments.map((s) => s.text)).toEqual([masked]);

      const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === model, model);
      expect(JSON.parse(row.get("redacted_entity_counts") ?? "{}")).toEqual({ email: 1 });
      const captured = decodedTextFor(sls, LOGSTORE, from);
      expect(captured).toContain(MASKED);
      expect(captured).not.toContain(EMAIL);
    },
  );

  test.for(each("audio-chunks"))(
    "%s: chat-style chunks are read as the transcript: an email split across two is masked, counted once",
    async ([model], ctx) => {
      if (!etcdReachable || !app || !sls) return ctx.skip();
      const from = sls.requests.length;

      const res = await transcribe(model);
      expect(res.status).toBe(200);
      const body = await res.text();
      expect(body, "no chunk reaches the caller unscanned").not.toContain("diarize-probe@exa");
      const content = events(body)
        .flatMap((e) => (e.choices as Array<{ delta?: { content?: string } }> | undefined) ?? [])
        .map((c) => c.delta?.content ?? "")
        .join("");
      expect(content).toBe(`Please write to ${MASKED} today.`);

      const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === model, model);
      expect(row.get("status_code")).toBe("200");
      expect(JSON.parse(row.get("redacted_entity_counts") ?? "{}")).toEqual({ email: 1 });
      const captured = decodedTextFor(sls, LOGSTORE, from);
      expect(captured).toContain(MASKED);
      expect(captured).not.toContain("diarize-probe@exa");
    },
  );
});
