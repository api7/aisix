import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a streamed transcription held back whole for an output scan
// (`stream_processing_mode: buffer_full`) is bounded by the guardrail's
// `max_buffer_bytes`, like a held stream on every other route.
//
//   fail_closed → a transcript longer than the cap is refused, and none of
//                 it reaches the caller;
//   fail_open   → it is released unscanned, and the usage row says so;
//   under the cap → held, scanned and masked as before.
//
// Every transcript ends with an email the row masks whenever it scans, so
// a raw email proves the transcript went out unscanned.

const KEY = "sk-audio-stream-buffer-cap-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aisix-e2e-obs";
const LOGSTORE = "audio-stream-buffer-cap";

const CAP = 1_000;
const EMAIL = "cap-probe@example.com";
const MASKED = "[EMAIL_REDACTED]";
const TAIL = ` reach me at ${EMAIL}`;
// 30 pieces of 100 bytes: three times the cap.
const PIECES = Array.from({ length: 30 }, (_, i) => `${String(i).padStart(2, "0")}${"t".repeat(98)}`);

const USAGE = { type: "tokens", input_tokens: 12, output_tokens: 34, total_tokens: 46 };
const done = (texts: string[]) => ({ type: "transcript.text.done", text: texts.join(""), usage: USAGE });
const frames = (events: object[]): string[] => events.map((e) => `data: ${JSON.stringify(e)}\n\n`);
const deltaStream = (texts: string[]) =>
  frames([...texts.map((delta) => ({ type: "transcript.text.delta", delta })), done(texts)]);
// A diarized transcription streams its text as speaker segments. No
// `transcript.text.done` follows, so only the segments can trip the cap.
const segmentStream = (texts: string[]) =>
  frames(
    texts.map((text, i) => ({
      type: "transcript.text.segment",
      id: `seg_${i}`,
      speaker: "A",
      start: i,
      end: i + 1,
      text,
    })),
  );

// An OpenAI-compatible server streaming the transcript as chat-style chunks.
const chunkStream = (texts: string[]) =>
  frames([
    ...texts.map((content) => ({ object: "transcription.chunk", choices: [{ delta: { content } }] })),
    { object: "transcription.chunk", choices: [], usage: { prompt_tokens: 12, completion_tokens: 34, total_tokens: 46 } },
  ]);

const STREAMS: Record<string, string[]> = {
  "chunk-transcriber-long": chunkStream([...PIECES, TAIL]),
  "gpt-4o-transcribe-long": deltaStream([...PIECES, TAIL]),
  "gpt-4o-transcribe-diarize-long": segmentStream([...PIECES, TAIL]),
  "gpt-4o-transcribe-short": deltaStream(["hello", TAIL]),
};

interface AudioUpstream {
  url: string;
  close(): Promise<void>;
}

async function startAudioUpstream(): Promise<AudioUpstream> {
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const form = Buffer.concat(chunks).toString("latin1");
      const model = /name="model"\r\n\r\n([^\r]*)\r\n/.exec(form)?.[1] ?? "";
      const stream = STREAMS[model];
      if (req.url?.startsWith("/v1/audio/transcriptions") && stream) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        // One frame at a time, so the cap trips while the upstream is
        // still sending.
        void (async () => {
          for (const frame of stream) {
            res.write(frame);
            await new Promise((r) => setTimeout(r, 5));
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

describe("a held streamed transcription is bounded by max_buffer_bytes", () => {
  let app: SpawnedApp | undefined;
  let upstream: AudioUpstream | undefined;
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
      name: "sls-audio-stream-buffer-cap",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
    });

    const pk = await seed.createProviderKey({
      display_name: "audio-stream-buffer-cap-up",
      api_key: "sk-mock-upstream",
      api_base: upstream.url,
    });

    const guardrail = (name: string, onExceeded: string) =>
      seed.createGuardrail(
        {
          name,
          enabled: true,
          hook_point: "output",
          kind: "pii",
          detectors: [{ type: "email", action: "mask" }],
          max_buffer_bytes: CAP,
          on_buffer_exceeded: onExceeded,
          stream_processing_mode: "buffer_full",
        },
        { attach: false },
      );
    const failClosed = await guardrail("audio-cap-fail-closed", "fail_closed");
    const failOpen = await guardrail("audio-cap-fail-open", "fail_open");

    for (const [display, upstreamModel, guard] of [
      ["audio-cap-closed", "gpt-4o-transcribe-long", failClosed],
      ["audio-cap-open", "gpt-4o-transcribe-long", failOpen],
      ["audio-cap-closed-segments", "gpt-4o-transcribe-diarize-long", failClosed],
      ["audio-cap-closed-chunks", "chunk-transcriber-long", failClosed],
      ["audio-cap-under", "gpt-4o-transcribe-short", failClosed],
    ] as const) {
      const model = await seed.createModel({
        display_name: display,
        provider: "openai",
        model_name: upstreamModel,
        provider_key_id: pk.id,
      });
      await seed.attachGuardrailToModel(guard.id, model.id);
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
        `--b\r\nContent-Disposition: form-data; name="file"; filename="a.mp3"\r\n` +
        `Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n`,
    });

  const usageRow = (model: string) =>
    waitForSlsLog(sls!, LOGSTORE, (l) => l.get("requested_model") === model, `a usage row for ${model}`);

  test("fail_closed refuses a transcript longer than the cap", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();

    const res = await transcribe("audio-cap-closed");
    expect(res.status).toBe(422);
    const text = await res.text();
    const body = JSON.parse(text) as { error: { type: string; message: string } };
    expect(body.error.type).toBe("content_filter");
    expect(body.error.message).toContain("output_buffer_exceeded");
    expect(text, "nothing held reaches the caller").not.toContain(PIECES[0]);

    const row = await usageRow("audio-cap-closed");
    expect(row.get("status_code")).toBe("422");
    expect(row.get("guardrail_blocked")).toBe("true");
  });

  test("fail_open releases a transcript longer than the cap unscanned and records it", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();

    const res = await transcribe("audio-cap-open");
    expect(res.status).toBe(200);
    const body = await res.text();
    expect(body).not.toContain("output_buffer_exceeded");
    expect(body).toContain(PIECES[0]);
    expect(body).toContain(PIECES[29]);
    expect(body, "released unscanned, so the mask never ran").toContain(EMAIL);
    expect(body).toContain("transcript.text.done");

    const row = await usageRow("audio-cap-open");
    expect(row.get("status_code")).toBe("200");
    expect(row.get("guardrail_bypassed_reason")).toBe("output_buffer_exceeded");
    expect(row.get("prompt_tokens")).toBe(String(USAGE.input_tokens));
    expect(row.get("completion_tokens")).toBe(String(USAGE.output_tokens));
  });

  test("fail_closed counts a diarized transcript's segments toward the cap", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();

    const res = await transcribe("audio-cap-closed-segments");
    expect(res.status).toBe(422);
    const text = await res.text();
    expect(text).toContain("output_buffer_exceeded");
    expect(text, "nothing held reaches the caller").not.toContain(PIECES[0]);
  });

  test("fail_closed counts a chat-style chunk stream's content toward the cap", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();

    const res = await transcribe("audio-cap-closed-chunks");
    expect(res.status).toBe(422);
    const text = await res.text();
    expect(text).toContain("output_buffer_exceeded");
    expect(text, "nothing held reaches the caller").not.toContain(PIECES[0]);
  });

  test("a transcript under the cap is held, scanned and masked", async (ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();

    const res = await transcribe("audio-cap-under");
    expect(res.status).toBe(200);
    const body = await res.text();
    expect(body).toContain(MASKED);
    expect(body).not.toContain(EMAIL);

    const row = await usageRow("audio-cap-under");
    expect(row.get("guardrail_bypassed_reason") ?? "").toBe("");
  });
});
