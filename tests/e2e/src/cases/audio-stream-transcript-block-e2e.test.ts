import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a streamed transcription held whole for a keyword output row (a kind
// with no window mode) is blocked by the transcript its frames carry, not by
// the SSE framing around it:
// - a keyword that appears only in the framing (`delta`, the event type and
//   key of every text delta) does not block;
// - a keyword split across two deltas, with no `transcript.text.done` to
//   repeat it whole, blocks;
// - a keyword the upstream wrote with a `\uXXXX` escape blocks;
// - a stream of chat-style chunks is read by the text its chunks carry.

const KEY = "sk-audio-stream-transcript-block-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const frame = (e: object) => `data: ${JSON.stringify(e)}\n\n`;
const delta = (text: string) => frame({ type: "transcript.text.delta", delta: text });

const STREAMS: Record<string, string[]> = {
  "framing-transcriber": [
    delta("Hello there, "),
    delta("how are you?"),
    frame({ type: "transcript.text.done", text: "Hello there, how are you?" }),
  ],
  "split-transcriber": [delta("the code is forbid"), delta("den-word, over.")],
  // An OpenAI-compatible server streaming chat-style chunks.
  "chunk-transcriber": [
    frame({ object: "transcription.chunk", choices: [{ delta: { content: "the forbidden-word is here" } }] }),
  ],
  "escaped-transcriber": [
    `data: {"type":"transcript.text.delta","delta":"meet at the caf\\u00e9 at noon"}\n\n`,
  ],
};

async function startAudioUpstream(): Promise<{ url: string; close(): Promise<void> }> {
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const form = Buffer.concat(chunks).toString("latin1");
      const model = /name="model"\r\n\r\n([^\r]*)\r\n/.exec(form)?.[1] ?? "";
      const stream = STREAMS[model];
      if (req.url?.startsWith("/v1/audio/transcriptions") && stream) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        void (async () => {
          for (const f of stream) {
            res.write(f);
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

// Model → (upstream model, the keywords its output row denies).
const MODELS: Record<string, [string, string[]]> = {
  "audio-framing-keyword": ["framing-transcriber", ["delta"]],
  "audio-split-keyword": ["split-transcriber", ["forbidden-word"]],
  "audio-escaped-keyword": ["escaped-transcriber", ["café"]],
  "audio-chunk-keyword": ["chunk-transcriber", ["forbidden-word"]],
};

describe("a streamed transcription held for a keyword output row", () => {
  let app: SpawnedApp | undefined;
  let upstream: Awaited<ReturnType<typeof startAudioUpstream>> | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startAudioUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "audio-stream-transcript-block-up",
      api_key: "sk-mock-upstream",
      api_base: upstream.url,
    });
    for (const [name, [upstreamModel, keywords]] of Object.entries(MODELS)) {
      const guard = await seed.createGuardrail(
        {
          name: `${name}-deny`,
          enabled: true,
          hook_point: "output",
          kind: "keyword",
          patterns: keywords.map((value) => ({ kind: "literal", value })),
        },
        { attach: false },
      );
      const model = await seed.createModel({
        display_name: name,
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

  test("a keyword found only in the SSE framing does not block", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await transcribe("audio-framing-keyword");
    const body = await res.text();
    expect(res.status, body).toBe(200);
    expect(body).toContain("how are you?");
  });

  test.for([
    ["audio-split-keyword", "forbid"],
    ["audio-escaped-keyword", "caf"],
    ["audio-chunk-keyword", "forbidden"],
  ])("%s: the keyword in the transcript text blocks", async ([model, fragment], ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await transcribe(model!);
    const body = await res.text();
    expect(res.status, body).toBe(422);
    expect(body).not.toContain(fragment!);
    expect((JSON.parse(body) as { error: { type: string } }).error.type).toBe("content_filter");
  });
});

