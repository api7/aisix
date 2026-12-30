import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  BLOCK_WORD,
  EtcdClient,
  MASK_KINDS,
  MASKS,
  ProxyClient,
  SeedClient,
  UNNAMED_WORD,
  pickFreePort,
  spawnApp,
  startMaskServices,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MaskKind,
  type MaskServices,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a mask from a guardrail service (`custom`, `bedrock`, `lakera`,
// `presidio`, `aliyun_ai_guardrail`) on the endpoints that are no
// conversation and can rewrite: embeddings, rerank, image generations and
// edits, speech, and transcriptions, the prompt and the transcript. The mask
// is applied in the fields a `pii` row rewrites, a block refuses, and a
// monitor row previews the mask. The surfaces that cannot rewrite are in
// guardrail-pii-mask-unsupported-e2e.
//
// An embeddings input can be thousands of texts, so what a check costs at the
// service is pinned here too.

const KEY = "sk-remote-mask-endpoints-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const SLS = { project: "aisix-e2e-obs", logstore: "remote-mask-endpoints", credential_ref: "mock" };
const FULL = "remote-mask-endpoints-full";
/** Too small for the structured output, so its rows carry the flat text. */
const FLAT = "remote-mask-endpoints-flat";
/** The upstream refuses a request with this in it. */
const FAIL_WORD = "FAILNOW";
const EMAIL = "zoe.probe@example.com";
const TEXT = `naïve: write to ${EMAIL} today`;

/** The transcript's words, as a provider with word timestamps lists them. */
const SPOKEN = ["Dear", "Ann", "Lee", "write", "to", EMAIL, "today"];
const verboseJson = ({ words, tokens }: { words: string[]; tokens: number[][] }, extra = "") =>
  `{ "duration": 3.50, "text": "${words[0]} ${words[1]} ${words[2]}, write to ${words[5]} today.", "words": [${
    [...words, ...(extra ? [extra] : [])]
      .map((word, i) => `{"word": ${JSON.stringify(word)}, "start": ${i}.10, "end": ${i}.90}`).join(", ")
  }], "segments": [{"id": 0, "text": " ${words[0]} ${words[1]} ${words[2]},", "tokens": ${JSON.stringify(tokens[0])}}, ` +
  `{"id": 1, "text": " write to ${words[5]} today.", "tokens": ${JSON.stringify(tokens[1])}}] }`;

interface Hit {
  guardrail_name: string;
  hook: string;
  action: string;
  counts?: Record<string, number>;
}

/** Answers each endpoint in its own shape; a transcript carries `EMAIL`. */
async function startUpstream() {
  const bodies: string[] = [];
  const frame = (e: object) => `data: ${JSON.stringify(e)}\n\n`;
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      bodies.push(body);
      const path = req.url ?? "";
      const json = (value: unknown) => {
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(value));
      };
      const said = `${TEXT} ${UNNAMED_WORD}`;
      if (path.endsWith("/messages")) {
        res.setHeader("content-type", "text/event-stream");
        const message = { id: "msg", type: "message", role: "assistant", model: "m", content: [], usage: { input_tokens: 1, output_tokens: 1 } };
        for (const e of [
          { type: "message_start", message },
          { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
          { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: said } },
          { type: "content_block_stop", index: 0 },
          { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 1 } },
          { type: "message_stop" },
        ]) res.write(`event: ${e.type}\n${frame(e)}`);
        res.end();
      } else if (path.endsWith("/chat/completions") && body.includes("SAY")) {
        res.setHeader("content-type", "text/event-stream");
        const chunk = (choice: object) => frame({ id: "c", object: "chat.completion.chunk", model: "m", choices: [{ index: 0, ...choice }] });
        res.end(`${chunk({ delta: { content: said } })}${chunk({ delta: {}, finish_reason: "stop" })}data: [DONE]\n\n`);
      } else if (body.includes(FAIL_WORD)) {
        res.statusCode = 400;
        json({ error: { message: "refused", type: "invalid_request_error" } });
      } else if (path.endsWith("/audio/transcriptions") && body.includes('name="stream"')) {
        res.setHeader("content-type", "text/event-stream");
        res.write(frame({ type: "transcript.text.delta", delta: `write to ${EMAIL.slice(0, 9)}` }));
        res.write(frame({ type: "transcript.text.delta", delta: `${EMAIL.slice(9)} today` }));
        res.end(frame({
          type: "transcript.text.done",
          text: `write to ${EMAIL} today`,
          usage: { type: "tokens", input_tokens: 1, output_tokens: 2, total_tokens: 3 },
        }));
      } else if (path.endsWith("/audio/transcriptions")) {
        const quiet = body.includes("quiet-transcriber");
        json({ text: quiet ? "nothing here" : TEXT, segments: [{ id: 0, text: quiet ? "nothing here" : TEXT }] });
      } else if (path.endsWith("/audio/translations")) {
        res.setHeader("content-type", "application/json");
        res.end(verboseJson({ words: [...SPOKEN], tokens: [[7, 8], [9]] }, body.includes('name="loose"') ? "so" : ""));
      } else if (path.endsWith("/chat/completions") && body.includes('"stream":true')) {
        res.setHeader("content-type", "text/event-stream");
        for (const content of [...`${"words ".repeat(20)}${TEXT} ${"words ".repeat(20)}`.match(/.{1,7}/gu)!]) {
          res.write(frame({ id: "c", object: "chat.completion.chunk", model: "m", choices: [{ index: 0, delta: { content } }] }));
        }
        res.end("data: [DONE]\n\n");
      } else if (path.endsWith("/chat/completions")) {
        json({
          id: "c", object: "chat.completion", model: "m",
          choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        });
      } else if (path.endsWith("/audio/speech")) {
        res.setHeader("content-type", "audio/mpeg");
        res.end("ID3");
      } else if (path.endsWith("/embeddings")) {
        json({
          object: "list",
          model: "m",
          data: [{ object: "embedding", index: 0, embedding: [0.5] }],
          usage: { prompt_tokens: 1, total_tokens: 1 },
        });
      } else if (path.endsWith("/rerank")) {
        json({ results: [{ index: 0, relevance_score: 0.5 }], usage: { total_tokens: 1 } });
      } else {
        json({ created: 1, data: [{ b64_json: "AA==" }] });
      }
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}/v1`,
    bodies,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

const BOUNDARY = "b";
const form = (fields: Record<string, string>, file: string) =>
  Object.entries(fields)
    .map(([k, v]) => `--${BOUNDARY}\r\nContent-Disposition: form-data; name="${k}"\r\n\r\n${v}\r\n`)
    .join("") +
  `--${BOUNDARY}\r\nContent-Disposition: form-data; name="${file}"; filename="a.bin"\r\n` +
  `Content-Type: application/octet-stream\r\n\r\nBYTES\r\n--${BOUNDARY}--\r\n`;

/** One caller-written request per endpoint; `texts` go where a mask can. */
interface Endpoint {
  path: string;
  slots: number;
  body(model: string, text: string): string;
}
const INPUTS: Record<string, Endpoint> = {
  embeddings: {
    path: "/v1/embeddings",
    slots: 2,
    body: (model, t) => JSON.stringify({ model, input: [`1 ${t}`, "clean", `2 ${t}`] }),
  },
  rerank: {
    path: "/v1/rerank",
    slots: 4,
    body: (model, t) =>
      JSON.stringify({ model, query: { text: `1 ${t}` }, instruction: `2 ${t}`, documents: [`3 ${t}`, { text: `4 ${t}` }] }),
  },
  image: { path: "/v1/images/generations", slots: 1, body: (model, t) => JSON.stringify({ model, prompt: `1 ${t}` }) },
  "image-edit": { path: "/v1/images/edits", slots: 1, body: (model, t) => form({ model, prompt: `1 ${t}` }, "image") },
  speech: {
    path: "/v1/audio/speech",
    slots: 2,
    body: (model, t) => JSON.stringify({ model, voice: "alloy", input: `1 ${t}`, instructions: `2 ${t}` }),
  },
  "transcription-prompt": {
    path: "/v1/audio/transcriptions",
    slots: 1,
    body: (model, t) => form({ model, prompt: `1 ${t}` }, "file"),
  },
};

describe("a guardrail service's mask on the endpoints that are no conversation", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let services: MaskServices | undefined;
  let upstream: Awaited<ReturnType<typeof startUpstream>> | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    sls = await startMockSls();
    services = await startMaskServices();
    upstream = await startUpstream();
    app = await spawnApp({
      extra: { bedrock_endpoint_url: services.url },
      extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "rme-sls", enabled: true, kind: "aliyun_sls", endpoint: sls.url, content_mode: "metadata_only", ...SLS,
    });
    await seed.createObservabilityExporter({
      name: "rme-full", enabled: true, kind: "aliyun_sls", endpoint: sls.url, content_mode: "full", ...SLS, logstore: FULL,
    });
    await seed.createObservabilityExporter({
      name: "rme-flat", enabled: true, kind: "aliyun_sls", endpoint: sls.url, content_mode: "full",
      content_max_bytes: 80, ...SLS, logstore: FLAT,
    });
    const pk = await seed.createProviderKey({ display_name: "rme-pk", api_key: "sk-mock", api_base: upstream.url });
    const models: Record<string, string> = {};
    const model = async (display_name: string, model_name = "m") => {
      const extra = display_name.startsWith("rerank") ? { provider: "cohere" } : { provider: "openai" };
      models[display_name] = (
        await seed.createModel({ display_name, model_name, provider_key_id: pk.id, ...extra })
      ).id;
    };
    const guard = async (name: string, hook_point: string, config: Record<string, unknown>, on: string[]) => {
      const row = await seed.createGuardrail(
        { name, enabled: true, hook_point, fail_open: false, ...config },
        { attach: false },
      );
      for (const m of on) await seed.attachGuardrailToModel(row.id, models[m]!);
    };
    for (const e of Object.keys(INPUTS)) {
      const upstreamModel = e === "transcription-prompt" ? "quiet-transcriber" : "m";
      await model(`${e}-enforce`, upstreamModel);
      await model(`${e}-monitor`, upstreamModel);
      await model(`${e}-rules`, upstreamModel);
    }
    for (const kind of MASK_KINDS) {
      await model(`embeddings-${kind}`);
      await model(`transcript-${kind}`);
      await guard(`rme-in-${kind}`, "input", services.row(kind), [`embeddings-${kind}`]);
      await guard(`rme-out-${kind}`, "output", services.row(kind), [`transcript-${kind}`]);
    }
    await model("unnamed-in");
    await guard("rme-unnamed-in", "input", services.row("presidio"), ["unnamed-in"]);
    const bridged = await seed.createProviderKey({
      display_name: "rme-bridged", api_key: "sk-mock", api_base: upstream.url, apis: {},
    });
    const native = await seed.createProviderKey({
      display_name: "rme-native", provider: "anthropic", adapter: "anthropic", api_key: "sk-mock",
      api_base: upstream.url.replace("/v1", ""),
    });
    for (const [display_name, provider, key] of [
      ["unnamed-responses", "openai", bridged.id], ["unnamed-messages", "anthropic", native.id],
    ] as const) {
      const row = await seed.createModel({ display_name, provider, model_name: "m", provider_key_id: key });
      models[display_name] = row.id;
      await guard(`rme-${display_name}`, "output", services.row("presidio"), [display_name]);
    }
    await model("transcript-pii");
    await guard(
      "rme-out-pii", "output", { kind: "pii", detectors: [{ type: "email", action: "mask" }] }, ["transcript-pii"],
    );
    await model("transcript-rules");
    const rules = { kind: "keyword", patterns: [
      { kind: "regex", value: "^\\d anchored$" }, { kind: "regex", value: "^naïve.*today$" }, { kind: "regex", value: "apart\\s+(clean|\\d)" },
    ] };
    await guard("rme-rules-in", "input", rules, Object.keys(INPUTS).map((e) => `${e}-rules`));
    await guard("rme-rules-out", "output", rules, ["transcript-rules"]);
    await model("transcript-monitor");
    await model("chat-counted");
    await guard("rme-counted", "input", services.row("aliyun_ai_guardrail"), ["chat-counted"]);
    await model("chat-unchanged");
    const unchanged = `export const checkInput = (ctx) => ({ action: "mask", segments: ctx.segments });`;
    const noop = { kind: "custom", timeout_ms: 5000, script: unchanged };
    await guard("rme-unchanged", "input", noop, ["chat-unchanged"]);
    await guard("rme-unchanged-monitor", "input", { ...noop, enforcement_mode: "monitor" }, ["chat-unchanged"]);
    const route = await seed.createPassthroughRoute({
      name: "rme-route", path_prefix: "/passthrough/rme", target_url: upstream.url, provider_key_id: pk.id,
    });
    const windowed = await seed.createGuardrail(
      {
        name: "rme-window", enabled: true, hook_point: "output", fail_open: false, ...services.row("custom"),
        stream_processing_mode: "window", window_size: 64, window_overlap_size: 32,
      },
      { attach: false },
    );
    await seed.attachGuardrailToRoute(windowed.id, route.id);
    const inputs = Object.keys(INPUTS);
    await guard("rme-enforce", "input", services.row("presidio"), inputs.map((e) => `${e}-enforce`));
    await guard("rme-monitor", "both", { ...services.row("presidio"), enforcement_mode: "monitor" }, [
      ...inputs.map((e) => `${e}-monitor`),
      "transcript-monitor",
    ]);
    await seed.createApiKey({ key_hash: sha256(KEY), allowed_models: ["*"], allowed_routes: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await services?.close();
    await sls?.close();
  });

  const post = async (path: string, body: string) => {
    const from = { up: upstream!.bodies.length, calls: services!.calls.length };
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${KEY}`,
        "content-type": body.startsWith("--") ? `multipart/form-data; boundary=${BOUNDARY}` : "application/json",
      },
      body,
    });
    const text = await res.text();
    return {
      status: res.status,
      text,
      requestId: res.headers.get("x-aisix-request-id") ?? "",
      sent: upstream!.bodies.slice(from.up),
      calls: services!.calls.slice(from.calls),
    };
  };
  const event = (requestId: string) =>
    waitForSlsLog(sls!, SLS.logstore, (l) => l.get("request_id") === requestId, requestId);
  const hits = (log: Map<string, string>, field: string) =>
    (JSON.parse(log.get(field) ?? "[]") as Hit[]).map(({ hook, action, counts }) => ({ hook, action, counts }));

  test.for(Object.keys(INPUTS))("%s: masked in every field, blocked, and previewed", async (name, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { path, slots, body } = INPUTS[name]!;
    const counts = { EMAIL_ADDRESS: slots };

    const masked = await post(path, body(`${name}-enforce`, TEXT));
    expect(masked.status, masked.text).toBe(200);
    expect(masked.sent).toHaveLength(1);
    expect(masked.sent[0]).not.toContain(EMAIL);
    for (let i = 1; i <= slots; i++) {
      expect(masked.sent[0]).toContain(`${i} naïve: write to <EMAIL_ADDRESS> today`);
    }
    const log = await event(masked.requestId);
    expect(hits(log, "guardrail_enforced_hits")).toEqual([{ hook: "input", action: "masked", counts }]);
    expect(JSON.parse(log.get("redacted_entity_counts")!)).toEqual(counts);

    const blocked = await post(path, body(`${name}-enforce`, `${TEXT} ${BLOCK_WORD}`));
    expect(blocked.status, blocked.text).toBe(422);
    expect(blocked.sent).toHaveLength(0);

    const watched = await post(path, body(`${name}-monitor`, TEXT));
    expect(watched.status).toBe(200);
    expect(watched.sent[0]).toContain(EMAIL);
    const preview = await event(watched.requestId);
    expect(hits(preview, "guardrail_monitor_hits")).toEqual([{ hook: "input", action: "would_mask", counts }]);
  });

  test.for(Object.keys(INPUTS))("%s: a built-in rule reads each text on its own", async (name, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { path, body } = INPUTS[name]!;
    const whole = await post(path, body(`${name}-rules`, "anchored"));
    expect(whole.status, whole.text).toBe(422);
    const across = await post(path, body(`${name}-rules`, "apart"));
    expect(across.status, across.text).toBe(200);
  });

  test("a built-in rule reads a transcript's text and each segment on its own", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await post("/v1/audio/transcriptions", form({ model: "transcript-rules" }, "file"));
    expect(res.status, res.text).toBe(422);
  });

  test.for(Object.keys(INPUTS))("%s: a failed request is exported as masked, named or not", async (name, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { path, body } = INPUTS[name]!;
    const res = await post(path, body(`${name}-enforce`, `${TEXT} ${UNNAMED_WORD} ${FAIL_WORD}`));
    expect(res.status, res.text).toBe(400);
    expect(res.sent[0]).not.toContain(EMAIL);
    const row = await waitForSlsLog(sls!, FULL, (l) => l.get("request_id") === res.requestId, res.requestId);
    const exported = [...row.values()].join("\n");
    expect(exported).toContain("<EMAIL_ADDRESS>");
    expect(exported).not.toContain(EMAIL);
  });

  test.for(MASK_KINDS)("embeddings under %s: each text keeps its own mask", async (kind, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { mask, label } = MASKS[kind];
    const input = ["clean", TEXT, "", "two\nlines", `${EMAIL} and ${EMAIL}`];
    const res = await post("/v1/embeddings", JSON.stringify({ model: `embeddings-${kind}`, input }));
    expect(res.status, res.text).toBe(200);
    const sent = JSON.parse(res.sent[0]!) as { input: string[] };
    expect(sent.input).toEqual(input.map((t) => t.replaceAll(EMAIL, mask)));
    const log = await event(res.requestId);
    // A script says which texts it changed, not how many values.
    const counts = { [label]: kind === "custom" ? 2 : 3 };
    expect(hits(log, "guardrail_enforced_hits")).toEqual([{ hook: "input", action: "masked", counts }]);
    expect(JSON.parse(log.get("redacted_entity_counts")!)).toEqual(counts);
  });

  // Calls to the service for N texts, clean and with one email. A text here
  // is 50 characters, and aliyun_ai_guardrail takes 2,000 a call.
  const chunks = (n: number) => Math.ceil((n * 51 - 1) / 2000);
  const COST: Record<Exclude<MaskKind, "custom">, (n: number, hit: boolean) => number> = {
    bedrock: () => 1,
    lakera: () => 1,
    presidio: (_, hit) => (hit ? 2 : 1),
    aliyun_ai_guardrail: (n) => chunks(n),
  };
  test.for(Object.keys(COST) as Exclude<MaskKind, "custom">[])(
    "%s: calls do not grow with the number of texts",
    { timeout: 60_000 },
    async (kind, ctx) => {
      if (!etcdReachable) return ctx.skip();
      for (const n of [1, 100, 2048]) {
        for (const hit of [false, true]) {
          const input = Array.from({ length: n }, (_, i) => `text ${i}`.padEnd(50, "."));
          if (hit) input[n >> 1] = `mail ${EMAIL}`.padEnd(50, " ");
          const res = await post("/v1/embeddings", JSON.stringify({ model: `embeddings-${kind}`, input }));
          expect(res.status, res.text).toBe(200);
          const sent = JSON.parse(res.sent[0]!) as { input: string | string[] };
          expect([sent.input].flat()).toEqual(input.map((t) => t.replace(EMAIL, MASKS[kind].mask)));
          expect(res.calls.length, `${n} texts, hit=${hit}`).toBe(COST[kind](n, hit));
        }
      }
    },
  );

  test.for(MASK_KINDS)("transcripts under %s: masked in every field", async (kind, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { mask, label } = MASKS[kind];
    const whole = await post("/v1/audio/transcriptions", form({ model: `transcript-${kind}` }, "file"));
    expect(whole.status, whole.text).toBe(200);
    const masked = TEXT.replace(EMAIL, mask);
    expect(JSON.parse(whole.text)).toEqual({ text: masked, segments: [{ id: 0, text: masked }] });
    const log = await event(whole.requestId);
    expect(hits(log, "guardrail_enforced_hits")).toEqual([
      { hook: "output", action: "masked", counts: { [label]: 2 } },
    ]);
  });

  // `bedrock` reads a stream once it has ended.
  test.for([...MASK_KINDS, "pii"] as const)("word timestamps under %s follow the masked text", async (kind, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const mask = kind === "pii" ? "[EMAIL_REDACTED]" : MASKS[kind].mask;
    const ask = (fields: Record<string, string>) =>
      post("/v1/audio/translations", form({ model: `transcript-${kind}`, response_format: "verbose_json", ...fields }, "file"));
    const words = SPOKEN.map((w) => w.replace(EMAIL, mask));

    const res = await ask({});
    expect(res.status, res.text).toBe(200);
    // Every other byte is the upstream's.
    expect(res.text).toBe(verboseJson({ words, tokens: [[7, 8], []] }));
    const log = await event(res.requestId);
    const label = kind === "pii" ? "email" : MASKS[kind].label;
    expect(JSON.parse(log.get("redacted_entity_counts")!)).toEqual({ [label]: 2 });
    expect(hits(log, "guardrail_enforced_hits").map((h) => h.action)).toEqual(["masked"]);

    // Words that do not say the text cannot be told to say the mask.
    const loose = await ask({ loose: "1" });
    expect(loose.status, loose.text).toBe(200);
    expect(loose.text).not.toContain(EMAIL);
    const body = JSON.parse(loose.text) as { text: string; words: unknown[] };
    expect(body.text).toContain(mask);
    expect(body.words).toEqual([]);
  });

  test.for(MASK_KINDS.filter((k) => k !== "bedrock"))("a streamed transcript under %s", async (kind, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { mask, label } = MASKS[kind];
    const res = await post("/v1/audio/transcriptions", form({ model: `transcript-${kind}`, stream: "true" }, "file"));
    expect(res.status, res.text).toBe(200);
    const events = res.text.split("\n\n").filter(Boolean).map((f) => JSON.parse(f.slice(6)) as Record<string, string>);
    const deltas = events.filter((e) => e.type === "transcript.text.delta").map((e) => e.delta).join("");
    expect(deltas).toBe(`write to ${mask} today`);
    expect(events.at(-1)!.text).toBe(`write to ${mask} today`);
    const log = await event(res.requestId);
    expect(JSON.parse(log.get("redacted_entity_counts")!)).toEqual({ [label]: 1 });
  });

  test("a transcript under a monitor row goes out as it is, and is previewed", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await post("/v1/audio/transcriptions", form({ model: "transcript-monitor" }, "file"));
    expect(JSON.parse(res.text).text).toBe(TEXT);
    const log = await event(res.requestId);
    expect(hits(log, "guardrail_monitor_hits")).toEqual([
      { hook: "output", action: "would_mask", counts: { EMAIL_ADDRESS: 2 } },
    ]);
  });

  test("a passthrough stream released by window goes out as it is, on the record", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await post(
      "/passthrough/rme/chat/completions",
      JSON.stringify({ model: "m", stream: true, messages: [{ role: "user", content: "hi" }] }),
    );
    expect(res.status).toBe(200);
    const text = [...res.text.matchAll(/"content":"([^"]*)"/g)].map((m) => m[1]).join("");
    expect(text).toContain(TEXT);
    expect(res.text).toContain("[DONE]");
    const log = await event(res.requestId);
    expect(log.get("redacted_entity_counts")).toBeUndefined();
    const found = hits(log, "guardrail_enforced_hits");
    expect(found.map(({ hook, action }) => ({ hook, action }))).toEqual([{ hook: "output", action: "mask_unsupported" }]);
    expect(found[0]!.counts!.custom).toBeGreaterThan(0);
  });

  test("a native request is sent as masked when the service names nothing", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const text = `${TEXT} ${UNNAMED_WORD}`;
    const contents = [{ role: "user", parts: [{ text }] }];
    const res = await post("/v1beta/models/unnamed-in:generateContent", JSON.stringify({ contents }));
    expect(res.status, res.text).toBe(200);
    expect(res.sent[0]).toContain("<EMAIL_ADDRESS>");
    expect(res.sent[0]).not.toContain(EMAIL);
  });

  test.for([
    ["unnamed-responses", "/v1/responses", { input: "SAY", stream: true }],
    ["unnamed-messages", "/v1/messages", { max_tokens: 9, stream: true, messages: [{ role: "user", content: "SAY" }] }],
  ] as const)("%s: a held stream is exported as masked when the service names nothing", async ([model, path, body], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await post(path, JSON.stringify({ model, ...body }));
    expect(res.status, res.text).toBe(200);
    expect(res.text).toContain("<EMAIL_ADDRESS>");
    expect(res.text).not.toContain(EMAIL);
    const row = await waitForSlsLog(sls!, FLAT, (l) => l.get("request_id") === res.requestId, res.requestId);
    expect(row.get("response")).toContain("<EMAIL_ADDRESS>");
    expect([...row.values()].join("\n")).not.toContain(EMAIL);
  });

  test("each masked value is counted, not each text or call", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const messages = [`a: ${EMAIL}`, `b: ${EMAIL} or ${EMAIL}`].map((content) => ({ role: "user", content }));
    const res = await post("/v1/chat/completions", JSON.stringify({ model: "chat-counted", messages }));
    expect(res.status, res.text).toBe(200);
    expect(res.sent[0]).not.toContain(EMAIL);
    const log = await event(res.requestId);
    expect(JSON.parse(log.get("redacted_entity_counts")!)).toEqual({ "1786": 3 });
  });

  test("a mask that changes nothing is recorded nowhere", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const messages = [{ role: "user", content: TEXT }];
    const res = await post("/v1/chat/completions", JSON.stringify({ model: "chat-unchanged", messages }));
    expect(res.status, res.text).toBe(200);
    expect(res.sent[0]).toContain(EMAIL);
    const log = await event(res.requestId);
    expect(hits(log, "guardrail_enforced_hits")).toEqual([]);
    expect(hits(log, "guardrail_monitor_hits")).toEqual([]);
  });
});
