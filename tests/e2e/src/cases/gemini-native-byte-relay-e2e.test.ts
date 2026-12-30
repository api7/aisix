import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  decodedTextFor, EtcdClient, ProxyClient, SeedClient, spawnApp, startMockSls, startOpenAiUpstream, taggedThoughtSignature,
  waitConfigPropagation, waitForSlsLog, waitForToken, type MockSls, type OpenAiUpstream, type SpawnedApp,
} from "../harness/index.js";

// E2E: a native Gemini request to a native Gemini upstream gets the
// upstream's own bytes back — key order, number spelling, unknown fields,
// whitespace and non-data SSE lines included. The gateway changes only what
// it must, in place: a thought signature is tagged with the key that issued
// it, a value an output guardrail masks is rewritten in the frames that
// carried it, and a candidate whose text was rewritten loses its log
// probabilities.

const CALLER = "sk-gemini-byte-relay";
const LOGSTORE = "gemini-byte-relay";
const EMAIL = "jane.doe@example.com";
const FILLER = "The quarterly report covers revenue, staffing and the plan for the next year. ";

const SIG = "c2lnbmF0dXJlLW9uZQ==";
const STREAM_FRAMES = [
  ": upstream keep-alive\n\n",
  `data:{"responseId":"r-1","candidates":[{"content":{"parts":[{"text":"Plan it.","thought":true,"thoughtSignature":"${SIG}"}],"role":"model"},"index":0,"zeta":{"b":1,"a":2}}],"modelVersion":"gemini-x","usageMetadata":{"totalTokenCount":3,"promptTokenCount":3}}\n\n`,
  `id: 7\ndata: {"candidates": [{"index": 0, "content": {"role": "model", "parts": [{"text": "Hello"}]}, "finishReason": "STOP", "avgLogprobs": -0.250}],\n`
    + `data: "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "thoughtsTokenCount": 1, "cachedContentTokenCount": 1, "totalTokenCount": 6, "trafficType": "ON_DEMAND"}, "modelVersion": "gemini-x", "futureField": 1.50}\n\n`,
];
const UNARY = `{\n  "candidates": [ {"content": {"parts": [{"text": "Plan.", "thought": true, "thoughtSignature": "${SIG}"}, {"text": "Hi"}], "role": "model"},`
  + ` "finishReason": "STOP", "index": 0, "avgLogprobs": -1.0e-1} ],\n  "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 1, "thoughtsTokenCount": 2, "totalTokenCount": 7},\n`
  + `  "modelVersion": "gemini-x", "unknownTop": {"n": 1.0, "list": []}\n}\n`;

const logprobs = (token: string) => `"logprobsResult":{"chosenCandidates":[{"token":${JSON.stringify(token)},"logProbability":-0.1}],"topCandidates":[]}`;
const textFrame = (text: string, extra = "") =>
  `data: {"candidates":[{"content":{"role":"model","parts":[{"text":${JSON.stringify(text)}}]},"index":0${extra}}],"modelVersion":"gemini-x"}\n\n`;
const thoughtFrame = (text: string) =>
  `data: {"candidates":[{"content":{"role":"model","parts":[{"text":${JSON.stringify(text)},"thought":true}]},"index":0}],"modelVersion":"gemini-x"}\n\n`;
const lastFrame = `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Done."}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":40,"totalTokenCount":44},"modelVersion":"gemini-x"}\n\n`;
const pieces = (text: string, n: number) =>
  Array.from({ length: Math.ceil(text.length / n) }, (_, i) => text.slice(i * n, (i + 1) * n));

// The pii stream: clean prose released early, then an address split over
// two frames that carry log probabilities, then a clean frame that keeps its own.
const CLEAN = pieces(FILLER.repeat(8), 40).map((t) => textFrame(t));
const SPLIT = [
  textFrame("Contact jane.doe@", `,"avgLogprobs":-0.5,${logprobs("Contact")}`),
  textFrame("example.com for access. ", `,"avgLogprobs":-0.5,${logprobs("example")}`),
];
const KEPT = textFrame(FILLER, `,"avgLogprobs":-0.25,${logprobs("The")}`);
const PII_WRITES = [CLEAN.join(""), ...SPLIT, KEPT, ...pieces(FILLER.repeat(3), 40).map((t) => textFrame(t)), lastFrame];
const THOUGHT = thoughtFrame("Considering jane.doe@example.com first.");
const BLOCK_WRITES = [...CLEAN, textFrame(`Write to ${EMAIL} today. `), ...CLEAN, lastFrame];
// Payloads spread over several data lines, as an upstream may write them.
const LINES_WRITES = [
  `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Mail ${EMAIL} now. "}]},"index":0,\n`
    + `data: ${logprobs("jane")}}],"modelVersion":"gemini-x"}\n\n`,
  `data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"notify","args":{\n`
    + `data: "to":"${EMAIL}"}}}]},"finishReason":"STOP","index":0}],"modelVersion":"gemini-x"}\n\n`,
];
// Search grounding quotes the answer, usually on the last frame.
const SOURCE = '{"retrievedContext":{"text":"a source"}}';
const grounding = (quote: string) =>
  `,"groundingMetadata":{"groundingChunks":[${SOURCE}],"groundingSupports":[{"segment":{"startIndex":1,"endIndex":9${quote}},"groundingChunkIndices":[0]}]}`;
const groundedFrame = (quote: string) =>
  `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Done."}]},"finishReason":"STOP","index":0${grounding(quote)}}],"modelVersion":"gemini-x"}\n\n`;
const QUOTE = `,"text":"Contact ${EMAIL} for access."`;
const GROUNDED_WRITES = [...SPLIT, ...CLEAN, groundedFrame(QUOTE)];
const GOOGLE_503 = { error: { code: 503, status: "UNAVAILABLE", message: "Overloaded.", details: [] } };

const hash = (s: string) => createHash("sha256").update(s).digest("hex");

function gate(): { wait: Promise<void>; open: () => void } {
  let open!: () => void;
  const wait = new Promise<void>((resolve) => (open = resolve));
  return { wait, open };
}

/** Reads a body as it arrives. */
class Wire {
  text = "";
  done = false;
  private readonly decoder = new TextDecoder();
  private inflight: Promise<ReadableStreamReadResult<Uint8Array>> | undefined;
  constructor(private readonly reader: ReadableStreamDefaultReader<Uint8Array>) {}

  async until(pred: (text: string) => boolean, ms: number): Promise<boolean> {
    const deadline = Date.now() + ms;
    while (!pred(this.text)) {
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
      if (next.done) this.done = true;
      else this.text += this.decoder.decode(next.value, { stream: true });
    }
    return true;
  }

  async rest(): Promise<string> {
    await this.until(() => false, 15_000);
    expect(this.done).toBe(true);
    return this.text;
  }
}

const frames = (wire: string) => wire.split(/(?<=\n\n)/).filter(Boolean);
const dataOf = (frame: string) => JSON.parse(frame.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5)).join("\n"));
const answerText = (wire: string) =>
  frames(wire).filter((f) => f.includes("data:")).map(dataOf)
    .flatMap((v) => v.candidates?.[0]?.content?.parts ?? [])
    .filter((p: { thought?: boolean }) => !p.thought)
    .map((p: { text?: string }) => p.text ?? "").join("");

describe("native Gemini responses are relayed byte for byte", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  const upstreams: Record<string, OpenAiUpstream> = {};
  const gates: Record<string, ReturnType<typeof gate>> = {};
  const keyIds: Record<string, string> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    app = await spawnApp({ extraEnv: { SLS_CRED_GBR_AK_ID: "mock-akid", SLS_CRED_GBR_AK_SECRET: "mock-secret" } });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "gemini-byte-relay", enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "gemini-byte-relay", logstore: LOGSTORE, credential_ref: "gbr", content_mode: "full",
    });
    gates.pii = gate();
    gates.thought = gate();
    upstreams.stream = await startOpenAiUpstream({ rawStreamFrames: STREAM_FRAMES });
    upstreams.unary = await startOpenAiUpstream({ rawBody: UNARY, rawContentType: "application/json" });
    upstreams.pii = await startOpenAiUpstream({ rawStreamFrames: PII_WRITES, afterFirstEvent: gates.pii.wait });
    upstreams.thought = await startOpenAiUpstream({ rawStreamFrames: [THOUGHT, ...CLEAN, lastFrame], afterFirstEvent: gates.thought.wait });
    upstreams.block = await startOpenAiUpstream({ rawStreamFrames: BLOCK_WRITES });
    upstreams.monitor = await startOpenAiUpstream({ rawStreamFrames: BLOCK_WRITES });
    upstreams.lines = await startOpenAiUpstream({ rawStreamFrames: LINES_WRITES });
    upstreams.tail = await startOpenAiUpstream({ rawStreamFrames: [STREAM_FRAMES[1]!, lastFrame.trimEnd()] });
    upstreams.piiunary = await startOpenAiUpstream({
      rawBody: UNARY.replace('"Hi"', JSON.stringify(`Write to ${EMAIL}.`)), rawContentType: "application/json",
    });
    upstreams.grounded = await startOpenAiUpstream({ rawStreamFrames: GROUNDED_WRITES });
    upstreams.groundedfull = await startOpenAiUpstream({ rawStreamFrames: GROUNDED_WRITES });
    upstreams.groundedclean = await startOpenAiUpstream({ rawStreamFrames: [...CLEAN, groundedFrame(',"text":"The quarterly report"')] });
    upstreams.groundedunary = await startOpenAiUpstream({
      rawBody: UNARY.replace('"Hi"', JSON.stringify(`Write to ${EMAIL}.`)).replace(', "avgLogprobs": -1.0e-1', grounding(QUOTE)),
      rawContentType: "application/json",
    });
    upstreams.down = await startOpenAiUpstream({ status: 503, errorBody: GOOGLE_503 });
    upstreams.inband = await startOpenAiUpstream({ rawStreamFrames: [`data: ${JSON.stringify(GOOGLE_503)}\n\n`] });
    upstreams.backup = await startOpenAiUpstream({ rawStreamFrames: STREAM_FRAMES });
    const masker = await seed.createGuardrail(
      { name: "gbr-mask", kind: "pii", enabled: true, hook_point: "output", detectors: [{ type: "email", action: "mask" }] },
      { attach: false },
    );
    const fullMasker = await seed.createGuardrail(
      { name: "gbr-mask-full", kind: "pii", enabled: true, hook_point: "output", detectors: [{ type: "email", action: "mask" }], stream_processing_mode: "buffer_full" },
      { attach: false },
    );
    const blocker = await seed.createGuardrail(
      { name: "gbr-block", kind: "pii", enabled: true, hook_point: "output", detectors: [{ type: "email", action: "block" }], window_size: 24, window_overlap_size: 4 },
      { attach: false },
    );
    const monitor = await seed.createGuardrail(
      { name: "gbr-monitor", kind: "pii", enabled: true, hook_point: "output", enforcement_mode: "monitor", detectors: [{ type: "email", action: "block" }] },
      { attach: false },
    );
    for (const [alias, up] of Object.entries(upstreams)) {
      const pk = await seed.createProviderKey({
        display_name: `gbr-${alias}`, api_key: "native-key", api_base: `${up.baseUrl}/v1beta`, apis: { gemini: {} },
      });
      keyIds[alias] = pk.id;
      const model = await seed.createModel({
        display_name: alias, provider: "openai", provider_key_id: pk.id, model_name: "gemini-upstream",
      });
      if (alias === "groundedfull") await seed.attachGuardrailToModel(fullMasker.id, model.id);
      if (["pii", "thought", "piiunary", "lines", "grounded", "groundedclean", "groundedunary"].includes(alias)) await seed.attachGuardrailToModel(masker.id, model.id);
      if (alias === "block") await seed.attachGuardrailToModel(blocker.id, model.id);
      if (alias === "monitor") await seed.attachGuardrailToModel(monitor.id, model.id);
    }
    await seed.createModel({
      display_name: "failover", routing: { strategy: "failover", targets: [{ model: "down" }, { model: "backup" }] },
    });
    // A stream budget makes the gateway wait for the first frame, so an
    // error the upstream reports there still fails over.
    await seed.createModel({
      display_name: "failover-inband", stream_timeout: 10_000,
      routing: { strategy: "failover", targets: [{ model: "inband" }, { model: "backup" }] },
    });
    await seed.createApiKey({
      key_hash: hash(CALLER), allowed_models: [...Object.keys(upstreams), "failover", "failover-inband"],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 120_000);

  afterAll(async () => {
    for (const g of Object.values(gates)) g.open();
    await app?.exit();
    await Promise.all(Object.values(upstreams).map((u) => u.close()));
    await sls?.close();
  });

  const call = (model: string, method: string, body: unknown = { contents: [{ role: "user", parts: [{ text: `ask ${model}` }] }] }) =>
    fetch(`${app!.proxyUrl}/v1beta/models/${model}:${method}`, {
      method: "POST", headers: { "x-aisix-api-key": CALLER, "content-type": "application/json" }, body: JSON.stringify(body),
    });
  const stream = (model: string, body?: unknown) => call(model, "streamGenerateContent?alt=sse", body);
  const row = (model: string) => waitForSlsLog(sls!, LOGSTORE, (l) => l.get("requested_model") === model, model);
  /** What the content capture holds of the request whose prompt is `prompt`. */
  const capture = async (prompt: string, from: number) => {
    await waitForToken(sls!, LOGSTORE, prompt, 20_000, from);
    return decodedTextFor(sls!, LOGSTORE, from);
  };
  const ask = (prompt: string) => ({ contents: [{ role: "user", parts: [{ text: prompt }] }] });

  test("a stream reaches the client as the upstream wrote it, with its usage recorded", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await stream("stream");
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toMatch(/text\/event-stream/);
    expect(await res.text()).toBe(STREAM_FRAMES.join("").replace(SIG, taggedThoughtSignature(SIG, keyIds.stream!)));
    const usage = await row("stream");
    expect(usage.get("status_code")).toBe("200");
    expect(usage.get("prompt_tokens")).toBe("3");
    expect(usage.get("completion_tokens")).toBe("2");
    expect(usage.get("reasoning_tokens")).toBe("1");
    expect(usage.get("cached_prompt_tokens")).toBe("1");
    expect(usage.get("total_tokens")).toBe("6");
  });

  test("a response body reaches the client as the upstream wrote it, and its signature round-trips", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("unary", "generateContent");
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toMatch(/application\/json/);
    const body = await res.text();
    const tagged = taggedThoughtSignature(SIG, keyIds.unary!);
    expect(body).toBe(UNARY.replace(SIG, tagged));
    const usage = await row("unary");
    expect(usage.get("prompt_tokens")).toBe("4");
    expect(usage.get("completion_tokens")).toBe("1");
    expect(usage.get("reasoning_tokens")).toBe("2");

    // The next turn carries the tagged signature back; the upstream gets its own.
    const next = await call("unary", "generateContent", {
      contents: [
        { role: "user", parts: [{ text: "ask" }] },
        JSON.parse(body).candidates[0].content,
        { role: "user", parts: [{ text: "and then?" }] },
      ],
    });
    expect(next.status).toBe(200);
    await next.text();
    const sent = JSON.parse(upstreams.unary!.receivedRequests.at(-1)!.body);
    expect(sent.contents[1].parts[0].thoughtSignature).toBe(SIG);
  });

  test("a default pii row releases early and masks an address split across frames, leaving every other byte", async (ctx) => {
    if (!app) return ctx.skip();
    const from = sls!.requests.length;
    const res = await stream("pii", ask("capture-pii-prompt"));
    expect(res.status).toBe(200);
    const wire = new Wire(res.body!.getReader());
    // The first write is clean prose; some of it leaves before the upstream goes on.
    expect(await wire.until((t) => answerText(t).length >= 200, 10_000), wire.text).toBe(true);
    gates.pii!.open();
    const out = frames(await wire.rest());
    const upstream = frames(PII_WRITES.join(""));
    expect(out).toHaveLength(upstream.length);
    expect(answerText(out.join(""))).toBe(answerText(upstream.join("")).replace(EMAIL, "[EMAIL_REDACTED]"));
    out.forEach((frame, i) => {
      if (!SPLIT.includes(upstream[i]!)) {
        expect(frame).toBe(upstream[i]);
        return;
      }
      // The frame's text is rewritten and its log probabilities are gone;
      // nothing else in it moved.
      const text = dataOf(frame).candidates[0].content.parts[0].text;
      const was = dataOf(upstream[i]!).candidates[0].content.parts[0].text;
      expect(frame).toBe(
        upstream[i]!.replace(JSON.stringify(was), JSON.stringify(text)).replace(/,"avgLogprobs":-0\.5,"logprobsResult":.*?"topCandidates":\[\]\}/, ""),
      );
    });
    expect(out.join("")).not.toContain("jane.doe");
    const captured = await capture("capture-pii-prompt", from);
    expect(captured).toContain(JSON.stringify(answerText(out.join(""))).slice(1, -1));
    expect(captured).not.toContain(EMAIL);
  });

  test("a masked answer is not repeated by its grounding, whose sources and offsets stay", async (ctx) => {
    if (!app) return ctx.skip();
    for (const alias of ["grounded", "groundedfull"]) {
      const out = frames(await (await stream(alias)).text());
      expect(answerText(out.join("")), alias).toContain("[EMAIL_REDACTED]");
      expect(out.join(""), alias).not.toContain("jane.doe");
      expect(out.at(-1), alias).toBe(groundedFrame(""));
    }
    const body = await (await call("groundedunary", "generateContent")).text();
    expect(body).toContain("[EMAIL_REDACTED]");
    expect(body).not.toContain("jane.doe");
    expect(body).toContain(grounding(""));
    // Nothing masked: the quote stays.
    const clean = await (await stream("groundedclean")).text();
    expect(clean).toBe([...CLEAN, groundedFrame(',"text":"The quarterly report"')].join(""));
  });

  test("a mask over payloads spread across data lines leaves nothing of the value behind", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await stream("lines");
    expect(res.status).toBe(200);
    const out = frames(await new Wire(res.body!.getReader()).rest());
    expect(out.join("")).not.toContain("jane");
    const [text, call] = out.map(dataOf);
    expect(text.candidates[0].content.parts[0].text).toBe("Mail [EMAIL_REDACTED] now. ");
    expect(text.candidates[0]).not.toHaveProperty("logprobsResult");
    expect(call.candidates[0].content.parts[0].functionCall.args).toEqual({ to: "[EMAIL_REDACTED]" });
  });

  test("a last frame the upstream left unterminated reaches the client terminated", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await stream("tail");
    expect(res.status).toBe(200);
    expect(await res.text()).toBe((STREAM_FRAMES[1]! + lastFrame).replace(SIG, taggedThoughtSignature(SIG, keyIds.tail!)));
  });

  test("thoughts are released as they arrive and never rewritten", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await stream("thought");
    expect(res.status).toBe(200);
    const wire = new Wire(res.body!.getReader());
    expect(await wire.until((t) => t.length >= THOUGHT.length, 10_000), wire.text).toBe(true);
    expect(wire.text).toBe(THOUGHT);
    gates.thought!.open();
    expect(await wire.rest()).toBe([THOUGHT, ...CLEAN, lastFrame].join(""));
  });

  test("a block mid-stream ends the stream with the in-stream error and is recorded as a 422", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await stream("block");
    expect(res.status).toBe(200);
    const out = frames(await new Wire(res.body!.getReader()).rest());
    const error = out.at(-1)!;
    expect(dataOf(error)).toMatchObject({ error: { code: 422 } });
    const sent = out.slice(0, -1);
    expect(sent.length).toBeGreaterThan(0);
    // What went out is the upstream's clean frames, unchanged.
    expect(sent).toEqual(BLOCK_WRITES.slice(0, sent.length));
    expect(out.join("")).not.toContain("jane.doe");
    const usage = await row("block");
    expect(usage.get("guardrail_blocked")).toBe("true");
    expect(usage.get("status_code")).toBe("422");
  });

  test("a monitor-only row lets the stream through as sent and records what it would have done", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await stream("monitor");
    expect(res.status).toBe(200);
    expect(await res.text()).toBe(BLOCK_WRITES.join(""));
    const hits = JSON.parse((await row("monitor")).get("guardrail_monitor_hits") ?? "[]");
    expect(hits).toContainEqual(expect.objectContaining({ action: "would_block", hook: "output", guardrail_name: "gbr-monitor" }));
  });

  test("a masked response body changes only the masked text and that candidate's log probabilities", async (ctx) => {
    if (!app) return ctx.skip();
    const from = sls!.requests.length;
    const res = await call("piiunary", "generateContent", ask("capture-piiunary-prompt"));
    expect(res.status).toBe(200);
    const raw = UNARY.replace('"Hi"', JSON.stringify(`Write to ${EMAIL}.`));
    expect(await res.text()).toBe(
      raw.replace(EMAIL, "[EMAIL_REDACTED]").replace(SIG, taggedThoughtSignature(SIG, keyIds.piiunary!)).replace(', "avgLogprobs": -1.0e-1', ""),
    );
    const captured = await capture("capture-piiunary-prompt", from);
    expect(captured).toContain("[EMAIL_REDACTED]");
    expect(captured).not.toContain(EMAIL);
  });

  test.for(["failover", "failover-inband"])("%s: a failure before the first byte fails over", async (model, ctx) => {
    if (!app) return ctx.skip();
    const res = await stream(model);
    expect(res.status).toBe(200);
    expect(await res.text()).toBe(STREAM_FRAMES.join("").replace(SIG, taggedThoughtSignature(SIG, keyIds.backup!)));
  });
});
