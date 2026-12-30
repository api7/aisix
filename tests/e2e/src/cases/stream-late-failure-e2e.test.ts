import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  AdminClient, EtcdClient, ProxyClient, SeedClient, spawnApp, startMockSls, waitConfigPropagation, waitForSlsLog,
  type MockSls, type SpawnedApp,
} from "../harness/index.js";

// An upstream that sent its whole answer and the finish signal may still
// drop the connection, go silent or report an error before the stream ends.
// The caller has everything it asked for, so every streaming entry ends the
// response as its protocol ends a complete one and records a 200. A failure
// before that point, or an answer whose finish is itself an error, stays one.

const CALLER = "sk-stream-late-failure";
const LOGSTORE = "stream-late-failure";
const EMAIL = "jane.doe@example.com";
const ANSWER = "the whole answer";

type Wire = "chat" | "gemini" | "messages" | "responses" | "transcript" | "chunks" | "speech";
interface Scenario {
  text?: string;
  usage?: boolean;
  /** `cut`: no finish signal. `failed`: the finish reason is an error. */
  finish?: "cut" | "failed" | "unspecified";
  /** What follows: a dropped connection, silence, or an error event, which
   *  `open-error` leaves without its blank line. */
  then?: "drop" | "stall" | "error" | "open-error";
  guard?: "window" | "held";
  /** The code of the error event, where the wire has one. */
  code?: string;
  /** Sent with a `Content-Length` that counts a frame after the answer. */
  sized?: boolean;
}
const SCENARIOS: Record<string, Scenario> = {
  usage: { usage: true },
  bare: {},
  stall: { usage: true, then: "stall" },
  "in-band": { usage: true, then: "error" },
  "open-in-band": { usage: true, then: "open-error" },
  "open-in-band-window": { usage: true, guard: "window", then: "open-error" },
  "open-in-band-held": { usage: true, guard: "held", then: "open-error" },
  window: { usage: true, guard: "window" },
  held: { usage: true, guard: "held" },
  "held-stall": { usage: true, guard: "held", then: "stall" },
  "held-in-band": { usage: true, guard: "held", then: "error" },
  "held-block": { usage: true, guard: "held", text: `write to ${EMAIL} now` },
  cut: { finish: "cut" },
  "cut-stall": { finish: "cut", then: "stall" },
  "window-block-stall": { finish: "cut", guard: "window", then: "stall", text: `write to ${EMAIL} now` },
  "cut-window-stall": { finish: "cut", guard: "window", then: "stall" },
  "cut-sized-stall": { finish: "cut", then: "stall", sized: true },
  sized: { usage: true, sized: true },
  "sized-stall": { usage: true, then: "stall", sized: true },
  "sized-in-band": { usage: true, then: "error", sized: true },
  "cut-in-band": { finish: "cut", then: "error" },
  "cut-held-in-band": { finish: "cut", guard: "held", then: "error" },
  "cut-refused": { finish: "cut", then: "error", code: "context_length_exceeded" },
  "cut-left": { finish: "cut", then: "stall" },
  "cut-held": { finish: "cut", guard: "held" },
  "cut-held-stall": { finish: "cut", guard: "held", then: "stall" },
};
// Only a chat upstream names its finish this way.
const FAILED_FINISH: Scenario = { finish: "failed" };
// Only Gemini has this value.
const UNSPECIFIED: Scenario = { finish: "unspecified" };

const sse = (type: string, data: Record<string, unknown>) =>
  `event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`;
const data = (v: unknown) => `data: ${JSON.stringify(v)}\n\n`;

/** The upstream's stream: its answer, and the frame a late error adds. */
function script(wire: Wire, model: string, s: Scenario): { answer: string; error: string } {
  const text = s.text ?? ANSWER;
  const ends = s.finish !== "cut";
  if (wire === "chat") {
    const chunk = (delta: unknown, finish: string | null = null, usage?: unknown) =>
      data({
        id: "chatcmpl-late", object: "chat.completion.chunk", created: 1_700_000_000, model,
        choices: [{ index: 0, delta, finish_reason: finish }], ...(usage ? { usage } : {}),
      });
    return {
      answer: chunk({ role: "assistant", content: text })
        + (ends
          ? chunk({}, s.finish === "failed" ? "error" : "stop",
            s.usage ? { prompt_tokens: 41, completion_tokens: 7, total_tokens: 48 } : undefined)
          : ""),
      error: data({ error: { message: "late trouble", type: "server_error" } }),
    };
  }
  if (wire === "gemini") {
    const frame = (part: string, finish?: string) =>
      data({
        candidates: [{ index: 0, content: { role: "model", parts: [{ text: part }] }, ...(finish ? { finishReason: finish } : {}) }],
        modelVersion: "gemini-x",
        ...(finish && s.usage ? { usageMetadata: { promptTokenCount: 41, candidatesTokenCount: 7, totalTokenCount: 48 } } : {}),
      });
    return {
      answer: frame(text) + (ends ? frame(".", s.finish === "unspecified" ? "FINISH_REASON_UNSPECIFIED" : "STOP") : ""),
      error: data({ error: { code: 503, status: "UNAVAILABLE", message: "late trouble" } }),
    };
  }
  if (wire === "messages") {
    const usage = s.usage ? { input_tokens: 41, output_tokens: 7 } : undefined;
    return {
      answer: sse("message_start", {
        message: { id: "msg_late", type: "message", role: "assistant", content: [], model, stop_reason: null, ...(usage ? { usage: { input_tokens: 41, output_tokens: 1 } } : {}) },
      })
        + sse("content_block_start", { index: 0, content_block: { type: "text", text: "" } })
        + sse("content_block_delta", { index: 0, delta: { type: "text_delta", text } })
        + (ends
          ? sse("content_block_stop", { index: 0 })
            + sse("message_delta", { delta: { stop_reason: "end_turn", stop_sequence: null }, ...(usage ? { usage } : {}) })
          : ""),
      error: sse("error", { error: { type: "api_error", message: "late trouble" } }),
    };
  }
  if (wire === "transcript") {
    return {
      answer: data({ type: "transcript.text.delta", delta: text })
        + (ends
          ? data({
            type: "transcript.text.done", text,
            ...(s.usage ? { usage: { type: "tokens", input_tokens: 41, output_tokens: 7, total_tokens: 48 } } : {}),
          })
          : ""),
      error: data({ error: { message: "late trouble", type: "server_error" } }),
    };
  }
  if (wire === "chunks") {
    // What an OpenAI-compatible server may stream for a transcription or a
    // translation; the usage comes on a frame of its own, here never sent.
    const chunk = (delta: unknown, finish: string | null = null) =>
      data({
        id: "trans-late", object: "translation.chunk", created: 1_700_000_000, model,
        choices: [{ index: 0, delta, finish_reason: finish }],
      });
    return {
      answer: chunk({ content: text }) + (ends ? chunk({ content: "" }, "stop") : ""),
      error: data({ error: { message: "late trouble", type: "server_error" } }),
    };
  }
  if (wire === "speech") {
    return {
      answer: data({ type: "speech.audio.delta", audio: Buffer.from(text).toString("base64") })
        + (ends ? data({ type: "speech.audio.done", usage: { input_tokens: 41, output_tokens: 7, total_tokens: 48 } }) : ""),
      error: data({ error: { message: "late trouble", type: "server_error" } }),
    };
  }
  const response = (status: string, extra = {}) => ({ id: "resp_late", object: "response", status, model, output: [], ...extra });
  const item = { type: "message", id: "msg_late", role: "assistant", status: "completed", content: [{ type: "output_text", text, annotations: [] }] };
  return {
    answer: sse("response.created", { response: response("in_progress") })
      + sse("response.output_text.delta", { item_id: "msg_late", output_index: 0, content_index: 0, delta: text })
      + (ends
        ? sse("response.completed", {
          response: response("completed", {
            output: [item], ...(s.usage ? { usage: { input_tokens: 41, output_tokens: 7, total_tokens: 48 } } : {}),
          }),
        })
        : ""),
    error: sse("error", { code: s.code ?? "server_error", message: "late trouble", param: null }),
  };
}

/** Plays the script an upstream model name `<wire>.<scenario>` stands for. */
async function startUpstream() {
  const calls: Record<string, number> = {};
  const server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const form = req.headers["content-type"]?.startsWith("multipart/form-data");
      const body = (form ? { model: /name="model"\r\n(?:[^\r]+\r\n)*\r\n([^\r]+)/.exec(raw)![1]! } : JSON.parse(raw)) as {
        model?: string; stream?: boolean;
      };
      const model = body.model ?? /models\/([^:]+):/.exec(decodeURIComponent(req.url!))![1]!;
      calls[model] = (calls[model] ?? 0) + 1;
      const [wire, name] = model.split("__") as [Wire, string];
      const s = name === "failed" ? FAILED_FINISH : name === "unspecified" ? UNSPECIFIED : SCENARIOS[name.replace(/^backup$/, "usage")]!;
      if (wire === "chat" && !body.stream) {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({
          id: "chatcmpl-member", object: "chat.completion", created: 1_700_000_000, model,
          choices: [{ index: 0, message: { role: "assistant", content: "a view" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
        }));
        return;
      }
      const { answer, error } = script(wire, model, s);
      const then: string = name === "backup" ? "end" : (s.then ?? "drop");
      res.writeHead(200, {
        "content-type": "text/event-stream",
        ...(s.sized ? { "content-length": Buffer.byteLength(answer + error) } : {}),
      });
      res.write(answer);
      if (then === "end") res.end();
      // Let the answer leave before what follows it.
      if (then === "drop") setTimeout(() => res.destroy(), 200);
      if (then === "error") setTimeout(() => res.end(error), 200);
      if (then === "open-error") setTimeout(() => res.end(error.trimEnd()), 200);
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as { port: number };
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    calls,
    async close() {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

// Each entry, and the wire of the upstream behind it.
const ENTRIES = {
  chat: "chat",
  "gemini-converted": "chat",
  "gemini-native": "gemini",
  "messages-native": "messages",
  "responses-native": "responses",
} as const satisfies Record<string, Wire>;
type Entry = keyof typeof ENTRIES;
const entries = Object.keys(ENTRIES) as Entry[];

describe("an upstream failure after the finished answer", () => {
  let app: SpawnedApp | undefined;
  let admin: AdminClient | undefined;
  let sls: MockSls | undefined;
  let upstream: Awaited<ReturnType<typeof startUpstream>> | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    upstream = await startUpstream();
    app = await spawnApp({ extraEnv: { SLS_CRED_LATE_AK_ID: "mock-akid", SLS_CRED_LATE_AK_SECRET: "mock-secret" } });
    admin = new AdminClient(app.adminUrl, app.adminKey, app.metricsUrl);
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "stream-late-failure", enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "stream-late-failure", logstore: LOGSTORE, credential_ref: "late", content_mode: "metadata_only",
    });
    const guards = Object.fromEntries(await Promise.all(
      Object.entries({ window: "window", held: "buffer_full" }).map(async ([guard, mode]) => [
        guard,
        (await seed.createGuardrail(
          {
            name: `late-${guard}`, enabled: true, kind: "pii", hook_point: "output",
            detectors: [{ type: "email", action: "block" }], stream_processing_mode: mode,
          },
          { attach: false },
        )).id,
      ]),
    ));
    const key = (display_name: string, path: string, extra: Record<string, unknown> = {}) =>
      seed.createProviderKey({ display_name, api_key: "sk-mock", api_base: `${upstream!.baseUrl}${path}`, ...extra });
    const keys: Record<Wire, { id: string }> = {
      chat: await key("late-chat", "/v1", { apis: {} }),
      gemini: await key("late-gemini", "/v1beta", { apis: { gemini: {} } }),
      messages: await key("late-messages", "", { provider: "anthropic", adapter: "anthropic" }),
      responses: await key("late-responses", "/v1"),
      transcript: await key("late-transcript", "/v1"),
      chunks: await key("late-chunks", "/v1"),
      speech: await key("late-speech", "/v1"),
    };
    const names: string[] = [];
    const model = async (wire: Wire, name: string, s: Scenario, extra: Record<string, unknown> = {}) => {
      const upstreamModel = `${wire}__${name}`;
      const created = await seed.createModel({
        display_name: upstreamModel, provider: wire === "messages" ? "anthropic" : "openai",
        model_name: upstreamModel, provider_key_id: keys[wire].id,
        ...(s.then === "stall" ? { stream_timeout: 1_500 } : {}), ...extra,
      });
      if (s.guard) await seed.attachGuardrailToModel(guards[s.guard]!, created.id);
      names.push(upstreamModel);
    };
    for (const wire of Object.keys(keys) as Wire[]) {
      for (const [name, s] of Object.entries(SCENARIOS)) {
        await model(wire, name, s, { cooldown: { enabled: true, default_seconds: 300 } });
      }
    }
    await model("chat", "failed", FAILED_FINISH);
    await model("gemini", "unspecified", UNSPECIFIED);
    await model("responses", "backup", {});
    await model("transcript", "backup", {});
    for (const [wire, first] of [
      ...["held", "held-stall", "held-in-band", "cut-held-stall"].map((name) => ["responses", name] as const),
      ...["held", "held-stall", "cut-held-stall"].map((name) => ["transcript", name] as const),
    ]) {
      const group = `failover-${wire}-${first}`;
      const routed = await seed.createModel({
        display_name: group,
        routing: {
          strategy: "failover", retries: 0, max_fallbacks: 1,
          targets: [{ model: `${wire}__${first}` }, { model: `${wire}__backup` }],
        },
      });
      await seed.attachGuardrailToModel(guards.held!, routed.id);
      names.push(group);
    }
    await seed.createModel({
      display_name: "late-ensemble",
      ensemble: { panel: [{ model: "chat__bare" }], judge: { model: "chat__usage" }, min_responses: 1 },
    });
    await seed.createModel({
      display_name: "late-ensemble-bare",
      ensemble: { panel: [{ model: "chat__usage" }], judge: { model: "chat__bare" }, min_responses: 1 },
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: [...names, "late-ensemble", "late-ensemble-bare"],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 120_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await sls?.close();
  });

  async function send(entry: Entry, model: string, extra: Record<string, unknown> = {}, leave = false) {
    const [path, body] = {
      chat: ["/v1/chat/completions", { model, stream: true, messages: [{ role: "user", content: "hi" }] }],
      messages: ["/v1/messages", { model, stream: true, max_tokens: 64, messages: [{ role: "user", content: "hi" }] }],
      responses: ["/v1/responses", { model, stream: true, input: "hi" }],
      gemini: [`/v1beta/models/${model}:streamGenerateContent?alt=sse`, { contents: [{ role: "user", parts: [{ text: "hi" }] }] }],
    }[entry.split("-")[0] as "chat" | "gemini" | "messages" | "responses"] as [string, Record<string, unknown>];
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-aisix-api-key": CALLER, authorization: `Bearer ${CALLER}` },
      body: JSON.stringify({ ...body, ...extra }),
    });
    return outcome(res, leave);
  }

  /** Whether the target is cooling down, once the request's row is out. */
  async function cooling(model: string) {
    const row = (await admin!.listModelStatuses()).find((r) => r.display_name === model);
    expect(row, model).toBeDefined();
    return row!.status === "cooldown";
  }

  /** How the response ended, and the usage row it left. */
  async function outcome(res: Response, leave = false) {
    let text = "";
    let aborted = false;
    const decoder = new TextDecoder();
    try {
      for await (const part of res.body!) {
        text += decoder.decode(part, { stream: true });
        if (leave) break;
      }
    } catch {
      aborted = true;
    }
    const requestId = res.headers.get("x-aisix-request-id")!;
    const row = await waitForSlsLog(sls!, LOGSTORE, (l) => l.get("request_id") === requestId, requestId);
    return { status: res.status, text, aborted, row };
  }

  const AUDIO = {
    transcript: "/v1/audio/transcriptions",
    chunks: "/v1/audio/translations",
    speech: "/v1/audio/speech",
  } as const;
  async function sendAudio(wire: keyof typeof AUDIO, model: string) {
    const headers = { authorization: `Bearer ${CALLER}` };
    const form = new FormData();
    form.set("model", model);
    form.set("stream", "true");
    form.set("file", new Blob([new Uint8Array([0x49, 0x44, 0x33])], { type: "audio/mpeg" }), "a.mp3");
    const res = await fetch(`${app!.proxyUrl}${AUDIO[wire]}`, {
      method: "POST",
      ...(wire === "speech"
        ? {
          headers: { ...headers, "content-type": "application/json" },
          body: JSON.stringify({ model, input: "hello", voice: "alloy", stream_format: "sse" }),
        }
        : { headers, body: form }),
    });
    return outcome(res);
  }

  const payloads = (text: string) =>
    text.split("\n").filter((l) => l.startsWith("data: ") && l !== "data: [DONE]")
      .map((l) => JSON.parse(l.slice(6)) as Record<string, any>);

  /** The response a complete answer gets from `entry`. */
  function expectComplete(entry: Entry, name: string, text: string) {
    const wire = ENTRIES[entry];
    const model = `${wire}__${name}`;
    const { answer } = script(wire, model, SCENARIOS[name]!);
    if (entry === "chat") {
      expect(text.endsWith("data: [DONE]\n\n"), text).toBe(true);
      const frames = payloads(text);
      expect(frames.every((f) => !f.error), text).toBe(true);
      expect(frames.map((f) => f.choices?.[0]?.delta?.content ?? "").join("")).toBe(ANSWER);
      expect(frames.filter((f) => f.choices?.[0]?.finish_reason === "stop")).toHaveLength(1);
    } else if (entry === "gemini-converted") {
      const frames = payloads(text);
      expect(frames.every((f) => !f.error), text).toBe(true);
      expect(frames.flatMap((f) => f.candidates?.[0]?.content?.parts ?? []).map((p) => p.text ?? "").join("")).toBe(ANSWER);
      expect(frames.filter((f) => f.candidates?.[0]?.finishReason === "STOP")).toHaveLength(1);
    } else if (entry === "gemini-native") {
      expect(text).toBe(answer);
    } else if (entry === "messages-native") {
      expect(text).toBe(answer + sse("message_stop", {}));
    } else {
      const frames = payloads(text);
      expect(frames.map((f) => f.type)).toEqual(["response.created", "response.output_text.delta", "response.completed"]);
      expect(frames[2]!.response.output[0].content[0].text).toBe(ANSWER);
    }
  }

  const completes = entries.flatMap((entry) =>
    ["usage", "bare", "stall", "in-band", "open-in-band", "open-in-band-window", "open-in-band-held", "window", "held", "held-stall", "held-in-band"].map((name) => [entry, name] as const));
  test.concurrent.for(completes)("%s completes: %s", async ([entry, name], ctx) => {
    if (!app) return ctx.skip();
    const model = `${ENTRIES[entry]}__${name}`;
    const { status, text, aborted, row } = await send(entry, model);
    // The `usage` targets also serve the cases that ask for two choices.
    if (name !== "usage") expect(await cooling(model)).toBe(false);
    expect(status).toBe(200);
    expect(aborted).toBe(false);
    expectComplete(entry, name, text);
    expect(row.get("status_code")).toBe("200");
    expect(row.get("error_class") ?? "").toBe("");
    if (SCENARIOS[name]!.usage) {
      expect(row.get("prompt_tokens")).toBe("41");
      expect(row.get("completion_tokens")).toBe("7");
    } else {
      expect(Number(row.get("prompt_tokens"))).toBeGreaterThan(0);
      expect(Number(row.get("completion_tokens"))).toBeGreaterThan(0);
    }
  });

  test.concurrent.for(["usage", "bare"])("chat reports usage only when asked: %s", async (name, ctx) => {
    if (!app) return ctx.skip();
    const without = await send("chat", `chat__${name}`);
    expectComplete("chat", name, without.text);
    expect(payloads(without.text).filter((f) => f.usage)).toHaveLength(0);
    const asked = await send("chat", `chat__${name}`, { stream_options: { include_usage: true } });
    expectComplete("chat", name, asked.text);
    const reports = payloads(asked.text).filter((f) => f.usage);
    expect(reports).toHaveLength(1);
    expect(reports[0]!.usage.prompt_tokens).toBe(Number(asked.row.get("prompt_tokens")));
    expect(reports[0]!.usage.completion_tokens).toBe(Number(asked.row.get("completion_tokens")));
  });

  test("an ensemble completes when its judge fails late", async (ctx) => {
    if (!app) return ctx.skip();
    // The judge writes one answer, whatever the caller's `n`.
    const { text, row } = await send("chat", "late-ensemble", { n: 2 });
    expectComplete("chat", "usage", text);
    expect(row.get("status_code")).toBe("200");
    // A judge that never reported usage leaves the panel's in the usage chunk.
    const bare = await send("chat", "late-ensemble-bare", { stream_options: { include_usage: true } });
    expectComplete("chat", "bare", bare.text);
    const reports = payloads(bare.text).filter((f) => f.usage);
    expect(reports.map((f) => f.usage.total_tokens)).toEqual([8]);
  });

  test.concurrent.for(entries)("%s: a guardrail block still wins", async (entry, ctx) => {
    if (!app) return ctx.skip();
    const { text, row } = await send(entry, `${ENTRIES[entry]}__held-block`);
    expect(text).not.toContain(EMAIL);
    expect(text).toContain("blocked by content policy");
    expect(row.get("guardrail_blocked")).toBe("true");
  });

  async function expectFailure(sent: Awaited<ReturnType<typeof send>>) {
    // A relayed stream that goes silent just ends, without its last events.
    const silent = sent.row.get("status_code") === "504";
    expect(
      silent || sent.aborted || sent.status !== 200 || payloads(sent.text).some((f) => f.error || f.type === "error"), sent.text,
    ).toBe(true);
    expect(sent.text).not.toContain("[DONE]");
    expect(sent.text).not.toContain("message_stop");
    expect(Number(sent.row.get("status_code"))).toBeGreaterThanOrEqual(500);
  }

  const cuts = entries.flatMap((entry) => ["cut", "cut-stall", "cut-in-band", "cut-held", "cut-held-stall", "cut-held-in-band"].map((name) => [entry, name] as const));
  test.concurrent.for(cuts)("%s: a failure before the finish is an error and cools the target down: %s", async ([entry, name], ctx) => {
    if (!app) return ctx.skip();
    const model = `${ENTRIES[entry]}__${name}`;
    await expectFailure(await send(entry, model));
    expect(await cooling(model)).toBe(true);
  });

  test("an error about the request itself leaves the target serving", async (ctx) => {
    if (!app) return ctx.skip();
    await expectFailure(await send("responses-native", "responses__cut-refused"));
    expect(await cooling("responses__cut-refused")).toBe(false);
  });

  test.concurrent.for(entries)("%s: a caller that leaves does not cool the target down", async (entry, ctx) => {
    if (!app) return ctx.skip();
    const { row } = await send(entry, `${ENTRIES[entry]}__cut-left`, {}, true);
    expect(row.get("status_code")).toBe("499");
    expect(await cooling(`${ENTRIES[entry]}__cut-left`)).toBe(false);
  });

  test("one finished choice of two is not the whole answer", async (ctx) => {
    if (!app) return ctx.skip();
    await expectFailure(await send("chat", "chat__usage", { n: 2 }));
    for (const model of ["chat__usage", "gemini__usage"]) {
      await expectFailure(await send("gemini-native", model, { generationConfig: { candidateCount: 2 } }));
    }
  });

  test("a finish reason Gemini leaves unspecified is no finish", async (ctx) => {
    if (!app) return ctx.skip();
    await expectFailure(await send("gemini-native", "gemini__unspecified"));
    // The same upstream, converted.
    await expectFailure(await send("chat", "gemini__unspecified"));
  });

  test("a finish reason of `error` is a failed answer", async (ctx) => {
    if (!app) return ctx.skip();
    await expectFailure(await send("chat", "chat__failed"));
  });

  // This guardrail mode reads the whole Responses stream before the client
  // gets a response head, where a failure is otherwise retried elsewhere.
  test.for(["held", "held-stall", "held-in-band"])("a whole held Responses answer is not retried: %s", async (name, ctx) => {
    if (!app) return ctx.skip();
    const { calls } = upstream!;
    const model = `responses__${name}`;
    const before = calls[model] ?? 0;
    const spare = calls.responses__backup ?? 0;
    for (const sent of [1, 2]) {
      const { status, text } = await send("responses-native", `failover-responses-${name}`);
      expect(status).toBe(200);
      expectComplete("responses-native", name, text);
      // The second request reaching the same target shows no cooldown.
      expect(calls[model]).toBe(before + sent);
    }
    expect(calls.responses__backup ?? 0).toBe(spare);
  });

  test("a held Responses answer that stalls before its end still fails over and cools the target down", async (ctx) => {
    if (!app) return ctx.skip();
    const { calls } = upstream!;
    const model = "responses__cut-held-stall";
    const spare = calls.responses__backup ?? 0;
    for (const sent of [1, 2]) {
      const { status, text } = await send("responses-native", "failover-responses-cut-held-stall");
      expect(status).toBe(200);
      expectComplete("responses-native", "held", text);
      expect(calls.responses__backup).toBe(spare + sent);
      // One call in all, from here or from the case above.
      expect(calls[model]).toBe(1);
    }
  });

  const audio = Object.keys(AUDIO) as (keyof typeof AUDIO)[];
  // Synthesized speech carries no text for an output guardrail to hold.
  const audioCompletes = audio.flatMap((wire) =>
    ["usage", "stall", "in-band", "open-in-band", ...(wire === "speech" ? ["sized", "sized-stall", "sized-in-band"] : ["window", "held", "held-stall", "held-in-band"])]
      .map((name) => [wire, name] as const));
  test.concurrent.for(audioCompletes)("audio %s completes: %s", async ([wire, name], ctx) => {
    if (!app) return ctx.skip();
    const model = `${wire}__${name}`;
    const { status, text, aborted, row } = await sendAudio(wire, model);
    expect(await cooling(model)).toBe(false);
    expect(status).toBe(200);
    expect(aborted).toBe(false);
    expect(text).toBe(script(wire, model, SCENARIOS[name]!).answer + (wire === "chunks" ? "data: [DONE]\n\n" : ""));
    expect(row.get("status_code")).toBe("200");
    expect(row.get("error_class") ?? "").toBe("");
    if (wire === "transcript") expect(row.get("completion_tokens")).toBe("7");
  });

  const audioCuts = audio.flatMap((wire) =>
    ["cut", "cut-stall", "cut-in-band", ...(wire === "speech" ? ["cut-sized-stall"] : ["cut-window-stall", "cut-held-in-band", "cut-held", "cut-held-stall"])].map((name) => [wire, name] as const));
  test.concurrent.for(audioCuts)("audio %s: a failure before the finish is an error and cools the target down: %s", async ([wire, name], ctx) => {
    if (!app) return ctx.skip();
    const sent = await sendAudio(wire, `${wire}__${name}`);
    await expectFailure(sent);
    expect(await cooling(`${wire}__${name}`)).toBe(true);
    if (wire === "speech" && name.endsWith("stall")) {
      expect(sent.row.get("status_code")).toBe("504");
      expect(sent.aborted).toBe(true);
    }
  });

  test.concurrent.for(["held-block", "window-block-stall"])("audio: a guardrail block still wins: %s", async (name, ctx) => {
    if (!app) return ctx.skip();
    const { text, row } = await sendAudio("transcript", `transcript__${name}`);
    expect(text).not.toContain(EMAIL);
    expect(text).toContain("blocked by content policy");
    expect(row.get("guardrail_blocked")).toBe("true");
    expect(row.get("status_code")).toBe("422");
    expect(row.get("error_class")).toBe("content_filter");
    expect(row.get("error_message")).toContain("blocked by content policy");
  });

  test("a whole held transcript is not retried, and one that stalls before its end is", async (ctx) => {
    if (!app) return ctx.skip();
    const { calls } = upstream!;
    for (const name of ["held", "held-stall"]) {
      const before = calls[`transcript__${name}`] ?? 0;
      for (const sent of [1, 2]) {
        const { status, row } = await sendAudio("transcript", `failover-transcript-${name}`);
        expect(status).toBe(200);
        expect(row.get("status_code")).toBe("200");
        expect(calls[`transcript__${name}`]).toBe(before + sent);
      }
    }
    expect(calls.transcript__backup ?? 0).toBe(0);
    expect((await sendAudio("transcript", "failover-transcript-cut-held-stall")).status).toBe(200);
    expect(calls.transcript__backup).toBe(1);
  });
});
