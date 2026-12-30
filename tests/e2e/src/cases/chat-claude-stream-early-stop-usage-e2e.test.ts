import { createHash } from "node:crypto";
import { createServer, type ServerResponse, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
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

// E2E: a stream to a Claude-protocol upstream that stops before its closing
// `message_delta` — the client goes away, or the upstream fails mid-stream.
// Claude reports the input and cache counts on the first event,
// `message_start`, so the usage event must carry those as reported rather
// than an estimate of the prompt, as `/v1/messages` does. That includes a
// client that leaves while Claude thinks silently, before the stream has
// anything to show, whether the response was already committed or still
// waited for its first chunk (a model with `stream_timeout`). Covered for a chat
// completions stream (with and without `include_usage`) on Anthropic and on
// Claude on Vertex AI, and for a Responses API stream on Anthropic.
//
// The same counts belong to an attempt that fails before its first content
// and hands over to the next target of a group: they are recorded on that
// attempt's own row, count against the token limits, and never add to the row
// of the target that answered.

const CALLER = "sk-claude-stream-early-stop";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "e2e";
const LOGSTORE = "claude-early-stop-store";

const INPUT = 1699;
const CACHE_READ = 300;
const CACHE_WRITE = 40;

function startFrames(): string {
  return [
    {
      type: "message_start",
      message: {
        id: "msg_early_stop",
        type: "message",
        role: "assistant",
        content: [],
        model: "claude-haiku-4-5",
        stop_reason: null,
        stop_sequence: null,
        usage: {
          input_tokens: INPUT,
          cache_read_input_tokens: CACHE_READ,
          cache_creation_input_tokens: CACHE_WRITE,
          output_tokens: 1,
        },
      },
    },
    { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "One, " } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "two, " } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "three." } },
  ]
    .map((f) => `event: ${f.type}\ndata: ${JSON.stringify(f)}\n\n`)
    .join("");
}

const UPSTREAM_ERROR = `event: error\ndata: ${JSON.stringify({
  type: "error",
  error: { type: "overloaded_error", message: "Overloaded" },
})}\n\n`;

const THINKING_START = `event: content_block_start\ndata: ${JSON.stringify({
  type: "content_block_start",
  index: 0,
  content_block: { type: "thinking", thinking: "", signature: "" },
})}\n\n`;

const BACKUP_USAGE = { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 };
const BACKUP_STREAM = [
  { choices: [{ index: 0, delta: { role: "assistant", content: "from backup" }, finish_reason: null }] },
  { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
  { choices: [], usage: BACKUP_USAGE },
]
  .map((c) => `data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 0, model: "m", ...c })}\n\n`)
  .join("") + "data: [DONE]\n\n";

// The same answer on the Responses API, which an OpenAI target serves itself.
const BACKUP_RESPONSE = [
  { type: "response.output_text.delta", item_id: "o", output_index: 0, content_index: 0, delta: "from backup" },
  {
    type: "response.completed",
    response: {
      id: "resp", object: "response", created_at: 0, status: "completed", model: "m", output: [],
      usage: { input_tokens: 5, output_tokens: 2, total_tokens: 7 },
    },
  },
]
  .map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`)
  .join("");

let thinkingRequests = 0;
let refusedRequests = 0;
const stalled: ServerResponse[] = [];

function startUpstream(): Server {
  const server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      const path = req.url ?? "";
      const body = JSON.parse(raw || "{}") as Record<string, unknown>;
      const target = path.includes(":stream") ? path : String(body.model ?? "");
      res.writeHead(200, { "content-type": "text/event-stream" });
      if (target.includes("backup")) {
        res.end(path.endsWith("/responses") ? BACKUP_RESPONSE : BACKUP_STREAM);
        return;
      }
      if (target.includes("no-content")) {
        refusedRequests += 1;
        res.end(startFrames().split("\n\n")[0] + "\n\n" + UPSTREAM_ERROR);
        return;
      }
      if (target.includes("thinking")) {
        // `display: "omitted"`: nothing more until the thinking is over.
        res.write(startFrames().split("\n\n")[0] + "\n\n" + THINKING_START);
        thinkingRequests += 1;
        stalled.push(res);
        return;
      }
      res.write(startFrames());
      if (target.includes("cut-error")) {
        res.end(UPSTREAM_ERROR);
      } else {
        stalled.push(res);
      }
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  return server;
}

const PLATFORMS = ["anthropic", "vertex"] as const;
const MODES = ["cut-error", "cut-hang"] as const;
const THINKING_MODELS: Record<string, Record<string, number>> = {
  "early-stop-thinking-chat": {},
  "early-stop-thinking-responses": {},
  "early-stop-thinking-peek-chat": { stream_timeout: 60_000 },
  "early-stop-thinking-peek-responses": { stream_timeout: 60_000 },
};
// Targets that report their input and fail before any content.
const FAILING = {
  "early-stop-fail-error": { platform: "anthropic", upstream: "claude-haiku-4-5-no-content", stream_timeout: 60_000 },
  "early-stop-fail-timeout": { platform: "anthropic", upstream: "claude-haiku-4-5-thinking", stream_timeout: 500 },
  "early-stop-fail-vertex": { platform: "vertex", upstream: "claude-haiku-4-5-no-content", stream_timeout: 60_000 },
} as const;
const groupOf = (target: string) => `${target}-group`;
const TPM_GROUP = "early-stop-fail-tpm-group";
const HANG_GROUP = "early-stop-fail-hang-group";
const TPM_CALLER = "sk-claude-stream-early-stop-tpm";
const modelName = (platform: string, mode: string) => `early-stop-${platform}-${mode}`;

describe("a Claude stream that stops before message_delta accounts the reported input and cache counts", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let sls: MockSls | undefined;
  let etcdReachable = false;
  const failingIds: Record<string, string> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = startUpstream();
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-ak-id",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-ak-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "claude-early-stop-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "claude-early-stop-proj",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
    });
    const anthropicPk = await seed.createProviderKey({
      display_name: "early-stop-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-anth-mock",
      api_base: baseUrl,
    });
    const vertexPk = await seed.createProviderKey({
      display_name: "early-stop-vertex-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.early-stop", project: "p", region: "us-east5" }),
      api_base: baseUrl,
    });
    const names: string[] = [];
    for (const platform of PLATFORMS) {
      for (const mode of MODES) {
        const name = modelName(platform, mode);
        names.push(name);
        // The mock reads the mode from the upstream model name.
        await seed.createModel({
          display_name: name,
          provider: platform === "anthropic" ? "anthropic" : "google",
          model_name: `claude-haiku-4-5-${mode}`,
          provider_key_id: platform === "anthropic" ? anthropicPk.id : vertexPk.id,
        });
      }
    }
    for (const [name, limits] of Object.entries(THINKING_MODELS)) {
      names.push(name);
      await seed.createModel({
        display_name: name,
        provider: "anthropic",
        model_name: "claude-haiku-4-5-thinking",
        provider_key_id: anthropicPk.id,
        ...limits,
      });
    }
    for (const [name, target] of Object.entries(FAILING)) {
      const model = await seed.createModel({
        display_name: name,
        provider: target.platform === "anthropic" ? "anthropic" : "google",
        model_name: target.upstream,
        provider_key_id: target.platform === "anthropic" ? anthropicPk.id : vertexPk.id,
        stream_timeout: target.stream_timeout,
        retries: 0,
      });
      failingIds[name] = model.id;
    }
    await seed.createModel({
      display_name: "early-stop-fail-tpm",
      provider: "anthropic",
      model_name: "claude-haiku-4-5-no-content",
      provider_key_id: anthropicPk.id,
      stream_timeout: 60_000,
      retries: 0,
      rate_limit: { tpm: INPUT },
    });
    const openaiPk = await seed.createProviderKey({
      display_name: "early-stop-openai-pk",
      provider: "openai",
      adapter: "openai",
      api_key: "sk-openai-mock",
      api_base: `${baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "early-stop-backup",
      provider: "openai",
      model_name: "backup",
      provider_key_id: openaiPk.id,
      stream_timeout: 60_000,
    });
    const groups: [string, string[]][] = [
      ...Object.keys(FAILING).map((t): [string, string[]] => [groupOf(t), [t, "early-stop-backup"]]),
      [TPM_GROUP, ["early-stop-fail-tpm", "early-stop-backup"]],
      [HANG_GROUP, ["early-stop-fail-error", "early-stop-thinking-peek-chat"]],
    ];
    for (const [name, targets] of groups) {
      names.push(name);
      await seed.createModel({
        display_name: name,
        routing: { strategy: "failover", targets: targets.map((model) => ({ model })) },
      });
    }
    names.push("early-stop-fail-error");
    await seed.createApiKey({
      key_hash: createHash("sha256").update(TPM_CALLER).digest("hex"),
      allowed_models: names,
      rate_limit: { tpm: INPUT },
    });
    // Seeded last: this key authenticating implies the whole seed set landed.
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: names });
    const probe = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  });

  afterAll(async () => {
    for (const res of stalled) res.destroy();
    await app?.exit();
    await sls?.close();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  // Reads the stream until `until` matches (then disconnects) or it ends.
  async function stream(path: string, body: Record<string, unknown>, until?: RegExp) {
    const abort = new AbortController();
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      signal: abort.signal,
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ stream: true, ...body }),
    });
    const requestId = res.headers.get("x-aisix-request-id") ?? "";
    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let raw = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      raw += decoder.decode(value, { stream: true });
      if (until?.test(raw)) {
        abort.abort();
        break;
      }
    }
    return { status: res.status, requestId, raw };
  }

  async function expectReportedInput(value: string, field = "request_id") {
    const row = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get(field) === value,
      `usage row for ${value}`,
      15_000,
    );
    const all = JSON.stringify([...row]);
    expect(row.get("prompt_tokens"), all).toBe(String(INPUT));
    expect(row.get("cache_read_tokens"), all).toBe(String(CACHE_READ));
    expect(row.get("cache_creation_tokens"), all).toBe(String(CACHE_WRITE));
    return row;
  }

  const MESSAGES = [{ role: "user", content: "Count to three." }];

  for (const platform of PLATFORMS) {
    for (const mode of MODES) {
      for (const includeUsage of [false, true]) {
        const stop = mode === "cut-error" ? "an in-stream upstream error" : "a client disconnect";
        test(`chat ${platform}: ${stop}${includeUsage ? " with include_usage" : ""}`, async (ctx) => {
          if (!etcdReachable || !app) return ctx.skip();
          const out = await stream(
            "/v1/chat/completions",
            {
              model: modelName(platform, mode),
              messages: MESSAGES,
              ...(includeUsage ? { stream_options: { include_usage: true } } : {}),
            },
            mode === "cut-hang" ? /three\./ : undefined,
          );
          expect(out.status, out.raw).toBe(200);
          expect(out.raw).toContain("three.");
          if (mode === "cut-error") expect(out.raw).toContain("event: error");
          expect(out.raw, out.raw).not.toContain('"usage"');
          await expectReportedInput(out.requestId);
        });
      }
    }
  }

  for (const model of Object.keys(THINKING_MODELS)) {
    const [path, body] = model.endsWith("-chat")
      ? ["/v1/chat/completions", { messages: MESSAGES }]
      : ["/v1/responses", { input: "Count to three." }];
    test(`${path} ${model}: a client disconnect while Claude thinks silently`, async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const before = thinkingRequests;
      const abort = new AbortController();
      const sent = fetch(`${app.proxyUrl}${path}`, {
        method: "POST",
        signal: abort.signal,
        headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
        body: JSON.stringify({ model, stream: true, ...body }),
      })
        .then((res) => res.text())
        .catch(() => "");
      await expect.poll(() => thinkingRequests).toBe(before + 1);
      // The upstream wrote `message_start`; let the gateway read it.
      await new Promise((resolve) => setTimeout(resolve, 500));
      abort.abort();
      await sent;
      const row = await expectReportedInput(model, "requested_model");
      expect(row.get("status_code")).toBe("499");
      expect(row.get("completion_tokens")).toBe("0");
    });
  }

  const INGRESS = {
    chat: (model: string) => ["/v1/chat/completions", { model, messages: MESSAGES }] as const,
    responses: (model: string) => ["/v1/responses", { model, input: "Count to three." }] as const,
  };
  const attemptRow = (requestId: string, index: number) =>
    waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId && (l.get("attempt_index") ?? "0") === String(index),
      `attempt ${index} of ${requestId}`,
      15_000,
    );
  function expectAttemptReportedInput(row: Map<string, string>, target: string) {
    const all = JSON.stringify([...row]);
    expect(row.get("model_id"), all).toBe(failingIds[target]);
    expect(row.get("status_code"), all).not.toBe("200");
    expect(row.get("prompt_tokens"), all).toBe(String(INPUT));
    expect(row.get("cache_read_tokens"), all).toBe(String(CACHE_READ));
    expect(row.get("cache_creation_tokens"), all).toBe(String(CACHE_WRITE));
    expect(row.get("completion_tokens"), all).toBe("0");
  }

  for (const [ingress, target] of [
    ["chat", "early-stop-fail-error"],
    ["chat", "early-stop-fail-timeout"],
    ["chat", "early-stop-fail-vertex"],
    ["responses", "early-stop-fail-error"],
    ["responses", "early-stop-fail-timeout"],
  ] as const) {
    test(`${ingress} ${target}: the failed attempt keeps its reported counts, the answer its own`, async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const [path, body] = INGRESS[ingress](groupOf(target));
      const out = await stream(path, body);
      expect(out.status, out.raw).toBe(200);
      expect(out.raw).toContain("from backup");
      expectAttemptReportedInput(await attemptRow(out.requestId, 0), target);
      const answered = await attemptRow(out.requestId, 1);
      const all = JSON.stringify([...answered]);
      expect(answered.get("status_code"), all).toBe("200");
      expect(answered.get("prompt_tokens"), all).toBe(String(BACKUP_USAGE.prompt_tokens));
      expect(answered.get("cache_read_tokens") ?? "0", all).toBe("0");
    });
  }

  test("a request whose only attempt fails keeps the counts on its one row", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const [path, body] = INGRESS.chat("early-stop-fail-error");
    const out = await stream(path, body);
    expect(out.status, out.raw).toBeGreaterThanOrEqual(500);
    expectAttemptReportedInput(await attemptRow(out.requestId, 0), "early-stop-fail-error");
  });

  test("a failed attempt keeps its counts when the client leaves during the next one", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const before = thinkingRequests;
    const abort = new AbortController();
    const [path, body] = INGRESS.chat(HANG_GROUP);
    const sent = fetch(`${app.proxyUrl}${path}`, {
      method: "POST",
      signal: abort.signal,
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ stream: true, ...body }),
    })
      .then((res) => res.text())
      .catch(() => "");
    await expect.poll(() => thinkingRequests).toBe(before + 1);
    abort.abort();
    await sent;
    const row = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("requested_model") === HANG_GROUP && (l.get("attempt_index") ?? "0") === "0",
      "the failed attempt's row",
      15_000,
    );
    expectAttemptReportedInput(row, "early-stop-fail-error");
  });

  test("the counts of a failed attempt use up its target's token limit", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    await awaitWindowHeadroom();
    const before = refusedRequests;
    const [path, body] = INGRESS.chat(TPM_GROUP);
    for (let i = 0; i < 2; i++) {
      const out = await stream(path, body);
      expect(out.raw).toContain("from backup");
    }
    expect(refusedRequests - before).toBe(1);
  });

  test("the counts of a failed attempt use up the caller's token limit", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const [path, body] = INGRESS.responses(groupOf("early-stop-fail-error"));
    await awaitWindowHeadroom();
    const statuses: number[] = [];
    for (let i = 0; i < 2; i++) {
      const res = await fetch(`${app.proxyUrl}${path}`, {
        method: "POST",
        headers: { authorization: `Bearer ${TPM_CALLER}`, "content-type": "application/json" },
        body: JSON.stringify({ stream: true, ...body }),
      });
      await res.text();
      statuses.push(res.status);
    }
    expect(statuses).toEqual([200, 429]);
  });

  test("responses anthropic: a client disconnect", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const out = await stream(
      "/v1/responses",
      { model: modelName("anthropic", "cut-hang"), input: "Count to three." },
      /three\./,
    );
    expect(out.status, out.raw).toBe(200);
    await expectReportedInput(out.requestId);
  });
});
