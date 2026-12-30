import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the Amazon Bedrock provider against a mock bedrock-runtime host.
//
// - Grok and OpenAI GPT 5.6+ addressed through a cross-region inference
//   profile are served by bedrock-runtime's OpenAI-compatible Chat
//   Completions endpoint (SigV4-signed), and fall back to Converse when the
//   request needs something only Converse offers.
// - Converse requests follow the chat request: alternating roles, stop
//   sequences, the output cap, `response_format`, `reasoning_effort` per
//   publisher, Bedrock-native request blocks, model-specific fields, media
//   inside tool results, and ARN model ids.
// - The caller receives the upstream's own error message, on Bedrock and on
//   the other bridges.
// - `x-amzn-requestid` is the recorded provider request id.
// - Cohere embeddings take the caller's `input_type`.

const CALLER = "sk-bedrock-converse-cc-e2e";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const PNG_1PX =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

type Received = { path: string; headers: Record<string, string>; raw: string; body: any };
type Reply = { status?: number; headers?: Record<string, string>; body: unknown };
type Responder = (r: Received) => Reply;

const CONVERSE_TEXT = (text: string) => ({
  output: { message: { role: "assistant", content: [{ text }] } },
  stopReason: "end_turn",
  usage: { inputTokens: 10, outputTokens: 3, totalTokens: 13 },
  metrics: { latencyMs: 5 },
});

const CONVERSE_STREAM_TEXT = (text: string) =>
  eventStream([
    ["messageStart", { role: "assistant" }],
    ["contentBlockDelta", { contentBlockIndex: 0, delta: { text } }],
    ["contentBlockStop", { contentBlockIndex: 0 }],
    ["messageStop", { stopReason: "end_turn" }],
    ["metadata", { usage: { inputTokens: 10, outputTokens: 3, totalTokens: 13 }, metrics: { latencyMs: 5 } }],
  ]);

const CHAT_COMPLETION = {
  id: "chatcmpl-bedrock-cc",
  object: "chat.completion",
  model: "global.openai.gpt-6.1-sol",
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "call_0", type: "function", function: { name: "get_weather", arguments: "{}" } },
          { id: "call_1", type: "function", function: { name: "get_weather", arguments: "{\"day\":2}" } },
        ],
      },
      finish_reason: "tool_calls",
    },
  ],
  usage: { prompt_tokens: 9, completion_tokens: 4, total_tokens: 13 },
};

/** The application inference profile this account may resolve, and the model it routes to. */
const CLAUDE_PROFILE_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/claudeprofile1";
/** The same for a Cohere Rerank model. */
const RERANK_PROFILE_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/rerankprofile1";

/** The default answer for each Bedrock operation the gateway calls. */
const defaultReply: Responder = (r): Reply => {
  if (r.path === "/inference-profiles/claudeprofile1") {
    return {
      body: {
        inferenceProfileArn: CLAUDE_PROFILE_ARN,
        inferenceProfileId: "claudeprofile1",
        type: "APPLICATION",
        status: "ACTIVE",
        models: [
          { modelArn: "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0" },
          { modelArn: "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0" },
        ],
      },
    };
  }
  if (r.path === "/inference-profiles/rerankprofile1") {
    return { body: {
      inferenceProfileArn: RERANK_PROFILE_ARN,
      models: [{ modelArn: "arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0" }],
    } };
  }
  if (r.path === `/model/${RERANK_PROFILE_ARN}/invoke`) {
    return { body: { results: [{ index: 1, relevance_score: 0.9 }] } };
  }
  if (r.path.startsWith("/inference-profiles/")) {
    return {
      status: 403,
      headers: { "x-amzn-errortype": "AccessDeniedException:http://internal.amazon.com/coral/com.amazon.coral.service/" },
      body: { message: "User is not authorized to perform: bedrock:GetInferenceProfile" },
    };
  }
  if (r.path.endsWith("/openai/v1/chat/completions")) {
    if (r.body.stream) {
      const frames = [
        { id: "chatcmpl-s", choices: [{ index: 0, delta: { role: "assistant", content: "Hi " } }] },
        { id: "chatcmpl-s", choices: [{ index: 0, delta: { content: "there" }, finish_reason: "stop" }] },
        { id: "chatcmpl-s", choices: [], usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 } },
      ];
      return {
        headers: { "content-type": "text/event-stream" },
        body: frames.map((f) => `data: ${JSON.stringify(f)}\n\n`).join("") + "data: [DONE]\n\n",
      };
    }
    return { body: CHAT_COMPLETION };
  }
  if (r.path.endsWith("/converse-stream")) {
    return {
      headers: { "content-type": "application/vnd.amazon.eventstream" },
      body: CONVERSE_STREAM_TEXT("streamed answer"),
    };
  }
  if (r.path.endsWith("/converse")) return { body: CONVERSE_TEXT("converse answer") };
  if (r.path.endsWith("/invoke")) {
    if (r.body.texts) {
      return { body: { id: "e1", response_type: "embeddings_by_type", embeddings: { float: [[0.1, 0.2], [0.3, 0.4]] }, meta: { billed_units: { input_tokens: 6 } } } };
    }
    return {
      body: {
        id: "msg_bdrk_1",
        type: "message",
        role: "assistant",
        model: "claude",
        content: [{ type: "text", text: "invoke answer" }],
        stop_reason: "end_turn",
        usage: { input_tokens: 5, output_tokens: 2 },
      },
    };
  }
  return { status: 404, body: { message: `no route ${r.path}` } };
};

describe("Amazon Bedrock: Converse, Chat Completions and errors", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  const received: Received[] = [];
  let respond: Responder = defaultReply;

  async function chat(body: Record<string, unknown>) {
    const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    return { status: res.status, text, requestId: res.headers.get("x-aisix-request-id") ?? "" };
  }

  /** The requests the upstream received while `run` was in flight. */
  async function capture<T>(run: () => Promise<T>): Promise<{ result: T; sent: Received[] }> {
    const before = received.length;
    const result = await run();
    return { result, sent: received.slice(before) };
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req: IncomingMessage, res) => {
      let raw = "";
      req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
      req.on("end", () => {
        let body: any = {};
        try {
          body = JSON.parse(raw || "{}");
        } catch {
          body = {};
        }
        const r: Received = {
          path: decodeURIComponent(req.url ?? ""),
          headers: Object.fromEntries(
            Object.entries(req.headers).map(([k, v]) => [k, Array.isArray(v) ? v.join(",") : (v ?? "")]),
          ),
          raw,
          body,
        };
        received.push(r);
        const reply = respond(r);
        const headers = { "content-type": "application/json", ...(reply.headers ?? {}) };
        res.writeHead(reply.status ?? 200, headers);
        res.end(
          typeof reply.body === "string" || Buffer.isBuffer(reply.body)
            ? reply.body
            : JSON.stringify(reply.body),
        );
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const base = `http://127.0.0.1:${addr.port}`;

    // The access-log line the request-id case reads is an INFO line.
    app = await spawnApp({ extraEnv: { RUST_LOG: "info" } });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "bedrock-cc-e2e-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-cc-e2e",
        secret_access_key: "sk-cc-e2e",
        region: "us-east-1",
      }),
      api_base: base,
    });
    const models: Array<[string, string]> = [
      ["cc-gpt", "global.openai.gpt-6.1-sol"],
      ["cc-gpt-bare", "openai.gpt-6-sol"],
      ["cc-grok", "us.xai.grok-4.6"],
      ["cc-grok-bare", "xai.grok-4.6"],
      ["cc-llama", "meta.llama3-3-70b-instruct-v1:0"],
      ["cc-gptoss", "openai.gpt-oss-120b-1:0"],
      ["cc-nova2", "us.amazon.nova-2-lite-v1:0"],
      ["cc-claude", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"],
      ["cc-arn-app", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123xyz"],
      ["cc-arn-app-claude", CLAUDE_PROFILE_ARN],
      ["cc-arn-app-rerank", RERANK_PROFILE_ARN],
      [
        "cc-arn-claude",
        "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
      ],
      ["cc-cohere", "cohere.embed-v4:0"],
    ];
    for (const [alias, name] of models) {
      await seed.createModel({
        display_name: alias,
        provider: "bedrock",
        model_name: name,
        provider_key_id: pk.id,
      });
    }
    for (const [alias, mode] of [
      ["cc-llama-window", {}],
      ["cc-llama-buffered", { stream_processing_mode: "buffer_full" }],
    ] as const) {
      const model = await seed.createModel({
        display_name: alias,
        provider: "bedrock",
        model_name: "meta.llama3-3-70b-instruct-v1:0",
        provider_key_id: pk.id,
      });
      const mask = await seed.createGuardrail(
        {
          name: `${alias}-pii`,
          enabled: true,
          kind: "pii",
          hook_point: "output",
          detectors: [{ type: "email", action: "mask" }],
          ...mode,
        },
        { attach: false },
      );
      await seed.attachGuardrailToModel(mask.id, model.id);
    }
    const azure = await seed.createProviderKey({
      display_name: "bedrock-cc-e2e-azure",
      provider: "azure-openai",
      adapter: "azure-openai",
      api_key: "az-key",
      api_base: base,
    });
    await seed.createModel({
      display_name: "cc-azure",
      provider: "azure-openai",
      model_name: "gpt-4o-mini",
      provider_key_id: azure.id,
    });
    const openai = await seed.createProviderKey({
      display_name: "bedrock-cc-e2e-openai",
      api_key: "sk-openai",
      api_base: `${base}/oai`,
    });
    await seed.createModel({
      display_name: "cc-openai",
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: openai.id,
    });
    // Seeded last: this key authenticating implies the whole seed set is in
    // the gateway's snapshot.
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      await res.text();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  const skip = (ctx: { skip: () => void }) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return true;
    }
    respond = defaultReply;
    return false;
  };

  const TOOLS = [
    { type: "function", function: { name: "get_weather", parameters: { type: "object", properties: {} } } },
  ];

  // ── Chat Completions route ──────────────────────────────────────────

  test("a GPT 5.6-class model on a cross-region profile answers through Chat Completions, signed for bedrock", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({
        model: "cc-gpt",
        messages: [{ role: "user", content: "weather?" }],
        tools: TOOLS,
        reasoning_effort: "none",
        max_tokens: 64,
        stop: ["END"],
        n: 1,
      }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent).toHaveLength(1);
    expect(sent[0].path).toBe("/openai/v1/chat/completions");
    expect(sent[0].headers.authorization).toMatch(/^AWS4-HMAC-SHA256 Credential=AKIA-cc-e2e\/\d{8}\/us-east-1\/bedrock\/aws4_request/);
    expect(sent[0].body.model).toBe("global.openai.gpt-6.1-sol");
    expect(sent[0].body.max_completion_tokens).toBe(64);
    expect(sent[0].body.max_tokens).toBeUndefined();
    expect(sent[0].body.stop).toEqual(["END"]);
    expect(sent[0].body.n).toBe(1);
    expect(sent[0].body.tools).toHaveLength(1);
    // The positional `call_0` / `call_1` are replaced by unique ids, one per call.
    const body = JSON.parse(result.text);
    const ids = body.choices[0].message.tool_calls.map((c: any) => c.id);
    expect(ids).toHaveLength(2);
    for (const id of ids) expect(id).toMatch(/^call_[0-9a-f]{32}$/);
    expect(ids[0]).not.toBe(ids[1]);
  });

  test("a Chat Completions error keeps the endpoint's own message and code", async (ctx) => {
    if (skip(ctx)) return;
    respond = () => ({
      status: 400,
      body: {
        error: {
          type: "invalid_request_error",
          code: "context_length_exceeded",
          message: "This model's maximum context length is 400000 tokens.",
        },
      },
    });
    const res = await chat({ model: "cc-gpt", messages: [{ role: "user", content: "hi" }] });
    expect(res.status).toBe(400);
    const body = JSON.parse(res.text);
    expect(body.error.message).toBe("This model's maximum context length is 400000 tokens.");
    expect(body.error.code).toBe("context_length_exceeded");
  });

  // AWS's refusal of a parameter for a model is answered with its own 400,
  // which the caller receives; nothing the caller sent is dropped first.
  const CHAT_COMPLETIONS_REFUSAL = "Unsupported parameter: 'temperature' is not supported with this model.";
  const refuseChatCompletions: Responder = (r) =>
    r.path.endsWith("/openai/v1/chat/completions")
      ? {
          status: 400,
          body: { error: { message: CHAT_COMPLETIONS_REFUSAL, type: "invalid_request_error", param: null, code: null } },
        }
      : defaultReply(r);

  test("a GPT model while it reasons gets its sampling and logprob parameters as sent", async (ctx) => {
    if (skip(ctx)) return;
    // Binary fractions, so the values survive the f32 sampling fields exactly.
    const params = {
      temperature: 0.5,
      top_p: 0.75,
      frequency_penalty: 0.5,
      presence_penalty: 0.25,
      logprobs: true,
      top_logprobs: 2,
      n: 2,
      stop: "END",
    };
    const { result, sent } = await capture(() =>
      chat({ model: "cc-gpt", messages: [{ role: "user", content: "hi" }], ...params }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent).toHaveLength(1);
    expect(sent[0].path).toBe("/openai/v1/chat/completions");
    expect(sent[0].body).toMatchObject(params);

    respond = refuseChatCompletions;
    const refused = await chat({ model: "cc-gpt", messages: [{ role: "user", content: "hi" }], ...params });
    expect(refused.status, refused.text).toBe(400);
    expect(JSON.parse(refused.text).error.message).toBe(CHAT_COMPLETIONS_REFUSAL);
  });

  test("Chat Completions streams through the same endpoint", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({ model: "cc-gpt", stream: true, messages: [{ role: "user", content: "hi" }] }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].path).toBe("/openai/v1/chat/completions");
    expect(sent[0].body.stream).toBe(true);
    expect(result.text).toContain("Hi ");
    expect(result.text).toContain("there");
    expect(result.text).toContain("[DONE]");
  });

  test("a GPT model with tools at its default effort falls back to Converse", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({ model: "cc-gpt", messages: [{ role: "user", content: "weather?" }], tools: TOOLS }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].path).toBe("/model/global.openai.gpt-6.1-sol/converse");
    expect(result.text).toContain("converse answer");
  });

  test("a Bedrock-native block keeps a Chat Completions model on Converse, at the top level", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({
        model: "cc-gpt",
        messages: [{ role: "user", content: "hi" }],
        guardrailConfig: { guardrailIdentifier: "gr-1", guardrailVersion: "2", trace: "enabled" },
        performanceConfig: { latency: "optimized" },
        requestMetadata: { team: "e2e" },
        service_tier: "auto",
      }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].path).toBe("/model/global.openai.gpt-6.1-sol/converse");
    expect(sent[0].body.guardrailConfig).toEqual({
      guardrailIdentifier: "gr-1",
      guardrailVersion: "2",
      trace: "enabled",
    });
    expect(sent[0].body.performanceConfig).toEqual({ latency: "optimized" });
    expect(sent[0].body.requestMetadata).toEqual({ team: "e2e" });
    expect(sent[0].body.serviceTier).toEqual({ type: "default" });
    // With a guardrail, the newest user text is what it evaluates.
    expect(sent[0].body.messages.at(-1).content).toEqual([{ guardContent: { text: { text: "hi" } } }]);
    expect(sent[0].body.additionalModelRequestFields).toBeUndefined();
  });

  test("a requested guardrail trace and response fields come back at the top level, streamed or not", async (ctx) => {
    if (skip(ctx)) return;
    const trace = {
      guardrail: {
        modelOutput: ["mail a@x.com"],
        inputAssessment: { "gr-1": { topicPolicy: { topics: [{ name: "t", type: "DENY", action: "BLOCKED" }] } } },
        // A member no SDK type knows is still the caller's to read.
        addedLater: { level: 2 },
      },
    };
    const extra = { stop_sequence: "END" };
    respond = (r) => {
      if (r.path.endsWith("/converse-stream")) {
        return {
          headers: { "content-type": "application/vnd.amazon.eventstream" },
          body: eventStream([
            ["messageStart", { role: "assistant" }],
            ["contentBlockDelta", { contentBlockIndex: 0, delta: { text: "streamed" } }],
            ["contentBlockStop", { contentBlockIndex: 0 }],
            ["messageStop", { stopReason: "end_turn", additionalModelResponseFields: extra }],
            ["metadata", { usage: { inputTokens: 10, outputTokens: 3, totalTokens: 13 }, metrics: { latencyMs: 5 }, trace }],
          ]),
        };
      }
      if (r.path.endsWith("/converse")) {
        return { body: { ...CONVERSE_TEXT("answer"), additionalModelResponseFields: extra, trace } };
      }
      const reply = defaultReply(r);
      return {
        ...reply,
        body: { ...(reply.body as object), "amazon-bedrock-guardrailAction": "NONE", "amazon-bedrock-trace": trace },
      };
    };
    const guardrailConfig = { guardrailIdentifier: "gr-1", guardrailVersion: "2", trace: "enabled" };
    const asked = {
      model: "cc-llama",
      guardrailConfig,
      additionalModelResponseFieldPaths: ["/stop_sequence"],
    };
    const ask = { messages: [{ role: "user", content: "hi" }] };
    const frames = (text: string) =>
      text
        .split("\n")
        .filter((l) => l.startsWith("data: {"))
        .map((l) => JSON.parse(l.slice(6)));

    const whole = JSON.parse((await chat({ ...asked, ...ask })).text);
    expect(whole.trace).toEqual(trace);
    expect(whole.additionalModelResponseFields).toEqual(extra);
    expect(whole.choices[0].message.content).toBe("answer");

    const streamed = frames((await chat({ ...asked, ...ask, stream: true })).text);
    const carrying = streamed.filter((f) => "trace" in f || "additionalModelResponseFields" in f);
    expect(carrying).toHaveLength(1);
    expect(carrying[0]).toEqual(streamed.at(-1));
    expect(carrying[0].choices[0].finish_reason).toBe("stop");
    expect(carrying[0].trace).toEqual(trace);
    expect(carrying[0].additionalModelResponseFields).toEqual(extra);

    // Claude, not streamed, is answered by InvokeModel, whose body names the
    // trace differently.
    const claude = JSON.parse((await chat({ model: "cc-claude", guardrailConfig, ...ask })).text);
    expect(claude["amazon-bedrock-trace"]).toEqual(trace);
    expect(claude).not.toHaveProperty("amazon-bedrock-guardrailAction");

    const responses = async (stream: boolean) => {
      const res = await fetch(`${app!.proxyUrl}/v1/responses`, {
        method: "POST",
        headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
        body: JSON.stringify({ ...asked, input: "hi", stream }),
      });
      return res.text();
    };
    expect(JSON.parse(await responses(false)).trace).toEqual(trace);
    const completed = frames(await responses(true)).at(-1);
    expect(completed.type).toBe("response.completed");
    expect(completed.response.trace).toEqual(trace);
    expect(completed.response.additionalModelResponseFields).toEqual(extra);

    // The trace quotes the model's text, so an output mask covers it too.
    for (const model of ["cc-llama-window", "cc-llama-buffered"]) {
      for (const stream of [false, true]) {
        const { text } = await chat({ ...asked, model, ...ask, stream });
        expect(text, `${model} stream=${stream}`).toContain('"modelOutput":["mail [EMAIL_REDACTED]"]');
        expect(text).not.toContain("a@x.com");
      }
    }

    // Not asked for: nothing of it is added, whatever the upstream sent.
    for (const body of [
      { model: "cc-llama" },
      { model: "cc-llama", stream: true },
      { model: "cc-claude" },
      { model: "cc-llama", guardrailConfig: { ...guardrailConfig, trace: "disabled" } },
    ]) {
      const { status, text } = await chat({ ...body, ...ask });
      expect(status, text).toBe(200);
      expect(text).not.toMatch(/trace|additionalModelResponseFields/);
    }
  });

  test("a guardrail evaluates the user's text, not a tool output beside it that answers no call", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/responses`, {
        method: "POST",
        headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
        body: JSON.stringify({
          model: "cc-nova2",
          input: [
            { type: "function_call_output", name: "ide_context", namespace: "agent", output: "open tabs" },
            { role: "user", content: "hi" },
          ],
          guardrailConfig: { guardrailIdentifier: "gr-1", guardrailVersion: "2" },
        }),
      });
      return { status: res.status, text: await res.text() };
    });
    expect(result.status, result.text).toBe(200);
    expect(sent[0].body.messages).toEqual([
      { role: "user", content: [{ text: "open tabs" }, { guardContent: { text: { text: "hi" } } }] },
    ]);
  });

  test("Grok keeps tools on Chat Completions and gets its penalties, stop, n and effort as sent", async (ctx) => {
    if (skip(ctx)) return;
    const params = {
      frequency_penalty: 0.5,
      presence_penalty: 0.5,
      reasoning_effort: "none",
      stop: ["END", "STOP"],
      n: 2,
    };
    const { result, sent } = await capture(() =>
      chat({ model: "cc-grok", messages: [{ role: "user", content: "weather?" }], tools: TOOLS, ...params }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].path).toBe("/openai/v1/chat/completions");
    expect(sent[0].body.model).toBe("us.xai.grok-4.6");
    expect(sent[0].body).toMatchObject(params);
    expect(sent[0].body.tools).toHaveLength(1);

    respond = refuseChatCompletions;
    const refused = await chat({ model: "cc-grok", messages: [{ role: "user", content: "hi" }], ...params });
    expect(refused.status, refused.text).toBe(400);
    expect(JSON.parse(refused.text).error.message).toBe(CHAT_COMPLETIONS_REFUSAL);
  });

  test("a non-string reasoning_effort reaches Chat Completions as sent", async (ctx) => {
    if (skip(ctx)) return;
    for (const model of ["cc-grok", "cc-gpt"]) {
      const { result, sent } = await capture(() =>
        chat({ model, messages: [{ role: "user", content: "hi" }], reasoning_effort: { level: "high" } }),
      );
      expect(result.status, result.text).toBe(200);
      expect(sent[0].path, model).toBe("/openai/v1/chat/completions");
      expect(sent[0].body.reasoning_effort, model).toEqual({ level: "high" });
    }
  });

  test("an in-region GPT id stays on Converse", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({ model: "cc-gpt-bare", messages: [{ role: "user", content: "hi" }] }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].path).toBe("/model/openai.gpt-6-sol/converse");
  });

  // ── Converse request shape ──────────────────────────────────────────

  test("ConverseStream merges a tool result and the user turn after it into one user message", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({
        model: "cc-claude",
        stream: true,
        tools: TOOLS,
        messages: [
          { role: "user", content: "weather?" },
          {
            role: "assistant",
            content: null,
            tool_calls: [{ id: "tooluse_1", type: "function", function: { name: "get_weather", arguments: "{}" } }],
          },
          { role: "tool", tool_call_id: "tooluse_1", content: "sunny" },
          { role: "user", content: "and tomorrow?" },
        ],
      }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].path).toMatch(/\/converse-stream$/);
    const roles = sent[0].body.messages.map((m: any) => m.role);
    expect(roles).toEqual(["user", "assistant", "user"]);
    const last = sent[0].body.messages[2].content;
    expect(last[0].toolResult.toolUseId).toBe("tooluse_1");
    expect(last.at(-1)).toEqual({ text: "and tomorrow?" });
  });

  test("a Claude reasoning effort rides output_config beside max_completion_tokens", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({
        model: "cc-claude",
        stream: true,
        messages: [{ role: "user", content: "think" }],
        max_completion_tokens: 3000,
        reasoning_effort: "high",
      }),
    );
    expect(result.status, result.text).toBe(200);
    const body = sent[0].body;
    expect(body.inferenceConfig.maxTokens).toBe(3000);
    expect(body.additionalModelRequestFields).toEqual({ output_config: { effort: "high" } });
  });

  test("a non-streamed Claude request with requestMetadata is served by Converse", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({ model: "cc-claude", messages: [{ role: "user", content: "hi" }], requestMetadata: { team: "e2e" } }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].path).toMatch(/\/converse$/);
    expect(sent[0].body.requestMetadata).toEqual({ team: "e2e" });
  });

  test("stop and max_completion_tokens reach inferenceConfig", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({ model: "cc-llama", messages: [{ role: "user", content: "hi" }], stop: "END", max_completion_tokens: 50 }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].body.inferenceConfig).toEqual({ maxTokens: 50, stopSequences: ["END"] });
  });

  // Models AWS refuses stop sequences for still get them, and the caller
  // receives AWS's refusal.
  test("gpt-oss, Grok and GPT get stop sequences on Converse, streamed or not", async (ctx) => {
    if (skip(ctx)) return;
    const refusal = "This model doesn't support the stopSequences field. Remove stopSequences and try again.";
    for (const model of ["cc-gptoss", "cc-grok-bare", "cc-gpt-bare"]) {
      for (const stream of [false, true]) {
        const what = `${model} stream=${stream}`;
        respond = defaultReply;
        const { result, sent } = await capture(() =>
          chat({ model, stream, messages: [{ role: "user", content: "hi" }], stop: ["END"], max_tokens: 50 }),
        );
        expect(result.status, `${what}: ${result.text}`).toBe(200);
        expect(sent[0].path, what).toMatch(stream ? /\/converse-stream$/ : /\/converse$/);
        expect(sent[0].body.inferenceConfig, what).toEqual({ maxTokens: 50, stopSequences: ["END"] });

        respond = () => ({
          status: 400,
          headers: { "x-amzn-errortype": "ValidationException:http://internal.amazon.com/coral/com.amazon.bedrock/" },
          body: { message: refusal },
        });
        const refused = await chat({ model, stream, messages: [{ role: "user", content: "hi" }], stop: ["END"] });
        expect(refused.status, `${what}: ${refused.text}`).toBe(400);
        expect(JSON.parse(refused.text).error.message, what).toBe(refusal);
      }
    }
  });

  // Converse is built from typed fields, so a value it cannot carry cannot be
  // forwarded for Bedrock to refuse: the gateway refuses it, naming the field.
  test("Converse refuses a stop or max_completion_tokens it cannot carry", async (ctx) => {
    if (skip(ctx)) return;
    const invalid: Array<[string, Record<string, unknown>]> = [
      ["stop", { stop: 5 }],
      ["stop", { stop: { a: 1 } }],
      ["stop", { stop: ["END", 1] }],
      ["stop", { stop: ["END", ""] }],
      ["max_completion_tokens", { max_completion_tokens: -1 }],
      ["max_completion_tokens", { max_completion_tokens: 1.5 }],
      ["max_completion_tokens", { max_completion_tokens: "many" }],
    ];
    const routes: Array<Record<string, unknown>> = [
      { model: "cc-llama" },
      { model: "cc-llama", stream: true },
      { model: "cc-gptoss" },
      { model: "cc-claude", stream: true },
      { model: "cc-claude", requestMetadata: { team: "a" } },
    ];
    for (const route of routes) {
      for (const [field, extra] of invalid) {
        const what = JSON.stringify({ ...route, ...extra });
        const { result, sent } = await capture(() =>
          chat({ ...route, messages: [{ role: "user", content: "hi" }], ...extra }),
        );
        expect(result.status, `${what}: ${result.text}`).toBe(400);
        const err = JSON.parse(result.text).error;
        expect(err.type, what).toBe("invalid_request_error");
        expect(err.message, what).toContain(field);
        expect(sent, what).toHaveLength(0);
      }
    }
    // A lone empty string is still skipped: Converse rejects it, and it asks
    // for nothing.
    const { result, sent } = await capture(() =>
      chat({ model: "cc-llama", messages: [{ role: "user", content: "hi" }], stop: "", max_completion_tokens: 50 }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].body.inferenceConfig).toEqual({ maxTokens: 50 });
  });

  // Converse refuses `stopSequences` beside an additional `stop_sequences`.
  test("ConverseStream to Claude lets a native stop_sequences win over stop", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({
        model: "cc-claude",
        stream: true,
        max_tokens: 60,
        stop: ["delta"],
        stop_sequences: ["beta"],
        messages: [{ role: "user", content: "hi" }],
      }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].path).toMatch(/\/converse-stream$/);
    expect(sent[0].body.inferenceConfig).toEqual({ maxTokens: 60 });
    expect(sent[0].body.additionalModelRequestFields).toEqual({ stop_sequences: ["beta"] });
  });

  // Values Claude's Messages API refuses are the upstream's to refuse, as on
  // the Anthropic route; a value OpenAI itself does not allow is refused,
  // naming the field.
  test("a non-streamed Claude request forwards stop as sent and refuses a wrong-typed stop or cap", async (ctx) => {
    if (skip(ctx)) return;
    const cases: Array<[Record<string, unknown>, Record<string, unknown>]> = [
      [{ stop: "" }, { stop_sequences: [""] }],
      [{ stop: ["", "gamma"] }, { stop_sequences: ["", "gamma"] }],
    ];
    for (const [extra, expected] of cases) {
      const { result, sent } = await capture(() =>
        chat({ model: "cc-claude", messages: [{ role: "user", content: "hi" }], ...extra }),
      );
      expect(result.status, result.text).toBe(200);
      expect(sent[0].path).toMatch(/\/invoke$/);
      expect(sent[0].body, JSON.stringify(extra)).toMatchObject(expected);
    }
    for (const [field, extra] of [
      ["stop", { stop: 5 }],
      ["max_completion_tokens", { max_completion_tokens: "many" }],
    ] as const) {
      const { result, sent } = await capture(() =>
        chat({ model: "cc-claude", messages: [{ role: "user", content: "hi" }], ...extra }),
      );
      expect(result.status, result.text).toBe(400);
      expect(JSON.parse(result.text).error.message).toContain(field);
      expect(sent).toHaveLength(0);
    }
  });

  test("an OpenAI GPT model on Converse gets reasoning.effort, its stop sequences, and its cap as sent", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({
        model: "cc-gpt-bare",
        messages: [{ role: "user", content: "hi" }],
        reasoning_effort: "high",
        stop: ["END"],
        max_tokens: 4,
      }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].body.additionalModelRequestFields).toEqual({ reasoning: { effort: "high" } });
    expect(sent[0].body.inferenceConfig).toEqual({ maxTokens: 4, stopSequences: ["END"] });
  });

  test("Nova 2 takes reasoning_effort as reasoningConfig", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({ model: "cc-nova2", messages: [{ role: "user", content: "hi" }], reasoning_effort: "medium" }),
    );
    expect(result.status, result.text).toBe(200);
    expect(sent[0].body.additionalModelRequestFields).toEqual({
      reasoningConfig: { type: "enabled", maxReasoningEffort: "medium" },
    });
  });

  test("gpt-oss gets reasoning_effort verbatim, outputConfig.textFormat for response_format, and model-specific fields", async (ctx) => {
    if (skip(ctx)) return;
    respond = (r) =>
      r.path.endsWith("/converse")
        ? {
            body: {
              output: { message: { role: "assistant", content: [{ text: '{"city":"Paris"}' }] } },
              stopReason: "end_turn",
              usage: { inputTokens: 10, outputTokens: 3, totalTokens: 13 },
              metrics: { latencyMs: 5 },
            },
          }
        : defaultReply(r);
    const { result, sent } = await capture(() =>
      chat({
        model: "cc-gptoss",
        messages: [{ role: "user", content: "where?" }],
        reasoning_effort: "high",
        response_format: {
          type: "json_schema",
          json_schema: { name: "place", schema: { type: "object", properties: { city: { type: "string" } } } },
        },
        additionalModelRequestFields: { custom_a: 1 },
        custom_b: "two",
        seed: 7,
      }),
    );
    expect(result.status, result.text).toBe(200);
    const body = sent[0].body;
    expect(body.additionalModelRequestFields).toEqual({
      custom_a: 1,
      custom_b: "two",
      reasoning_effort: "high",
      seed: 7,
    });
    expect(body.toolConfig).toBeUndefined();
    const definition = body.outputConfig.textFormat.structure.jsonSchema;
    expect(definition.name).toBe("place");
    expect(JSON.parse(definition.schema)).toEqual({
      type: "object",
      properties: { city: { type: "string" } },
      additionalProperties: false,
    });
    const reply = JSON.parse(result.text);
    expect(JSON.parse(reply.choices[0].message.content)).toEqual({ city: "Paris" });
    expect(reply.choices[0].finish_reason).toBe("stop");
  });

  test("tool_choice none with tool history sends no toolConfig and the history as text", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(() =>
      chat({
        model: "cc-llama",
        tools: TOOLS,
        tool_choice: "none",
        messages: [
          { role: "user", content: "weather?" },
          {
            role: "assistant",
            content: null,
            tool_calls: [{ id: "tooluse_9", type: "function", function: { name: "get_weather", arguments: "{}" } }],
          },
          { role: "tool", tool_call_id: "tooluse_9", content: "sunny" },
        ],
      }),
    );
    expect(result.status, result.text).toBe(200);
    const body = sent[0].body;
    expect(body.toolConfig).toBeUndefined();
    expect(JSON.stringify(body.messages)).not.toContain("toolUse");
    expect(body.messages[1].content).toEqual([{ text: "[tool call tooluse_9: get_weather({})]" }]);
    expect(body.messages[2].content).toEqual([{ text: "[tool result for tooluse_9: sunny]" }]);
  });

  test("a tool result's image rides beside the toolResult for every model, after the turn's results", async (ctx) => {
    if (skip(ctx)) return;
    const image = { type: "image_url", image_url: { url: `data:image/png;base64,${PNG_1PX}` } };
    const messages = [
      { role: "user", content: "look" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "tooluse_a", type: "function", function: { name: "get_weather", arguments: "{}" } },
          { id: "tooluse_b", type: "function", function: { name: "get_weather", arguments: "{}" } },
        ],
      },
      { role: "tool", tool_call_id: "tooluse_a", content: [{ type: "text", text: "chart a" }, image], cache_control: { type: "ephemeral" } },
      { role: "tool", tool_call_id: "tooluse_b", content: [{ type: "text", text: "chart b" }, image] },
    ];
    for (const [model, stream] of [["cc-claude", true], ["cc-gpt-bare", false]] as const) {
      const { result, sent } = await capture(() => chat({ model, stream, tools: TOOLS, messages }));
      expect(result.status, result.text).toBe(200);
      const turn = sent[0].body.messages[2].content;
      // Claude's breakpoint on the first result follows that result's image.
      expect(turn.map((b: any) => Object.keys(b)[0]), model).toEqual(
        model === "cc-claude"
          ? ["toolResult", "toolResult", "image", "cachePoint", "image"]
          : ["toolResult", "toolResult", "image", "image"],
      );
      expect(turn[0].toolResult).toEqual({ toolUseId: "tooluse_a", content: [{ text: "chart a" }] });
      expect(turn[1].toolResult).toEqual({ toolUseId: "tooluse_b", content: [{ text: "chart b" }] });
      expect(turn[2].image.format).toBe("png");
    }
  });

  test("Nova gets a cache point only after text and plain-text or spreadsheet documents", async (ctx) => {
    if (skip(ctx)) return;
    const cache_control = { type: "ephemeral" };
    const file = (mime: string, name: string) => ({
      type: "file",
      file: { filename: name, file_data: `data:${mime};base64,${Buffer.from("a,b").toString("base64")}` },
      cache_control,
    });
    const image = { type: "image_url", image_url: { url: `data:image/png;base64,${PNG_1PX}` }, cache_control };
    const messages = [
      { role: "system", content: [{ type: "text", text: "rules", cache_control }] },
      {
        role: "user",
        content: [
          { type: "text", text: "look", cache_control },
          image,
          file("application/pdf", "a.pdf"),
          file("text/csv", "a.csv"),
        ],
      },
      {
        role: "assistant",
        content: null,
        tool_calls: [{ id: "tooluse_a", type: "function", function: { name: "get_weather", arguments: "{}" } }],
        cache_control,
      },
      { role: "tool", tool_call_id: "tooluse_a", content: "sunny", cache_control },
      { role: "user", content: [{ type: "text", text: "and" }, { ...image, cache_control: undefined }], cache_control },
      { role: "assistant", content: "ok", cache_control },
      { role: "user", content: "go on" },
    ];
    for (const stream of [false, true]) {
      const { result, sent } = await capture(() => chat({ model: "cc-nova2", stream, tools: TOOLS, messages }));
      expect(result.status, result.text).toBe(200);
      const { system, messages: turns } = sent[0].body;
      const kinds = (blocks: any[]) => blocks.map((b) => Object.keys(b)[0]);
      expect(kinds(system)).toEqual(["text", "cachePoint"]);
      expect(turns.map((t: any) => kinds(t.content))).toEqual([
        ["text", "cachePoint", "image", "document", "document", "cachePoint"],
        ["toolUse"],
        ["toolResult", "text", "image"],
        ["text", "cachePoint"],
        ["text"],
      ]);
    }
  });

  test("ARN model ids dispatch: an application inference profile it cannot resolve through Converse, a Claude profile through InvokeModel", async (ctx) => {
    if (skip(ctx)) return;
    const app1 = await capture(() => chat({ model: "cc-arn-app", messages: [{ role: "user", content: "hi" }] }));
    expect(app1.result.status, app1.result.text).toBe(200);
    expect(app1.sent.map((r) => r.path)).toContain(
      "/model/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123xyz/converse",
    );
    const claude = await capture(() => chat({ model: "cc-arn-claude", messages: [{ role: "user", content: "hi" }] }));
    expect(claude.result.status, claude.result.text).toBe(200);
    expect(claude.sent[0].path).toMatch(/inference-profile\/us\.anthropic\.claude-sonnet-4-5-20250929-v1:0\/invoke$/);
    expect(claude.result.text).toContain("invoke answer");
  });

  test("an application inference profile resolved to Cohere Rerank reranks", async (ctx) => {
    if (skip(ctx)) return;
    const res = await fetch(`${app!.proxyUrl}/v1/rerank`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model: "cc-arn-app-rerank", query: "q", documents: ["a", "b"] }),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    expect(JSON.parse(text).results).toMatchObject([{ index: 1, relevance_score: 0.9 }]);
  });

  test("an application inference profile resolved to Claude is served as Claude, looked up once", async (ctx) => {
    if (skip(ctx)) return;
    const lookups = () => received.filter((r) => r.path === "/inference-profiles/claudeprofile1");
    const invoke = await capture(() => chat({ model: "cc-arn-app-claude", messages: [{ role: "user", content: "hi" }] }));
    expect(invoke.result.status, invoke.result.text).toBe(200);
    expect(invoke.sent.at(-1)!.path).toBe(`/model/${CLAUDE_PROFILE_ARN}/invoke`);
    const lookup = received.find((r) => r.path === "/inference-profiles/claudeprofile1")!;
    expect(lookup.headers.authorization).toMatch(/^AWS4-HMAC-SHA256 Credential=AKIA-cc-e2e\/\d{8}\/us-east-1\/bedrock\//);

    // A streamed chat takes Converse, where Claude's cache points apply.
    const stream = await capture(() =>
      chat({
        model: "cc-arn-app-claude",
        stream: true,
        messages: [{ role: "user", content: [{ type: "text", text: "hi", cache_control: { type: "ephemeral" } }] }],
      }),
    );
    expect(stream.result.status, stream.result.text).toBe(200);
    const converse = stream.sent.at(-1)!;
    expect(converse.path).toBe(`/model/${CLAUDE_PROFILE_ARN}/converse-stream`);
    expect(converse.body.messages[0].content).toEqual([{ text: "hi" }, { cachePoint: { type: "default" } }]);

    // /v1/messages takes Bedrock's own Anthropic route.
    const messages = await capture(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/messages`, {
        method: "POST",
        headers: { "x-api-key": CALLER, "anthropic-version": "2023-06-01", "content-type": "application/json" },
        body: JSON.stringify({ model: "cc-arn-app-claude", max_tokens: 16, messages: [{ role: "user", content: "hi" }] }),
      });
      return { status: res.status, text: await res.text() };
    });
    expect(messages.result.status, messages.result.text).toBe(200);
    expect(messages.sent.at(-1)!.path).toBe(`/model/${CLAUDE_PROFILE_ARN}/invoke`);
    expect(messages.sent.at(-1)!.body.anthropic_version).toBe("bedrock-2023-05-31");

    expect(lookups()).toHaveLength(1);
  });

  // ── Errors and request ids ──────────────────────────────────────────

  test("a Bedrock error reaches the caller with its own message, and an overflow carries context_length_exceeded", async (ctx) => {
    if (skip(ctx)) return;
    respond = () => ({
      status: 400,
      headers: { "x-amzn-errortype": "ValidationException:http://internal.amazon.com/coral/com.amazon.bedrock/" },
      body: { message: "Input is too long for requested model." },
    });
    const res = await chat({ model: "cc-llama", messages: [{ role: "user", content: "hi" }] });
    expect(res.status).toBe(400);
    const body = JSON.parse(res.text);
    expect(body.error.message).toBe("Input is too long for requested model.");
    expect(body.error.code).toBe("context_length_exceeded");
  });

  test("an Azure error and an OpenAI 5xx reach the caller with the upstream's own message", async (ctx) => {
    if (skip(ctx)) return;
    respond = (r) =>
      r.path.startsWith("/oai")
        ? { status: 503, body: { error: { message: "engine offline shard 47", type: "server_error" } } }
        : {
            status: 404,
            body: { error: { code: "DeploymentNotFound", message: "The API deployment for this resource does not exist." } },
          };
    const azure = await chat({ model: "cc-azure", messages: [{ role: "user", content: "hi" }] });
    expect(azure.status).toBe(404);
    expect(JSON.parse(azure.text).error.message).toBe("The API deployment for this resource does not exist.");
    const openai = await chat({ model: "cc-openai", messages: [{ role: "user", content: "hi" }] });
    expect(openai.status).toBe(502);
    expect(JSON.parse(openai.text).error.message).toBe("engine offline shard 47");
  });

  test("x-amzn-requestid is the recorded provider request id for a Converse call", async (ctx) => {
    if (skip(ctx)) return;
    respond = (r) => ({ ...defaultReply(r), headers: { "x-amzn-requestid": "bedrock-req-e2e-7f3a" } });
    const res = await chat({ model: "cc-llama", messages: [{ role: "user", content: "hi" }] });
    expect(res.status, res.text).toBe(200);
    expect(JSON.parse(res.text).id).toBe("bedrock-req-e2e-7f3a");
    const line = await waitForLogLine(
      app!,
      (l) => l.includes("proxy request completed") && l.includes(`request_id="${res.requestId}"`),
      "the access-log line for the Converse request",
    );
    expect(line).toContain(`provider_request_id="bedrock-req-e2e-7f3a"`);
  });

  // ── Embeddings ──────────────────────────────────────────────────────

  test("Cohere embeddings take the caller's input_type and read the v4 response and its usage", async (ctx) => {
    if (skip(ctx)) return;
    const { result, sent } = await capture(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/embeddings`, {
        method: "POST",
        headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
        body: JSON.stringify({ model: "cc-cohere", input: ["a", "b"], input_type: "search_query" }),
      });
      return { status: res.status, text: await res.text() };
    });
    expect(result.status, result.text).toBe(200);
    expect(sent[0].path).toBe("/model/cohere.embed-v4:0/invoke");
    expect(sent[0].body).toEqual({ texts: ["a", "b"], input_type: "search_query" });
    const body = JSON.parse(result.text);
    expect(body.data.map((d: any) => d.embedding)).toEqual([[0.1, 0.2], [0.3, 0.4]]);
    expect(body.usage.prompt_tokens).toBe(6);
  });
});
