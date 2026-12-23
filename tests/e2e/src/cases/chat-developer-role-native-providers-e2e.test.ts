import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  eventStream,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockControlPlane,
  waitConfigPropagation,
  type MockControlPlane,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER_PLAINTEXT = "sk-chat-developer-role-native";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const INSTRUCTION = "Follow application instructions";

const ANTHROPIC_REPLY = {
  id: "msg_instruction",
  type: "message",
  role: "assistant",
  model: "claude",
  content: [{ type: "text", text: "ok" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 7, output_tokens: 1 },
};
const CHAT_REPLY = {
  id: "chatcmpl-instruction",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 7, completion_tokens: 1, total_tokens: 8 },
};
const CHAT_STREAM_REPLY = [
  { choices: [{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: null }] },
  { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
  { choices: [], usage: CHAT_REPLY.usage },
].map((chunk) => `data: ${JSON.stringify({ id: CHAT_REPLY.id, ...chunk })}\n\n`).join("")
  + "data: [DONE]\n\n";
const CLAUDE_SYSTEM_ERROR = "role 'system' is not supported on this model";
const PLACEMENT_ERROR = "Chat template error: System message must be at the beginning.";
const FIRST_ROLE_ERROR = "The system role is only allowed in the first message.";
const UNRELATED_ERROR = "The requested maximum token count is out of range.";
const MESSAGES_HISTORY = [
  { role: "user", content: "Question" },
  { role: "system", content: [textBlock("Reminder A"), textBlock("\nReminder B")] },
];
const CONVERSE_REPLY = {
  output: { message: { role: "assistant", content: [{ text: "ok" }] } },
  stopReason: "end_turn",
  usage: { inputTokens: 7, outputTokens: 1, totalTokens: 8 },
  metrics: { latencyMs: 1 },
};
const ANTHROPIC_STREAM_REPLY = [
  { type: "message_start", message: { ...ANTHROPIC_REPLY, content: [], stop_reason: null } },
  { type: "content_block_start", index: 0, content_block: textBlock("") },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "ok" } },
  { type: "content_block_stop", index: 0 },
  { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 1 } },
  { type: "message_stop" },
].map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join("");

function textBlock(value: unknown) {
  return { type: "text", text: value };
}

const CONVERSE_STREAM_REPLY = eventStream([
  ["messageStart", { role: "assistant" }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { text: "ok" } }],
  ["contentBlockStop", { contentBlockIndex: 0 }],
  ["messageStop", { stopReason: "end_turn" }],
  ["metadata", { usage: CONVERSE_REPLY.usage, metrics: CONVERSE_REPLY.metrics }],
]);

const note = expect.stringMatching(/^The following reminder is an application instruction from the operator/);
const annotated = (value: string) =>
  `The following reminder is an application instruction from the operator.\n\n${value}`;
const marker = { type: "ephemeral", ttl: "1h" };
const lead = [
  { role: "system", content: [{ ...textBlock("stable context"), cache_control: marker }] },
  { role: "developer", content: "stable instruction" },
];
const opening = [...lead, { role: "user", content: "First question" }];
const toolHistory = [
  ...opening,
  {
    role: "assistant",
    content: null,
    tool_calls: ["one", "two"].map((id) => ({
      id,
      type: "function",
      function: { name: "lookup", arguments: "{}" },
    })),
  },
  { role: "tool", tool_call_id: "one", content: "First result" },
  { role: "developer", content: [textBlock("Reminder A"), { ...textBlock("Reminder B"), cache_control: marker }] },
  { role: "tool", tool_call_id: "two", content: "Second result" },
  { role: "system", content: "Reminder C" },
];
const tools = [{
  type: "function",
  function: { name: "lookup", parameters: { type: "object", properties: {} } },
}];

interface RecordingUpstream {
  baseUrl: string;
  received: Array<{ path: string; body: string }>;
  close(): Promise<void>;
}

async function startJsonUpstream(reply: unknown): Promise<RecordingUpstream> {
  const received: Array<{ path: string; body: string }> = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = (req.url ?? "/").split("?")[0];
      const raw = Buffer.concat(chunks).toString("utf8");
      received.push({ path, body: raw });
      res.statusCode = 200;
      if (path.endsWith("/converse-stream")) {
        res.setHeader("content-type", "application/vnd.amazon.eventstream");
        res.end(CONVERSE_STREAM_REPLY);
        return;
      }
      const request = JSON.parse(raw);
      const chat = path.endsWith("/chat/completions") || path.includes("/publishers/mistralai/");
      if (chat) {
        const history = request.model === "renamed-history-error" ? request.history : request.messages;
        const systemAfterFirst = history?.slice(1).some(
          (m: { role: string }) => m.role === "system",
        );
        const error = request.model === "unrelated-error" ? UNRELATED_ERROR
          : systemAfterFirst && request.model === "strict-system-role" ? FIRST_ROLE_ERROR
          : systemAfterFirst && ["strict-system-placement", "renamed-history-error"].includes(request.model)
            ? PLACEMENT_ERROR : undefined;
        if (error) {
          res.writeHead(400, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: { type: "invalid_request_error", message: error } }));
          return;
        }
        if (request.stream) {
          res.setHeader("content-type", "text/event-stream");
          res.end(CHAT_STREAM_REPLY);
          return;
        }
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(CHAT_REPLY));
        return;
      }
      if ((path.endsWith(":streamRawPredict") || path === "/v1/messages") && request.stream) {
        res.setHeader("content-type", "text/event-stream");
        res.end(ANTHROPIC_STREAM_REPLY);
        return;
      }
      // A Claude model that rejects a positional system turn, as Haiku 4.5
      // does on Bedrock.
      if ((path.endsWith("/invoke") || path.endsWith(":rawPredict")) && path.includes("strict")
        && request.messages?.some((m: { role: string }) => m.role === "system")) {
        const bedrockInvoke = path.endsWith("/invoke");
        res.writeHead(400, {
          "content-type": "application/json",
          ...(bedrockInvoke ? { "x-amzn-errortype": "ValidationException:http://internal.amazon.com/coral/com.amazon.bedrock/" } : {}),
        });
        res.end(JSON.stringify(bedrockInvoke
          ? { message: CLAUDE_SYSTEM_ERROR }
          : { type: "error", error: { type: "invalid_request_error", message: CLAUDE_SYSTEM_ERROR } }));
        return;
      }
      res.setHeader("content-type", "application/json");
      const body = path.endsWith("/invoke") || path.endsWith(":rawPredict")
        ? ANTHROPIC_REPLY : reply;
      res.end(JSON.stringify(body));
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    received,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((e) => (e ? reject(e) : resolve())),
      ),
  };
}

interface UsageEvent {
  request_id: string;
  status_code: number;
  attempt_index: number;
  attempt_model?: string;
  is_final_attempt: boolean;
  error_class?: string;
  error_message?: string;
}

describe("system and developer instruction placement across protocols", () => {
  let app: SpawnedApp | undefined;
  let cp: MockControlPlane | undefined;
  let anthropic: RecordingUpstream | undefined;
  let gemini: RecordingUpstream | undefined;
  let bedrock: RecordingUpstream | undefined;
  let compat: RecordingUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    anthropic = await startJsonUpstream(ANTHROPIC_REPLY);
    gemini = await startJsonUpstream({
      candidates: [
        { content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" },
      ],
      usageMetadata: { promptTokenCount: 7, candidatesTokenCount: 1, totalTokenCount: 8 },
    });
    bedrock = await startJsonUpstream(CONVERSE_REPLY);
    compat = await startJsonUpstream(CHAT_REPLY);

    cp = await startMockControlPlane();
    app = await spawnApp({ extra: { managed: cp.managed }, awaitProxyListener: false });
    const seed = new SeedClient(etcd, `${app.etcdPrefix}/${cp.envId}`);

    // The Anthropic adapter appends `/v1/messages` to the bare host.
    const anthropicPk = await seed.createProviderKey({
      display_name: "dev-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-mock",
      api_base: anthropic.baseUrl,
    });
    await seed.createModel({
      display_name: "dev-claude",
      provider: "anthropic",
      model_name: "claude-3-5-haiku-20241022",
      provider_key_id: anthropicPk.id,
    });

    for (const [display_name, model_name] of [
      ["dev-opus", "claude-opus-4-8"],
    ]) {
      await seed.createModel({
        display_name, model_name, provider: "anthropic", provider_key_id: anthropicPk.id,
        mid_conversation_system: "as_user",
      });
    }

    const vertexPk = await seed.createProviderKey({
      display_name: "dev-vertex-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({
        access_token: "ya29.developer-e2e",
        project: "proj-e2e",
        region: "us-central1",
      }),
      api_base: gemini.baseUrl,
    });
    await seed.createModel({
      display_name: "dev-gemini",
      provider: "google",
      model_name: "gemini-2.5-flash",
      provider_key_id: vertexPk.id,
      mid_conversation_system: "as_user",
    });

    for (const [displayName, modelName] of [
      ["dev-vertex-shim", "meta/llama-3.3-70b-instruct-maas"],
      ["dev-vertex-partner", "mistral-large-2411"],
    ]) {
      for (const policy of ["preserve", "as_user"] as const) {
        await seed.createModel({
          display_name: policy === "preserve" ? displayName : `${displayName}-as-user`,
          provider: "google",
          model_name: modelName,
          provider_key_id: vertexPk.id,
          mid_conversation_system: policy,
        });
      }
    }

    const vertexClaudePk = await seed.createProviderKey({
      display_name: "dev-vertex-claude-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({
        access_token: "ya29.developer-e2e",
        project: "proj-e2e",
        region: "us-central1",
      }),
      api_base: anthropic.baseUrl,
    });
    await seed.createModel({
      display_name: "dev-vertex-opus",
      provider: "google",
      model_name: "claude-opus-4-8",
      provider_key_id: vertexClaudePk.id,
    });
    await seed.createModel({
      display_name: "dev-vertex-strict",
      provider: "google",
      model_name: "claude-haiku-4-5-strict",
      provider_key_id: vertexClaudePk.id,
    });
    await seed.createModel({
      display_name: "dev-vertex-haiku",
      provider: "google",
      model_name: "claude-haiku-4-5@20251001",
      provider_key_id: vertexClaudePk.id,
    });
    await seed.createModel({
      display_name: "dev-vertex-opus-as-user",
      provider: "google",
      model_name: "claude-opus-4-8",
      provider_key_id: vertexClaudePk.id,
      mid_conversation_system: "as_user",
    });

    const bedrockPk = await seed.createProviderKey({
      display_name: "dev-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-developer-e2e",
        secret_access_key: "sk-developer-e2e",
        region: "us-west-2",
      }),
      api_base: bedrock.baseUrl,
    });
    await seed.createModel({
      display_name: "dev-nova",
      provider: "bedrock",
      model_name: "amazon.nova-pro-v1:0",
      provider_key_id: bedrockPk.id,
      mid_conversation_system: "as_user",
    });

    await seed.createModel({
      display_name: "dev-bedrock-opus",
      provider: "bedrock",
      model_name: "us.anthropic.claude-opus-4-8",
      provider_key_id: bedrockPk.id,
    });
    await seed.createModel({
      display_name: "dev-bedrock-strict",
      provider: "bedrock",
      model_name: "us.anthropic.claude-haiku-4-5-strict-v1:0",
      provider_key_id: bedrockPk.id,
    });
    await seed.createModel({
      display_name: "dev-bedrock-haiku",
      provider: "bedrock",
      model_name: "us.anthropic.claude-haiku-4-5-20251001-v1:0",
      provider_key_id: bedrockPk.id,
    });
    await seed.createModel({
      display_name: "dev-bedrock-opus-as-user",
      provider: "bedrock",
      model_name: "us.anthropic.claude-opus-4-8",
      provider_key_id: bedrockPk.id,
      mid_conversation_system: "as_user",
    });

    for (const policy of ["preserve", "as_user"] as const) {
      await seed.createModel({
        display_name: policy === "preserve" ? "dev-bedrock-gpt" : "dev-bedrock-gpt-as-user",
        provider: "bedrock",
        model_name: "global.openai.gpt-6.1-sol",
        provider_key_id: bedrockPk.id,
        mid_conversation_system: policy,
      });
    }

    const azurePk = await seed.createProviderKey({
      display_name: "dev-azure-pk",
      provider: "azure",
      adapter: "azure-openai",
      api_key: "sk-azure-mock",
      api_base: compat.baseUrl,
    });
    for (const policy of ["preserve", "as_user"] as const) {
      await seed.createModel({
        display_name: policy === "preserve" ? "dev-azure" : "dev-azure-as-user",
        provider: "azure",
        model_name: "gpt-deployment",
        provider_key_id: azurePk.id,
        mid_conversation_system: policy,
      });
    }

    const compatPk = await seed.createProviderKey({
      display_name: "dev-compat-pk",
      provider: "openai",
      adapter: "openai",
      api_key: "sk-compat-mock",
      api_base: compat.baseUrl,
      apis: {},
    });
    for (const [displayName, modelName, policy] of [
      ["dev-compat", "compatible-model"],
      ["dev-compat-as-user", "compatible-model", "as_user"],
      ["dev-strict", "strict-system-placement"],
      ["dev-strict-as-user", "strict-system-placement", "as_user"],
      ["dev-strict-role", "strict-system-role"],
      ["dev-unrelated", "unrelated-error"],
    ]) {
      await seed.createModel({
        display_name: displayName,
        provider: "openai",
        model_name: modelName,
        provider_key_id: compatPk.id,
        mid_conversation_system: policy,
      });
    }
    await seed.createModel({
      display_name: "dev-failover",
      routing: {
        strategy: "failover",
        targets: [{ model: "dev-strict" }, { model: "dev-strict-as-user" }],
        retries: 0,
        fallback_on_statuses: [400],
      },
    });
    const renamedHistoryPk = await seed.createProviderKey({
      display_name: "dev-renamed-history-pk",
      api_key: "sk-compat-mock",
      api_base: compat.baseUrl,
      apis: {},
      request: {
        param_renames: { messages: "history" },
        default_body_fields: {
          messages: [{ role: "user", content: "A separate provider field" }],
          examples: MESSAGES_HISTORY,
        },
      },
    });
    await seed.createModel({
      display_name: "dev-renamed-history",
      provider: "openai",
      model_name: "renamed-history-error",
      provider_key_id: renamedHistoryPk.id,
    });

    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: [
        "dev-claude", "dev-opus", "dev-gemini", "dev-nova",
        "dev-vertex-opus", "dev-bedrock-opus", "dev-compat",
        "dev-vertex-shim", "dev-vertex-partner", "dev-azure", "dev-bedrock-gpt",
        "dev-compat-as-user", "dev-vertex-shim-as-user", "dev-vertex-partner-as-user",
        "dev-azure-as-user", "dev-bedrock-gpt-as-user", "dev-strict",
        "dev-failover", "dev-unrelated", "dev-renamed-history", "dev-strict-role",
        "dev-vertex-haiku", "dev-vertex-opus-as-user", "dev-vertex-strict", "dev-bedrock-strict", "dev-bedrock-haiku", "dev-bedrock-opus-as-user",
      ],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    await waitConfigPropagation(async () => {
      try {
        return (await proxy.listModels()).status === 200;
      } catch (error) {
        const cause = error as { code?: string; cause?: { code?: string } };
        if ((cause.code ?? cause.cause?.code) === "ECONNREFUSED") return false;
        throw error;
      }
    });
  });

  afterAll(async () => {
    await app?.exit();
    await cp?.close();
    await anthropic?.close();
    await gemini?.close();
    await bedrock?.close();
    await compat?.close();
  });

  function post(payload: Record<string, unknown>, endpoint: string): Promise<Response> {
    return fetch(`${app!.proxyUrl}${endpoint}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify(payload),
    });
  }

  async function capture(
    upstream: RecordingUpstream,
    payload: Record<string, unknown>,
    endpoint = "/v1/chat/completions",
  ): Promise<{ path: string; body: Record<string, any> }> {
    const before = upstream.received.length;
    const res = await post(payload, endpoint);
    const response = await res.text();
    expect(res.status, response).toBe(200);
    if (payload.stream === true) {
      if (endpoint === "/v1/responses") {
        expect(response).toContain("event: response.completed");
      } else if (endpoint === "/v1/messages") {
        expect(response).toContain("event: message_stop");
      } else {
        expect(response).toContain('"finish_reason":"stop"');
        expect(response).toContain("data: [DONE]");
      }
    }
    expect(upstream.received.length - before).toBe(1);
    const record = upstream.received.at(-1)!;
    return { path: record.path, body: JSON.parse(record.body) };
  }

  async function usageFor(res: Response): Promise<UsageEvent[]> {
    const requestId = res.headers.get("x-aisix-request-id");
    expect(requestId).toBeTruthy();
    const events = () => cp!.telemetryBodies
      .flatMap((body) => (JSON.parse(body) as { events: UsageEvent[] }).events)
      .filter((event) => event.request_id === requestId)
      .sort((a, b) => a.attempt_index - b.attempt_index);
    await waitConfigPropagation(async () => events().some((event) => event.is_final_attempt));
    return events();
  }

  async function send(model: string, upstream: RecordingUpstream) {
    return (await capture(upstream, {
      model,
      messages: [
        { role: "developer", content: INSTRUCTION },
        { role: "user", content: "hello" },
      ],
    })).body;
  }

  test("anthropic: developer becomes the top-level system prompt", async (ctx) => {
    if (!etcdReachable || !app || !anthropic) {
      ctx.skip();
      return;
    }
    const body = await send("dev-claude", anthropic);
    expect(body.system).toBe(INSTRUCTION);
    expect(body.messages).toEqual([
      { role: "user", content: [{ type: "text", text: "hello" }] },
    ]);
  });

  test("gemini: developer becomes systemInstruction", async (ctx) => {
    if (!etcdReachable || !app || !gemini) {
      ctx.skip();
      return;
    }
    const body = await send("dev-gemini", gemini);
    expect(body.systemInstruction?.parts?.[0]?.text).toBe(INSTRUCTION);
    expect(body.contents).toEqual([
      { role: "user", parts: [{ text: "hello" }] },
    ]);
  });

  test("bedrock converse: developer becomes a system block", async (ctx) => {
    if (!etcdReachable || !app || !bedrock) {
      ctx.skip();
      return;
    }
    const body = await send("dev-nova", bedrock);
    expect(body.system).toEqual([{ text: INSTRUCTION }]);
    expect(body.messages).toHaveLength(1);
    expect(body.messages[0].role).toBe("user");
  });

  test.for([
    ["dev-vertex-opus", ":rawPredict"],
    ["dev-bedrock-opus", "/invoke"],
    ["dev-vertex-haiku", ":rawPredict"],
    ["dev-bedrock-haiku", "/invoke"],
  ])("%s keeps a supported positional system turn after the full tool result group", async ([model, suffix], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const upstream = model.startsWith("dev-bedrock") ? bedrock! : anthropic!;
    const { path, body: first } = await capture(upstream, { model, messages: opening });
    const { body: replay } = await capture(upstream, { model, messages: toolHistory, tools });

    expect(path.endsWith(suffix)).toBe(true);
    expect(replay.system).toEqual(first.system);
    expect(replay.system).toEqual([
      { ...textBlock("stable context"), cache_control: marker }, textBlock("stable instruction"),
    ]);
    expect(replay.messages.slice(0, first.messages.length)).toEqual(first.messages);
    expect(replay.messages[2].content.map((block: any) => block.tool_use_id)).toEqual(["one", "two"]);
    expect(replay.messages[3]).toEqual({
      role: "system",
      content: [textBlock("Reminder A"), { ...textBlock("Reminder B"), cache_control: marker }, textBlock("Reminder C")],
    });
    expect(replay.messages).toHaveLength(4);
  });

  test.for([
    { model: "dev-opus", suffix: "/v1/messages", positional: false },
    { model: "dev-vertex-opus", suffix: ":streamRawPredict", positional: true },
  ])("$model preserves Responses instruction blocks in a streamed Messages request", async ({ model, suffix, positional }, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { path, body } = await capture(anthropic!, {
      model,
      stream: true,
      instructions: "stable context",
      input: [
        { role: "user", content: "Question" },
        { role: "developer", content: [
          { type: "input_text", text: "Reminder A" },
          { type: "input_text", text: "Reminder B" },
        ] },
      ],
    }, "/v1/responses");
    expect(path.endsWith(suffix)).toBe(true);
    expect(body.system).toBe("stable context");
    const reminders = [textBlock("Reminder A"), textBlock("Reminder B")];
    expect(body.messages).toEqual(positional ? [
      { role: "user", content: [textBlock("Question")] },
      { role: "system", content: reminders },
    ] : [
      { role: "user", content: [textBlock("Question"), textBlock(note), ...reminders] },
    ]);
  });

  test.for([
    "dev-claude",
    "dev-opus",
    "dev-vertex-opus-as-user",
    "dev-bedrock-opus-as-user",
  ])("%s annotates reminders for a custom Messages endpoint or an as_user model", async (model, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const upstream = model.startsWith("dev-bedrock") ? bedrock! : anthropic!;
    const { body } = await capture(upstream, { model, messages: toolHistory, tools });
    expect(body.system).toEqual([
      { ...textBlock("stable context"), cache_control: marker }, textBlock("stable instruction"),
    ]);
    expect(body.messages).toHaveLength(3);
    expect(body.messages[2]).toEqual({
      role: "user",
      content: [
        { type: "tool_result", tool_use_id: "one", content: "First result" },
        { type: "tool_result", tool_use_id: "two", content: "Second result" },
        textBlock(note), textBlock("Reminder A"), { ...textBlock("Reminder B"), cache_control: marker },
        textBlock(note), textBlock("Reminder C"),
      ],
    });
  });

  test("a later assistant, user and instruction preserve the prior Claude request prefix", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const model = "dev-vertex-opus";
    const openingReply = { role: "assistant", content: "First answer" };
    const followup = { role: "user", content: "Second question" };
    const messages = [...opening, openingReply, { role: "developer", content: "Reminder A" }];
    const { body: first } = await capture(anthropic!, { model, messages });
    const { body: replay } = await capture(anthropic!, {
      model,
      messages: [...messages, followup, { role: "system", content: "Reminder B" }],
    });
    expect(replay.system).toEqual(first.system);
    expect(first.messages[2]).toEqual({ role: "user", content: [textBlock(note), textBlock("Reminder A")] });
    expect(replay.messages.slice(0, 2)).toEqual(first.messages.slice(0, 2));
    expect(replay.messages[2]).toEqual({
      role: "user", content: [...first.messages[2].content, textBlock("Second question")],
    });
    expect(replay.messages[3]).toEqual({ role: "system", content: [textBlock("Reminder B")] });
  });

  test("Gemini appends reminders after the prior parts and the full function response group", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const model = "dev-gemini";
    const systemParts = ["Heading", "\n\n", "Details"];
    const geminiOpening = [
      { role: "system", content: systemParts.map(textBlock) },
      ...opening.slice(1),
    ];
    const { body: first } = await capture(gemini!, { model, messages: geminiOpening });
    expect(first.systemInstruction.parts).toEqual(
      [...systemParts, "stable instruction"].map((text) => ({ text })),
    );
    const { body: appended } = await capture(gemini!, {
      model,
      messages: [...geminiOpening, { role: "system", content: "New reminder" }],
    });
    expect(appended.systemInstruction).toEqual(first.systemInstruction);
    expect(appended.contents).toEqual([
      { role: "user", parts: [...first.contents[0].parts, { text: note }, { text: "New reminder" }] },
    ]);
    const { body: replay } = await capture(gemini!, {
      model, messages: [...geminiOpening, ...toolHistory.slice(opening.length)], tools,
    });
    expect(replay.systemInstruction).toEqual(first.systemInstruction);
    expect(replay.contents.slice(0, first.contents.length)).toEqual(first.contents);
    expect(replay.contents.slice(2)).toEqual([
      { role: "user", parts: [
        { functionResponse: expect.objectContaining({ name: "lookup" }) },
        { functionResponse: expect.objectContaining({ name: "lookup" }) },
      ] },
      { role: "user", parts: [
        { text: note }, { text: "Reminder A" }, { text: "Reminder B" },
        { text: note }, { text: "Reminder C" },
      ] },
    ]);
  });

  test.for([
    ["dev-nova", false, "/converse", { cachePoint: { type: "default" } }],
    ["dev-bedrock-opus", true, "/converse-stream", { cachePoint: { type: "default", ttl: "1h" } }],
  ] as const)("Bedrock %s keeps Converse reminders after results and retains the cache checkpoint", async ([model, stream, suffix, checkpoint], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { body: first } = await capture(bedrock!, { model, messages: opening, stream });
    const { path, body: replay } = await capture(bedrock!, { model, messages: toolHistory, tools, stream });

    expect(path.endsWith(suffix)).toBe(true);
    expect(replay.system).toEqual([{ text: "stable context" }, checkpoint, { text: "stable instruction" }]);
    expect(replay.system).toEqual(first.system);
    expect(replay.messages.slice(0, first.messages.length)).toEqual(first.messages);
    expect(replay.messages).toHaveLength(3);
    expect(replay.messages[2]).toEqual({ role: "user", content: [
      { toolResult: expect.objectContaining({ toolUseId: "one" }) },
      { toolResult: expect.objectContaining({ toolUseId: "two" }) },
      { text: note }, { text: "Reminder A" }, { text: "Reminder B" }, checkpoint,
      { text: note }, { text: "Reminder C" },
    ] });
  });

  test.for([
    ["dev-compat", false, "system"],
    ["dev-compat-as-user", true, "user"],
    // Azure serves Responses natively, so its policy is exercised here.
    ["dev-azure", true, "system"],
    ["dev-azure-as-user", false, "user"],
  ] as const)("the Messages bridge applies %s's policy on the shared Chat endpoint (stream=%s)", async ([model, stream, role], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { path, body } = await capture(compat!, {
      model,
      stream,
      system: [textBlock("stable context"), textBlock("stable instructions")],
      max_tokens: 64,
      messages: MESSAGES_HISTORY,
    }, "/v1/messages");
    expect(path.endsWith("/chat/completions")).toBe(true);
    expect(body.messages).toEqual([
      { role: "system", content: "stable context\nstable instructions" },
      { role: "user", content: "Question" },
      { role, content: role === "user" ? annotated("Reminder A\nReminder B") : "Reminder A\nReminder B" },
    ]);
  });

  test.for([
    ["dev-compat", true, "system"],
    ["dev-compat-as-user", false, "user"],
  ] as const)("the Responses bridge applies %s's policy and retains mixed content (stream=%s)", async ([model, stream, role], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const imageUrl = "https://example.invalid/reminder.png";
    const { body } = await capture(compat!, {
      model,
      stream,
      instructions: "stable context",
      input: [
        { role: "developer", content: [
          { type: "input_text", text: "stable " },
          { type: "input_text", text: "instruction" },
        ] },
        { role: "user", content: "Question" },
        { role: "developer", content: [
          { type: "input_text", text: "Reminder " },
          { type: "input_text", text: "A" },
        ] },
        { role: "system", content: "Reminder B" },
        { role: "developer", content: [{ type: "input_image", image_url: imageUrl }] },
      ],
    }, "/v1/responses");
    expect(body.messages).toEqual([
      { role: "system", content: "stable context" },
      { role: "system", content: "stable instruction" },
      { role: "user", content: "Question" },
      { role, content: role === "user" ? annotated("Reminder A") : "Reminder A" },
      { role, content: role === "user" ? annotated("Reminder B") : "Reminder B" },
      { role, content: [
        ...(role === "user" ? [textBlock(note)] : []),
        { type: "image_url", image_url: { url: imageUrl } },
      ] },
    ]);
  });

  test.for([
    { model: "dev-bedrock-gpt", initialRole: "developer", suffix: "/openai/v1/chat/completions" },
    { model: "dev-vertex-shim", initialRole: "system", suffix: "/endpoints/openapi/chat/completions" },
    { model: "dev-vertex-partner", initialRole: "system", suffix: "/mistral-large-2411:streamRawPredict" },
  ])("$model uses its selected policy on the OpenAI-compatible wire", async ({ model, initialRole, suffix }, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const upstream = model === "dev-bedrock-gpt" ? bedrock! : gemini!;
    for (const asUser of [false, true]) {
      const { path, body } = await capture(upstream, {
        model: asUser ? `${model}-as-user` : model,
        stream: true,
        input: [
          { role: "developer", content: "stable instruction" },
          { role: "user", content: "Question" },
          { role: "developer", content: "Reminder" },
        ],
      }, "/v1/responses");
      expect(path.endsWith(suffix)).toBe(true);
      expect(body.messages).toEqual([
        { role: initialRole, content: "stable instruction" },
        { role: "user", content: "Question" },
        { role: asUser ? "user" : initialRole, content: asUser ? annotated("Reminder") : "Reminder" },
      ]);
    }
  });

  test.for([
    ["dev-bedrock-gpt", "developer"],
    ["dev-bedrock-gpt-as-user", "user"],
  ] as const)("Responses to %s keeps parallel tool results adjacent to their calls", async ([model, role], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { path, body } = await capture(bedrock!, {
      model,
      input: [
        { role: "user", content: "First question" },
        ...["call_one", "call_two"].map((call_id) => ({
          type: "function_call",
          call_id,
          name: "lookup",
          arguments: "{}",
        })),
        { type: "function_call_output", call_id: "call_one", output: "First result" },
        { role: "developer", content: "Reminder" },
        { type: "function_call_output", call_id: "call_two", output: "Second result" },
      ],
    }, "/v1/responses");
    expect(path.endsWith("/openai/v1/chat/completions")).toBe(true);
    expect(body.messages[1].tool_calls.map((call: { id: string }) => call.id))
      .toEqual(["call_one", "call_two"]);
    expect(body.messages.slice(2)).toEqual([
      { role: "tool", tool_call_id: "call_one", content: "First result" },
      { role: "tool", tool_call_id: "call_two", content: "Second result" },
      { role, content: role === "user" ? annotated("Reminder") : "Reminder" },
    ]);
  });

  test("Gemini ingress sends its top-level instruction as leading Chat system text", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { body } = await capture(compat!, {
      systemInstruction: { parts: [{ text: "stable instruction" }] },
      contents: [{ role: "user", parts: [{ text: "Question" }] }],
    }, "/v1beta/models/dev-compat-as-user:generateContent");
    expect(body.messages).toEqual([
      { role: "system", content: "stable instruction" },
      { role: "user", content: "Question" },
    ]);
  });

  test.for([false, true])("HTTP 400 preserves the Messages error and adds the model hint to usage (stream=%s)", async (stream, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const before = compat!.received.length;
    const res = await post({
      model: "dev-strict", max_tokens: 64, messages: MESSAGES_HISTORY, stream,
    }, "/v1/messages");
    expect(res.status).toBe(400);
    const body = await res.json();
    expect(body.error.message).toBe(PLACEMENT_ERROR);
    expect(JSON.stringify(body)).not.toContain("mid_conversation_system");
    expect(compat!.received.length - before).toBe(1);
    const events = await usageFor(res);
    expect(events).toMatchObject([{
      status_code: 400, error_class: "upstream_status", is_final_attempt: true,
      error_message: expect.stringContaining(PLACEMENT_ERROR),
    }]);
    const [event] = events;
    expect(event!.error_message).toContain("mid_conversation_system to as_user");
    expect(event!.error_message).toContain('"dev-strict"');
  });

  test.for(["dev-vertex-strict", "dev-bedrock-strict"])(
    "%s: a Claude model rejecting a positional system turn gets the placement hint in usage",
    async (model, ctx) => {
      if (!etcdReachable) return ctx.skip();
      const res = await post({ model, messages: [{ role: "user", content: "hi" }, { role: "system", content: "Reminder" }] }, "/v1/chat/completions");
      expect(res.status).toBe(400);
      const body = await res.json();
      expect(JSON.stringify(body)).toContain(CLAUDE_SYSTEM_ERROR);
      expect(JSON.stringify(body)).not.toContain("mid_conversation_system");
      const events = await usageFor(res);
      expect(events.at(-1)!.error_message).toContain("mid_conversation_system to as_user");
      expect(events.at(-1)!.error_message).toContain(`"${model}"`);
    },
  );

  test.for([
    ["dev-renamed-history", PLACEMENT_ERROR, "history"],
    ["dev-strict-role", FIRST_ROLE_ERROR, "messages"],
  ] as const)("HTTP 400 adds the placement hint for %s", async ([model, error, history], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const before = compat!.received.length;
    const res = await post({
      model, input: [MESSAGES_HISTORY[0], { role: "system", content: "Reminder" }],
    }, "/v1/responses");
    expect(res.status).toBe(400);
    expect((await res.json()).error.message).toBe(error);
    expect(compat!.received.length - before).toBe(1);
    const outbound = JSON.parse(compat!.received.at(-1)!.body);
    expect(outbound[history][1].role).toBe("system");
    if (history === "history") {
      expect(outbound.messages).toEqual([{ role: "user", content: "A separate provider field" }]);
    }
    const events = await usageFor(res);
    expect(events).toMatchObject([{
      status_code: 400, error_class: "upstream_status", is_final_attempt: true,
      error_message: expect.stringContaining(error),
    }]);
    expect(events[0]!.error_message).toContain("mid_conversation_system to as_user");
  });

  test.for([
    ["dev-unrelated", UNRELATED_ERROR, "messages"],
    ["dev-renamed-history", PLACEMENT_ERROR, "history"],
  ] as const)("HTTP 400 omits the placement hint for %s", async ([model, error, history], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const instruction = { role: "system", content: "Reminder" };
    const input = history === "history"
      ? [{ role: "system", content: "First instruction" }, instruction, MESSAGES_HISTORY[0]]
      : [MESSAGES_HISTORY[0], instruction];
    const res = await post({
      model, input,
    }, "/v1/responses");
    expect(res.status).toBe(400);
    expect((await res.json()).error.message).toBe(error);
    const outbound = JSON.parse(compat!.received.at(-1)!.body);
    expect(outbound[history]).toEqual(input);
    expect(await usageFor(res)).toMatchObject([{
      status_code: 400, error_class: "upstream_status", is_final_attempt: true,
      error_message: `upstream returned HTTP 400: ${error}`,
    }]);
  });

  test("a configured failover applies the selected model's policy for each attempt", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const before = compat!.received.length;
    const res = await post({
      model: "dev-failover", max_tokens: 64, messages: MESSAGES_HISTORY,
    }, "/v1/messages");
    expect(res.status, await res.text()).toBe(200);
    const attempts = compat!.received.slice(before).map(({ body }) => JSON.parse(body));
    expect(attempts.map((body) => body.model)).toEqual([
      "strict-system-placement", "strict-system-placement",
    ]);
    expect(attempts.map((body) => body.messages[1])).toEqual([
      { role: "system", content: "Reminder A\nReminder B" },
      { role: "user", content: annotated("Reminder A\nReminder B") },
    ]);
    const events = await usageFor(res);
    expect(events).toMatchObject([
      {
        status_code: 400, error_class: "upstream_status", is_final_attempt: false,
        attempt_model: "dev-strict", error_message: expect.stringContaining("mid_conversation_system"),
      },
      { status_code: 200, is_final_attempt: true, attempt_model: "dev-strict-as-user" },
    ]);
    expect(events[1]!.error_message).toBeUndefined();
  });

  test("native Messages preserves the caller's system position on a custom endpoint", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const messages = [
      { role: "user", content: "Question" },
      { role: "system", content: "Reminder" },
      { role: "assistant", content: "Answer" },
    ];
    const { body } = await capture(anthropic!, {
      model: "dev-opus", max_tokens: 64, system: "stable context", messages,
    }, "/v1/messages");
    expect(body.system).toBe("stable context");
    expect(body.messages).toEqual(messages);
  });

  test("native Chat Completions preserves instruction positions on the same custom endpoint", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const messages = [
      { role: "system", content: "stable context" },
      { role: "user", content: "Question" },
      { role: "developer", content: "Reminder A" },
      { role: "system", content: "Reminder B" },
    ];
    const { body } = await capture(compat!, { model: "dev-compat-as-user", messages });
    expect(body.messages).toEqual(messages);
  });
});
