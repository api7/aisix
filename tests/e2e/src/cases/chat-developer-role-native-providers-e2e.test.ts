import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  eventStream,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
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
      if ((path.endsWith(":streamRawPredict") || path === "/v1/messages") && JSON.parse(raw).stream) {
        res.setHeader("content-type", "text/event-stream");
        res.end(ANTHROPIC_STREAM_REPLY);
        return;
      }
      res.setHeader("content-type", "application/json");
      const body = path.endsWith("/invoke") || path.endsWith(":rawPredict")
        ? ANTHROPIC_REPLY : path.endsWith("/chat/completions") ? CHAT_REPLY : reply;
      res.end(JSON.stringify(body));
    });
  });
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

describe("system and developer instruction placement across protocols", () => {
  let app: SpawnedApp | undefined;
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

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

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
    });

    await seed.createModel({
      display_name: "dev-vertex-shim",
      provider: "google",
      model_name: "meta/llama-3.3-70b-instruct-maas",
      provider_key_id: vertexPk.id,
    });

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
    });

    await seed.createModel({
      display_name: "dev-bedrock-opus",
      provider: "bedrock",
      model_name: "us.anthropic.claude-opus-4-8",
      provider_key_id: bedrockPk.id,
    });

    await seed.createModel({
      display_name: "dev-bedrock-gpt",
      provider: "bedrock",
      model_name: "global.openai.gpt-6.1-sol",
      provider_key_id: bedrockPk.id,
    });

    const azurePk = await seed.createProviderKey({
      display_name: "dev-azure-pk",
      provider: "azure",
      adapter: "azure-openai",
      api_key: "sk-azure-mock",
      api_base: compat.baseUrl,
    });
    await seed.createModel({
      display_name: "dev-azure",
      provider: "azure",
      model_name: "gpt-deployment",
      provider_key_id: azurePk.id,
    });

    const compatPk = await seed.createProviderKey({
      display_name: "dev-compat-pk",
      provider: "openai",
      adapter: "openai",
      api_key: "sk-compat-mock",
      api_base: compat.baseUrl,
      apis: {},
    });
    await seed.createModel({
      display_name: "dev-compat",
      provider: "openai",
      model_name: "compatible-model",
      provider_key_id: compatPk.id,
    });

    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: [
        "dev-claude", "dev-opus", "dev-gemini", "dev-nova",
        "dev-vertex-opus", "dev-bedrock-opus", "dev-compat",
        "dev-vertex-shim", "dev-azure", "dev-bedrock-gpt",
      ],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      await res.text();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await anthropic?.close();
    await gemini?.close();
    await bedrock?.close();
    await compat?.close();
  });

  async function capture(
    upstream: RecordingUpstream,
    payload: Record<string, unknown>,
    endpoint = "/v1/chat/completions",
  ): Promise<{ path: string; body: Record<string, any> }> {
    const before = upstream.received.length;
    const res = await fetch(`${app!.proxyUrl}${endpoint}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify(payload),
    });
    const response = await res.text();
    expect(res.status, response).toBe(200);
    if (payload.stream === true) {
      if (endpoint === "/v1/responses") {
        expect(response).toContain("event: response.completed");
      } else {
        expect(response).toContain('"finish_reason":"stop"');
        expect(response).toContain("data: [DONE]");
      }
    }
    expect(upstream.received.length - before).toBe(1);
    const record = upstream.received.at(-1)!;
    return { path: record.path, body: JSON.parse(record.body) };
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
  ])("%s keeps a supported positional system turn after the full tool result group", async ([model, suffix], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const upstream = model === "dev-bedrock-opus" ? bedrock! : anthropic!;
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

  test.for(["dev-claude", "dev-opus"])("%s annotates reminders for a custom Messages endpoint", async (model, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { body } = await capture(anthropic!, { model, messages: toolHistory, tools });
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

  test("the Messages bridge annotates a reminder for a custom Chat Completions API", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { body } = await capture(compat!, {
      model: "dev-compat",
      system: [textBlock("stable context"), textBlock("stable instructions")],
      max_tokens: 64,
      messages: [
        { role: "user", content: "Question" },
        { role: "system", content: [textBlock("Reminder A"), textBlock("\nReminder B")] },
      ],
    }, "/v1/messages");
    expect(body.messages).toEqual([
      { role: "system", content: "stable context\nstable instructions" },
      { role: "user", content: "Question" },
      { role: "user", content: annotated("Reminder A\nReminder B") },
    ]);
  });

  test("the Responses bridge annotates both roles and preserves media for custom Chat", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const imageUrl = "https://example.invalid/reminder.png";
    const { body } = await capture(compat!, {
      model: "dev-compat",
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
      { role: "user", content: annotated("Reminder A") },
      { role: "user", content: annotated("Reminder B") },
      { role: "user", content: [textBlock(note), { type: "image_url", image_url: { url: imageUrl } }] },
    ]);
  });

  test.for([
    { model: "dev-azure", initialRole: "system", reminderRole: "system" },
    { model: "dev-bedrock-gpt", initialRole: "developer", reminderRole: "developer" },
    { model: "dev-vertex-shim", initialRole: "system", reminderRole: "user" },
  ])("$model applies the instruction roles of the actual Chat Completions target", async ({ model, initialRole, reminderRole }, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const upstream = model === "dev-azure" ? compat! : model === "dev-bedrock-gpt" ? bedrock! : gemini!;
    const { path, body } = await capture(upstream, {
      model,
      input: [
        { role: "developer", content: "stable instruction" },
        { role: "user", content: "Question" },
        { role: "developer", content: "Reminder" },
      ],
    }, "/v1/responses");
    expect(path.endsWith("/chat/completions")).toBe(true);
    expect(body.messages).toEqual([
      { role: initialRole, content: "stable instruction" },
      { role: "user", content: "Question" },
      {
        role: reminderRole,
        content: reminderRole === "user" ? annotated("Reminder") : "Reminder",
      },
    ]);
  });

  test("Responses sends both tool results before a developer turn on Bedrock Chat Completions", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { path, body } = await capture(bedrock!, {
      model: "dev-bedrock-gpt",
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
      { role: "developer", content: "Reminder" },
    ]);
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
    const { body } = await capture(compat!, { model: "dev-compat", messages });
    expect(body.messages).toEqual(messages);
  });
});
