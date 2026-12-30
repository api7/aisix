import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, beforeEach, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: Claude's extended thinking survives a tool loop on every translated
// route. Claude signs each thinking block; on the next turn it wants the
// block back, signature intact, ahead of the tool_use it led to. Without
// it Claude silently stops thinking on that turn, and a block with an
// empty signature is refused outright.
//
// A Chat Completions caller receives the blocks as `thinking_blocks` on
// the assistant message (`delta.thinking_blocks` when streamed) and sends
// them back the same way. Claude on Vertex AI
// answers in the Anthropic Messages wire, Claude on Bedrock streams
// through Converse; a block either route produced goes back to the other
// in its own form. No other upstream ever receives the blocks.

const CALLER = "sk-claude-thinking-continuity";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const VERTEX = "vertex-claude-thinking";
const BEDROCK = "bedrock-claude-thinking";
const DEEPSEEK = "bedrock-deepseek-thinking";
const OPENAI = "openai-thinking";
const COMPATIBLE = "anthropic-compatible-thinking";

const THINKING = "The user wants the weather in Paris, so I call get_weather.";
const SIGNATURE = "SIG_c0ffee_claude_thinking";
const REDACTED = "REDACTED_9f1e_claude_ciphertext";
const ANSWER = "Let me check the weather in Paris.";
const TOOL_ID = "toolu_thinking_1";

const TOOLS = [
  {
    type: "function",
    function: {
      name: "get_weather",
      description: "Weather for a city",
      parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
    },
  },
];

const ANTHROPIC_REPLY = {
  id: "msg_thinking",
  type: "message",
  role: "assistant",
  model: "claude-haiku-4-5",
  content: [
    { type: "thinking", thinking: THINKING, signature: SIGNATURE },
    { type: "redacted_thinking", data: REDACTED },
    { type: "text", text: ANSWER },
    { type: "tool_use", id: TOOL_ID, name: "get_weather", input: { city: "Paris" } },
  ],
  stop_reason: "tool_use",
  usage: { input_tokens: 40, output_tokens: 30 },
};

function sse(events: Array<Record<string, unknown>>): string {
  return events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join("");
}

const ANTHROPIC_STREAM = sse([
  {
    type: "message_start",
    message: { ...ANTHROPIC_REPLY, content: [], stop_reason: null, usage: { input_tokens: 40, output_tokens: 1 } },
  },
  { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "", signature: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: THINKING.slice(0, 20) } },
  { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: THINKING.slice(20) } },
  { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: SIGNATURE } },
  { type: "content_block_stop", index: 0 },
  { type: "content_block_start", index: 1, content_block: { type: "redacted_thinking", data: REDACTED } },
  { type: "content_block_stop", index: 1 },
  { type: "content_block_start", index: 2, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 2, delta: { type: "text_delta", text: ANSWER } },
  { type: "content_block_stop", index: 2 },
  {
    type: "content_block_start",
    index: 3,
    content_block: { type: "tool_use", id: TOOL_ID, name: "get_weather", input: {} },
  },
  { type: "content_block_delta", index: 3, delta: { type: "input_json_delta", partial_json: '{"city":"Paris"}' } },
  { type: "content_block_stop", index: 3 },
  { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 30 } },
  { type: "message_stop" },
]);

// Converse carries Claude's redacted data as the bytes of `redactedContent`.
const REDACTED_B64 = Buffer.from(REDACTED).toString("base64");

const CONVERSE_STREAM = eventStream([
  ["messageStart", { role: "assistant" }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { reasoningContent: { text: THINKING.slice(0, 20) } } }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { reasoningContent: { text: THINKING.slice(20) } } }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { reasoningContent: { signature: SIGNATURE } } }],
  ["contentBlockStop", { contentBlockIndex: 0 }],
  ["contentBlockDelta", { contentBlockIndex: 1, delta: { reasoningContent: { redactedContent: REDACTED_B64 } } }],
  ["contentBlockStop", { contentBlockIndex: 1 }],
  ["contentBlockDelta", { contentBlockIndex: 2, delta: { text: ANSWER } }],
  ["contentBlockStop", { contentBlockIndex: 2 }],
  ["contentBlockStart", { contentBlockIndex: 3, start: { toolUse: { toolUseId: TOOL_ID, name: "get_weather" } } }],
  ["contentBlockDelta", { contentBlockIndex: 3, delta: { toolUse: { input: '{"city":"Paris"}' } } }],
  ["contentBlockStop", { contentBlockIndex: 3 }],
  ["messageStop", { stopReason: "tool_use" }],
  ["metadata", { usage: { inputTokens: 40, outputTokens: 30, totalTokens: 70 }, metrics: { latencyMs: 10 } }],
]);

const CONVERSE_REPLY = {
  output: {
    message: {
      role: "assistant",
      content: [
        { reasoningContent: { reasoningText: { text: THINKING, signature: SIGNATURE } } },
        { reasoningContent: { redactedContent: REDACTED_B64 } },
        { text: ANSWER },
      ],
    },
  },
  stopReason: "end_turn",
  usage: { inputTokens: 40, outputTokens: 30, totalTokens: 70 },
  metrics: { latencyMs: 10 },
};

const OPENAI_REPLY = {
  id: "chatcmpl-thinking",
  object: "chat.completion",
  created: 0,
  model: "gpt-4o",
  choices: [{ index: 0, finish_reason: "stop", message: { role: "assistant", content: "done" } }],
  usage: { prompt_tokens: 5, completion_tokens: 1, total_tokens: 6 },
};

const EXPECTED_THINKING_BLOCKS = [
  { type: "thinking", thinking: THINKING, signature: SIGNATURE },
  { type: "redacted_thinking", data: REDACTED },
];

interface Captured {
  path: string;
  body: any;
}

describe("Claude thinking survives a tool loop on translated routes", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  let captured: Captured[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      const parts: Buffer[] = [];
      req.on("data", (c: Buffer) => parts.push(c));
      req.on("end", () => {
        const path = decodeURIComponent(req.url ?? "");
        const raw = Buffer.concat(parts).toString("utf8");
        captured.push({ path, body: raw ? JSON.parse(raw) : undefined });
        if (path.endsWith(":streamRawPredict") || (path.endsWith("/v1/messages") && raw.includes('"stream":true'))) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(ANTHROPIC_STREAM);
        } else if (path.endsWith(":rawPredict") || path.endsWith("/v1/messages") || path.endsWith("/invoke")) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify(ANTHROPIC_REPLY));
        } else if (path.endsWith("/converse-stream")) {
          res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream" });
          res.end(CONVERSE_STREAM);
        } else if (path.endsWith("/converse")) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify(CONVERSE_REPLY));
        } else if (path.endsWith("/chat/completions")) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify(OPENAI_REPLY));
        } else {
          res.writeHead(404, { "content-type": "application/json" });
          res.end(JSON.stringify({ message: `unexpected path ${path}` }));
        }
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const base = `http://127.0.0.1:${addr.port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const vertexPk = await seed.createProviderKey({
      display_name: "vertex-thinking-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.thinking", project: "p", region: "us-east5" }),
      api_base: base,
    });
    await seed.createModel({
      display_name: VERTEX,
      provider: "google",
      model_name: "claude-haiku-4-5",
      provider_key_id: vertexPk.id,
    });
    const bedrockSecret = JSON.stringify({
      access_key_id: "AKIA-thinking",
      secret_access_key: "sk-thinking",
      region: "us-west-2",
    });
    const bedrockPk = await seed.createProviderKey({
      display_name: "bedrock-thinking-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: bedrockSecret,
      api_base: base,
    });
    await seed.createModel({
      display_name: BEDROCK,
      provider: "bedrock",
      model_name: "us.anthropic.claude-haiku-4-5-20251001-v1:0",
      provider_key_id: bedrockPk.id,
    });
    await seed.createModel({
      display_name: DEEPSEEK,
      provider: "bedrock",
      model_name: "us.deepseek.r1-v1:0",
      provider_key_id: bedrockPk.id,
    });
    const openaiPk = await seed.createProviderKey({
      display_name: "openai-thinking-pk",
      api_key: "sk-openai-thinking",
      api_base: `${base}/v1`,
    });
    await seed.createModel({
      display_name: OPENAI,
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: openaiPk.id,
    });
    const compatiblePk = await seed.createProviderKey({
      display_name: "anthropic-compatible-thinking-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-compatible-thinking",
      api_base: base,
    });
    await seed.createModel({
      display_name: COMPATIBLE,
      provider: "anthropic",
      model_name: "claude-haiku-4-5",
      provider_key_id: compatiblePk.id,
    });
    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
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

  beforeEach(() => {
    captured = [];
  });

  async function post(path: string, body: unknown): Promise<string> {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "x-api-key": CALLER,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    return text;
  }

  function sseData(text: string): any[] {
    return text
      .split("\n")
      .filter((l) => l.startsWith("data: ") && l !== "data: [DONE]")
      .map((l) => JSON.parse(l.slice("data: ".length)));
  }

  /** The thinking blocks a stream's `delta.thinking_blocks` fragments add up to. */
  function streamedThinkingBlocks(raw: string): any[] {
    const blocks = new Map<number, any>();
    for (const chunk of sseData(raw)) {
      for (const fragment of chunk.choices?.[0]?.delta?.thinking_blocks ?? []) {
        expect(typeof fragment.index).toBe("number");
        const block = blocks.get(fragment.index) ?? { type: fragment.type };
        if (fragment.type === "thinking") {
          block.thinking = (block.thinking ?? "") + (fragment.thinking ?? "");
          if (fragment.signature) block.signature = fragment.signature;
        } else {
          block.data = fragment.data;
        }
        blocks.set(fragment.index, block);
      }
    }
    return [...blocks.entries()].sort(([a], [b]) => a - b).map(([, b]) => b);
  }

  function chatTurn(model: string, stream: boolean, history: unknown[] = []) {
    return {
      model,
      stream,
      max_tokens: 2048,
      thinking: { type: "enabled", budget_tokens: 1024 },
      tools: TOOLS,
      messages: [{ role: "user", content: "What's the weather in Paris?" }, ...history],
    };
  }

  /** The assistant turn and tool result a client replays, carrying `thinkingBlocks`. */
  function replay(thinkingBlocks: unknown[]): unknown[] {
    return [
      {
        role: "assistant",
        content: ANSWER,
        thinking_blocks: thinkingBlocks,
        tool_calls: [
          { id: TOOL_ID, type: "function", function: { name: "get_weather", arguments: '{"city":"Paris"}' } },
        ],
      },
      { role: "tool", tool_call_id: TOOL_ID, content: "18°C, clear" },
    ];
  }

  function lastBody(suffix: string): any {
    const hit = captured.filter((c) => c.path.endsWith(suffix)).at(-1);
    expect(hit, `no upstream request to *${suffix}: ${captured.map((c) => c.path).join(", ")}`).toBeDefined();
    return hit!.body;
  }

  /** The replayed assistant turn of an Anthropic Messages body. */
  function anthropicAssistant(body: any): any[] {
    return body.messages.find((m: any) => m.role === "assistant").content;
  }

  /** The replayed assistant turn of a Converse body. */
  function converseAssistant(body: any): any[] {
    return body.messages.find((m: any) => m.role === "assistant").content;
  }

  const ANTHROPIC_REPLAYED = [
    { type: "thinking", thinking: THINKING, signature: SIGNATURE },
    { type: "redacted_thinking", data: REDACTED },
  ];
  const CONVERSE_REPLAYED = [
    { reasoningContent: { reasoningText: { text: THINKING, signature: SIGNATURE } } },
    { reasoningContent: { redactedContent: REDACTED_B64 } },
  ];

  test("Chat Completions → Claude in the Anthropic wire, not streamed", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const turn1 = JSON.parse(await post("/v1/chat/completions", chatTurn(VERTEX, false)));
    const message = turn1.choices[0].message;
    expect(message.thinking_blocks).toEqual(EXPECTED_THINKING_BLOCKS);
    expect(message.reasoning_content).toBe(THINKING);

    // An unsigned block — from a model that issues no signature — is never
    // handed to Claude, which refuses it.
    const blocks = [...message.thinking_blocks, { type: "thinking", thinking: "unsigned", signature: "" }];
    await post("/v1/chat/completions", chatTurn(VERTEX, false, replay(blocks)));
    const sent = anthropicAssistant(lastBody(":rawPredict"));
    expect(sent.slice(0, 2)).toEqual(ANTHROPIC_REPLAYED);
    expect(sent.map((b: any) => b.type)).toEqual(["thinking", "redacted_thinking", "text", "tool_use"]);
    expect(JSON.stringify(sent)).not.toContain("unsigned");
  });

  test("Chat Completions → Claude in the Anthropic wire, streamed", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const raw = await post("/v1/chat/completions", chatTurn(VERTEX, true));
    const deltas = sseData(raw).map((c) => c.choices?.[0]?.delta ?? {});
    expect(deltas.map((d) => d.reasoning_content ?? "").join("")).toBe(THINKING);
    const blocks = streamedThinkingBlocks(raw);
    expect(blocks).toEqual(EXPECTED_THINKING_BLOCKS);

    await post("/v1/chat/completions", chatTurn(VERTEX, true, replay(blocks)));
    const sent = anthropicAssistant(lastBody(":streamRawPredict"));
    expect(sent.slice(0, 2)).toEqual(ANTHROPIC_REPLAYED);
    expect(sent.map((b: any) => b.type)).toEqual(["thinking", "redacted_thinking", "text", "tool_use"]);
  });

  test("Chat Completions → Claude through Converse, streamed and not", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const raw = await post("/v1/chat/completions", chatTurn(BEDROCK, true));
    const blocks = streamedThinkingBlocks(raw);
    expect(blocks).toEqual(EXPECTED_THINKING_BLOCKS);

    await post("/v1/chat/completions", chatTurn(BEDROCK, true, replay(blocks)));
    const sent = converseAssistant(lastBody("/converse-stream"));
    expect(sent.slice(0, 2)).toEqual(CONVERSE_REPLAYED);
    expect(sent.map((b: any) => Object.keys(b)[0])).toEqual([
      "reasoningContent",
      "reasoningContent",
      "text",
      "toolUse",
    ]);

    // Claude on Bedrock answers a request that names `requestMetadata`
    // through Converse when not streamed too.
    const plain = JSON.parse(
      await post("/v1/chat/completions", { ...chatTurn(BEDROCK, false), requestMetadata: { tenant: "t" } }),
    );
    expect(plain.choices[0].message.thinking_blocks).toEqual(EXPECTED_THINKING_BLOCKS);
  });

  test("a block from one Claude route goes back to the other in its form", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const fromVertex = JSON.parse(await post("/v1/chat/completions", chatTurn(VERTEX, false))).choices[0].message
      .thinking_blocks;
    await post("/v1/chat/completions", chatTurn(BEDROCK, true, replay(fromVertex)));
    expect(converseAssistant(lastBody("/converse-stream")).slice(0, 2)).toEqual(CONVERSE_REPLAYED);

    const fromBedrock = streamedThinkingBlocks(await post("/v1/chat/completions", chatTurn(BEDROCK, true)));
    await post("/v1/chat/completions", chatTurn(VERTEX, false, replay(fromBedrock)));
    expect(anthropicAssistant(lastBody(":rawPredict")).slice(0, 2)).toEqual(ANTHROPIC_REPLAYED);
  });

  test("no other upstream receives the blocks, and none renders them", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const history = replay(EXPECTED_THINKING_BLOCKS);

    // Converse for another publisher: its own signed reasoning stays out
    // of the reply, and Claude's blocks stay out of its request.
    const deepseekRaw = await post("/v1/chat/completions", chatTurn(DEEPSEEK, false, history));
    expect(JSON.parse(deepseekRaw).choices[0].message.reasoning_content).toBe(THINKING);
    expect(deepseekRaw).not.toContain("thinking_blocks");
    expect(deepseekRaw).not.toContain(SIGNATURE);
    const deepseekBody = JSON.stringify(lastBody("/converse"));
    expect(deepseekBody).not.toContain("reasoningContent");
    expect(deepseekBody).not.toContain(SIGNATURE);

    await post("/v1/chat/completions", chatTurn(OPENAI, false, history));
    const openaiBody = JSON.stringify(lastBody("/chat/completions"));
    expect(openaiBody).not.toContain("thinking_blocks");
    expect(openaiBody).not.toContain(SIGNATURE);

    // A third-party endpoint speaking the Anthropic wire is not Claude:
    // Claude's signatures are not sent to it, and its own are not shown
    // as Claude's.
    const compatibleRaw = await post("/v1/chat/completions", chatTurn(COMPATIBLE, false, history));
    expect(compatibleRaw).not.toContain("thinking_blocks");
    const compatibleBody = JSON.stringify(lastBody("/v1/messages"));
    expect(compatibleBody).not.toContain(SIGNATURE);
    expect(compatibleBody).not.toContain(REDACTED);
  });
});
