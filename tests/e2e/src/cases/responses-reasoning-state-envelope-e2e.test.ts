import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: on `/v1/responses` served by translating to another protocol, the
// opaque reasoning state an upstream returns on a turn rides back to the
// client in the turn's `reasoning` item `encrypted_content`, as an
// `aisix_state_v1:` envelope, and the next turn hands it back to an upstream
// that can read it:
//
// - Claude's signed thinking and redacted thinking go to any Claude target,
//   whichever key or route served the turn;
// - everything else — message fields the Responses API has no place for
//   (`reasoning_details`, a message-level `encrypted_content`, fields nobody
//   has named yet) and a Gemini answer part's `thoughtSignature` — goes back
//   only to the provider key that returned it;
// - any other target gets the readable reasoning text alone.
//
// On the native Responses route a replayed envelope is removed before the
// body is forwarded, and the gateway's own context tags are untagged or
// removed wherever they sit in the input, nested parts included. No mock
// upstream ever receives a gateway marker.

const CALLER = "sk-responses-reasoning-envelope";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const OR_A = "envelope-openrouter-a";
const OR_B = "envelope-openrouter-b";
const VERTEX_CLAUDE = "envelope-vertex-claude";
const BEDROCK_CLAUDE = "envelope-bedrock-claude";
const GEMINI_A = "envelope-gemini-a";
const GEMINI_B = "envelope-gemini-b";
const NATIVE_A = "envelope-native-a";
const NATIVE_B = "envelope-native-b";

const PROMPT = "What's the weather in Paris?";
const TOOL_ID = "call_envelope_1";
const ARGUMENTS = '{"city":"Paris"}';
const TOOLS = [
  {
    type: "function",
    name: "get_weather",
    description: "Weather for a city",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
];

// ── OpenAI-compatible upstream (an OpenRouter-style reasoning model) ──
const PLAN = "I should call get_weather for Paris.";
const REASONING_DETAILS = [
  { type: "reasoning.text", text: PLAN, signature: "OR_SIG_1", format: "anthropic-claude-v1", index: 0 },
  { type: "reasoning.encrypted", data: "OR_ENCRYPTED_2", format: "anthropic-claude-v1", index: 1 },
];
const QWEN_CIPHERTEXT = "QWEN_MESSAGE_LEVEL_CIPHERTEXT";
const FUTURE_FIELD = { opaque: ["never", "named", "before"], n: 7 };

const OPENAI_REPLY = {
  id: "chatcmpl-envelope",
  object: "chat.completion",
  created: 0,
  model: "anthropic/claude-haiku-4.5",
  choices: [
    {
      index: 0,
      finish_reason: "tool_calls",
      message: {
        role: "assistant",
        content: null,
        reasoning: PLAN,
        reasoning_details: REASONING_DETAILS,
        encrypted_content: QWEN_CIPHERTEXT,
        x_future_field: FUTURE_FIELD,
        tool_calls: [{ id: TOOL_ID, type: "function", function: { name: "get_weather", arguments: ARGUMENTS } }],
      },
    },
  ],
  usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 },
};

function chunk(delta: Record<string, unknown>, finish: string | null = null) {
  return {
    id: "chatcmpl-envelope",
    object: "chat.completion.chunk",
    created: 0,
    model: "anthropic/claude-haiku-4.5",
    choices: [{ index: 0, delta, finish_reason: finish }],
  };
}

const OPENAI_STREAM =
  [
    chunk({ role: "assistant", reasoning: PLAN.slice(0, 10), reasoning_details: [REASONING_DETAILS[0]] }),
    chunk({ reasoning: PLAN.slice(10), reasoning_details: [REASONING_DETAILS[1]] }),
    chunk({
      tool_calls: [
        { index: 0, id: TOOL_ID, type: "function", function: { name: "get_weather", arguments: ARGUMENTS } },
      ],
    }),
    // Message-level state the upstream sends only with its last frame.
    chunk({ encrypted_content: QWEN_CIPHERTEXT, x_future_field: FUTURE_FIELD }, "tool_calls"),
    {
      id: "chatcmpl-envelope",
      object: "chat.completion.chunk",
      created: 0,
      model: "m",
      choices: [],
      usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 },
    },
  ]
    .map((c) => `data: ${JSON.stringify(c)}\n\n`)
    .join("") + "data: [DONE]\n\n";

// ── Claude (Vertex AI's anthropic publisher, and Bedrock) ──
const THINKING = "The user wants the weather in Paris, so I call get_weather.";
const SIGNATURE = "SIG_envelope_claude_thinking";
const REDACTED = "REDACTED_envelope_claude_ciphertext";
const REDACTED_B64 = Buffer.from(REDACTED).toString("base64");

const ANTHROPIC_REPLY = {
  id: "msg_envelope",
  type: "message",
  role: "assistant",
  model: "claude-haiku-4-5",
  content: [
    { type: "thinking", thinking: THINKING, signature: SIGNATURE },
    { type: "redacted_thinking", data: REDACTED },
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
  { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: THINKING } },
  { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: SIGNATURE } },
  { type: "content_block_stop", index: 0 },
  { type: "content_block_start", index: 1, content_block: { type: "redacted_thinking", data: REDACTED } },
  { type: "content_block_stop", index: 1 },
  {
    type: "content_block_start",
    index: 2,
    content_block: { type: "tool_use", id: TOOL_ID, name: "get_weather", input: {} },
  },
  { type: "content_block_delta", index: 2, delta: { type: "input_json_delta", partial_json: ARGUMENTS } },
  { type: "content_block_stop", index: 2 },
  { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 30 } },
  { type: "message_stop" },
]);

const CONVERSE_REPLY = {
  output: {
    message: {
      role: "assistant",
      content: [
        { reasoningContent: { reasoningText: { text: THINKING, signature: SIGNATURE } } },
        { reasoningContent: { redactedContent: REDACTED_B64 } },
        { toolUse: { toolUseId: TOOL_ID, name: "get_weather", input: { city: "Paris" } } },
      ],
    },
  },
  stopReason: "tool_use",
  usage: { inputTokens: 40, outputTokens: 30, totalTokens: 70 },
  metrics: { latencyMs: 10 },
};

const CONVERSE_STREAM = eventStream([
  ["messageStart", { role: "assistant" }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { reasoningContent: { text: THINKING } } }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { reasoningContent: { signature: SIGNATURE } } }],
  ["contentBlockStop", { contentBlockIndex: 0 }],
  ["contentBlockDelta", { contentBlockIndex: 1, delta: { reasoningContent: { redactedContent: REDACTED_B64 } } }],
  ["contentBlockStop", { contentBlockIndex: 1 }],
  ["contentBlockStart", { contentBlockIndex: 2, start: { toolUse: { toolUseId: TOOL_ID, name: "get_weather" } } }],
  ["contentBlockDelta", { contentBlockIndex: 2, delta: { toolUse: { input: ARGUMENTS } } }],
  ["contentBlockStop", { contentBlockIndex: 2 }],
  ["messageStop", { stopReason: "tool_use" }],
  ["metadata", { usage: { inputTokens: 40, outputTokens: 30, totalTokens: 70 }, metrics: { latencyMs: 10 } }],
]);

const ANTHROPIC_REPLAYED = [
  { type: "thinking", thinking: THINKING, signature: SIGNATURE },
  { type: "redacted_thinking", data: REDACTED },
];
const CONVERSE_REPLAYED = [
  { reasoningContent: { reasoningText: { text: THINKING, signature: SIGNATURE } } },
  { reasoningContent: { redactedContent: REDACTED_B64 } },
];

// ── Gemini (on Vertex AI) ──
const GEMINI_ANSWER = "Let me look that up.";
const GEMINI_TEXT_SIGNATURE = "GEMINI_TEXT_PART_SIGNATURE";
const GEMINI_REPLY = {
  candidates: [
    {
      content: {
        role: "model",
        parts: [
          { text: GEMINI_ANSWER, thoughtSignature: GEMINI_TEXT_SIGNATURE },
          { functionCall: { name: "get_weather", args: { city: "Paris" } } },
        ],
      },
      finishReason: "STOP",
    },
  ],
  usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5, totalTokenCount: 15 },
};

// ── Native OpenAI Responses ──
const NATIVE_CIPHERTEXT = "NATIVE_REASONING_CIPHERTEXT";
const NATIVE_REPLY = {
  id: "resp_native_envelope",
  object: "response",
  created_at: 0,
  status: "completed",
  model: "gpt-5",
  output: [
    { type: "reasoning", id: "rs_native", summary: [], encrypted_content: NATIVE_CIPHERTEXT },
    {
      type: "message",
      id: "msg_native",
      role: "assistant",
      status: "completed",
      content: [{ type: "output_text", text: "ok", annotations: [] }],
    },
  ],
  usage: { input_tokens: 5, output_tokens: 1, total_tokens: 6 },
};

interface Captured {
  path: string;
  raw: string;
  body: any;
}

describe("reasoning state rides a /v1/responses turn in an envelope", () => {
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
        captured.push({ path, raw, body: raw ? JSON.parse(raw) : undefined });
        const streamed = raw.includes('"stream":true');
        const json = (body: unknown) => {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify(body));
        };
        if (path.endsWith("/chat/completions")) {
          if (streamed) {
            res.writeHead(200, { "content-type": "text/event-stream" });
            res.end(OPENAI_STREAM);
          } else json(OPENAI_REPLY);
        } else if (path.endsWith("/responses")) {
          json(NATIVE_REPLY);
        } else if (path.endsWith(":streamRawPredict")) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(ANTHROPIC_STREAM);
        } else if (path.endsWith(":rawPredict") || path.endsWith("/invoke")) {
          json(ANTHROPIC_REPLY);
        } else if (path.endsWith(":generateContent")) {
          json(GEMINI_REPLY);
        } else if (path.endsWith("/converse-stream")) {
          res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream" });
          res.end(CONVERSE_STREAM);
        } else if (path.endsWith("/converse")) {
          json(CONVERSE_REPLY);
        } else {
          res.writeHead(404, { "content-type": "application/json" });
          res.end(JSON.stringify({ message: `unexpected path ${path}` }));
        }
      });
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const base = `http://127.0.0.1:${addr.port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const alias of [OR_A, OR_B]) {
      const pk = await seed.createProviderKey({
        display_name: `${alias}-pk`,
        provider: "openrouter",
        adapter: "openai",
        api_key: "sk-or-envelope",
        api_base: `${base}/${alias}/v1`,
      });
      await seed.createModel({
        display_name: alias,
        provider: "openrouter",
        model_name: "anthropic/claude-haiku-4.5",
        provider_key_id: pk.id,
      });
    }
    const vertexA = await seed.createProviderKey({
      display_name: "envelope-vertex-a-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.envelope", project: "proj-a", region: "us-east5" }),
      api_base: base,
    });
    const vertexB = await seed.createProviderKey({
      display_name: "envelope-vertex-b-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.envelope", project: "proj-b", region: "us-east5" }),
      api_base: base,
    });
    await seed.createModel({
      display_name: VERTEX_CLAUDE,
      provider: "google",
      model_name: "claude-haiku-4-5",
      provider_key_id: vertexA.id,
    });
    await seed.createModel({
      display_name: GEMINI_A,
      provider: "google",
      model_name: "gemini-3-flash",
      provider_key_id: vertexA.id,
    });
    await seed.createModel({
      display_name: GEMINI_B,
      provider: "google",
      model_name: "gemini-3-flash",
      provider_key_id: vertexB.id,
    });
    const bedrock = await seed.createProviderKey({
      display_name: "envelope-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({ access_key_id: "AKIA-envelope", secret_access_key: "sk", region: "us-west-2" }),
      api_base: base,
    });
    await seed.createModel({
      display_name: BEDROCK_CLAUDE,
      provider: "bedrock",
      model_name: "us.anthropic.claude-haiku-4-5-20251001-v1:0",
      provider_key_id: bedrock.id,
    });
    for (const alias of [NATIVE_A, NATIVE_B]) {
      const pk = await seed.createProviderKey({
        display_name: `${alias}-pk`,
        provider: "openai",
        api_key: `sk-${alias}`,
        api_base: `${base}/${alias}/v1`,
      });
      await seed.createModel({ display_name: alias, provider: "openai", model_name: "gpt-5", provider_key_id: pk.id });
    }
    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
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

  // No gateway marker of any kind ever reaches an upstream.
  afterEach(() => {
    for (const c of captured) {
      expect(c.raw, c.path).not.toContain("aisix_state_v1:");
      expect(c.raw, c.path).not.toContain("aisix_enc_v1:");
    }
  });

  async function respond(body: Record<string, unknown>): Promise<any> {
    const res = await fetch(`${app!.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    if (!body.stream) return JSON.parse(text);
    // The output a streaming client records: each `output_item.done` item,
    // in the order the events arrived.
    const events = text
      .split("\n")
      .filter((l) => l.startsWith("data: "))
      .map((l) => JSON.parse(l.slice("data: ".length)));
    const done = events.filter((e) => e.type === "response.output_item.done").map((e) => e.item);
    const completed = events.find((e) => e.type === "response.completed");
    expect(completed, text).toBeDefined();
    return { output: done, completed: completed.response };
  }

  const turn1 = (model: string, stream: boolean) => ({
    model,
    stream,
    tools: TOOLS,
    input: [{ role: "user", content: PROMPT }],
  });

  // The next turn: the first turn's output replayed as recorded, plus the
  // tool result.
  const turn2 = (model: string, output: any[]) => ({
    model,
    tools: TOOLS,
    input: [
      { role: "user", content: PROMPT },
      ...output,
      {
        type: "function_call_output",
        call_id: output.find((i) => i.type === "function_call")?.call_id ?? TOOL_ID,
        output: "18°C, clear",
      },
    ],
  });

  function envelopeOf(output: any[]): string {
    const reasoning = output.find((i) => i.type === "reasoning");
    expect(reasoning, JSON.stringify(output)).toBeDefined();
    expect(reasoning.encrypted_content).toMatch(/^aisix_state_v1:/);
    return reasoning.encrypted_content;
  }

  function lastBody(match: (path: string) => boolean): any {
    const hit = captured.filter((c) => match(c.path)).at(-1);
    expect(hit, `no matching upstream request: ${captured.map((c) => c.path).join(", ")}`).toBeDefined();
    return hit!.body;
  }

  const assistantOf = (body: any) => body.messages.find((m: any) => m.role === "assistant");

  describe("an OpenAI-compatible upstream's message fields", () => {
    for (const stream of [false, true]) {
      test(`go back verbatim to the same key only${stream ? ", streamed" : ""}`, async (ctx) => {
        if (!etcdReachable || !app) return ctx.skip();
        const first = await respond(turn1(OR_A, stream));
        envelopeOf(first.output);
        if (stream) {
          // The reasoning item comes ahead of the call it led to, in the
          // completed output as in the event order.
          expect(first.output.map((i: any) => i.type)).toEqual(["reasoning", "function_call"]);
          expect(first.completed.output.map((i: any) => i.type)).toEqual(["reasoning", "function_call"]);
          expect(first.completed.output[0].encrypted_content).toBe(first.output[0].encrypted_content);
        }

        await respond(turn2(OR_A, first.output));
        const same = assistantOf(lastBody((p) => p.startsWith(`/${OR_A}/`)));
        expect(same.reasoning_details).toEqual(REASONING_DETAILS);
        expect(same.encrypted_content).toBe(QWEN_CIPHERTEXT);
        expect(same.x_future_field).toEqual(FUTURE_FIELD);
        expect(same.reasoning_content).toBe(PLAN);
        expect(same.tool_calls[0].id).toBe(TOOL_ID);

        await respond(turn2(OR_B, first.output));
        const other = assistantOf(lastBody((p) => p.startsWith(`/${OR_B}/`)));
        expect(other).not.toHaveProperty("reasoning_details");
        expect(other).not.toHaveProperty("encrypted_content");
        expect(other).not.toHaveProperty("x_future_field");
        expect(other.reasoning_content).toBe(PLAN);
      });
    }
  });

  describe("Claude's thinking", () => {
    for (const stream of [false, true]) {
      test(`goes to any Claude target and no other${stream ? ", streamed" : ""}`, async (ctx) => {
        if (!etcdReachable || !app) return ctx.skip();
        const first = await respond(turn1(VERTEX_CLAUDE, stream));
        envelopeOf(first.output);
        const reasoning = first.output.find((i: any) => i.type === "reasoning");
        expect(reasoning.summary[0].text).toBe(THINKING);

        await respond(turn2(VERTEX_CLAUDE, first.output));
        const vertex = lastBody((p) => p.endsWith(":rawPredict")).messages.find((m: any) => m.role === "assistant");
        expect(vertex.content.slice(0, 2)).toEqual(ANTHROPIC_REPLAYED);

        // Another key and another route.
        await respond({ ...turn2(BEDROCK_CLAUDE, first.output), stream: true });
        const converse = lastBody((p) => p.endsWith("/converse-stream")).messages.find(
          (m: any) => m.role === "assistant",
        );
        expect(converse.content.slice(0, 2)).toEqual(CONVERSE_REPLAYED);

        await respond(turn2(OR_A, first.output));
        const openrouter = JSON.stringify(lastBody((p) => p.startsWith(`/${OR_A}/`)));
        expect(openrouter).not.toContain(SIGNATURE);
        expect(openrouter).not.toContain(REDACTED);
        expect(assistantOf(lastBody((p) => p.startsWith(`/${OR_A}/`))).reasoning_content).toBe(THINKING);
      });
    }

    test("from Converse goes back to Claude in the Anthropic wire", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = await respond(turn1(BEDROCK_CLAUDE, true));
      envelopeOf(first.output);
      await respond(turn2(VERTEX_CLAUDE, first.output));
      const vertex = lastBody((p) => p.endsWith(":rawPredict")).messages.find((m: any) => m.role === "assistant");
      expect(vertex.content.slice(0, 2)).toEqual(ANTHROPIC_REPLAYED);
    });
  });

  test("a Gemini answer part's signature goes back to the same key only", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const first = await respond(turn1(GEMINI_A, false));
    const envelope = envelopeOf(first.output);
    // The answer the client was shown is not repeated in the envelope.
    expect(Buffer.from(envelope.slice("aisix_state_v1:".length), "base64url").toString()).not.toContain(
      GEMINI_ANSWER,
    );

    await respond(turn2(GEMINI_A, first.output));
    const same = lastBody((p) => p.includes("/projects/proj-a/") && p.endsWith(":generateContent"));
    const sameParts = same.contents.find((c: any) => c.role === "model").parts;
    expect(sameParts).toContainEqual({ text: GEMINI_ANSWER, thoughtSignature: GEMINI_TEXT_SIGNATURE });

    await respond(turn2(GEMINI_B, first.output));
    const other = lastBody((p) => p.includes("/projects/proj-b/") && p.endsWith(":generateContent"));
    expect(JSON.stringify(other)).not.toContain(GEMINI_TEXT_SIGNATURE);
    expect(other.contents.find((c: any) => c.role === "model").parts).toContainEqual({ text: GEMINI_ANSWER });
  });

  describe("native Responses passthrough", () => {
    test("removes a replayed envelope, keeping readable reasoning", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const bridged = await respond(turn1(OR_A, false));
      const envelope = envelopeOf(bridged.output);
      await respond({
        model: NATIVE_A,
        input: [
          { role: "user", content: PROMPT },
          { type: "reasoning", id: "rs_with_text", summary: [{ type: "summary_text", text: PLAN }], encrypted_content: envelope },
          { type: "reasoning", id: "rs_state_only", summary: [], encrypted_content: envelope },
          { role: "user", content: "and tomorrow?" },
        ],
      });
      const sent = lastBody((p) => p.startsWith(`/${NATIVE_A}/`)).input;
      const reasoning = sent.filter((i: any) => i.type === "reasoning");
      expect(reasoning).toEqual([{ type: "reasoning", summary: [{ type: "summary_text", text: PLAN }] }]);
      expect(sent).toHaveLength(3);
    });

    test("untags or removes gateway tags nested in Codex agent output", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = await respond({ model: NATIVE_A, input: [{ role: "user", content: PROMPT }] });
      const tagged = first.output.find((i: any) => i.type === "reasoning").encrypted_content;
      expect(tagged).toMatch(/^aisix_enc_v1:/);
      const bridged = await respond(turn1(OR_A, false));
      const envelope = envelopeOf(bridged.output);
      // Codex re-embeds a sub-agent's encrypted content in an
      // `agent_message` and a `function_call_output`.
      const history = [
        { role: "user", content: PROMPT },
        {
          type: "agent_message",
          author: "worker",
          recipient: "root",
          content: [{ type: "encrypted_content", encrypted_content: tagged }],
        },
        {
          type: "function_call_output",
          call_id: "call_sub",
          output: [
            { type: "input_text", text: "sub-agent reply" },
            { type: "encrypted_content", encrypted_content: tagged },
            { type: "encrypted_content", encrypted_content: envelope },
          ],
        },
      ];

      await respond({ model: NATIVE_A, input: history });
      const same = lastBody((p) => p.startsWith(`/${NATIVE_A}/`)).input;
      expect(same[1].content[0].encrypted_content).toBe(NATIVE_CIPHERTEXT);
      expect(same[2].output[1].encrypted_content).toBe(NATIVE_CIPHERTEXT);
      expect(same[2].output[2]).not.toHaveProperty("encrypted_content");

      await respond({ model: NATIVE_B, input: history });
      const other = lastBody((p) => p.startsWith(`/${NATIVE_B}/`)).input;
      expect(other[1].content[0]).not.toHaveProperty("encrypted_content");
      expect(other[2].output[1]).not.toHaveProperty("encrypted_content");
      expect(other[2].output[0]).toEqual({ type: "input_text", text: "sub-agent reply" });
    });
  });
});
