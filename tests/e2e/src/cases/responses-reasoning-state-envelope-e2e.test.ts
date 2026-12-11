import { createCipheriv, createDecipheriv, createHash, hkdfSync, randomBytes } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, test } from "vitest";
import {
  E2E_ID_SIGNING_KEY,
  EtcdClient,
  SeedClient,
  eventStream,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: on `/v1/responses` served by translating to another protocol, the
// opaque reasoning state an upstream returns on a turn rides back to the
// client in the turn's `reasoning` item `encrypted_content`, as an envelope
// sealed under the environment's `id_signing_key`, and the next turn hands
// it back to an upstream that can read it:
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
// removed in any `encrypted_content` of the input, nested parts included,
// and a configured passthrough route speaking the Responses protocol does
// the same. No mock upstream ever receives a gateway marker.
//
// The client can neither read nor write an envelope: a tampered one, one
// sealed under another key and a hand-written unsealed one carry nothing,
// and without an `id_signing_key` no envelope is written or read.

const ENVELOPE_PREFIX = "aisix_enc_v1:state_v1.";

function envelopeKey(secret: string): Buffer {
  return Buffer.from(hkdfSync("sha256", secret, "aisix/id-signing-key", "aisix/reasoning-state/aead-key/v1", 32));
}

function sealEnvelope(state: unknown, secret: string): string {
  const nonce = randomBytes(12);
  const cipher = createCipheriv("chacha20-poly1305", envelopeKey(secret), nonce, { authTagLength: 16 });
  const plain = Buffer.from(JSON.stringify(state));
  cipher.setAAD(Buffer.from(ENVELOPE_PREFIX), { plaintextLength: plain.length });
  const sealed = Buffer.concat([cipher.update(plain), cipher.final(), cipher.getAuthTag()]);
  return ENVELOPE_PREFIX + Buffer.concat([nonce, sealed]).toString("base64url");
}

function openEnvelope(envelope: string, secret: string): string {
  const raw = Buffer.from(envelope.slice(ENVELOPE_PREFIX.length), "base64url");
  const decipher = createDecipheriv("chacha20-poly1305", envelopeKey(secret), raw.subarray(0, 12), {
    authTagLength: 16,
  });
  decipher.setAAD(Buffer.from(ENVELOPE_PREFIX), { plaintextLength: raw.length - 28 });
  decipher.setAuthTag(raw.subarray(raw.length - 16));
  return Buffer.concat([decipher.update(raw.subarray(12, raw.length - 16)), decipher.final()]).toString();
}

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
  // The same seed on a gateway with no `id_signing_key`.
  let keyless: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  let captured: Captured[] = [];
  const providerKeyIds: Record<string, string> = {};
  // Set by a case whose own prompt text starts with a marker prefix.
  let promptCarriesPrefix = false;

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
    keyless = await spawnApp({ idSigningKey: null });
    const keylessSeed = new SeedClient(etcd, keyless.etcdPrefix);
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const alias of [OR_A, OR_B]) {
      const pk = await seed.createProviderKey({
        display_name: `${alias}-pk`,
        provider: "openrouter",
        adapter: "openai",
        api_key: "sk-or-envelope",
        api_base: `${base}/${alias}/v1`,
      });
      providerKeyIds[alias] = pk.id;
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
      providerKeyIds[alias] = pk.id;
      await seed.createModel({ display_name: alias, provider: "openai", model_name: "gpt-5", provider_key_id: pk.id });
      await seed.createPassthroughRoute({
        name: `${alias}-route`,
        path_prefix: `/${alias}-route`,
        target_url: `${base}/${alias}-route/v1`,
        provider_key_id: pk.id,
      });
      // The same key, but a caller may send its own upstream credential.
      await seed.createPassthroughRoute({
        name: `${alias}-byo-route`,
        path_prefix: `/${alias}-byo-route`,
        target_url: `${base}/${alias}-byo-route/v1`,
        provider_key_id: pk.id,
        auth_mode: "header_key",
        auth_header_name: "x-aisix-api-key",
        forward_client_headers: ["authorization"],
      });
    }
    for (const alias of [OR_A, NATIVE_A]) {
      const pk = await keylessSeed.createProviderKey({
        display_name: `${alias}-pk`,
        provider: alias === OR_A ? "openrouter" : "openai",
        adapter: "openai",
        api_key: "sk-keyless",
        api_base: `${base}/keyless-${alias}/v1`,
      });
      await keylessSeed.createModel({
        display_name: alias,
        provider: alias === OR_A ? "openrouter" : "openai",
        model_name: alias === OR_A ? "anthropic/claude-haiku-4.5" : "gpt-5",
        provider_key_id: pk.id,
      });
    }
    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    for (const [s, gateway] of [
      [seed, app],
      [keylessSeed, keyless],
    ] as const) {
      await s.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"], allowed_routes: ["*"] });
      await waitConfigPropagation(async () => {
        const res = await fetch(`${gateway.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
        await res.text();
        return res.status === 200;
      });
    }
  });

  afterAll(async () => {
    await app?.exit();
    await keyless?.exit();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  beforeEach(() => {
    captured = [];
    promptCarriesPrefix = false;
  });

  // No gateway marker of any kind ever reaches an upstream.
  afterEach(() => {
    if (promptCarriesPrefix) return;
    for (const c of captured) {
      expect(c.raw, c.path).not.toContain("aisix_state_v1:");
      expect(c.raw, c.path).not.toContain("aisix_enc_v1:");
    }
  });

  async function respond(body: Record<string, unknown>, gateway = app!, path = "/v1/responses"): Promise<any> {
    const res = await fetch(`${gateway.proxyUrl}${path}`, {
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
    expect(reasoning.encrypted_content.startsWith(ENVELOPE_PREFIX), reasoning.encrypted_content).toBe(true);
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
    expect(envelope).not.toContain(GEMINI_TEXT_SIGNATURE);
    const opened = openEnvelope(envelope, E2E_ID_SIGNING_KEY);
    expect(opened).toContain(GEMINI_TEXT_SIGNATURE);
    expect(opened).not.toContain(GEMINI_ANSWER);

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
      expect(same[1].content).toEqual([{ type: "encrypted_content", encrypted_content: NATIVE_CIPHERTEXT }]);
      // The envelope's part goes whole: a bare `{type: "encrypted_content"}`
      // is no valid part.
      expect(same[2].output).toEqual([
        { type: "input_text", text: "sub-agent reply" },
        { type: "encrypted_content", encrypted_content: NATIVE_CIPHERTEXT },
      ]);

      // Another key reads none of it: the parts go, and the containers stay
      // behind empty, which OpenAI accepts.
      await respond({ model: NATIVE_B, input: history });
      const other = lastBody((p) => p.startsWith(`/${NATIVE_B}/`)).input;
      expect(other[1]).toEqual({ type: "agent_message", author: "worker", recipient: "root", content: [] });
      expect(other[2].output).toEqual([{ type: "input_text", text: "sub-agent reply" }]);
      expect(other).toHaveLength(3);
    });
  });

  describe("an envelope the gateway did not seal", () => {
    const replayed = (encrypted: string) => [
      { type: "reasoning", summary: [{ type: "summary_text", text: PLAN }], encrypted_content: encrypted },
      { type: "function_call", call_id: TOOL_ID, name: "get_weather", arguments: ARGUMENTS },
    ];
    const carried = () => ({
      fields: { provider_key: providerKeyIds[OR_A], fields: { reasoning_details: REASONING_DETAILS } },
    });
    const unsealed = (prefix: string) => prefix + Buffer.from(JSON.stringify(carried())).toString("base64url");

    async function carriedTo(encrypted: string): Promise<any> {
      await respond(turn2(OR_A, replayed(encrypted)));
      return assistantOf(lastBody((p) => p.startsWith(`/${OR_A}/`)));
    }

    test("carries nothing when tampered with", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = await respond(turn1(OR_A, false));
      const envelope = envelopeOf(first.output);
      expect(envelope).not.toContain("OR_SIG_1");
      const raw = Buffer.from(envelope.slice(ENVELOPE_PREFIX.length), "base64url");
      raw[raw.length - 1] ^= 1;
      const tampered = ENVELOPE_PREFIX + raw.toString("base64url");
      const output = first.output.map((i: any) => (i.type === "reasoning" ? { ...i, encrypted_content: tampered } : i));

      await respond(turn2(OR_A, output));
      const sent = assistantOf(lastBody((p) => p.startsWith(`/${OR_A}/`)));
      expect(sent).not.toHaveProperty("reasoning_details");
      expect(sent).not.toHaveProperty("encrypted_content");
      expect(sent).not.toHaveProperty("x_future_field");
      expect(sent.reasoning_content).toBe(PLAN);
    });

    test("carries nothing when sealed under another key or written by hand", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      // The environment's own seal is what makes an envelope carry state.
      expect((await carriedTo(sealEnvelope(carried(), E2E_ID_SIGNING_KEY))).reasoning_details).toEqual(
        REASONING_DETAILS,
      );
      for (const forged of [
        sealEnvelope(carried(), "another-environment-signing-key-0123456789"),
        unsealed(ENVELOPE_PREFIX),
        unsealed("aisix_state_v1:"),
      ]) {
        const sent = await carriedTo(forged);
        expect(sent, forged).not.toHaveProperty("reasoning_details");
        expect(sent.reasoning_content).toBe(PLAN);
      }
    });
  });

  test("without an id_signing_key no envelope is written and none is read", async (ctx) => {
    if (!etcdReachable || !keyless) return ctx.skip();
    for (const stream of [false, true]) {
      const first = await respond(turn1(OR_A, stream), keyless);
      const reasoning = first.output.find((i: any) => i.type === "reasoning");
      expect(reasoning.summary[0].text).toBe(PLAN);
      expect(reasoning, JSON.stringify(reasoning)).not.toHaveProperty("encrypted_content");
    }

    const envelope = sealEnvelope({ fields: { provider_key: "any", fields: { x: 1 } } }, E2E_ID_SIGNING_KEY);
    const replay = [{ type: "reasoning", summary: [{ type: "summary_text", text: PLAN }], encrypted_content: envelope }];
    await respond(turn2(OR_A, [...replay, { type: "function_call", call_id: TOOL_ID, name: "get_weather", arguments: ARGUMENTS }]), keyless);
    expect(assistantOf(lastBody((p) => p.startsWith(`/keyless-${OR_A}/`))).reasoning_content).toBe(PLAN);

    await respond({ model: NATIVE_A, input: [{ role: "user", content: PROMPT }, ...replay] }, keyless);
    const native = lastBody((p) => p.startsWith(`/keyless-${NATIVE_A}/`)).input;
    expect(native[1]).toEqual({ type: "reasoning", summary: [{ type: "summary_text", text: PLAN }] });
  });

  test("text that merely starts with a marker prefix reaches the upstream unchanged", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    promptCarriesPrefix = true;
    const input = [
      { role: "user", content: [{ type: "input_text", text: `${ENVELOPE_PREFIX}what does this mean?` }] },
      { type: "function_call_output", call_id: "call_a", output: "aisix_enc_v1:abc;def" },
      {
        type: "function_call_output",
        call_id: "call_b",
        output: [{ type: "input_text", text: "aisix_state_v1:e30" }],
      },
    ];
    await respond({ model: NATIVE_A, input });
    expect(lastBody((p) => p.startsWith(`/${NATIVE_A}/`)).input).toEqual(input);

    await respond({ model: OR_A, input: [input[0]] });
    const user = lastBody((p) => p.startsWith(`/${OR_A}/`)).messages.find((m: any) => m.role === "user");
    expect(JSON.stringify(user.content)).toContain(`${ENVELOPE_PREFIX}what does this mean?`);

    // A passthrough route relays such a body byte for byte (its keys here
    // are deliberately out of order).
    const routed = { model: "gpt-5", input, instructions: "be brief" };
    await respond(routed, app!, `/${NATIVE_A}-route/responses`);
    const raw = captured.filter((c) => c.path.startsWith(`/${NATIVE_A}-route/`)).at(-1)!.raw;
    expect(raw).toBe(JSON.stringify(routed));
  });

  test("a configured passthrough route speaking Responses never forwards a gateway marker", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const first = await respond({ model: NATIVE_A, input: [{ role: "user", content: PROMPT }] });
    const tagged = first.output.find((i: any) => i.type === "reasoning").encrypted_content;
    expect(tagged).toMatch(/^aisix_enc_v1:/);
    const envelope = envelopeOf((await respond(turn1(OR_A, false))).output);
    const body = {
      model: "gpt-5",
      input: [
        { role: "user", content: PROMPT },
        { type: "reasoning", id: "rs_tagged", summary: [], encrypted_content: tagged },
        { type: "reasoning", id: "rs_env", summary: [{ type: "summary_text", text: PLAN }], encrypted_content: envelope },
        {
          type: "agent_message",
          author: "worker",
          recipient: "root",
          content: [{ type: "encrypted_content", encrypted_content: tagged }],
        },
      ],
    };

    // The route's provider key served the tagged ciphertext: it gets it back.
    const same = await respond(body, app!, `/${NATIVE_A}-route/responses`);
    expect(same.output[0].encrypted_content).toBe(NATIVE_CIPHERTEXT);
    const sameSent = lastBody((p) => p.startsWith(`/${NATIVE_A}-route/`)).input;
    expect(sameSent[1]).toEqual({ type: "reasoning", id: "rs_tagged", summary: [], encrypted_content: NATIVE_CIPHERTEXT });
    expect(sameSent[2]).toEqual({ type: "reasoning", summary: [{ type: "summary_text", text: PLAN }] });
    expect(sameSent[3].content[0].encrypted_content).toBe(NATIVE_CIPHERTEXT);

    // Another key's route gets none of it.
    await respond(body, app!, `/${NATIVE_B}-route/responses`);
    const otherSent = lastBody((p) => p.startsWith(`/${NATIVE_B}-route/`)).input;
    expect(otherSent.map((i: any) => i.type ?? i.role)).toEqual(["user", "reasoning", "agent_message"]);
    expect(otherSent[1]).toEqual({ type: "reasoning", summary: [{ type: "summary_text", text: PLAN }] });
    expect(otherSent[2].content).toEqual([]);

    // A caller that sends its own upstream credential is not the route's
    // provider key, even on that key's route.
    const byo = await fetch(`${app!.proxyUrl}/${NATIVE_A}-byo-route/responses`, {
      method: "POST",
      headers: {
        "x-aisix-api-key": CALLER,
        authorization: "Bearer sk-callers-own-upstream-key",
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    expect(byo.status, await byo.text()).toBe(200);
    const byoHit = captured.filter((c) => c.path.startsWith(`/${NATIVE_A}-byo-route/`)).at(-1)!;
    expect(byoHit.raw).not.toContain(NATIVE_CIPHERTEXT);
    expect(byoHit.body.input.map((i: any) => i.type ?? i.role)).toEqual(["user", "reasoning", "agent_message"]);
  });
});
