import { createDecipheriv, createHash, hkdfSync } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, test } from "vitest";
import {
  E2E_ID_SIGNING_KEY,
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: on `/v1/messages`, the reasoning state an upstream returns that the
// Anthropic Messages API has no place for rides back to the client sealed
// under the environment's `id_signing_key`, and the next turn hands it back
// only to the provider key that produced it:
//
// - on a translated route (an OpenAI-compatible or a native Gemini
//   upstream), as the `signature` of the thinking block holding the
//   readable reasoning, or as the `data` of a `redacted_thinking` block
//   when there is none;
// - on the native route to a third-party Anthropic-compatible endpoint, as
//   the endpoint's own thinking signatures and redacted data, sealed in
//   place.
//
// A replayed envelope degrades to what the target accepts today: removed
// before a Claude target, an unsigned thinking block for another
// Anthropic-compatible endpoint, the readable reasoning text elsewhere. No
// mock upstream ever receives an envelope. Without an `id_signing_key` the
// gateway answers exactly as before.

const ENVELOPE_PREFIX = "aisix_enc_v1:state_v1.";

function openEnvelope(envelope: string, secret = E2E_ID_SIGNING_KEY): string {
  const key = Buffer.from(
    hkdfSync("sha256", secret, "aisix/id-signing-key", "aisix/reasoning-state/aead-key/v1", 32),
  );
  const raw = Buffer.from(envelope.slice(ENVELOPE_PREFIX.length), "base64url");
  const decipher = createDecipheriv("chacha20-poly1305", key, raw.subarray(0, 12), { authTagLength: 16 });
  decipher.setAAD(Buffer.from(ENVELOPE_PREFIX), { plaintextLength: raw.length - 28 });
  decipher.setAuthTag(raw.subarray(raw.length - 16));
  return Buffer.concat([decipher.update(raw.subarray(12, raw.length - 16)), decipher.final()]).toString();
}

const isEnvelope = (v: unknown) => typeof v === "string" && v.startsWith(ENVELOPE_PREFIX);

const CALLER = "sk-messages-reasoning-envelope";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const OR_A = "msg-envelope-openrouter-a";
const OR_B = "msg-envelope-openrouter-b";
const GEMINI_A = "msg-envelope-gemini-a";
const GEMINI_B = "msg-envelope-gemini-b";
const THIRD_A = "msg-envelope-third-a";
const THIRD_B = "msg-envelope-third-b";
const CLAUDE = "msg-envelope-claude";

const PROMPT = "What's the weather in Paris?";
const TOOL_ID = "call_msg_envelope_1";
const ARGUMENTS = '{"city":"Paris"}';
const TOOLS = [
  {
    name: "get_weather",
    description: "Weather for a city",
    input_schema: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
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
  id: "chatcmpl-msg-envelope",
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
    id: "chatcmpl-msg-envelope",
    object: "chat.completion.chunk",
    created: 0,
    model: "anthropic/claude-haiku-4.5",
    choices: [{ index: 0, delta, finish_reason: finish }],
  };
}

const usageFrame = {
  id: "chatcmpl-msg-envelope",
  object: "chat.completion.chunk",
  created: 0,
  model: "m",
  choices: [],
  usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 },
};

const sseOf = (frames: unknown[]) => frames.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n";

const OPENAI_STREAM = sseOf([
  chunk({ role: "assistant", reasoning: PLAN.slice(0, 10), reasoning_details: [REASONING_DETAILS[0]] }),
  // A field the upstream streams in parts, the first before the tool call
  // ends the thinking block, the rest with the last frame.
  chunk({
    reasoning: PLAN.slice(10),
    reasoning_details: [REASONING_DETAILS[1]],
    encrypted_content: QWEN_CIPHERTEXT.slice(0, 10),
  }),
  chunk({
    tool_calls: [{ index: 0, id: TOOL_ID, type: "function", function: { name: "get_weather", arguments: ARGUMENTS } }],
  }),
  // Message-level state the upstream sends only with its last frame.
  chunk({ encrypted_content: QWEN_CIPHERTEXT.slice(10), x_future_field: FUTURE_FIELD }, "tool_calls"),
  usageFrame,
]);

// ── Gemini (on Vertex AI): an answer part's signature, no readable reasoning ──
const GEMINI_ANSWER = "Let me look that up.";
const GEMINI_TEXT_SIGNATURE = "GEMINI_TEXT_PART_SIGNATURE";
const GEMINI_PARTS = [
  { text: GEMINI_ANSWER, thoughtSignature: GEMINI_TEXT_SIGNATURE },
  { functionCall: { name: "get_weather", args: { city: "Paris" } } },
];
const GEMINI_USAGE = { promptTokenCount: 10, candidatesTokenCount: 5, totalTokenCount: 15 };
const GEMINI_REPLY = {
  candidates: [{ content: { role: "model", parts: GEMINI_PARTS }, finishReason: "STOP" }],
  usageMetadata: GEMINI_USAGE,
};
const GEMINI_STREAM = [
  { candidates: [{ content: { role: "model", parts: [GEMINI_PARTS[0]] } }] },
  { candidates: [{ content: { role: "model", parts: [GEMINI_PARTS[1]] }, finishReason: "STOP" }], usageMetadata: GEMINI_USAGE },
]
  .map((c) => `data: ${JSON.stringify(c)}\r\n\r\n`)
  .join("");

// ── A third-party Anthropic-compatible endpoint ──
const THIRD_THINKING = "Paris weather needs the tool.";
const THIRD_SIGNATURE = "THIRD_PARTY_SIGNATURE_1";
const THIRD_REDACTED = "THIRD_PARTY_REDACTED_1";
const THIRD_REPLY = {
  id: "msg_third",
  type: "message",
  role: "assistant",
  model: "third-reasoner",
  content: [
    { type: "thinking", thinking: THIRD_THINKING, signature: THIRD_SIGNATURE },
    { type: "redacted_thinking", data: THIRD_REDACTED },
    { type: "tool_use", id: TOOL_ID, name: "get_weather", input: { city: "Paris" } },
  ],
  stop_reason: "tool_use",
  usage: { input_tokens: 40, output_tokens: 30 },
};

function anthropicSse(events: Array<Record<string, unknown>>): string {
  return events
    .map((e) => {
      // A payload may span several `data:` lines; the signature's does here.
      const data = JSON.stringify(e).replace('"delta":{"type":"signature_delta"', '"delta":\ndata: {"type":"signature_delta"');
      return `event: ${e.type}\ndata: ${data}\n\n`;
    })
    .join("");
}

const THIRD_STREAM = anthropicSse([
  {
    type: "message_start",
    message: { ...THIRD_REPLY, content: [], stop_reason: null, usage: { input_tokens: 40, output_tokens: 1 } },
  },
  { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "", signature: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: THIRD_THINKING } },
  { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: THIRD_SIGNATURE } },
  { type: "content_block_stop", index: 0 },
  { type: "content_block_start", index: 1, content_block: { type: "redacted_thinking", data: THIRD_REDACTED } },
  { type: "content_block_stop", index: 1 },
  { type: "content_block_start", index: 2, content_block: { type: "tool_use", id: TOOL_ID, name: "get_weather", input: {} } },
  { type: "content_block_delta", index: 2, delta: { type: "input_json_delta", partial_json: ARGUMENTS } },
  { type: "content_block_stop", index: 2 },
  { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 30 } },
  { type: "message_stop" },
]);

const PLAIN_ANTHROPIC_REPLY = {
  id: "msg_plain",
  type: "message",
  role: "assistant",
  model: "claude-haiku-4-5",
  content: [{ type: "text", text: "18°C" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 40, output_tokens: 3 },
};

interface Captured {
  path: string;
  raw: string;
  body: any;
}

/// The content blocks a streaming Messages client records, assembled the
/// way the Anthropic SDK does.
function assemble(text: string): any[] {
  const content: any[] = [];
  const partial: Record<number, string> = {};
  for (const frame of text.split("\n\n")) {
    const data = frame
      .split("\n")
      .filter((l) => l.startsWith("data: "))
      .map((l) => l.slice("data: ".length))
      .join("\n");
    if (!data) continue;
    const e = JSON.parse(data);
    if (e.type === "content_block_start") content[e.index] = { ...e.content_block };
    if (e.type === "content_block_delta") {
      const b = content[e.index];
      if (e.delta.type === "thinking_delta") b.thinking += e.delta.thinking;
      if (e.delta.type === "signature_delta") b.signature = e.delta.signature;
      if (e.delta.type === "text_delta") b.text += e.delta.text;
      if (e.delta.type === "input_json_delta") partial[e.index] = (partial[e.index] ?? "") + e.delta.partial_json;
    }
    if (e.type === "content_block_stop" && partial[e.index] !== undefined) {
      content[e.index].input = JSON.parse(partial[e.index]);
    }
  }
  return content;
}

describe("reasoning state rides a /v1/messages turn sealed", () => {
  let app: SpawnedApp | undefined;
  let keyless: SpawnedApp | undefined;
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
        const events = (body: string) => {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(body);
        };
        if (path.endsWith("/chat/completions")) {
          if (streamed) events(OPENAI_STREAM);
          else json(OPENAI_REPLY);
        } else if (path.includes(":streamGenerateContent")) {
          events(GEMINI_STREAM);
        } else if (path.endsWith(":generateContent")) {
          json(GEMINI_REPLY);
        } else if (path.endsWith("/v1/messages/count_tokens")) {
          json({ input_tokens: 42 });
        } else if (path.startsWith("/third-") && path.endsWith("/v1/messages")) {
          if (streamed) events(THIRD_STREAM);
          else json(THIRD_REPLY);
        } else if (path.endsWith("/v1/messages")) {
          json(PLAIN_ANTHROPIC_REPLY);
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
    for (const gateway of [app, keyless]) {
      const seed = new SeedClient(etcd, gateway.etcdPrefix);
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
      for (const [alias, project] of [
        [GEMINI_A, "proj-a"],
        [GEMINI_B, "proj-b"],
      ]) {
        const pk = await seed.createProviderKey({
          display_name: `${alias}-pk`,
          provider: "google",
          adapter: "vertex",
          api_key: JSON.stringify({ access_token: "ya29.envelope", project, region: "us-east5" }),
          api_base: base,
        });
        await seed.createModel({
          display_name: alias,
          provider: "google",
          model_name: "gemini-3-flash",
          provider_key_id: pk.id,
        });
      }
      for (const [alias, path] of [
        [THIRD_A, "third-a"],
        [THIRD_B, "third-b"],
      ]) {
        const routed = alias === THIRD_A;
        const pk = await seed.createProviderKey({
          display_name: `${alias}-pk`,
          provider: "byo",
          adapter: "anthropic",
          api_key: "sk-third",
          api_base: `${base}/${path}`,
        });
        await seed.createModel({
          display_name: alias,
          provider: "byo",
          model_name: "third-reasoner",
          provider_key_id: pk.id,
        });
        if (routed) {
          // The same endpoint reached through a configured passthrough route.
          await seed.createPassthroughRoute({
            name: "msg-envelope-third-route",
            path_prefix: "/third-route",
            target_url: `${base}/third-a-route/v1`,
            provider_key_id: pk.id,
          });
        }
      }
      const claude = await seed.createProviderKey({
        display_name: `${CLAUDE}-pk`,
        provider: "anthropic",
        api_key: "sk-ant-envelope",
        api_base: `${base}/claude`,
      });
      await seed.createModel({
        display_name: CLAUDE,
        provider: "anthropic",
        model_name: "claude-haiku-4-5",
        provider_key_id: claude.id,
      });
      await seed.createPassthroughRoute({
        name: "msg-envelope-claude-route",
        path_prefix: "/claude-route",
        target_url: `${base}/claude-route/v1`,
        provider_key_id: claude.id,
      });
      // Seeded last, so this key authenticating implies the whole seed set
      // has reached the gateway's snapshot.
      await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"], allowed_routes: ["*"] });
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
  });

  // No envelope ever reaches an upstream.
  afterEach(() => {
    for (const c of captured) expect(c.raw, c.path).not.toContain("aisix_enc_v1:");
  });

  async function post(path: string, body: Record<string, unknown>, gateway = app!): Promise<string> {
    const res = await fetch(`${gateway.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    return text;
  }

  /// The assistant content a client records for one turn.
  async function messages(body: Record<string, unknown>, gateway = app!): Promise<any[]> {
    const text = await post("/v1/messages", body, gateway);
    return body.stream ? assemble(text) : JSON.parse(text).content;
  }

  const turn1 = (model: string, stream: boolean) => ({
    model,
    stream,
    max_tokens: 1024,
    tools: TOOLS,
    messages: [{ role: "user", content: PROMPT }],
  });

  const turn2 = (model: string, content: any[]) => ({
    model,
    max_tokens: 1024,
    tools: TOOLS,
    messages: [
      { role: "user", content: PROMPT },
      { role: "assistant", content },
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: content.find((b) => b.type === "tool_use")?.id ?? TOOL_ID,
            content: "18°C, clear",
          },
        ],
      },
    ],
  });

  function lastBody(match: (path: string) => boolean): any {
    const hit = captured.filter((c) => match(c.path)).at(-1);
    expect(hit, `no matching upstream request: ${captured.map((c) => c.path).join(", ")}`).toBeDefined();
    return hit!.body;
  }

  const assistantOf = (body: any) => body.messages.find((m: any) => m.role === "assistant");

  describe("an OpenAI-compatible upstream's reasoning state", () => {
    for (const stream of [false, true]) {
      test(`signs the thinking block and goes back to the same key only${stream ? ", streamed" : ""}`, async (ctx) => {
        if (!etcdReachable || !app) return ctx.skip();
        const first = await messages(turn1(OR_A, stream));
        const thinking = first.find((b) => b.type === "thinking");
        expect(thinking.thinking).toBe(PLAN);
        expect(isEnvelope(thinking.signature), JSON.stringify(first)).toBe(true);
        expect(openEnvelope(thinking.signature)).toContain("OR_ENCRYPTED_2");
        expect(first.findIndex((b) => b.type === "thinking")).toBeLessThan(
          first.findIndex((b) => b.type === "tool_use"),
        );
        if (stream) {
          // State that arrived after the thinking block stopped is sealed
          // in a redacted block at the end of the turn.
          const redacted = first.filter((b) => b.type === "redacted_thinking");
          expect(redacted).toHaveLength(1);
          expect(openEnvelope(redacted[0].data)).toContain(QWEN_CIPHERTEXT.slice(10));
        }

        await messages(turn2(OR_A, first));
        const same = assistantOf(lastBody((p) => p.startsWith(`/${OR_A}/`)));
        expect(same.reasoning_details).toEqual(REASONING_DETAILS);
        expect(same.encrypted_content).toBe(QWEN_CIPHERTEXT);
        expect(same.x_future_field).toEqual(FUTURE_FIELD);
        expect(same.reasoning_content).toBe(PLAN);

        await messages(turn2(OR_B, first));
        const other = assistantOf(lastBody((p) => p.startsWith(`/${OR_B}/`)));
        expect(other).not.toHaveProperty("reasoning_details");
        expect(other).not.toHaveProperty("encrypted_content");
        expect(other).not.toHaveProperty("x_future_field");
        expect(other.reasoning_content).toBe(PLAN);
      });
    }

    test("is removed before a Claude target and unsigned for another compatible endpoint", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = await messages(turn1(OR_A, true));

      await messages(turn2(CLAUDE, first));
      const claude = assistantOf(lastBody((p) => p.startsWith("/claude/")));
      expect(claude.content.map((b: any) => b.type)).toEqual(["tool_use"]);

      await messages(turn2(THIRD_A, first));
      const third = assistantOf(lastBody((p) => p.startsWith("/third-a/")));
      expect(third.content.map((b: any) => b.type)).toEqual(["thinking", "tool_use"]);
      expect(third.content[0]).toEqual({ type: "thinking", thinking: PLAN, signature: "" });
    });
  });

  describe("a Gemini answer part's signature", () => {
    for (const stream of [false, true]) {
      test(`rides a redacted block and goes back to the same key only${stream ? ", streamed" : ""}`, async (ctx) => {
        if (!etcdReachable || !app) return ctx.skip();
        const first = await messages(turn1(GEMINI_A, stream));
        expect(first.some((b) => b.type === "thinking")).toBe(false);
        const redacted = first.filter((b) => b.type === "redacted_thinking");
        expect(redacted, JSON.stringify(first)).toHaveLength(1);
        const opened = openEnvelope(redacted[0].data);
        expect(opened).toContain(GEMINI_TEXT_SIGNATURE);
        expect(opened).not.toContain(GEMINI_ANSWER);

        await messages(turn2(GEMINI_A, first));
        const same = lastBody((p) => p.includes("/projects/proj-a/") && p.includes(":generateContent"));
        expect(same.contents.find((c: any) => c.role === "model").parts).toContainEqual({
          text: GEMINI_ANSWER,
          thoughtSignature: GEMINI_TEXT_SIGNATURE,
        });

        await messages(turn2(GEMINI_B, first));
        const other = lastBody((p) => p.includes("/projects/proj-b/") && p.includes(":generateContent"));
        expect(JSON.stringify(other)).not.toContain(GEMINI_TEXT_SIGNATURE);
        expect(other.contents.find((c: any) => c.role === "model").parts).toContainEqual({ text: GEMINI_ANSWER });

        await messages(turn2(CLAUDE, first));
        const claude = assistantOf(lastBody((p) => p.startsWith("/claude/")));
        expect(claude.content.some((b: any) => b.type === "redacted_thinking")).toBe(false);
      });
    }
  });

  describe("a third-party Anthropic-compatible endpoint's signatures", () => {
    for (const stream of [false, true]) {
      test(`are sealed and come back on its own key only${stream ? ", streamed" : ""}`, async (ctx) => {
        if (!etcdReachable || !app) return ctx.skip();
        const first = await messages(turn1(THIRD_A, stream));
        expect(JSON.stringify(first)).not.toContain(THIRD_SIGNATURE);
        expect(JSON.stringify(first)).not.toContain(THIRD_REDACTED);
        expect(first[0].thinking).toBe(THIRD_THINKING);
        expect(isEnvelope(first[0].signature)).toBe(true);
        expect(first[1].type).toBe("redacted_thinking");
        expect(isEnvelope(first[1].data)).toBe(true);

        await messages(turn2(THIRD_A, first));
        expect(assistantOf(lastBody((p) => p.startsWith("/third-a/"))).content.slice(0, 2)).toEqual([
          { type: "thinking", thinking: THIRD_THINKING, signature: THIRD_SIGNATURE },
          { type: "redacted_thinking", data: THIRD_REDACTED },
        ]);

        await messages(turn2(THIRD_B, first));
        expect(assistantOf(lastBody((p) => p.startsWith("/third-b/"))).content.map((b: any) => b.type)).toEqual([
          "thinking",
          "tool_use",
        ]);
        expect(assistantOf(lastBody((p) => p.startsWith("/third-b/"))).content[0]).toEqual({
          type: "thinking",
          thinking: THIRD_THINKING,
          signature: "",
        });

        await messages(turn2(CLAUDE, first));
        expect(assistantOf(lastBody((p) => p.startsWith("/claude/"))).content.map((b: any) => b.type)).toEqual([
          "tool_use",
        ]);

        // count_tokens counts the history `/v1/messages` would send.
        await post("/v1/messages/count_tokens", turn2(THIRD_A, first));
        expect(
          assistantOf(lastBody((p) => p.startsWith("/third-a/") && p.endsWith("/count_tokens"))).content[0],
        ).toEqual({ type: "thinking", thinking: THIRD_THINKING, signature: THIRD_SIGNATURE });
        await post("/v1/messages/count_tokens", turn2(CLAUDE, first));
        expect(
          assistantOf(lastBody((p) => p.startsWith("/claude/") && p.endsWith("/count_tokens"))).content.map(
            (b: any) => b.type,
          ),
        ).toEqual(["tool_use"]);

        // A configured passthrough route: its own key gets the originals
        // back, a Claude route none of it.
        await post("/third-route/v1/messages", turn2("third-reasoner", first));
        expect(assistantOf(lastBody((p) => p.startsWith("/third-a-route/"))).content.slice(0, 2)).toEqual([
          { type: "thinking", thinking: THIRD_THINKING, signature: THIRD_SIGNATURE },
          { type: "redacted_thinking", data: THIRD_REDACTED },
        ]);
        await post("/claude-route/v1/messages", turn2("claude-haiku-4-5", first));
        expect(
          assistantOf(lastBody((p) => p.startsWith("/claude-route/"))).content.map((b: any) => b.type),
        ).toEqual(["tool_use"]);

        // A translated target gets the readable text.
        await messages(turn2(OR_A, first));
        expect(assistantOf(lastBody((p) => p.startsWith(`/${OR_A}/`))).reasoning_content).toBe(THIRD_THINKING);
      });
    }
  });

  describe("without an id_signing_key", () => {
    for (const stream of [false, true]) {
      test(`answers as before${stream ? ", streamed" : ""}`, async (ctx) => {
        if (!etcdReachable || !keyless) return ctx.skip();
        const translated = await messages(turn1(OR_A, stream), keyless);
        expect(translated.find((b) => b.type === "thinking")).toEqual({
          type: "thinking",
          thinking: PLAN,
          signature: "",
        });
        expect(translated.some((b) => b.type === "redacted_thinking")).toBe(false);
        const gemini = await messages(turn1(GEMINI_A, stream), keyless);
        expect(gemini.some((b) => b.type === "redacted_thinking" || b.type === "thinking")).toBe(false);

        const third = await messages(turn1(THIRD_A, stream), keyless);
        expect(third.slice(0, 2)).toEqual([
          { type: "thinking", thinking: THIRD_THINKING, signature: THIRD_SIGNATURE },
          { type: "redacted_thinking", data: THIRD_REDACTED },
        ]);
      });
    }
  });

  // A third-party endpoint's signature and redacted thinking stream in
  // events of their own, which a Chat Completions caller is never shown.
  test("a chat stream has no frame for reasoning state alone", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const text = await post("/v1/chat/completions", {
      model: THIRD_A,
      stream: true,
      messages: [{ role: "user", content: PROMPT }],
    });
    const frames = text
      .split("\n")
      .filter((l) => l.startsWith("data: ") && l !== "data: [DONE]")
      .map((l) => JSON.parse(l.slice("data: ".length)));
    expect(frames.map((f) => f.choices?.[0]?.delta?.reasoning_content ?? "").join("")).toBe(THIRD_THINKING);
    expect(frames.some((f) => f.choices?.[0]?.delta?.tool_calls)).toBe(true);
    for (const f of frames) {
      for (const choice of f.choices ?? []) {
        const empty = Object.keys(choice.delta ?? {}).length === 0 && choice.finish_reason == null;
        expect(empty, JSON.stringify(f)).toBe(false);
      }
    }
  });
});
