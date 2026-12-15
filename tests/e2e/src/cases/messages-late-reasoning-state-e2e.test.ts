import { createDecipheriv, createHash, hkdfSync } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, beforeEach, describe, expect, test } from "vitest";
import {
  E2E_ID_SIGNING_KEY,
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a streamed `/v1/messages` turn translated from another protocol ends
// with its answer. Headless agent clients (Claude Code's `-p` / SDK mode)
// take the turn's last content block as the answer, so a `redacted_thinking`
// block written after the text reads as an empty result.
//
// - Reasoning state the upstream sends before the answer starts — in a
//   message field as well as in a reasoning item — is sealed into a block
//   ahead of the text, and the next turn hands it back to the same key.
// - A Gemini answer signature that arrives only after the answer started
//   (native Gemini's closing signed empty part; the OpenAI-compatible
//   endpoint's `extra_content` on its last frame) is not carried: the next
//   turn replays the answer text without it, which Gemini accepts. The same
//   holds for OpenRouter's `reasoning_details` entry in Gemini's format that
//   names no tool call; one naming a tool call is still carried.
// - Annotations (URL citations from a Chat Completions or a Responses
//   upstream) arrive after the answer started and are not carried either.

const ENVELOPE_PREFIX = "aisix_enc_v1:state_v1.";

function openEnvelope(envelope: string): string {
  const key = Buffer.from(
    hkdfSync("sha256", E2E_ID_SIGNING_KEY, "aisix/id-signing-key", "aisix/reasoning-state/aead-key/v1", 32),
  );
  const raw = Buffer.from(envelope.slice(ENVELOPE_PREFIX.length), "base64url");
  const decipher = createDecipheriv("chacha20-poly1305", key, raw.subarray(0, 12), { authTagLength: 16 });
  decipher.setAAD(Buffer.from(ENVELOPE_PREFIX), { plaintextLength: raw.length - 28 });
  decipher.setAuthTag(raw.subarray(raw.length - 16));
  return Buffer.concat([decipher.update(raw.subarray(12, raw.length - 16)), decipher.final()]).toString();
}

const CALLER = "sk-messages-late-reasoning-state";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const VERTEX = "late-state-vertex";
const COMPAT_LATE = "late-state-compat-late";
const COMPAT_EARLY = "late-state-compat-early";
const OPENROUTER = "late-state-openrouter";
const OR_GEMINI = "late-state-openrouter-gemini";
const OR_GEMINI_TOOL = "late-state-openrouter-gemini-tool";
const ANNOTATED = "late-state-annotated";
const RESPONSES = "late-state-responses";

const PROMPT = "Say hello.";
const ANSWER = ["Hello", ", world."];
const LATE_SIGNATURE = "GEMINI_LATE_ANSWER_SIGNATURE";
const EARLY_SIGNATURE = "GEMINI_EARLY_ANSWER_SIGNATURE";
const EARLY_CIPHERTEXT = "MESSAGE_FIELD_STATE_BEFORE_THE_ANSWER";
const OR_ANSWER_SIGNATURE = "OPENROUTER_GEMINI_ANSWER_SIGNATURE";
const OR_CALL_SIGNATURE = "OPENROUTER_GEMINI_CALL_SIGNATURE";
const CALL_ID = "call_late_state_1";
const CITATION = { url: "https://example.com/rust", title: "Rust", start_index: 0, end_index: 5 };
const geminiDetail = (data: string, id?: string | null) => ({
  type: "reasoning.encrypted",
  format: "google-gemini-v1",
  index: 0,
  ...(id === undefined ? {} : { id }),
  data,
});

const GEMINI_USAGE = { promptTokenCount: 4, candidatesTokenCount: 3, totalTokenCount: 7 };
const geminiFrame = (parts: unknown[], finish = false) => ({
  candidates: [{ content: { role: "model", parts }, ...(finish ? { finishReason: "STOP" } : {}) }],
  ...(finish ? { usageMetadata: GEMINI_USAGE } : {}),
});
// Native Gemini closes a text answer with an empty signed part.
const VERTEX_STREAM = [
  geminiFrame([{ text: ANSWER[0] }]),
  geminiFrame([{ text: ANSWER[1] }]),
  geminiFrame([{ text: "", thoughtSignature: LATE_SIGNATURE }], true),
]
  .map((c) => `data: ${JSON.stringify(c)}\r\n\r\n`)
  .join("");

function chunk(delta: Record<string, unknown>, finish: string | null = null) {
  return {
    id: "chatcmpl-late-state",
    object: "chat.completion.chunk",
    created: 0,
    model: "m",
    choices: [{ index: 0, delta, finish_reason: finish }],
  };
}
const usageFrame = { ...chunk({}), choices: [], usage: { prompt_tokens: 4, completion_tokens: 3, total_tokens: 7 } };
const sseOf = (frames: unknown[]) => frames.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n";
const googleSignature = (signature: string) => ({ google: { thought_signature: signature } });

const STREAMS: Record<string, string> = {
  // Google's OpenAI-compatible endpoint sends a text answer's signature
  // with its last frame.
  [COMPAT_LATE]: sseOf([
    chunk({ role: "assistant", content: ANSWER[0] }),
    chunk({ content: ANSWER[1] }),
    chunk({ extra_content: googleSignature(LATE_SIGNATURE) }, "stop"),
    usageFrame,
  ]),
  [COMPAT_EARLY]: sseOf([
    chunk({ role: "assistant", content: ANSWER[0], extra_content: googleSignature(EARLY_SIGNATURE) }),
    chunk({ content: ANSWER[1] }, "stop"),
    usageFrame,
  ]),
  // OpenRouter sends a Gemini answer's signature after the answer's text.
  [OR_GEMINI]: sseOf([
    chunk({ role: "assistant", content: ANSWER.join("") }),
    chunk({ content: "", reasoning_details: [geminiDetail(OR_ANSWER_SIGNATURE, null)] }),
    chunk({ reasoning_details: [geminiDetail(`${OR_ANSWER_SIGNATURE}_NO_ID`)] }, "stop"),
    usageFrame,
  ]),
  // A function call's signature names its call.
  [OR_GEMINI_TOOL]: sseOf([
    chunk({ role: "assistant", content: ANSWER[0] }),
    chunk({ content: "", reasoning_details: [geminiDetail(OR_CALL_SIGNATURE, CALL_ID)] }),
    chunk({
      tool_calls: [{ index: 0, id: CALL_ID, type: "function", function: { name: "get_weather", arguments: '{"city":"Paris"}' } }],
    }),
    chunk({}, "tool_calls"),
    usageFrame,
  ]),
  // A search model's citations come with the last frame.
  [ANNOTATED]: sseOf([
    chunk({ role: "assistant", content: ANSWER.join("") }),
    chunk({ annotations: [{ type: "url_citation", url_citation: CITATION }] }, "stop"),
    usageFrame,
  ]),
  // Message-level state ahead of the answer, with no readable reasoning.
  [OPENROUTER]: sseOf([
    chunk({ role: "assistant", encrypted_content: EARLY_CIPHERTEXT }),
    chunk({ content: ANSWER[0] }),
    chunk({ content: ANSWER[1] }, "stop"),
    usageFrame,
  ]),
};

const RESPONSES_USAGE = { input_tokens: 4, output_tokens: 3, total_tokens: 7 };
const RESPONSES_MESSAGE = {
  type: "message",
  id: "msg_late_state",
  role: "assistant",
  status: "completed",
  content: [{ type: "output_text", text: ANSWER.join(""), annotations: [{ type: "url_citation", ...CITATION }] }],
};
const RESPONSES_STREAM = [
  { type: "response.created", response: { id: "resp_late_state", object: "response", status: "in_progress", output: [] } },
  { type: "response.output_item.added", output_index: 0, item: { ...RESPONSES_MESSAGE, content: [] } },
  { type: "response.output_text.delta", output_index: 0, item_id: RESPONSES_MESSAGE.id, content_index: 0, delta: ANSWER[0] },
  { type: "response.output_text.delta", output_index: 0, item_id: RESPONSES_MESSAGE.id, content_index: 0, delta: ANSWER[1] },
  {
    type: "response.output_text.annotation.added",
    output_index: 0,
    item_id: RESPONSES_MESSAGE.id,
    content_index: 0,
    annotation_index: 0,
    annotation: { type: "url_citation", ...CITATION },
  },
  { type: "response.output_item.done", output_index: 0, item: RESPONSES_MESSAGE },
  {
    type: "response.completed",
    response: { id: "resp_late_state", object: "response", status: "completed", output: [RESPONSES_MESSAGE], usage: RESPONSES_USAGE },
  },
]
  .map((f) => `event: ${f.type}\ndata: ${JSON.stringify(f)}\n\n`)
  .join("");

/// The content blocks a streaming Messages client records, assembled the
/// way the Anthropic SDK does.
function assemble(text: string): any[] {
  const content: any[] = [];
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
    }
  }
  return content;
}

describe("a streamed /v1/messages turn ends with its answer", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  let captured: Array<{ path: string; body: any }> = [];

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
        const body = raw ? JSON.parse(raw) : undefined;
        captured.push({ path, body });
        const alias = path.split("/")[1];
        if (path.includes(":streamGenerateContent")) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(VERTEX_STREAM);
        } else if (path.endsWith("/responses") && alias === RESPONSES && body?.stream) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(RESPONSES_STREAM);
        } else if (path.endsWith("/chat/completions") && STREAMS[alias] && body?.stream) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(STREAMS[alias]);
        } else {
          res.writeHead(404, { "content-type": "application/json" });
          res.end(JSON.stringify({ message: `unexpected ${path}` }));
        }
      });
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const base = `http://127.0.0.1:${addr.port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const vertex = await seed.createProviderKey({
      display_name: `${VERTEX}-pk`,
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.late-state", project: "proj-late", region: "us-east5" }),
      api_base: base,
    });
    await seed.createModel({ display_name: VERTEX, provider: "google", model_name: "gemini-3-flash", provider_key_id: vertex.id });
    for (const [alias, provider] of [
      [COMPAT_LATE, "google"],
      [COMPAT_EARLY, "google"],
      [OPENROUTER, "openrouter"],
      [OR_GEMINI, "openrouter"],
      [OR_GEMINI_TOOL, "openrouter"],
      [ANNOTATED, "openai"],
    ]) {
      const pk = await seed.createProviderKey({
        display_name: `${alias}-pk`,
        provider,
        adapter: "openai",
        api_key: "sk-late-state",
        api_base: `${base}/${alias}/v1`,
      });
      await seed.createModel({ display_name: alias, provider, model_name: "m", provider_key_id: pk.id });
    }
    const responses = await seed.createProviderKey({
      display_name: `${RESPONSES}-pk`,
      provider: "byo",
      api_key: "sk-late-state",
      api_base: `${base}/${RESPONSES}/v1`,
      apis: { chat_completions: { enabled: false }, responses: {} },
    });
    await seed.createModel({ display_name: RESPONSES, provider: "byo", model_name: "m", provider_key_id: responses.id });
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

  const TOOLS = [
    { name: "get_weather", input_schema: { type: "object", properties: { city: { type: "string" } } } },
  ];

  async function turn(model: string, history: any[] = []): Promise<any[]> {
    const res = await fetch(`${app!.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({
        model,
        stream: true,
        max_tokens: 256,
        tools: TOOLS,
        messages: [{ role: "user", content: PROMPT }, ...history],
      }),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    return assemble(text);
  }

  const followUp = (content: any[]) => [
    { role: "assistant", content },
    { role: "user", content: "And again." },
  ];

  function answerIsLast(content: any[]) {
    expect(content.at(-1), JSON.stringify(content)).toEqual({ type: "text", text: ANSWER.join("") });
  }

  test("a native Gemini answer signature closing the turn is not carried", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const first = await turn(VERTEX);
    answerIsLast(first);
    expect(first.map((b) => b.type)).toEqual(["text"]);

    await turn(VERTEX, followUp(first));
    const replayed = captured.at(-1)!.body.contents.find((c: any) => c.role === "model");
    expect(replayed.parts).toEqual([{ text: ANSWER.join("") }]);
  });

  test("an OpenAI-compatible Gemini answer signature on the last frame is not carried", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const first = await turn(COMPAT_LATE);
    answerIsLast(first);
    expect(first.map((b) => b.type)).toEqual(["text"]);

    await turn(COMPAT_LATE, followUp(first));
    const replayed = captured.at(-1)!.body.messages.find((m: any) => m.role === "assistant");
    expect(replayed.content).toBe(ANSWER.join(""));
    expect(JSON.stringify(replayed)).not.toContain(LATE_SIGNATURE);
  });

  test("an OpenAI-compatible Gemini answer signature with the answer's first frame rides ahead of it", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const first = await turn(COMPAT_EARLY);
    answerIsLast(first);
    expect(first.map((b) => b.type)).toEqual(["redacted_thinking", "text"]);
    expect(openEnvelope(first[0].data)).toContain(EARLY_SIGNATURE);

    await turn(COMPAT_EARLY, followUp(first));
    const replayed = captured.at(-1)!.body.messages.find((m: any) => m.role === "assistant");
    expect(replayed.extra_content).toEqual(googleSignature(EARLY_SIGNATURE));
  });

  test("message-field state sent before the answer rides ahead of it", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const first = await turn(OPENROUTER);
    answerIsLast(first);
    expect(first.map((b) => b.type)).toEqual(["redacted_thinking", "text"]);
    expect(openEnvelope(first[0].data)).toContain(EARLY_CIPHERTEXT);

    await turn(OPENROUTER, followUp(first));
    const replayed = captured.at(-1)!.body.messages.find((m: any) => m.role === "assistant");
    expect(replayed.encrypted_content).toBe(EARLY_CIPHERTEXT);
  });

  test("an OpenRouter Gemini answer signature after the answer is not carried", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const first = await turn(OR_GEMINI);
    answerIsLast(first);
    expect(first.map((b) => b.type)).toEqual(["text"]);

    await turn(OR_GEMINI, followUp(first));
    const replayed = captured.at(-1)!.body.messages.find((m: any) => m.role === "assistant");
    expect(replayed.content).toBe(ANSWER.join(""));
    expect(JSON.stringify(replayed)).not.toContain(OR_ANSWER_SIGNATURE);
  });

  test("an OpenRouter Gemini function-call signature is still carried", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const first = await turn(OR_GEMINI_TOOL);
    const redacted = first.filter((b) => b.type === "redacted_thinking");
    expect(redacted, JSON.stringify(first)).toHaveLength(1);
    expect(openEnvelope(redacted[0].data)).toContain(OR_CALL_SIGNATURE);

    const call = first.find((b) => b.type === "tool_use");
    await turn(OR_GEMINI_TOOL, [
      { role: "assistant", content: first },
      { role: "user", content: [{ type: "tool_result", tool_use_id: call.id, content: "sunny" }] },
    ]);
    const replayed = captured.at(-1)!.body.messages.find((m: any) => m.role === "assistant");
    expect(replayed.reasoning_details).toContainEqual(
      expect.objectContaining({ data: OR_CALL_SIGNATURE, id: CALL_ID }),
    );
  });

  for (const model of [ANNOTATED, RESPONSES]) {
    test(`annotations arriving with the answer are not carried after it (${model})`, async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = await turn(model);
      answerIsLast(first);
      expect(first.map((b) => b.type)).toEqual(["text"]);
    });
  }
});
