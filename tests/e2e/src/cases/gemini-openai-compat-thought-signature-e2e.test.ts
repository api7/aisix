import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: Gemini thought signatures survive a tool loop through Google AI
// Studio's OpenAI-compatible `/chat/completions` (`provider: "google"`).
//
// Gemini 3 returns each tool call with
// `extra_content.google.thought_signature` and rejects the next turn when
// the replayed call comes back without it. Clients of `/v1/responses`,
// `/v1/messages`, and many `/v1/chat/completions` clients replay a call from
// its id, name and arguments alone, so the signature must survive that
// round trip and reach the upstream in `extra_content` again. A history
// whose call never had a signature gets Google's documented placeholder.
// Any other OpenAI-compatible target sees the plain id and no
// `extra_content`.

const CALLER_PLAINTEXT = "sk-gemini-compat-thought-signature";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
// Standard base64 with the characters an id cannot carry as they are.
const SIGNATURE = "EqQBCqEB+/xyZ9==";
// Base64 of `skip_thought_signature_validator`, Google's documented value
// for a function call replayed without a signature of its own.
const PLACEHOLDER = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I=";
const UPSTREAM_CALL_ID = "call_13298561420097269030";
const GOOGLE = "sig-gemini";
// Another Google key: Gemini refuses a signature a different backend issued.
const GOOGLE_OTHER_KEY = "sig-gemini-other-key";
const OTHER = "sig-deepseek";
const PROMPT = "What is the weather in Paris?";
const WEATHER_PARAMS = {
  type: "object",
  properties: { city: { type: "string" } },
  required: ["city"],
};
const ARGUMENTS = JSON.stringify({ city: "Paris" });

const SIGNED_CALL = {
  extra_content: { google: { thought_signature: SIGNATURE } },
  function: { arguments: ARGUMENTS, name: "get_weather" },
  id: UPSTREAM_CALL_ID,
  type: "function",
};

function reply(message: Record<string, unknown>, finish: string) {
  return {
    id: "m8cba4PTGqnQ2OMPko7jgAo",
    object: "chat.completion",
    created: 1796982683,
    model: "gemini-3.5-flash-lite",
    choices: [{ index: 0, message: { role: "assistant", ...message }, finish_reason: finish }],
    usage: { prompt_tokens: 30, completion_tokens: 20, total_tokens: 50 },
  };
}

// The stream shape captured from Google: the whole call, signature included,
// in one chunk without `index`, closed by `stop`.
function stream(delta: Record<string, unknown>): string {
  const chunk = (d: Record<string, unknown>, finish?: string) =>
    JSON.stringify({
      choices: [
        { delta: { role: "assistant", ...d }, ...(finish ? { finish_reason: finish } : {}), index: 0 },
      ],
      created: 1796982683,
      id: "m8cba4PTGqnQ2OMPko7jgAo",
      model: "gemini-3.5-flash-lite",
      object: "chat.completion.chunk",
    });
  return [chunk(delta), chunk({}, "stop"), "[DONE]"].map((e) => `data: ${e}\n\n`).join("");
}

describe("Gemini thought signatures through Google's OpenAI-compatible endpoint", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  const received: any[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Answers a turn that carries a tool result with text, any other turn
    // with the signed tool call.
    upstream = createServer((req, res) => {
      let raw = "";
      req.on("data", (c) => (raw += c));
      req.on("end", () => {
        const body = JSON.parse(raw || "{}");
        received.push(body);
        const answered = (body.messages ?? []).some((m: any) => m.role === "tool");
        if (body.stream) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(stream(answered ? { content: "Sunny." } : { tool_calls: [SIGNED_CALL] }));
        } else {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify(
              answered
                ? reply({ content: "Sunny." }, "stop")
                : reply({ content: null, tool_calls: [SIGNED_CALL] }, "stop"),
            ),
          );
        }
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [provider, alias, name] of [
      ["google", GOOGLE, "gemini-3.5-flash-lite"],
      ["google", GOOGLE_OTHER_KEY, "gemini-3.5-flash-lite"],
      ["deepseek", OTHER, "deepseek-chat"],
    ]) {
      const pk = await seed.createProviderKey({
        display_name: `${alias}-pk`,
        provider,
        adapter: "openai",
        api_key: "sk-thought-signature-mock",
        api_base: `http://127.0.0.1:${addr.port}`,
      });
      await seed.createModel({ display_name: alias, provider, model_name: name, provider_key_id: pk.id });
    }
    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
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
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  async function post(path: string, body: unknown): Promise<string> {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "x-api-key": CALLER_PLAINTEXT,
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

  // The tool calls of the assistant turn the upstream last received.
  function replayedCalls(): any[] {
    const assistant = received.at(-1).messages.filter((m: any) => m.role === "assistant");
    return assistant.at(-1).tool_calls;
  }

  function expectSigned(calls: any[]) {
    expect(calls).toHaveLength(1);
    expect(calls[0].id).toBe(UPSTREAM_CALL_ID);
    expect(calls[0].extra_content).toEqual({ google: { thought_signature: SIGNATURE } });
  }

  function expectPlaceholder(calls: any[], id: string) {
    expect(calls[0].id).toBe(id);
    expect(calls[0].extra_content).toEqual({ google: { thought_signature: PLACEHOLDER } });
  }

  function expectPlain(calls: any[]) {
    expect(calls[0].id).toBe(UPSTREAM_CALL_ID);
    expect(calls[0]).not.toHaveProperty("extra_content");
  }

  describe("/v1/responses", () => {
    const tools = [{ type: "function", name: "get_weather", parameters: WEATHER_PARAMS }];
    const turn2 = (model: string, callId: string) => ({
      model,
      tools,
      input: [
        { role: "user", content: PROMPT },
        { type: "function_call", call_id: callId, name: "get_weather", arguments: ARGUMENTS },
        { type: "function_call_output", call_id: callId, output: '{"weather":"sunny"}' },
      ],
    });
    const callIdOf = (output: any[]) => output.find((i) => i.type === "function_call").call_id;

    test("the replayed function_call carries the signature to the upstream", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const turn1 = JSON.parse(
        await post("/v1/responses", { model: GOOGLE, tools, tool_choice: "required", input: PROMPT }),
      );
      const done = JSON.parse(await post("/v1/responses", turn2(GOOGLE, callIdOf(turn1.output))));
      expect(done.status).toBe("completed");
      expectSigned(replayedCalls());
      expect(received.at(-1).messages.find((m: any) => m.role === "tool").tool_call_id).toBe(
        UPSTREAM_CALL_ID,
      );
    });

    test("streamed: the replayed function_call carries the signature to the upstream", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const events = sseData(
        await post("/v1/responses", { model: GOOGLE, tools, input: PROMPT, stream: true }),
      );
      const added = events.find(
        (e) => e.type === "response.output_item.added" && e.item.type === "function_call",
      );
      const completed = events.find((e) => e.type === "response.completed");
      const callId = callIdOf(completed.response.output);
      expect(added.item.call_id).toBe(callId);
      sseData(await post("/v1/responses", { ...turn2(GOOGLE, callId), stream: true }));
      expectSigned(replayedCalls());
    });

    test("a call without a signature gets the placeholder", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      await post("/v1/responses", turn2(GOOGLE, "call_from_another_model"));
      expectPlaceholder(replayedCalls(), "call_from_another_model");
    });

    test("a signature issued through another Google key is replaced by the placeholder", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const turn1 = JSON.parse(
        await post("/v1/responses", { model: GOOGLE, tools, tool_choice: "required", input: PROMPT }),
      );
      const callId = callIdOf(turn1.output);
      await post("/v1/responses", turn2(GOOGLE_OTHER_KEY, callId));
      expectPlaceholder(replayedCalls(), UPSTREAM_CALL_ID);
      // The key that issued it still gets it back.
      await post("/v1/responses", turn2(GOOGLE, callId));
      expectSigned(replayedCalls());
    });

    test("another OpenAI-compatible target gets the plain id", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const turn1 = JSON.parse(await post("/v1/responses", { model: OTHER, tools, input: PROMPT }));
      await post("/v1/responses", turn2(OTHER, callIdOf(turn1.output)));
      expectPlain(replayedCalls());
    });
  });

  describe("/v1/messages", () => {
    const tools = [{ name: "get_weather", input_schema: WEATHER_PARAMS }];
    const turn2 = (model: string, id: string) => ({
      model,
      max_tokens: 256,
      tools,
      messages: [
        { role: "user", content: PROMPT },
        { role: "assistant", content: [{ type: "tool_use", id, name: "get_weather", input: { city: "Paris" } }] },
        { role: "user", content: [{ type: "tool_result", tool_use_id: id, content: "sunny" }] },
      ],
    });
    const turn1 = (model: string, stream = false) => ({
      model,
      max_tokens: 256,
      tools,
      messages: [{ role: "user", content: PROMPT }],
      ...(stream ? { stream } : {}),
    });
    const toolUseId = (content: any[]) => content.find((b) => b.type === "tool_use").id;

    test("the replayed tool_use carries the signature to the upstream", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = JSON.parse(await post("/v1/messages", turn1(GOOGLE)));
      await post("/v1/messages", turn2(GOOGLE, toolUseId(first.content)));
      expectSigned(replayedCalls());
    });

    test("streamed: the replayed tool_use carries the signature to the upstream", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const events = sseData(await post("/v1/messages", turn1(GOOGLE, true)));
      const start = events.find(
        (e) => e.type === "content_block_start" && e.content_block?.type === "tool_use",
      );
      await post("/v1/messages", turn2(GOOGLE, start.content_block.id));
      expectSigned(replayedCalls());
    });

    test("a call without a signature gets the placeholder", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      await post("/v1/messages", turn2(GOOGLE, "toolu_from_another_model"));
      expectPlaceholder(replayedCalls(), "toolu_from_another_model");
    });

    test("another OpenAI-compatible target gets the plain id", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = JSON.parse(await post("/v1/messages", turn1(OTHER)));
      await post("/v1/messages", turn2(OTHER, toolUseId(first.content)));
      expectPlain(replayedCalls());
    });
  });

  describe("/v1/chat/completions", () => {
    const tools = [{ type: "function", function: { name: "get_weather", parameters: WEATHER_PARAMS } }];
    // A client that rebuilds the call from id, name and arguments only.
    const turn2 = (model: string, id: string) => ({
      model,
      tools,
      messages: [
        { role: "user", content: PROMPT },
        {
          role: "assistant",
          content: null,
          tool_calls: [{ id, type: "function", function: { name: "get_weather", arguments: ARGUMENTS } }],
        },
        { role: "tool", tool_call_id: id, content: "sunny" },
      ],
    });

    test("a call rebuilt from id, name and arguments carries the signature", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = JSON.parse(
        await post("/v1/chat/completions", { model: GOOGLE, tools, messages: [{ role: "user", content: PROMPT }] }),
      );
      const call = first.choices[0].message.tool_calls[0];
      expect(call.extra_content).toEqual({ google: { thought_signature: SIGNATURE } });
      await post("/v1/chat/completions", turn2(GOOGLE, call.id));
      expectSigned(replayedCalls());
      expect(received.at(-1).messages.find((m: any) => m.role === "tool").tool_call_id).toBe(
        UPSTREAM_CALL_ID,
      );
    });

    test("streamed: the call keeps extra_content and its id carries the signature", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const chunks = sseData(
        await post("/v1/chat/completions", {
          model: GOOGLE,
          tools,
          stream: true,
          messages: [{ role: "user", content: PROMPT }],
        }),
      );
      const calls = chunks.flatMap((c) => c.choices?.[0]?.delta?.tool_calls ?? []);
      expect(calls).toHaveLength(1);
      expect(calls[0].extra_content).toEqual({ google: { thought_signature: SIGNATURE } });
      await post("/v1/chat/completions", turn2(GOOGLE, calls[0].id));
      expectSigned(replayedCalls());
    });

    test("a call without a signature gets the placeholder", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      await post("/v1/chat/completions", turn2(GOOGLE, "call_from_another_model"));
      expectPlaceholder(replayedCalls(), "call_from_another_model");
    });

    test("a message replayed whole goes to another Google key with the placeholder", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = JSON.parse(
        await post("/v1/chat/completions", { model: GOOGLE, tools, messages: [{ role: "user", content: PROMPT }] }),
      );
      const message = first.choices[0].message;
      expect(message.tool_calls[0].extra_content).toEqual({ google: { thought_signature: SIGNATURE } });
      // The whole assistant message, `extra_content` included, as Google
      // tells OpenAI SDK clients to send it back.
      const replay = (model: string) => ({
        model,
        tools,
        messages: [
          { role: "user", content: PROMPT },
          message,
          { role: "tool", tool_call_id: message.tool_calls[0].id, content: "sunny" },
        ],
      });
      await post("/v1/chat/completions", replay(GOOGLE_OTHER_KEY));
      expectPlaceholder(replayedCalls(), UPSTREAM_CALL_ID);
      await post("/v1/chat/completions", replay(GOOGLE));
      expectSigned(replayedCalls());
    });

    test("another OpenAI-compatible target gets the plain id", async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const first = JSON.parse(
        await post("/v1/chat/completions", { model: OTHER, tools, messages: [{ role: "user", content: PROMPT }] }),
      );
      await post("/v1/chat/completions", turn2(OTHER, first.choices[0].message.tool_calls[0].id));
      expectPlain(replayedCalls());
    });
  });
});
