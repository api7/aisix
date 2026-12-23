// A follow-up turn goes back to the provider key that issued the reasoning
// state it carries, on every chat-style ingress: `/v1/chat/completions`,
// `/v1/messages`, `/v1/responses` and Gemini `generateContent`.
//
// Two Gemini deployments on different provider keys sit behind one
// round-robin group. Gemini binds a thought signature to the backend that
// issued it: the mock below answers 400 to a replayed call whose signature
// another key issued, as Google does, and accepts Google's documented
// placeholder. A turn served by one member must keep reaching that member,
// with its real signature, however the group balances; when that member
// cannot serve, the turn goes to the other with the placeholder.
//
// Reasoning state an official Claude publisher issued goes back to any
// Claude target, so it does not hold a conversation on one member.
import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, PLACEHOLDER_THOUGHT_SIGNATURE, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp,
} from "../harness/index.js";

const CALLER = "sk-chat-ingress-context-affinity";
const PROMPT = "What is the weather in Paris?";
const ARGUMENTS = JSON.stringify({ city: "Paris" });
const WEATHER_PARAMS = { type: "object", properties: { city: { type: "string" } }, required: ["city"] };
const signatureOf = (member: string) => Buffer.from(`signature-of-${member}`).toString("base64");
const FOLLOW_UPS = 4;

type Received = { member: string; path: string; body: any };

describe("context affinity on every chat ingress", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  const received: Received[] = [];
  const down = new Set<string>();

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = createServer(async (req, res) => {
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(chunk);
      const raw = Buffer.concat(chunks).toString();
      const body = raw ? JSON.parse(raw) : {};
      const path = decodeURIComponent(req.url ?? "");
      const member = path.includes("/projects/")
        ? path.split("/projects/")[1].split("/")[0]
        : path.split("/")[1];
      received.push({ member, path, body });
      const json = (status: number, payload: unknown) => {
        res.writeHead(status, { "content-type": "application/json" });
        res.end(JSON.stringify(payload));
      };
      if (down.has(member)) {
        json(503, { error: { code: 503, message: "unavailable", status: "UNAVAILABLE" } });
        return;
      }
      if (path.endsWith("/v1/messages/count_tokens")) {
        json(200, { input_tokens: 7 });
        return;
      }
      if (path.endsWith(":rawPredict")) {
        const answered = body.messages.some((m: any) =>
          Array.isArray(m.content) && m.content.some((b: any) => b.type === "tool_result"));
        json(200, {
          id: "msg_affinity", type: "message", role: "assistant", model: "claude-haiku-4-5",
          content: answered
            ? [{ type: "text", text: "Sunny." }]
            : [
              { type: "thinking", thinking: "I call get_weather.", signature: `claude-signature-${member}` },
              { type: "tool_use", id: "toolu_affinity", name: "get_weather", input: { city: "Paris" } },
            ],
          stop_reason: answered ? "end_turn" : "tool_use",
          usage: { input_tokens: 10, output_tokens: 5 },
        });
        return;
      }
      if (member.startsWith("or-")) {
        // An OpenRouter-style reasoning model: its state rides `reasoning_details`.
        json(200, {
          id: "chatcmpl-affinity", object: "chat.completion", created: 1, model: "openai/gpt-5",
          choices: [{ index: 0, finish_reason: "stop", message: { role: "assistant", content: "Sunny.",
            reasoning_details: [{ type: "reasoning.encrypted", data: `state-of-${member}`, index: 0 }] } }],
          usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
        });
        return;
      }
      // Google's OpenAI-compatible endpoint.
      const own = signatureOf(member);
      for (const m of body.messages ?? []) {
        for (const call of m.tool_calls ?? []) {
          const sig = call.extra_content?.google?.thought_signature;
          if (sig !== undefined && sig !== own && sig !== PLACEHOLDER_THOUGHT_SIGNATURE) {
            json(400, { error: { code: 400, message: "Corrupted thought signature.", status: "INVALID_ARGUMENT" } });
            return;
          }
        }
      }
      const answered = (body.messages ?? []).some((m: any) => m.role === "tool");
      const message = answered
        ? { role: "assistant", content: "Sunny." }
        : {
          role: "assistant", content: null,
          tool_calls: [{ id: `call_${member}`, type: "function",
            function: { name: "get_weather", arguments: ARGUMENTS },
            extra_content: { google: { thought_signature: own } } }],
        };
      json(200, {
        id: "chatcmpl-affinity", object: "chat.completion", created: 1, model: "gemini-3-flash",
        choices: [{ index: 0, message, finish_reason: answered ? "stop" : "tool_calls" }],
        usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((r) => upstream!.listen(0, "127.0.0.1", r));
    const base = `http://127.0.0.1:${(upstream.address() as AddressInfo).port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const gemini = async (member: string) => {
      const pk = await seed.createProviderKey({
        display_name: `${member}-pk`, provider: "google", adapter: "openai",
        api_key: "sk-affinity", api_base: `${base}/${member}`,
      });
      await seed.createModel({ display_name: member, provider: "google", model_name: "gemini-3-flash",
        provider_key_id: pk.id, cooldown: { enabled: true, default_seconds: 300 } });
    };
    for (const member of ["gem-a", "gem-b"]) await gemini(member);
    // One pair per ingress: a member put in cooldown stays there.
    for (let i = 0; i < Object.keys(INGRESSES).length; i++) {
      for (const member of [`cool${i}-a`, `cool${i}-b`]) await gemini(member);
    }
    for (const member of ["or-a", "or-b"]) {
      const pk = await seed.createProviderKey({
        display_name: `${member}-pk`, provider: "openrouter", adapter: "openai",
        api_key: "sk-affinity", api_base: `${base}/${member}`,
      });
      await seed.createModel({ display_name: member, provider: "openrouter", model_name: "openai/gpt-5",
        provider_key_id: pk.id });
    }
    const anthropic = await seed.createProviderKey({
      display_name: "anth-a-pk", provider: "anthropic", adapter: "anthropic",
      api_key: "sk-ant-affinity", api_base: `${base}/anth-a`,
    });
    await seed.createModel({ display_name: "anth-a", provider: "anthropic", model_name: "claude-haiku-4-5",
      provider_key_id: anthropic.id });
    for (const member of ["claude-a", "claude-b"]) {
      const pk = await seed.createProviderKey({
        display_name: `${member}-pk`, provider: "google", adapter: "vertex", api_base: base,
        api_key: JSON.stringify({ access_token: "ya29.affinity", project: member, region: "us-east5" }),
      });
      await seed.createModel({ display_name: member, provider: "google", model_name: "claude-haiku-4-5",
        provider_key_id: pk.id });
    }
    const group = (name: string, members: string[]) => seed.createModel({
      display_name: name, routing: { strategy: "round_robin", targets: members.map((model) => ({ model })) },
    });
    await group("gem-group", ["gem-a", "gem-b"]);
    for (let i = 0; i < Object.keys(INGRESSES).length; i++) {
      await group(`cool${i}-group`, [`cool${i}-a`, `cool${i}-b`]);
    }
    await group("claude-group", ["claude-a", "claude-b"]);
    await group("or-group", ["or-a", "or-b"]);
    await group("mixed-group", ["gem-a", "claude-a"]);
    // One attempt only: a member that cannot count must not take it.
    await seed.createModel({ display_name: "count-group",
      routing: { strategy: "failover", max_fallbacks: 0, targets: [{ model: "anth-a" }, { model: "gem-a" }] } });
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.text();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    if (upstream) await new Promise<void>((r) => upstream!.close(() => r()));
  });

  async function post(path: string, body: unknown): Promise<any> {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`, "x-api-key": CALLER, "x-goog-api-key": CALLER,
        "anthropic-version": "2023-06-01", "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    return JSON.parse(text);
  }

  /** One ingress: how its first turn is asked, and how its follow-up replays that turn. */
  interface Ingress {
    path: (model: string) => string;
    first: (model: string) => unknown;
    followUp: (model: string, firstReply: any) => unknown;
  }

  const INGRESSES: Record<string, Ingress> = {
    "/v1/chat/completions": {
      path: () => "/v1/chat/completions",
      first: (model) => ({ model, tools: [{ type: "function", function: { name: "get_weather", parameters: WEATHER_PARAMS } }],
        messages: [{ role: "user", content: PROMPT }] }),
      followUp: (model, reply) => {
        const message = reply.choices[0].message;
        return { model, tools: [{ type: "function", function: { name: "get_weather", parameters: WEATHER_PARAMS } }],
          messages: [{ role: "user", content: PROMPT }, message,
            { role: "tool", tool_call_id: message.tool_calls[0].id, content: "sunny" }] };
      },
    },
    "/v1/messages": {
      path: () => "/v1/messages",
      first: (model) => ({ model, max_tokens: 256, tools: [{ name: "get_weather", input_schema: WEATHER_PARAMS }],
        messages: [{ role: "user", content: PROMPT }] }),
      followUp: (model, reply) => {
        const call = reply.content.find((b: any) => b.type === "tool_use");
        return { model, max_tokens: 256, tools: [{ name: "get_weather", input_schema: WEATHER_PARAMS }],
          messages: [{ role: "user", content: PROMPT }, { role: "assistant", content: reply.content },
            { role: "user", content: [{ type: "tool_result", tool_use_id: call.id, content: "sunny" }] }] };
      },
    },
    "/v1/responses": {
      path: () => "/v1/responses",
      first: (model) => ({ model, tools: [{ type: "function", name: "get_weather", parameters: WEATHER_PARAMS }],
        input: [{ role: "user", content: PROMPT }] }),
      followUp: (model, reply) => {
        const call = reply.output.find((i: any) => i.type === "function_call");
        return { model, tools: [{ type: "function", name: "get_weather", parameters: WEATHER_PARAMS }],
          input: [{ role: "user", content: PROMPT }, ...reply.output,
            { type: "function_call_output", call_id: call.call_id, output: '{"weather":"sunny"}' }] };
      },
    },
    "generateContent": {
      path: (model) => `/v1beta/models/${model}:generateContent`,
      first: () => ({ contents: [{ role: "user", parts: [{ text: PROMPT }] }],
        tools: [{ functionDeclarations: [{ name: "get_weather", parameters: WEATHER_PARAMS }] }] }),
      followUp: (_model, reply) => ({
        contents: [{ role: "user", parts: [{ text: PROMPT }] }, reply.candidates[0].content,
          { role: "user", parts: [{ functionResponse: { name: "get_weather", response: { weather: "sunny" } } }] }],
        tools: [{ functionDeclarations: [{ name: "get_weather", parameters: WEATHER_PARAMS }] }],
      }),
    },
  };

  /** The signature of the call the upstream received a follow-up with. */
  const replayedSignature = (r: Received) =>
    r.body.messages.find((m: any) => m.tool_calls).tool_calls[0].extra_content?.google?.thought_signature;

  for (const [index, [name, ingress]] of Object.entries(INGRESSES).entries()) {
    test(`${name}: every follow-up goes back to the member that served the turn, with its own signature`, async (ctx) => {
      if (!app) return ctx.skip();
      const before = received.length;
      const first = await post(ingress.path("gem-group"), ingress.first("gem-group"));
      const origin = received.at(-1)!.member;
      expect(received.length).toBe(before + 1);
      for (let i = 0; i < FOLLOW_UPS; i++) {
        const sent = received.length;
        await post(ingress.path("gem-group"), ingress.followUp("gem-group", first));
        const attempts = received.slice(sent);
        expect(attempts.map((r) => r.member), `follow-up ${i}`).toEqual([origin]);
        expect(replayedSignature(attempts[0])).toBe(signatureOf(origin));
      }
    });

    test(`${name}: a member that cannot serve hands the turn to the other with the placeholder`, async (ctx) => {
      if (!app) return ctx.skip();
      const model = `cool${index}-group`;
      const first = await post(ingress.path(model), ingress.first(model));
      const origin = received.at(-1)!.member;
      const other = origin === `cool${index}-a` ? `cool${index}-b` : `cool${index}-a`;
      down.add(origin);
      try {
        // The origin fails: the same request fails over.
        let sent = received.length;
        await post(ingress.path(model), ingress.followUp(model, first));
        let attempts = received.slice(sent);
        expect(attempts.map((r) => r.member)).toEqual([origin, other]);
        expect(replayedSignature(attempts[1])).toBe(PLACEHOLDER_THOUGHT_SIGNATURE);
        down.delete(origin);
        // Cooling down now: not tried at all.
        sent = received.length;
        await post(ingress.path(model), ingress.followUp(model, first));
        attempts = received.slice(sent);
        expect(attempts.map((r) => r.member)).toEqual([other]);
        expect(replayedSignature(attempts[0])).toBe(PLACEHOLDER_THOUGHT_SIGNATURE);
      } finally {
        down.delete(origin);
      }
    });
  }

  // Where the ingress has no place for the state, it rides an envelope.
  const CARRIED: Record<string, { first: unknown; followUp: (reply: any) => unknown; envelope: (reply: any) => string }> = {
    "/v1/messages": {
      first: { model: "or-group", max_tokens: 256, messages: [{ role: "user", content: PROMPT }] },
      followUp: (reply) => ({ model: "or-group", max_tokens: 256, messages: [{ role: "user", content: PROMPT },
        { role: "assistant", content: reply.content }, { role: "user", content: "And tomorrow?" }] }),
      envelope: (reply) => {
        const block = reply.content.find((b: any) => b.type === "redacted_thinking" || b.type === "thinking");
        return block?.data ?? block?.signature;
      },
    },
    "/v1/responses": {
      first: { model: "or-group", input: [{ role: "user", content: PROMPT }] },
      followUp: (reply) => ({ model: "or-group", input: [{ role: "user", content: PROMPT }, ...reply.output,
        { role: "user", content: "And tomorrow?" }] }),
      envelope: (reply) => reply.output.find((i: any) => i.type === "reasoning")?.encrypted_content,
    },
  };

  for (const [path, carried] of Object.entries(CARRIED)) {
    test(`${path}: state carried in an envelope keeps the conversation on the key that issued it`, async (ctx) => {
      if (!app) return ctx.skip();
      const first = await post(path, carried.first);
      expect(carried.envelope(first)).toMatch(/^aisix_enc_v1:state_v2\./);
      const origin = received.at(-1)!.member;
      for (let i = 0; i < FOLLOW_UPS; i++) {
        const sent = received.length;
        await post(path, carried.followUp(first));
        const attempts = received.slice(sent);
        expect(attempts.map((r) => r.member), `follow-up ${i}`).toEqual([origin]);
        const assistant = attempts[0].body.messages.find((m: any) => m.role === "assistant");
        expect(assistant.reasoning_details).toEqual([{ type: "reasoning.encrypted", data: `state-of-${origin}`, index: 0 }]);
      }
    });
  }

  test("a newer Claude turn leaves a follow-up unpinned instead of returning it to an older Gemini turn's key", async (ctx) => {
    if (!app) return ctx.skip();
    const messages = INGRESSES["/v1/messages"];
    // Turn 1 on Gemini, turn 2 on Claude, then the conversation continues on a group of both.
    const gemini = await post("/v1/messages", messages.first("gem-a"));
    const geminiCall = gemini.content.find((b: any) => b.type === "tool_use");
    const history = [
      { role: "user", content: PROMPT },
      { role: "assistant", content: gemini.content },
      { role: "user", content: [{ type: "tool_result", tool_use_id: geminiCall.id, content: "sunny" }] },
    ];
    const claudeTurn = await post("/v1/messages", { model: "claude-a", max_tokens: 256,
      tools: [{ name: "get_weather", input_schema: WEATHER_PARAMS }], messages: [{ role: "user", content: PROMPT }] });
    expect(claudeTurn.content.find((b: any) => b.type === "thinking")?.signature).toBe("claude-signature-claude-a");
    const claudeCall = claudeTurn.content.find((b: any) => b.type === "tool_use");
    const followUp = { model: "mixed-group", max_tokens: 256,
      tools: [{ name: "get_weather", input_schema: WEATHER_PARAMS }],
      messages: [...history, { role: "assistant", content: claudeTurn.content },
        { role: "user", content: [{ type: "tool_result", tool_use_id: claudeCall.id, content: "sunny" }] }] };
    const sent = received.length;
    for (let i = 0; i < FOLLOW_UPS; i++) await post("/v1/messages", followUp);
    expect(new Set(received.slice(sent).map((r) => r.member))).toEqual(new Set(["gem-a", "claude-a"]));
  });

  test("count_tokens counts for the member whose key issued the history's state", async (ctx) => {
    if (!app) return ctx.skip();
    const messages = INGRESSES["/v1/messages"];
    const gemini = await post("/v1/messages", messages.first("gem-a"));
    const body = messages.followUp("count-group", gemini) as Record<string, unknown>;
    delete body.max_tokens;
    const sent = received.length;
    // The group's first member would answer 7. `gem-a` issued the state, so
    // it serves the turn, and the gateway counts for it.
    const counted = await post("/v1/messages/count_tokens", body);
    expect(counted.input_tokens).toBeGreaterThan(7);
    expect(received.slice(sent)).toEqual([]);
  });

  test("reasoning a Claude publisher issued does not hold the conversation on one member", async (ctx) => {
    if (!app) return ctx.skip();
    const first = await post("/v1/responses", INGRESSES["/v1/responses"].first("claude-group"));
    const reasoning = first.output.find((i: any) => i.type === "reasoning");
    expect(reasoning?.encrypted_content).toMatch(/^aisix_enc_v1:state_v2\./);
    const sent = received.length;
    for (let i = 0; i < FOLLOW_UPS; i++) {
      await post("/v1/responses", INGRESSES["/v1/responses"].followUp("claude-group", first));
    }
    const members = new Set(received.slice(sent).map((r) => r.member));
    expect(members).toEqual(new Set(["claude-a", "claude-b"]));
    // Each member still got the Claude signature back.
    for (const r of received.slice(sent)) {
      const thinking = r.body.messages.find((m: any) => m.role === "assistant").content
        .find((b: any) => b.type === "thinking");
      expect(thinking?.signature).toMatch(/^claude-signature-claude-/);
    }
  });
});
