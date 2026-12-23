import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `proxy.expose_debug_headers` sends the same debug response headers on
// every chat-family route, not only on /v1/chat/completions. A caller of a
// model group reaching it through the Anthropic Messages API (and its token
// counter) or the Responses API gets `x-aisix-call-id`, and
// `x-aisix-served-by` naming the target that answered, exactly as a chat
// completions caller does — streamed or not. With the setting off (the
// default) none of them is sent, on any of these routes.

const CALLER_PLAINTEXT = "sk-debug-headers-family-e2e";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const DEBUG_HEADERS = ["x-aisix-call-id", "x-aisix-served-by", "x-aisix-route"];

const CLAUDE = "claude-3-5-haiku-20241022";

const MESSAGE = {
  id: "msg_dh",
  type: "message",
  role: "assistant",
  model: CLAUDE,
  content: [{ type: "text", text: "hi" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 3, output_tokens: 1 },
};

const MESSAGE_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: { ...MESSAGE, content: [], stop_reason: null },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "hi" } }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 1 } }),
  JSON.stringify({ type: "message_stop" }),
];

const RESPONSE = {
  id: "resp_dh",
  object: "response",
  status: "completed",
  model: "gpt-4o-mini",
  output: [
    {
      type: "message",
      id: "msg_dh",
      role: "assistant",
      status: "completed",
      content: [{ type: "output_text", text: "hi", annotations: [] }],
    },
  ],
  usage: { input_tokens: 3, output_tokens: 1, total_tokens: 4 },
};

const RESPONSE_EVENTS = [
  JSON.stringify({ type: "response.created", response: { ...RESPONSE, status: "in_progress", output: [] } }),
  JSON.stringify({ type: "response.output_text.delta", delta: "hi" }),
  JSON.stringify({ type: "response.completed", response: RESPONSE }),
  "[DONE]",
];

interface Case {
  label: string;
  path: string;
  model: string;
  body: Record<string, unknown>;
}

const MESSAGES_BODY = { max_tokens: 16, messages: [{ role: "user", content: "hello" }] };

// Each direct model sits behind its own one-target group, `<model>-group`.
const CASES: Case[] = [
  { label: "/v1/messages", path: "/v1/messages", model: "dh-msg", body: MESSAGES_BODY },
  {
    label: "/v1/messages streamed",
    path: "/v1/messages",
    model: "dh-msg-stream",
    body: { ...MESSAGES_BODY, stream: true },
  },
  {
    label: "/v1/messages/count_tokens",
    path: "/v1/messages/count_tokens",
    model: "dh-count",
    body: { messages: [{ role: "user", content: "hello" }] },
  },
  {
    label: "/v1/responses/input_tokens",
    path: "/v1/responses/input_tokens",
    model: "dh-count",
    body: { input: "hello" },
  },
  {
    label: ":countTokens",
    path: "/v1beta/models/{model}:countTokens",
    model: "dh-resp",
    body: { contents: [{ role: "user", parts: [{ text: "hello" }] }] },
  },
  { label: "/v1/responses", path: "/v1/responses", model: "dh-resp", body: { input: "hello" } },
  {
    label: "/v1/responses streamed",
    path: "/v1/responses",
    model: "dh-resp-stream",
    body: { input: "hello", stream: true },
  },
];

describe.each([
  { expose: undefined, label: "default config" },
  { expose: true, label: "proxy.expose_debug_headers: true" },
])("chat-family debug response headers ($label)", ({ expose }) => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp(expose === undefined ? {} : { exposeDebugHeaders: expose });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const model = async (
      name: string,
      opts: Parameters<typeof startOpenAiUpstream>[0],
      provider: "anthropic" | "openai",
    ) => {
      const upstream = await startOpenAiUpstream(opts);
      upstreams.push(upstream);
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        api_key: "sk-mock",
        provider,
        api_base: provider === "anthropic" ? upstream.baseUrl : `${upstream.baseUrl}/v1`,
      });
      await seed.createModel({
        display_name: name,
        provider,
        model_name: provider === "anthropic" ? CLAUDE : "gpt-4o-mini",
        provider_key_id: pk.id,
      });
      await seed.createModel({
        display_name: `${name}-group`,
        routing: { strategy: "failover", targets: [{ model: name }] },
      });
    };
    await model("dh-msg", { nonStreamBody: MESSAGE }, "anthropic");
    await model("dh-msg-stream", { streamEvents: MESSAGE_EVENTS }, "anthropic");
    await model("dh-count", { nonStreamBody: { input_tokens: 5 } }, "anthropic");
    await model("dh-resp", { nonStreamBody: RESPONSE }, "openai");
    await model("dh-resp-stream", { streamEvents: RESPONSE_EVENTS }, "openai");
    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
    const probe = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  async function send(c: Case, model: string): Promise<Response> {
    const res = await fetch(`${app!.proxyUrl}${c.path.replace("{model}", model)}`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": CALLER_PLAINTEXT,
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify({ ...c.body, model }),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    expect(res.headers.get("x-aisix-request-id")).toBeTruthy();
    return res;
  }

  test.for(CASES)("$label through a model group", async (c, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await send(c, `${c.model}-group`);
    if (expose) {
      expect(res.headers.get("x-aisix-served-by")).toBe(c.model);
      expect(res.headers.get("x-aisix-call-id")).toBe(res.headers.get("x-aisix-request-id"));
    } else {
      for (const name of DEBUG_HEADERS) expect(res.headers.get(name), name).toBeNull();
    }
  });

  test.for(CASES)("$label to a direct model", async (c, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const res = await send(c, c.model);
    // A direct model names no routing target: the caller sent its name.
    expect(res.headers.get("x-aisix-served-by")).toBeNull();
    if (expose) {
      expect(res.headers.get("x-aisix-call-id")).toBe(res.headers.get("x-aisix-request-id"));
    } else {
      for (const name of DEBUG_HEADERS) expect(res.headers.get(name), name).toBeNull();
    }
  });
});
