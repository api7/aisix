import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a Provider Key's `request.drop_params` removes fields from the body
// the upstream receives, after the gateway has translated the request into
// the upstream's protocol. The motivating client always sends
// `reasoning_effort` on Chat Completions; on a Claude upstream that becomes
// `output_config.effort`, which some Claude models reject. One path,
// `output_config.effort`, must remove it whether Claude is reached through
// the Anthropic API, Bedrock InvokeModel or Bedrock Converse, and must leave
// the structured-output `format` that travels beside it.
//
// It also pins that the rest of the request override family reaches the
// Anthropic API on the chat translation, as it does on every other upstream.

const CALLER_PLAINTEXT = "sk-provider-key-drop-params";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const ANTHROPIC_REPLY = {
  id: "msg_drop_params",
  type: "message",
  role: "assistant",
  model: "claude-haiku-4-5",
  content: [{ type: "text", text: "{\"name\":\"x\"}" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 10, output_tokens: 3 },
};
const OPENAI_REPLY = {
  id: "chatcmpl-drop-params",
  object: "chat.completion",
  created: 1,
  model: "gpt-5",
  choices: [{ index: 0, message: { role: "assistant", content: "{\"name\":\"x\"}" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 10, completion_tokens: 3, total_tokens: 13 },
};
const CONVERSE_STREAM = eventStream([
  ["messageStart", { role: "assistant" }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { text: "{\"name\":\"x\"}" } }],
  ["contentBlockStop", { contentBlockIndex: 0 }],
  ["messageStop", { stopReason: "end_turn" }],
  ["metadata", { usage: { inputTokens: 10, outputTokens: 3, totalTokens: 13 }, metrics: { latencyMs: 5 } }],
]);

const RESPONSE_FORMAT = {
  type: "json_schema",
  json_schema: {
    name: "person",
    schema: { type: "object", properties: { name: { type: "string" } }, required: ["name"] },
  },
};

function chatBody(model: string, extra: Record<string, unknown> = {}, stream = false): unknown {
  return {
    model,
    stream,
    max_tokens: 64,
    reasoning_effort: "medium",
    response_format: RESPONSE_FORMAT,
    messages: [{ role: "user", content: "Name a person." }],
    ...extra,
  };
}

describe("Provider Key request.drop_params", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  const received: Array<{ path: string; body: any }> = [];
  let etcdReachable = false;

  async function send(
    endpoint: string,
    body: unknown,
    headers: Record<string, string> = {},
  ): Promise<{ path: string; body: any }> {
    const before = received.length;
    const res = await fetch(`${app!.proxyUrl}${endpoint}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER_PLAINTEXT}`, "content-type": "application/json", ...headers },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    expect(received.length).toBe(before + 1);
    return received[before];
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      let raw = "";
      req.on("data", (c) => (raw += c));
      req.on("end", () => {
        const path = req.url ?? "";
        received.push({ path, body: JSON.parse(raw) });
        if (path.endsWith("/converse-stream")) {
          res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream" });
          res.end(CONVERSE_STREAM);
        } else if (path.includes("titan-embed")) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify({ embedding: [0.1, 0.2], inputTextTokenCount: 2 }));
        } else if (path.includes("cohere.embed")) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify({ id: "e", embeddings: [[0.1, 0.2]], texts: ["hello"], response_type: "embeddings_floats" }));
        } else if (path.endsWith("/count-tokens")) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify({ inputTokens: 11 }));
        } else if (path.endsWith("/chat/completions")) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify(OPENAI_REPLY));
        } else {
          // The Anthropic API's /v1/messages and Bedrock's InvokeModel both
          // answer in the Anthropic Messages shape.
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify(ANTHROPIC_REPLY));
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
    const drop = { drop_params: ["output_config.effort", "top_k", "no_such.field"] };

    const anthropicDrop = await seed.createProviderKey({
      display_name: "drop-params-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-drop-params",
      api_base: base,
      request: drop,
    });
    const anthropicRename = await seed.createProviderKey({
      display_name: "drop-params-anthropic-rename-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-rename",
      api_base: base,
      request: { param_renames: { temperature: "temperature_renamed" }, default_body_fields: { service_tier: "auto" } },
    });
    const bedrock = await seed.createProviderKey({
      display_name: "drop-params-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-drop-params",
        secret_access_key: "sk-drop-params",
        region: "us-east-1",
      }),
      api_base: base,
      request: { drop_params: ["output_config.effort", "anthropic_beta"] },
    });
    const bedrockEmbed = await seed.createProviderKey({
      display_name: "drop-params-bedrock-embed-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-drop-params-embed",
        secret_access_key: "sk-drop-params-embed",
        region: "us-east-1",
      }),
      api_base: base,
      request: { default_body_fields: { normalize: false }, drop_params: ["dimensions", "truncate"] },
    });
    const bedrockChatCompletions = await seed.createProviderKey({
      display_name: "drop-params-bedrock-cc-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-drop-params-cc",
        secret_access_key: "sk-drop-params-cc",
        region: "us-east-1",
      }),
      api_base: base,
      request: { default_body_fields: { max_tokens: 4096 }, drop_params: ["reasoning_effort"] },
    });
    const openai = await seed.createProviderKey({
      display_name: "drop-params-openai-pk",
      provider: "openai",
      adapter: "openai",
      api_key: "sk-openai-drop-params",
      api_base: `${base}/v1`,
      request: { drop_params: ["reasoning_effort", "response_format.json_schema.strict"] },
    });
    for (const [alias, provider, name, pk] of [
      ["drop-anthropic", "anthropic", "claude-haiku-4-5", anthropicDrop.id],
      ["rename-anthropic", "anthropic", "claude-haiku-4-5", anthropicRename.id],
      ["drop-bedrock-claude", "bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0", bedrock.id],
      ["drop-openai", "openai", "gpt-5", openai.id],
      ["drop-bedrock-titan", "bedrock", "amazon.titan-embed-text-v2:0", bedrockEmbed.id],
      ["drop-bedrock-cohere", "bedrock", "cohere.embed-english-v3", bedrockEmbed.id],
      ["drop-bedrock-grok", "bedrock", "us.xai.grok-4.6", bedrockChatCompletions.id],
    ] as const) {
      await seed.createModel({ display_name: alias, provider, model_name: name, provider_key_id: pk });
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

  test("chat to the Anthropic API drops the nested effort and a top-level field, keeps the format", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send("/v1/chat/completions", chatBody("drop-anthropic", { top_k: 5 }));
    expect(sent.path).toBe("/v1/messages");
    expect(sent.body.output_config).toBeDefined();
    expect(sent.body.output_config.effort).toBeUndefined();
    expect(sent.body.output_config.format.type).toBe("json_schema");
    expect(sent.body.top_k).toBeUndefined();
    // The path the request does not contain changed nothing else.
    expect(sent.body.max_tokens).toBe(64);
    expect(sent.body.messages).toEqual([{ role: "user", content: [{ type: "text", text: "Name a person." }] }]);
  });

  test("/v1/messages to the Anthropic API drops the caller's own effort", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send("/v1/messages", {
      model: "drop-anthropic",
      max_tokens: 64,
      output_config: { effort: "high" },
      messages: [{ role: "user", content: "Hi" }],
    });
    expect(sent.path).toBe("/v1/messages");
    expect(sent.body.output_config).toEqual({});
    expect(sent.body.max_tokens).toBe(64);
  });

  test("chat to the Anthropic API applies param_renames and default_body_fields", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send("/v1/chat/completions", chatBody("rename-anthropic", { temperature: 0.5 }));
    expect(sent.path).toBe("/v1/messages");
    expect(sent.body.temperature).toBeUndefined();
    expect(sent.body.temperature_renamed).toBe(0.5);
    expect(sent.body.service_tier).toBe("auto");
    expect(sent.body.output_config.effort).toBe("medium");
  });

  test("chat to Claude on Bedrock InvokeModel drops output_config.effort", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send("/v1/chat/completions", chatBody("drop-bedrock-claude"));
    expect(sent.path).toMatch(/\/invoke$/);
    expect(sent.body.output_config).toBeDefined();
    expect(sent.body.output_config.effort).toBeUndefined();
    expect(sent.body.output_config.format.type).toBe("json_schema");
  });

  test("streamed chat to Claude on Bedrock Converse drops the same path inside additionalModelRequestFields", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send("/v1/chat/completions", chatBody("drop-bedrock-claude", {}, true));
    expect(sent.path).toMatch(/\/converse-stream$/);
    const native = sent.body.additionalModelRequestFields;
    expect(native).toBeDefined();
    expect(native.output_config?.effort).toBeUndefined();
    // Structured output still reaches Converse.
    expect(JSON.stringify(sent.body)).toContain("person");
    expect(sent.body.messages[0].content[0].text).toBe("Name a person.");
  });

  test("/v1/messages to Claude on Bedrock drops a field the platform adds from the caller's headers", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send(
      "/v1/messages",
      {
        model: "drop-bedrock-claude",
        max_tokens: 64,
        output_config: { effort: "high" },
        messages: [{ role: "user", content: "Hi" }],
      },
      { "anthropic-beta": "context-1m-2025-08-07" },
    );
    expect(sent.path).toMatch(/\/invoke$/);
    expect(sent.body.anthropic_version).toBeDefined();
    expect(sent.body.anthropic_beta).toBeUndefined();
    expect(sent.body.output_config).toEqual({});
  });

  test("/v1/messages/count_tokens to Claude on Bedrock drops the path from the counted body", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send("/v1/messages/count_tokens", {
      model: "drop-bedrock-claude",
      output_config: { effort: "high" },
      messages: [{ role: "user", content: "Hi" }],
    });
    expect(sent.path).toMatch(/\/count-tokens$/);
    const counted = JSON.parse(Buffer.from(sent.body.input.invokeModel.body, "base64").toString("utf8"));
    expect(counted.messages).toBeDefined();
    expect(counted.output_config).toEqual({});
  });

  test("embeddings to Titan on Bedrock apply default_body_fields and drop_params", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send("/v1/embeddings", { model: "drop-bedrock-titan", input: "hello", dimensions: 256 });
    expect(sent.path).toMatch(/titan-embed-text-v2.*\/invoke$/);
    expect(sent.body.inputText).toBe("hello");
    expect(sent.body.normalize).toBe(false);
    expect(sent.body.dimensions).toBeUndefined();
  });

  test("embeddings to Cohere on Bedrock apply default_body_fields and drop_params", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send("/v1/embeddings", { model: "drop-bedrock-cohere", input: ["hello"], truncate: "END" });
    expect(sent.path).toMatch(/cohere\.embed-english-v3\/invoke$/);
    expect(sent.body.texts).toEqual(["hello"]);
    expect(sent.body.normalize).toBe(false);
    expect(sent.body.truncate).toBeUndefined();
  });

  test("chat to Bedrock's Chat Completions endpoint applies overrides and sends one token cap", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const defaulted = await send("/v1/chat/completions", chatBody("drop-bedrock-grok", { max_tokens: undefined }));
    expect(defaulted.path).toBe("/openai/v1/chat/completions");
    expect(defaulted.body.reasoning_effort).toBeUndefined();
    expect(defaulted.body.max_completion_tokens).toBe(4096);
    expect(defaulted.body.max_tokens).toBeUndefined();

    const capped = await send("/v1/chat/completions", chatBody("drop-bedrock-grok", { max_tokens: 256 }));
    expect(capped.body.max_completion_tokens).toBe(256);
    expect(capped.body.max_tokens).toBeUndefined();
  });

  test("chat to an OpenAI upstream drops a top-level and a nested field", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await send(
      "/v1/chat/completions",
      chatBody("drop-openai", {
        response_format: { ...RESPONSE_FORMAT, json_schema: { ...RESPONSE_FORMAT.json_schema, strict: true } },
      }),
    );
    expect(sent.path).toBe("/v1/chat/completions");
    expect(sent.body.reasoning_effort).toBeUndefined();
    expect(sent.body.response_format.json_schema.strict).toBeUndefined();
    expect(sent.body.response_format.json_schema.name).toBe("person");
  });
});
