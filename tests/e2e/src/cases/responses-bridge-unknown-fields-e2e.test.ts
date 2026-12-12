import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a `/v1/responses` request served by translating to another protocol
// keeps the top-level fields the translation does not read, as a
// `/v1/chat/completions` request would: a provider's own parameter (Claude's
// `anthropic_beta`) and a field nobody has named yet reach the upstream. A
// field the Responses API itself defines and the translation does not read
// (server-side state, `include`, and the ones Codex sends on every turn such
// as `prompt_cache_key`, which Google's OpenAI-compatible endpoint rejects)
// still does not.

const CALLER_PLAINTEXT = "sk-responses-bridge-unknown-fields";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const ANTHROPIC_MESSAGE = {
  id: "msg_unknown_fields",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "hello" }],
  model: "claude-haiku-4-5",
  stop_reason: "end_turn",
  usage: { input_tokens: 5, output_tokens: 4 },
};

const CHAT_COMPLETION = {
  id: "chatcmpl-unknown-fields",
  object: "chat.completion",
  created: 1765000000,
  model: "relay-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "hello" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 5, completion_tokens: 1, total_tokens: 6 },
};

const BETA = ["interleaved-thinking-2025-05-14"];
const UNKNOWN = { vendor_knob: { level: 3 } };
// Fields of the Responses API the translation does not read.
const RESPONSES_ONLY = {
  prompt_cache_key: "conversation-1",
  prompt_cache_retention: "24h",
  safety_identifier: "user-1",
  service_tier: "priority",
  stream_options: { include_obfuscation: false },
  user: "end-user",
  store: false,
  include: ["reasoning.encrypted_content"],
  metadata: { run: "e2e" },
  truncation: "auto",
  background: false,
  max_tool_calls: 4,
  client_metadata: { session: "s-1" },
  conversation: "conv_123",
  prompt: { id: "pmpt_123" },
};

describe("/v1/responses translated to another protocol keeps the fields it does not translate", () => {
  let app: SpawnedApp | undefined;
  let claude: OpenAiUpstream | undefined;
  let chat: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    claude = await startOpenAiUpstream({ nonStreamBody: ANTHROPIC_MESSAGE });
    chat = await startOpenAiUpstream({ nonStreamBody: CHAT_COMPLETION });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const anthropicPk = await seed.createProviderKey({
      display_name: "unknown-fields-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-mock",
      api_base: claude.baseUrl,
    });
    await seed.createModel({
      display_name: "unknown-fields-claude",
      provider: "anthropic",
      model_name: "claude-haiku-4-5",
      provider_key_id: anthropicPk.id,
    });
    const bedrockPk = await seed.createProviderKey({
      display_name: "unknown-fields-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-unknown-fields",
        secret_access_key: "sk-unknown-fields",
        region: "us-west-2",
      }),
      api_base: claude.baseUrl,
    });
    await seed.createModel({
      display_name: "unknown-fields-bedrock-claude",
      provider: "bedrock",
      model_name: "us.anthropic.claude-haiku-4-5-20251001-v1:0",
      provider_key_id: bedrockPk.id,
    });
    const chatPk = await seed.createProviderKey({
      display_name: "unknown-fields-chat-pk",
      provider: "deepseek",
      adapter: "openai",
      api_key: "sk-chat-mock",
      api_base: chat.baseUrl,
    });
    const googlePk = await seed.createProviderKey({
      display_name: "unknown-fields-google-pk",
      provider: "google",
      adapter: "openai",
      api_key: "sk-google-mock",
      api_base: chat.baseUrl,
    });
    await seed.createModel({
      display_name: "unknown-fields-google",
      provider: "google",
      model_name: "gemini-3.5-flash-lite",
      provider_key_id: googlePk.id,
    });
    await seed.createModel({
      display_name: "unknown-fields-chat",
      provider: "deepseek",
      model_name: "deepseek-chat",
      provider_key_id: chatPk.id,
    });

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
    await claude?.close();
    await chat?.close();
  });

  async function sent(upstream: OpenAiUpstream, body: Record<string, unknown>): Promise<Record<string, any>> {
    const baseline = upstream.receivedRequests.length;
    const res = await fetch(`${app!.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${CALLER_PLAINTEXT}` },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    const request = upstream.receivedRequests.slice(baseline).at(-1);
    expect(request, "the upstream was called").toBeDefined();
    return JSON.parse(request!.body);
  }

  function request(model: string) {
    return {
      model,
      input: "hello",
      anthropic_beta: BETA,
      ...UNKNOWN,
      ...RESPONSES_ONLY,
    };
  }

  function expectNoResponsesOnlyField(body: Record<string, any>) {
    for (const field of Object.keys(RESPONSES_ONLY)) {
      expect(body, field).not.toHaveProperty(field);
    }
  }

  test("Claude receives the caller's anthropic_beta and an unknown field", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const body = await sent(claude!, request("unknown-fields-claude"));
    expect(body.anthropic_beta).toEqual(BETA);
    expect(body.vendor_knob).toEqual(UNKNOWN.vendor_knob);
    expectNoResponsesOnlyField(body);
  });

  test("Claude on Bedrock receives the caller's anthropic_beta", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const body = await sent(claude!, request("unknown-fields-bedrock-claude"));
    expect(body.anthropic_beta).toEqual(BETA);
    expectNoResponsesOnlyField(body);
  });

  test("an OpenAI-compatible upstream receives both and none of the Responses-only fields", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const body = await sent(chat!, request("unknown-fields-chat"));
    expect(body.anthropic_beta).toEqual(BETA);
    expect(body.vendor_knob).toEqual(UNKNOWN.vendor_knob);
    expectNoResponsesOnlyField(body);
  });

  test("a Codex request reaches Google's OpenAI-compatible endpoint without the fields it rejects", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const body = await sent(chat!, {
      model: "unknown-fields-google",
      input: "hello",
      store: false,
      include: ["reasoning.encrypted_content"],
      prompt_cache_key: "conversation-1",
      stream_options: { include_obfuscation: false },
      client_metadata: { session: "s-1" },
    });
    for (const field of ["store", "include", "prompt_cache_key", "stream_options", "client_metadata"]) {
      expect(body, field).not.toHaveProperty(field);
    }
  });
});
