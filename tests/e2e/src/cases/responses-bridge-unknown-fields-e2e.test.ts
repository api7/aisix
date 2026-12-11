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
// `anthropic_beta`) and a field nobody has named yet reach the upstream. The
// Responses fields chat completions cannot carry (server-side state,
// `include`, `metadata`, …) still do not.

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
// Fields of the Responses API that chat completions has no place for.
const RESPONSES_ONLY = {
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
      prompt_cache_key: "conversation-1",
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

  test("an OpenAI-compatible upstream receives both, and a field both APIs share", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const body = await sent(chat!, request("unknown-fields-chat"));
    expect(body.anthropic_beta).toEqual(BETA);
    expect(body.vendor_knob).toEqual(UNKNOWN.vendor_knob);
    expect(body.prompt_cache_key).toBe("conversation-1");
    expectNoResponsesOnlyField(body);
  });
});
