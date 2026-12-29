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

// E2E: a top-level request field named like one the target wire builds from
// the conversation — Anthropic's `system`, Converse's `system` — is not
// relayed raw. Relayed, it would reach the model unseen by the input
// guardrails (which read the conversation) or collide with the field the
// gateway built, on `/v1/chat/completions` and `/v1/responses` alike. Nor
// is one inside Bedrock's `additionalModelRequestFields`, whose entries
// merge into Claude's own request body.

const CALLER_PLAINTEXT = "sk-top-level-conversation-field";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const INJECTED = "INJECTED-SYSTEM-PROMPT-7f3a";
const BLOCKED = "forbidden-phrase-91c";
const EMAIL = "someone@example.com";
const REAL = "You are a careful assistant.";

const ANTHROPIC_MESSAGE = {
  id: "msg_top_level_field",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "hello" }],
  model: "claude-haiku-4-5",
  stop_reason: "end_turn",
  usage: { input_tokens: 5, output_tokens: 1 },
};

const CONVERSE_REPLY = {
  output: { message: { role: "assistant", content: [{ text: "hello" }] } },
  stopReason: "end_turn",
  usage: { inputTokens: 5, outputTokens: 1, totalTokens: 6 },
};

describe("a top-level field named like a conversation field of the target wire is not relayed", () => {
  let app: SpawnedApp | undefined;
  let claude: OpenAiUpstream | undefined;
  let converse: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    claude = await startOpenAiUpstream({ nonStreamBody: ANTHROPIC_MESSAGE });
    converse = await startOpenAiUpstream({ nonStreamBody: CONVERSE_REPLY });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const anthropicPk = await seed.createProviderKey({
      display_name: "conversation-field-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-mock",
      api_base: claude.baseUrl,
    });
    await seed.createModel({
      display_name: "conversation-field-claude",
      provider: "anthropic",
      model_name: "claude-haiku-4-5",
      provider_key_id: anthropicPk.id,
    });
    const bedrockPk = await seed.createProviderKey({
      display_name: "conversation-field-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-conversation-field",
        secret_access_key: "sk-conversation-field",
        region: "us-west-2",
      }),
      api_base: converse.baseUrl,
    });
    await seed.createModel({
      display_name: "conversation-field-nova",
      provider: "bedrock",
      model_name: "us.amazon.nova-lite-v1:0",
      provider_key_id: bedrockPk.id,
    });

    const invokePk = await seed.createProviderKey({
      display_name: "conversation-field-invoke-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-conversation-field",
        secret_access_key: "sk-conversation-field",
        region: "us-west-2",
      }),
      api_base: claude.baseUrl,
    });
    for (const [name, guardrail] of [
      ["block", { kind: "keyword", patterns: [{ kind: "literal", value: BLOCKED }] }],
      ["mask", { kind: "pii", detectors: [{ type: "email", action: "mask" }] }],
    ] as const) {
      const model = await seed.createModel({
        display_name: `conversation-field-invoke-${name}`,
        provider: "bedrock",
        model_name: "anthropic.claude-haiku-4-5-20251001-v1:0",
        provider_key_id: invokePk.id,
      });
      const row = await seed.createGuardrail(
        { name: `conversation-field-${name}`, enabled: true, hook_point: "input", ...guardrail },
        { attach: false },
      );
      await seed.attachGuardrailToModel(row.id, model.id);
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
    await claude?.close();
    await converse?.close();
  });

  async function sent(upstream: OpenAiUpstream, path: string, body: Record<string, unknown>): Promise<string> {
    const baseline = upstream.receivedRequests.length;
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${CALLER_PLAINTEXT}` },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    const request = upstream.receivedRequests.slice(baseline).at(-1);
    expect(request, "the upstream was called").toBeDefined();
    return request!.body;
  }

  const nested = (model: string, content: string, additional: Record<string, unknown>) => ({
    model,
    messages: [
      { role: "system", content: REAL },
      { role: "user", content },
    ],
    additionalModelRequestFields: { ...additional, top_k: 7 },
  });

  test("Claude on Bedrock: a conversation in additionalModelRequestFields does not replace the checked one", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const body = nested("conversation-field-invoke-block", "hello", {
      messages: [{ role: "user", content: BLOCKED }],
      system: INJECTED,
    });
    const raw = await sent(claude!, "/v1/chat/completions", body);
    expect(raw).not.toContain(BLOCKED);
    expect(raw).not.toContain(INJECTED);
    const wire = JSON.parse(raw);
    expect(JSON.stringify(wire.messages)).toContain("hello");
    expect(JSON.stringify(wire.system)).toContain(REAL);
    // The object's other entries still merge into the model's own request.
    expect(wire.top_k).toBe(7);
  });

  test("Claude on Bedrock: a masked conversation is not undone by additionalModelRequestFields", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const body = nested("conversation-field-invoke-mask", `write to ${EMAIL}`, {
      messages: [{ role: "user", content: `write to ${EMAIL}` }],
    });
    const raw = await sent(claude!, "/v1/chat/completions", body);
    expect(raw).not.toContain(EMAIL);
    expect(JSON.stringify(JSON.parse(raw).messages)).toContain("write to");
  });

  const chat = (model: string) => ({
    model,
    messages: [
      { role: "system", content: REAL },
      { role: "user", content: "hello" },
    ],
    system: INJECTED,
  });
  const responses = (model: string) => ({ model, instructions: REAL, input: "hello", system: INJECTED });

  for (const [label, path, body] of [
    ["/v1/chat/completions", "/v1/chat/completions", chat],
    ["/v1/responses", "/v1/responses", responses],
  ] as const) {
    test(`${label}: Claude gets only the conversation's system prompt`, async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const raw = await sent(claude!, path, body("conversation-field-claude"));
      expect(raw).not.toContain(INJECTED);
      expect(JSON.stringify(JSON.parse(raw).system)).toContain(REAL);
    });

    test(`${label}: Converse gets only the conversation's system prompt`, async (ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const raw = await sent(converse!, path, body("conversation-field-nova"));
      expect(raw).not.toContain(INJECTED);
      expect(JSON.stringify(JSON.parse(raw).system)).toContain(REAL);
    });
  }
});
