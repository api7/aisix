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

// OpenAI's Chat Completions API deprecates `max_tokens` in favour of
// `max_completion_tokens`, and its reasoning models reject the old name. A
// caller that sends `max_tokens` through an `openai` key reaches the upstream
// with `max_completion_tokens` whatever the model, from every inbound protocol
// that ends in an upstream Chat Completions call, and so does every deployment
// on an `azure-openai` key. Every other parameter is
// forwarded as sent, and an operator's own `param_renames` on the key still
// decides last.

const CALLER_PLAINTEXT = "sk-reasoning-token-cap-936";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const auth = { authorization: `Bearer ${CALLER_PLAINTEXT}` };

const CHAT_BODY = {
  id: "chatcmpl-936",
  object: "chat.completion",
  created: 1,
  model: "upstream",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
};
const CHAT_STREAM = [
  JSON.stringify({
    id: "chatcmpl-936",
    object: "chat.completion.chunk",
    model: "upstream",
    choices: [{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
    usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
  }),
  "[DONE]",
];

type Key =
  | "openai"
  | "openai-stream"
  | "openai-bridged-responses"
  | "openai-operator-rename"
  | "openai-default-cap"
  | "azure"
  | "azure-default-cap"
  | "openai-default-cap-renamed"
  | "azure-default-cap-renamed"
  | "openai-default-cap-renamed-elsewhere"
  | "azure-default-cap-renamed-elsewhere"
  | "openrouter";
type Inbound = "chat" | "chat-stream" | "messages" | "responses";

interface Case {
  label: string;
  key: Key;
  inbound: Inbound;
  /** The upstream model name — for Azure, the deployment name. */
  upstreamModel: string;
  /** Extra caller fields; `chat` and `messages` send `max_tokens: 50`. */
  extra?: Record<string, unknown>;
  /** The token-cap fields the upstream must receive, and nothing else of the two. */
  want: { max_tokens?: number; max_completion_tokens?: number; max_output_tokens?: number };
}

const cases: Case[] = [
  { label: "openai o-series", key: "openai", inbound: "chat", upstreamModel: "o3-mini", want: { max_completion_tokens: 50 } },
  { label: "openai gpt-5", key: "openai", inbound: "chat", upstreamModel: "gpt-5-mini", want: { max_completion_tokens: 50 } },
  {
    label: "openai gpt-5, both caps sent",
    key: "openai",
    inbound: "chat",
    upstreamModel: "gpt-5-nano",
    extra: { max_completion_tokens: 80 },
    want: { max_completion_tokens: 80 },
  },
  { label: "openai gpt-5-chat", key: "openai", inbound: "chat", upstreamModel: "gpt-5-chat-latest", want: { max_completion_tokens: 50 } },
  { label: "openai gpt-4o", key: "openai", inbound: "chat", upstreamModel: "gpt-4o", want: { max_completion_tokens: 50 } },
  {
    label: "openai fine-tuned model id",
    key: "openai",
    inbound: "chat",
    upstreamModel: "ft:gpt-4.1-mini:acme::B7x2",
    want: { max_completion_tokens: 50 },
  },
  { label: "openai streamed", key: "openai-stream", inbound: "chat-stream", upstreamModel: "gpt-5", want: { max_completion_tokens: 50 } },
  { label: "openai via /v1/messages", key: "openai", inbound: "messages", upstreamModel: "o1", want: { max_completion_tokens: 50 } },
  {
    label: "openai via /v1/responses",
    key: "openai-bridged-responses",
    inbound: "responses",
    upstreamModel: "gpt-5.1",
    want: { max_completion_tokens: 40 },
  },
  {
    label: "openai, operator renames the cap back",
    key: "openai-operator-rename",
    inbound: "chat",
    upstreamModel: "o3",
    want: { max_tokens: 50 },
  },
  // Only OpenAI's own API defines `max_completion_tokens`; OpenRouter
  // documents `max_tokens` alone, so the caller's field goes out as sent
  // even when the model is one of OpenAI's.
  {
    label: "openrouter serving an OpenAI reasoning model",
    key: "openrouter",
    inbound: "chat",
    upstreamModel: "openai/o3-mini",
    want: { max_tokens: 50 },
  },
  { label: "azure o-series deployment", key: "azure", inbound: "chat", upstreamModel: "prod-o3-deploy", want: { max_completion_tokens: 50 } },
  { label: "azure gpt-5-chat", key: "azure", inbound: "chat", upstreamModel: "gpt-5-chat", want: { max_completion_tokens: 50 } },
  { label: "azure gpt-4o deployment", key: "azure", inbound: "chat", upstreamModel: "gpt-4o-prod", want: { max_completion_tokens: 50 } },
  { label: "azure custom deployment name", key: "azure", inbound: "chat", upstreamModel: "team-chat", want: { max_completion_tokens: 50 } },
  // A key's `default_body_fields` `max_tokens` fills in behind the caller: it
  // must not come back beside a converted cap, and it is converted itself.
  {
    label: "openai, key default max_tokens, caller sent max_tokens",
    key: "openai-default-cap",
    inbound: "chat",
    upstreamModel: "o4-mini",
    want: { max_completion_tokens: 50 },
  },
  {
    label: "openai, key default max_tokens, caller sent no cap",
    key: "openai-default-cap",
    inbound: "chat",
    upstreamModel: "gpt-5-pro",
    extra: { max_tokens: undefined },
    want: { max_completion_tokens: 64 },
  },
  {
    label: "openai gpt-4o-mini, key default max_tokens, caller sent no cap",
    key: "openai-default-cap",
    inbound: "chat",
    upstreamModel: "gpt-4o-mini",
    extra: { max_tokens: undefined },
    want: { max_completion_tokens: 64 },
  },
  {
    label: "azure, key default max_tokens, caller sent max_tokens",
    key: "azure-default-cap",
    inbound: "chat",
    upstreamModel: "o4-default-deploy",
    want: { max_completion_tokens: 50 },
  },
  {
    label: "azure, key default max_tokens, caller sent no cap",
    key: "azure-default-cap",
    inbound: "chat",
    upstreamModel: "gpt-5-default-deploy",
    extra: { max_tokens: undefined },
    want: { max_completion_tokens: 64 },
  },
  // An operator's rename of the cap back to max_tokens covers a default too.
  {
    label: "openai, key default max_tokens renamed back, caller sent no cap",
    key: "openai-default-cap-renamed",
    inbound: "chat",
    upstreamModel: "gpt-4o-renamed-default",
    extra: { max_tokens: undefined },
    want: { max_tokens: 64 },
  },
  {
    label: "azure, key default max_tokens renamed back, caller sent no cap",
    key: "azure-default-cap-renamed",
    inbound: "chat",
    upstreamModel: "gpt-4o-renamed-default-deploy",
    extra: { max_tokens: undefined },
    want: { max_tokens: 64 },
  },
  // The caller's cap, once renamed, is not replaced by the key default.
  {
    label: "openai, key default and rename to another field, caller sent max_tokens",
    key: "openai-default-cap-renamed-elsewhere",
    inbound: "chat",
    upstreamModel: "gpt-4o-renamed-elsewhere",
    want: { max_output_tokens: 50 },
  },
  {
    label: "azure, key default and rename to another field, caller sent max_tokens",
    key: "azure-default-cap-renamed-elsewhere",
    inbound: "chat",
    upstreamModel: "gpt-4o-renamed-elsewhere-deploy",
    want: { max_output_tokens: 50 },
  },
  {
    label: "azure gpt-4.1, key default max_tokens, caller sent no cap",
    key: "azure-default-cap",
    inbound: "chat",
    upstreamModel: "gpt-41-default-deploy",
    extra: { max_tokens: undefined },
    want: { max_completion_tokens: 64 },
  },
];

describe("OpenAI receives max_completion_tokens", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let plain: OpenAiUpstream | undefined;
  let sse: OpenAiUpstream | undefined;

  const post = (path: string, body: Record<string, unknown>): Promise<Response> =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { ...auth, "content-type": "application/json" },
      body: JSON.stringify(body),
    });

  function call(c: Case, model: string): Promise<Response> {
    const messages = [{ role: "user", content: "hi" }];
    switch (c.inbound) {
      case "chat":
        return post("/v1/chat/completions", { model, messages, max_tokens: 50, temperature: 0.5, ...c.extra });
      case "chat-stream":
        return post("/v1/chat/completions", { model, messages, stream: true, max_tokens: 50, temperature: 0.5 });
      case "messages":
        return post("/v1/messages", { model, messages, max_tokens: 50, temperature: 0.5 });
      case "responses":
        return post("/v1/responses", { model, input: "hi", max_output_tokens: 40, temperature: 0.5 });
    }
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    plain = await startOpenAiUpstream({ nonStreamBody: CHAT_BODY });
    sse = await startOpenAiUpstream({ streamEvents: CHAT_STREAM });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const keys: Record<Key, string> = {
      openai: (await seed.createProviderKey({ display_name: "k936-openai", api_key: "sk-mock", api_base: `${plain.baseUrl}/v1` })).id,
      "openai-stream": (
        await seed.createProviderKey({ display_name: "k936-openai-stream", api_key: "sk-mock", api_base: `${sse.baseUrl}/v1` })
      ).id,
      // No native Responses surface, so /v1/responses is bridged to Chat Completions.
      "openai-bridged-responses": (
        await seed.createProviderKey({
          display_name: "k936-openai-bridged",
          api_key: "sk-mock",
          api_base: `${plain.baseUrl}/v1`,
          apis: {},
        })
      ).id,
      "openai-operator-rename": (
        await seed.createProviderKey({
          display_name: "k936-openai-rename",
          api_key: "sk-mock",
          api_base: `${plain.baseUrl}/v1`,
          request: { param_renames: { max_completion_tokens: "max_tokens" } },
        })
      ).id,
      "openai-default-cap": (
        await seed.createProviderKey({
          display_name: "k936-openai-default-cap",
          api_key: "sk-mock",
          api_base: `${plain.baseUrl}/v1`,
          request: { default_body_fields: { max_tokens: 64 } },
        })
      ).id,
      "azure-default-cap": (
        await seed.createProviderKey({
          display_name: "k936-azure-default-cap",
          api_key: "azure-mock",
          api_base: plain.baseUrl,
          provider: "azure",
          adapter: "azure-openai",
          request: { default_body_fields: { max_tokens: 64 } },
        })
      ).id,
      "openai-default-cap-renamed": (
        await seed.createProviderKey({
          display_name: "k936-openai-default-cap-renamed",
          api_key: "sk-mock",
          api_base: `${plain.baseUrl}/v1`,
          request: { default_body_fields: { max_tokens: 64 }, param_renames: { max_completion_tokens: "max_tokens" } },
        })
      ).id,
      "azure-default-cap-renamed": (
        await seed.createProviderKey({
          display_name: "k936-azure-default-cap-renamed",
          api_key: "azure-mock",
          api_base: plain.baseUrl,
          provider: "azure",
          adapter: "azure-openai",
          request: { default_body_fields: { max_tokens: 64 }, param_renames: { max_completion_tokens: "max_tokens" } },
        })
      ).id,
      "openai-default-cap-renamed-elsewhere": (
        await seed.createProviderKey({
          display_name: "k936-openai-default-cap-renamed-elsewhere",
          api_key: "sk-mock",
          api_base: `${plain.baseUrl}/v1`,
          request: { default_body_fields: { max_tokens: 64 }, param_renames: { max_completion_tokens: "max_output_tokens" } },
        })
      ).id,
      "azure-default-cap-renamed-elsewhere": (
        await seed.createProviderKey({
          display_name: "k936-azure-default-cap-renamed-elsewhere",
          api_key: "azure-mock",
          api_base: plain.baseUrl,
          provider: "azure",
          adapter: "azure-openai",
          request: { default_body_fields: { max_tokens: 64 }, param_renames: { max_completion_tokens: "max_output_tokens" } },
        })
      ).id,
      openrouter: (
        await seed.createProviderKey({
          display_name: "k936-openrouter",
          api_key: "sk-or-mock",
          api_base: `${plain.baseUrl}/v1`,
          provider: "openrouter",
        })
      ).id,
      azure: (
        await seed.createProviderKey({
          display_name: "k936-azure",
          api_key: "azure-mock",
          api_base: plain.baseUrl,
          provider: "azure",
          adapter: "azure-openai",
        })
      ).id,
    };
    for (const c of cases) {
      await seed.createModel({
        display_name: `m936-${c.upstreamModel}`,
        provider: c.key.startsWith("azure") ? "azure" : c.key === "openrouter" ? "openrouter" : "openai",
        model_name: c.upstreamModel,
        provider_key_id: keys[c.key],
      });
    }
    // Seeded last: the key authenticating implies the whole set is live.
    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: auth });
      await res.arrayBuffer();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await plain?.close();
    await sse?.close();
  });

  test.for(cases)("$label", { timeout: 30_000 }, async (c, ctx) => {
    if (!etcdReachable || !app || !plain || !sse) return ctx.skip();
    const res = await call(c, `m936-${c.upstreamModel}`);
    const text = await res.text();
    expect(res.status, `${c.label}: ${text}`).toBe(200);

    const upstream = c.key === "openai-stream" ? sse : plain;
    const sent = upstream.receivedRequests
      .filter((r) => r.path.includes("/chat/completions"))
      .map((r) => JSON.parse(r.body) as Record<string, unknown>)
      .filter((b) => b.model === c.upstreamModel);
    expect(sent, `${c.label}: upstream chat requests for ${c.upstreamModel}`).toHaveLength(1);
    const body = sent[0];
    expect(
      {
        max_tokens: body.max_tokens,
        max_completion_tokens: body.max_completion_tokens,
        max_output_tokens: body.max_output_tokens,
      },
      `${c.label}: token cap fields of ${JSON.stringify(body)}`,
    ).toEqual({ max_tokens: undefined, max_completion_tokens: undefined, max_output_tokens: undefined, ...c.want });
    // Nothing else about the request changes.
    expect(body.temperature, `${c.label}: temperature`).toBe(0.5);
  });
});
