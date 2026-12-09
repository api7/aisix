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

// E2E: an OpenAI-shape reasoning effort, and an operator's effort mapping,
// reach every Claude model as `output_config.effort` on every bridge that
// builds an Anthropic body. The gateway does not decide from the model name
// which models take the parameter; a model that does not answers with the
// upstream's own error, and an operator can drop the effort with the
// model's `effort_mapping`.
//
// Assertions read what the mock upstream received: Anthropic's own API,
// Bedrock `/invoke` and `/converse-stream`, and Vertex `:rawPredict`.

const CALLER_PLAINTEXT = "sk-effort-output-config-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const ANTHROPIC_MESSAGE = {
  id: "msg_effort_01",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "hello" }],
  model: "claude-sonnet-4-5",
  stop_reason: "end_turn",
  usage: { input_tokens: 5, output_tokens: 4 },
};

// Every Claude generation, plus a name with no Claude version at all (an
// Anthropic-compatible endpoint serving another vendor's model).
const DIRECT_MODELS = [
  ["effort-sonnet-45", "claude-sonnet-4-5"],
  ["effort-haiku-45", "claude-haiku-4-5-20251001"],
  ["effort-sonnet-37", "claude-3-7-sonnet-20250219"],
  ["effort-opus-45", "claude-opus-4-5"],
  ["effort-sonnet-46", "claude-sonnet-4-6"],
  ["effort-unversioned", "glm-4.6"],
] as const;
const DIRECT = DIRECT_MODELS.map(([alias]) => alias);

// `/v1/messages` and `/v1/messages/count_tokens` carry no OpenAI effort;
// an operator effort mapping is what injects one there.
const MAPPED_MODELS = [
  ["mapped-sonnet-45", "claude-sonnet-4-5"],
  ["mapped-haiku-45", "claude-haiku-4-5-20251001"],
  ["mapped-opus-45", "claude-opus-4-5"],
  ["mapped-sonnet-46", "claude-sonnet-4-6"],
] as const;

describe("reasoning effort → output_config.effort on every Anthropic-body bridge, whatever the Claude model", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({ nonStreamBody: ANTHROPIC_MESSAGE });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const anthropicPk = await seed.createProviderKey({
      display_name: "effort-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-mock",
      api_base: upstream.baseUrl,
    });
    for (const [alias, name] of DIRECT_MODELS) {
      await seed.createModel({
        display_name: alias,
        provider: "anthropic",
        model_name: name,
        provider_key_id: anthropicPk.id,
      });
    }

    for (const [alias, name] of MAPPED_MODELS) {
      await seed.createModel({
        display_name: alias,
        provider: "anthropic",
        model_name: name,
        provider_key_id: anthropicPk.id,
        effort_mapping: { "": "high" },
      });
    }

    const bedrockPk = await seed.createProviderKey({
      display_name: "effort-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-effort-e2e",
        secret_access_key: "sk-effort-e2e",
        region: "us-west-2",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "effort-bedrock",
      provider: "bedrock",
      model_name: "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
      provider_key_id: bedrockPk.id,
    });

    const vertexPk = await seed.createProviderKey({
      display_name: "effort-vertex-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({
        access_token: "ya29.effort-e2e",
        project: "proj-e2e",
        region: "us-east5",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "effort-vertex",
      provider: "google",
      model_name: "claude-sonnet-4-5@20250929",
      provider_key_id: vertexPk.id,
    });

    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      if (res.status !== 200) {
        await res.text();
        return false;
      }
      const body = (await res.json()) as { data?: Array<{ id?: string }> };
      return (body.data ?? []).some((m) => m.id === "effort-vertex");
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  /** POST to the gateway and return the body the upstream received. */
  async function upstreamBody(
    endpoint: "/v1/chat/completions" | "/v1/responses",
    body: Record<string, unknown>,
    pathPattern: RegExp,
    expectOk = true,
  ): Promise<Record<string, any>> {
    const baseline = upstream!.receivedRequests.length;
    const res = await fetch(`${app!.proxyUrl}${endpoint}`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
      },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    if (expectOk) expect(res.status, text).toBe(200);
    const sent = upstream!.receivedRequests
      .slice(baseline)
      .find((r) => pathPattern.test(r.path));
    expect(sent, `no upstream request matched ${pathPattern}`).toBeDefined();
    return JSON.parse(sent!.body) as Record<string, any>;
  }

  /** POST an Anthropic-shape body and return what the upstream received. */
  async function anthropicUpstreamBody(
    endpoint: "/v1/messages" | "/v1/messages/count_tokens",
    body: Record<string, unknown>,
  ): Promise<Record<string, any>> {
    const baseline = upstream!.receivedRequests.length;
    const res = await fetch(`${app!.proxyUrl}${endpoint}`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-api-key": CALLER_PLAINTEXT },
      body: JSON.stringify({ messages: [{ role: "user", content: "probe" }], ...body }),
    });
    const text = await res.text();
    // The mock answers a Messages reply on every path, which the
    // token-counting route cannot read; only the request is asserted there.
    if (endpoint === "/v1/messages") expect(res.status, text).toBe(200);
    const sent = upstream!.receivedRequests
      .slice(baseline)
      .find((r) => r.path.endsWith(endpoint));
    expect(sent, `no upstream request to ${endpoint}`).toBeDefined();
    return JSON.parse(sent!.body) as Record<string, any>;
  }

  function chat(model: string, extra: Record<string, unknown>) {
    return {
      model,
      messages: [{ role: "user", content: "probe" }],
      ...extra,
    };
  }

  const MESSAGES = /\/v1\/messages$/;

  test("chat → every model: each tier becomes output_config.effort", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    for (const model of DIRECT) {
      for (const [effort, tier] of [
        ["minimal", "low"],
        ["low", "low"],
        ["medium", "medium"],
        ["high", "high"],
        ["xhigh", "xhigh"],
        ["max", "max"],
      ] as const) {
        const label = `${model} ${effort}`;
        const body = await upstreamBody(
          "/v1/chat/completions",
          chat(model, { reasoning_effort: effort }),
          MESSAGES,
        );
        expect(body.output_config, label).toEqual({ effort: tier });
        expect(body.thinking, label).toBeUndefined();
        expect(body.reasoning_effort, label).toBeUndefined();
        expect(body.max_tokens, label).toBe(4096);
      }
    }
  });

  test("a caller's max_tokens is sent as written beside the effort", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    for (const max_tokens of [1024, 2000]) {
      const body = await upstreamBody(
        "/v1/chat/completions",
        chat("effort-haiku-45", { reasoning_effort: "high", max_tokens }),
        MESSAGES,
      );
      expect(body.max_tokens).toBe(max_tokens);
      expect(body.output_config).toEqual({ effort: "high" });
      expect(body.thinking).toBeUndefined();
    }
  });

  test("none stays the disabled thinking mode on every model", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    for (const model of DIRECT) {
      const body = await upstreamBody(
        "/v1/chat/completions",
        chat(model, { reasoning_effort: "none" }),
        MESSAGES,
      );
      expect(body.thinking, model).toEqual({ type: "disabled" });
      expect(body.output_config, model).toBeUndefined();
      expect(body.max_tokens, model).toBe(4096);
    }
  });

  test("streaming chat takes the same translation", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    const body = await upstreamBody(
      "/v1/chat/completions",
      chat("effort-sonnet-45", { reasoning_effort: "medium", stream: true }),
      MESSAGES,
      false,
    );
    expect(body.stream).toBe(true);
    expect(body.output_config).toEqual({ effort: "medium" });
    expect(body.thinking).toBeUndefined();
  });

  test("/v1/responses reasoning.effort becomes output_config.effort", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    for (const model of ["effort-sonnet-45", "effort-sonnet-46"]) {
      const body = await upstreamBody(
        "/v1/responses",
        { model, input: "probe", reasoning: { effort: "low" }, max_output_tokens: 3000 },
        MESSAGES,
      );
      expect(body.output_config, model).toEqual({ effort: "low" });
      expect(body.thinking, model).toBeUndefined();
      expect(body.max_tokens, model).toBe(3000);
    }
  });

  test("Bedrock /invoke carries the effort", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    const body = await upstreamBody(
      "/v1/chat/completions",
      chat("effort-bedrock", { reasoning_effort: "low" }),
      /\/invoke$/,
    );
    expect(body.output_config).toEqual({ effort: "low" });
    expect(body.anthropic_beta).toEqual(["effort-2025-11-24"]);
    expect(body.thinking).toBeUndefined();
    expect(body.max_tokens).toBe(4096);
  });

  test("Bedrock /converse-stream carries the effort", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    // The mock answers JSON rather than an AWS event stream, so only the
    // request is asserted.
    const body = await upstreamBody(
      "/v1/chat/completions",
      chat("effort-bedrock", { reasoning_effort: "medium", stream: true }),
      /\/converse-stream$/,
      false,
    );
    // Bedrock takes effort on Claude before 4.6 behind a beta, on Converse as on /invoke.
    expect(body.additionalModelRequestFields).toEqual({
      output_config: { effort: "medium" },
      anthropic_beta: ["effort-2025-11-24"],
    });
  });

  test("Vertex :rawPredict carries the effort", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    const body = await upstreamBody(
      "/v1/chat/completions",
      chat("effort-vertex", { reasoning_effort: "high" }),
      /:rawPredict$/,
    );
    expect(body.output_config).toEqual({ effort: "high" });
    expect(body.thinking).toBeUndefined();
    expect(body.max_tokens).toBe(4096);
  });

  test("/v1/messages: a mapped effort is written as output_config.effort on every model", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    for (const [model] of MAPPED_MODELS) {
      const body = await anthropicUpstreamBody("/v1/messages", { model, max_tokens: 3000 });
      expect(body.output_config, model).toEqual({ effort: "high" });
      expect(body.thinking, model).toBeUndefined();
      expect(body.max_tokens, model).toBe(3000);
    }

    // A thinking mode the caller sent natively is kept, and the depth
    // joins it.
    const nativeThinking = { type: "enabled", budget_tokens: 1500 };
    const withThinking = await anthropicUpstreamBody("/v1/messages", {
      model: "mapped-haiku-45",
      max_tokens: 8000,
      thinking: nativeThinking,
    });
    expect(withThinking.thinking).toEqual(nativeThinking);
    expect(withThinking.output_config).toEqual({ effort: "high" });
    expect(withThinking.max_tokens).toBe(8000);
  });

  test("/v1/messages/count_tokens: the same rewrite, with no max_tokens added", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    for (const model of ["mapped-sonnet-45", "mapped-sonnet-46"]) {
      const body = await anthropicUpstreamBody("/v1/messages/count_tokens", { model });
      expect(body.output_config, model).toEqual({ effort: "high" });
      expect(body.thinking, model).toBeUndefined();
      expect(body.max_tokens, model).toBeUndefined();
    }
  });
});
