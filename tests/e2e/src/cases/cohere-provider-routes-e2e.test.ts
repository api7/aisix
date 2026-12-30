import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  AdminClient,
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER = "sk-cohere-provider-routes";
const headers = { authorization: `Bearer ${CALLER}`, "content-type": "application/json" };
const REGION = "us-west-2";
const VECTOR = [0.25, -0.5];
const VECTOR_BASE64 = "AACAPgAAAL8=";
const RESULTS = [{ index: 1, relevance_score: 0.984 }];
const LOGSTORE = "cohere-provider-routes";
const BLOCKED_TEXT = "blocked-rerank-sample";
const STAGE_DELAY_MS = 600;

const rerankCases = [
  {
    name: "azure-rerank",
    provider: "azure",
    adapter: "azure-openai",
    basePath: "/providers/cohere",
    key: "azure-rerank-resource-key",
    expectedAuth: "Bearer azure-rerank-resource-key",
    model: "production-reranker",
    path: "/providers/cohere/v2/rerank",
  },
  {
    name: "openrouter-rerank",
    provider: "openrouter",
    adapter: "openai",
    basePath: "/api/v1",
    key: "openrouter-test-key",
    expectedAuth: "Bearer openrouter-test-key",
    model: "cohere/rerank-5-fast",
    path: "/api/v1/rerank",
  },
  {
    name: "vercel-rerank",
    provider: "vercel",
    adapter: "openai",
    basePath: "/v1",
    key: "vercel-test-key",
    expectedAuth: "Bearer vercel-test-key",
    model: "cohere/rerank-v3.5",
    path: "/v1/rerank",
  },
  {
    name: "bedrock-rerank-sigv4",
    provider: "bedrock",
    adapter: "bedrock",
    basePath: "",
    key: JSON.stringify({
      auth_type: "access_key",
      access_key_id: "AKIA-E2E",
      secret_access_key: "test-signing-secret",
      region: REGION,
    }),
    expectedAuth: /^AWS4-HMAC-SHA256 Credential=AKIA-E2E\/\d{8}\/us-west-2\/bedrock\/aws4_request,/,
    model: "cohere.rerank-v3-5:0",
    path: "/model/cohere.rerank-v3-5:0/invoke",
  },
  {
    name: "bedrock-rerank-bearer",
    provider: "bedrock",
    adapter: "bedrock",
    basePath: "",
    key: JSON.stringify({ auth_type: "api_key", api_key: "bedrock-test-key", region: REGION }),
    expectedAuth: "Bearer bedrock-test-key",
    model: "cohere.rerank-v3-5:0",
    path: "/model/cohere.rerank-v3-5:0/invoke",
  },
] as const;

const nativeOverrideCases = rerankCases
  .filter((route) => route.name === "azure-rerank" || route.name === "bedrock-rerank-bearer")
  .map((route) => ({ ...route, name: `${route.name}-overrides` }));

const query = "What is the capital of France?";
const documents = ["Berlin is the capital of Germany.", "Paris is the capital of France."];
const rerankRequest = { query, documents, top_n: 1 };
const cohereRerankResponse = {
  id: "rank-01",
  results: RESULTS,
  meta: { api_version: { version: "2" }, billed_units: { search_units: 1 } },
};
const openRouterRerankResponse = {
  id: "gen-rerank-01",
  model: "cohere/rerank-5-fast",
  results: RESULTS,
  usage: { search_units: 1, total_tokens: 17, cost: 0.00001 },
};
const openAiEmbedResponse = {
  object: "list",
  model: "text-embedding-deployment",
  data: [{ object: "embedding", index: 0, embedding: VECTOR }],
  usage: { prompt_tokens: 7, total_tokens: 7 },
};

const entraTimeoutCases = [
  { name: "cohere-embed-cold-token", route: "embeddings", cohere: true, slowBody: false },
  { name: "openai-embed-cold-token", route: "embeddings", cohere: false, slowBody: false },
  { name: "cohere-rerank-cold-token", route: "rerank", cohere: true, slowBody: false },
  { name: "cohere-embed-shared-deadline", route: "embeddings", cohere: true, slowBody: true },
  { name: "cohere-rerank-shared-deadline", route: "rerank", cohere: true, slowBody: true },
] as const;

describe("Cohere retrieval through provider keys", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let entra: OpenAiUpstream | undefined;
  let unavailableEntra: OpenAiUpstream | undefined;
  let unavailableModelId: string;
  const upstreams = new Map<string, OpenAiUpstream>();

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        SLS_CRED_COHERE_AK_ID: "sls-access-key",
        SLS_CRED_COHERE_AK_SECRET: "sls-test-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "cohere-retrieval",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e",
      logstore: LOGSTORE,
      credential_ref: "cohere",
    });
    await seed.createGuardrail({
      name: "rerank-input-check",
      enabled: true,
      hook_point: "input",
      kind: "keyword",
      patterns: [{ kind: "literal", value: BLOCKED_TEXT }],
    });

    for (const route of [...rerankCases, ...nativeOverrideCases]) {
      const body = route.provider === "openrouter" ? openRouterRerankResponse : cohereRerankResponse;
      const upstream = await startOpenAiUpstream({ nonStreamBody: body });
      upstreams.set(route.name, upstream);
      const pk = await seed.createProviderKey({
        display_name: `${route.name}-key`,
        provider: route.provider,
        adapter: route.adapter,
        api_base: `${upstream.baseUrl}${route.basePath}`,
        api_key: route.key,
        ...(route.provider === "azure" ? { azure_cohere: true, api_version: "v1" } : {}),
        request: {
          default_headers: { "x-operator-test": "applied" },
          ...(route.name.endsWith("-overrides") ? {
            param_renames: {
              top_k: "top_n",
              query_alias: "query",
              documents_alias: "documents",
              model_alias: "model",
            },
            default_body_fields: { max_tokens_per_doc: 128, api_version: 1, unrelated_default: true },
          } : {}),
        },
      });
      await seed.createModel({
        display_name: route.name,
        provider: route.provider,
        model_name: route.model,
        provider_key_id: pk.id,
      });
    }

    const nativeFloatResponse = { embeddings: { float: [VECTOR] } };
    const azureCases = [
      ["azure-embed-float", { embeddings: { float: [VECTOR, [1, 0.5]] }, meta: { billed_units: { input_tokens: 37 } } }, true, {}],
      ["azure-embed-input-default", nativeFloatResponse, true, { input_type: "classification" }],
      ["azure-embed-base64", { embeddings: { base64: [VECTOR_BASE64] }, meta: { billed_units: { input_tokens: 7 } } }, true, {}],
      ["azure-openai-embed", openAiEmbedResponse, false, {}],
    ] as const;
    for (const [name, body, cohere, defaults] of azureCases) {
      const upstream = await startOpenAiUpstream({ nonStreamBody: body });
      upstreams.set(name, upstream);
      const pk = await seed.createProviderKey({
        display_name: `${name}-key`,
        provider: "azure",
        adapter: "azure-openai",
        api_base: upstream.baseUrl,
        api_key: "azure-embed-resource-key",
        ...(cohere ? { azure_cohere: true, api_version: "v1" } : {}),
        request: {
          default_headers: { "x-operator-test": "applied" },
          default_body_fields: defaults,
        },
      });
      await seed.createModel({
        display_name: name,
        provider: "azure",
        model_name: cohere ? "production-embedder" : "text-embedding-deployment",
        provider_key_id: pk.id,
      });
    }

    entra = await startOpenAiUpstream({
      responseDelayMs: STAGE_DELAY_MS,
      nonStreamBody: { access_token: "entra-token", expires_in: 3600, token_type: "Bearer" },
    });
    unavailableEntra = await startOpenAiUpstream({
      status: 503,
      errorBody: { error: "temporarily_unavailable" },
    });
    for (const testCase of [...entraTimeoutCases, {
      name: "cohere-rerank-token-error", route: "rerank", cohere: true, slowBody: false,
    }] as const) {
      const { name, route, cohere, slowBody } = testCase;
      const unavailable = name === "cohere-rerank-token-error";
      const body = route === "rerank" ? cohereRerankResponse : cohere ? nativeFloatResponse : openAiEmbedResponse;
      const upstream = await startOpenAiUpstream(slowBody ? {
        rawBodyChunks: [JSON.stringify(body)],
        rawContentType: "application/json",
        eventDelayMs: STAGE_DELAY_MS,
      } : { nonStreamBody: body });
      upstreams.set(name, upstream);
      const pk = await seed.createProviderKey({
        display_name: `${name}-key`,
        provider: "azure",
        adapter: "azure-openai",
        api_base: upstream.baseUrl,
        api_key: JSON.stringify({
          tenant_id: name,
          client_id: "e2e-client-id",
          client_secret: "e2e-client-secret",
          authority_host: (unavailable ? unavailableEntra : entra).baseUrl,
        }),
        ...(cohere ? { azure_cohere: true } : {}),
      });
      const model = await seed.createModel({
        display_name: name,
        provider: "azure",
        model_name: "production-retrieval",
        provider_key_id: pk.id,
        timeout: slowBody || unavailable ? 1000 : 350,
        retries: unavailable || (route === "rerank" && slowBody) ? 1 : 0,
        ...(unavailable ? { cooldown: { enabled: true, trigger_statuses: [503] } } : {}),
      });
      if (unavailable) unavailableModelId = model.id;
    }

    const openRouterEmbed = await startOpenAiUpstream({ nonStreamBody: openAiEmbedResponse });
    upstreams.set("openrouter-embed", openRouterEmbed);
    const openRouterKey = await seed.createProviderKey({
      display_name: "openrouter-embed-key",
      provider: "openrouter",
      adapter: "openai",
      api_base: `${openRouterEmbed.baseUrl}/api/v1`,
      api_key: "openrouter-embed-test-key",
    });
    await seed.createModel({
      display_name: "openrouter-embed",
      provider: "openrouter",
      model_name: "cohere/embed-5-fast",
      provider_key_id: openRouterKey.id,
    });

    const nvidiaEmbed = await startOpenAiUpstream({ nonStreamBody: openAiEmbedResponse });
    upstreams.set("nvidia-embed", nvidiaEmbed);
    const nvidiaKey = await seed.createProviderKey({
      display_name: "nvidia-embed-key",
      provider: "nvidia",
      adapter: "openai",
      api_base: `${nvidiaEmbed.baseUrl}/v1`,
      api_key: "nvidia-embed-test-key",
      request: { default_body_fields: { input_type: "passage" } },
    });
    await seed.createModel({
      display_name: "nvidia-embed",
      provider: "nvidia",
      model_name: "nvidia/nv-embedqa-e5-v5",
      provider_key_id: nvidiaKey.id,
    });

    const bedrockEmbeddings = [
      ["bedrock-embed", { embeddings: [VECTOR], response_type: "embeddings_floats" }],
      ["bedrock-embed-int8", { embeddings: { int8: [[7, -3]] }, response_type: "embeddings_by_type" }],
    ] as const;
    for (const [name, body] of bedrockEmbeddings) {
      const upstream = await startOpenAiUpstream({ nonStreamBody: body });
      upstreams.set(name, upstream);
      const key = await seed.createProviderKey({
        display_name: `${name}-key`,
        provider: "bedrock",
        adapter: "bedrock",
        api_base: upstream.baseUrl,
        api_key: JSON.stringify({ auth_type: "api_key", api_key: "bedrock-embed-test-key", region: REGION }),
      });
      await seed.createModel({
        display_name: name,
        provider: "bedrock",
        model_name: "cohere.embed-v4:0",
        provider_key_id: key.id,
      });
    }

    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers });
      await res.arrayBuffer();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all([
      ...[...upstreams.values()].map((server) => server.close()),
      sls?.close(),
      entra?.close(),
      unavailableEntra?.close(),
    ]);
  });

  async function send(route: string, model: string, request: Record<string, unknown>, status = 200) {
    const upstream = upstreams.get(model)!;
    const prior = upstream.receivedRequests.length;
    const response = await fetch(`${app!.proxyUrl}/v1/${route}`, {
      method: "POST",
      headers,
      body: JSON.stringify({ model, ...request }),
    });
    const text = await response.text();
    expect(response.status, text).toBe(status);
    return { response, text, sent: upstream.receivedRequests.slice(prior) };
  }

  test.for(rerankCases)("$name preserves rerank results and uses the target credential", async (route, ctx) => {
    if (!app) return ctx.skip();
    const { sent, text } = await send("rerank", route.name, rerankRequest);
    expect(sent).toHaveLength(1);
    expect(decodeURIComponent(sent[0].path)).toBe(route.path);
    if (typeof route.expectedAuth === "string") {
      expect(sent[0].headers.authorization).toBe(route.expectedAuth);
    } else {
      expect(sent[0].headers.authorization).toMatch(route.expectedAuth);
    }
    expect(sent[0].headers["api-key"]).toBeUndefined();
    expect(sent[0].headers["x-operator-test"]).toBe("applied");
    expect(JSON.parse(sent[0].body)).toEqual(
      route.adapter === "bedrock"
        ? { ...rerankRequest, api_version: 2 }
        : { ...rerankRequest, model: route.model },
    );
    expect(JSON.parse(text)).toEqual(
      route.provider === "openrouter"
        ? { ...openRouterRerankResponse, model: route.name }
        : cohereRerankResponse,
    );
  });

  test.for(nativeOverrideCases)("$name applies native controls and keeps screened text", async (route, ctx) => {
    if (!app) return ctx.skip();
    const { sent } = await send("rerank", route.name, {
      query,
      documents,
      top_k: 1,
      api_version: 3,
      query_alias: BLOCKED_TEXT,
      documents_alias: [BLOCKED_TEXT],
      model_alias: "unexpected-deployment",
    });
    expect(sent).toHaveLength(1);
    expect(JSON.parse(sent[0].body)).toEqual({
      ...rerankRequest,
      max_tokens_per_doc: 128,
      ...(route.adapter === "bedrock" ? { api_version: 2 } : { model: route.model }),
    });
    const blocked = await send("rerank", route.name, { query: BLOCKED_TEXT, documents }, 422);
    expect(blocked.sent).toHaveLength(0);
  });

  test.for(entraTimeoutCases)("$name counts Entra exchange against the model timeout", async (testCase, ctx) => {
    if (!app || !entra) return ctx.skip();
    const { name, route, slowBody } = testCase;
    const request = route === "rerank" ? rerankRequest : { input: query };
    const status = slowBody && route === "rerank" ? 502 : 504;
    const { sent } = await send(route, name, request, status);
    expect(entra.receivedRequests.filter((req) => req.path === `/${name}/oauth2/v2.0/token`)).toHaveLength(1);
    expect(sent).toHaveLength(slowBody ? 1 : 0);
    if (slowBody) expect(sent[0].headers.authorization).toBe("Bearer entra-token");
  });

  test("Foundry rerank records an Entra 503 against the model's cooldown", async (ctx) => {
    if (!app || !unavailableEntra) return ctx.skip();
    const { sent } = await send("rerank", "cohere-rerank-token-error", rerankRequest, 502);
    expect(unavailableEntra.receivedRequests).toHaveLength(2);
    expect(sent).toHaveLength(0);
    const admin = new AdminClient(app.adminUrl, app.adminKey, app.metricsUrl);
    const statuses = await admin.listModelStatuses();
    expect(statuses.find((row) => row.id === unavailableModelId)).toMatchObject({
      status: "cooldown",
      status_reason: "upstream_server_error",
    });
  });

  test("Foundry embeds texts with deployment, dimensions, overrides and reported usage", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const { response, sent, text } = await send("embeddings", "azure-embed-float", {
      input: documents,
      dimensions: 1024,
      embedding_types: ["float"],
      truncate: "NONE",
      max_tokens: 128,
      user: "ignored-by-the-native-api",
    });
    expect(sent).toHaveLength(1);
    expect(sent[0].path).toBe("/providers/cohere/v2/embed");
    expect(sent[0].headers.authorization).toBe("Bearer azure-embed-resource-key");
    expect(sent[0].headers["api-key"]).toBeUndefined();
    expect(sent[0].headers["x-operator-test"]).toBe("applied");
    expect(JSON.parse(sent[0].body)).toEqual({
      model: "production-embedder",
      texts: documents,
      output_dimension: 1024,
      input_type: "search_document",
      embedding_types: ["float"],
      truncate: "NONE",
      max_tokens: 128,
    });
    expect(JSON.parse(text)).toEqual({
      object: "list",
      model: "azure-embed-float",
      data: [
        { object: "embedding", index: 0, embedding: VECTOR },
        { object: "embedding", index: 1, embedding: [1, 0.5] },
      ],
      usage: { prompt_tokens: 37, total_tokens: 37 },
    });
    const requestId = response.headers.get("x-aisix-request-id");
    expect(requestId).toBeTruthy();
    const row = await waitForSlsLog(sls, LOGSTORE, (log) => log.get("request_id") === requestId, "Foundry embed usage");
    expect(row.get("prompt_tokens")).toBe("37");
  });

  test("Foundry embeds a single string using base64 and the requested input purpose", async (ctx) => {
    if (!app) return ctx.skip();
    const { sent, text } = await send("embeddings", "azure-embed-base64", {
      input: query,
      input_type: "search_query",
      encoding_format: "base64",
    });
    expect(sent).toHaveLength(1);
    expect(JSON.parse(sent[0].body)).toEqual({
      model: "production-embedder",
      texts: [query],
      input_type: "search_query",
      embedding_types: ["base64"],
    });
    expect(JSON.parse(text).data).toEqual([{ object: "embedding", index: 0, embedding: VECTOR_BASE64 }]);
  });

  test("Foundry uses the configured input purpose only when the caller omits it", async (ctx) => {
    if (!app) return ctx.skip();
    const fromKey = await send("embeddings", "azure-embed-input-default", { input: query });
    expect(fromKey.sent).toHaveLength(1);
    expect(JSON.parse(fromKey.sent[0].body).input_type).toBe("classification");
    const fromCaller = await send("embeddings", "azure-embed-input-default", {
      input: query,
      input_type: "search_query",
    });
    expect(fromCaller.sent).toHaveLength(1);
    expect(JSON.parse(fromCaller.sent[0].body).input_type).toBe("search_query");
  });

  test.for([
    { field: "embedding_types", extra: { embedding_types: ["float", "base64"] } },
    { field: "images", extra: { images: ["data:image/png;base64,AA=="] } },
    { field: "inputs", extra: { inputs: [{ content: [{ type: "text", text: "outside input" }] }] } },
    { field: "texts", extra: { texts: ["outside input"] } },
  ])("Foundry rejects unsupported $field before calling upstream", async ({ field, extra }, ctx) => {
    if (!app) return ctx.skip();
    const { sent, text } = await send("embeddings", "azure-embed-float", { input: query, ...extra }, 400);
    expect(JSON.parse(text).error.message).toContain(field);
    expect(sent).toHaveLength(0);
  });

  test("an Azure key without the opt-in keeps its OpenAI embeddings route", async (ctx) => {
    if (!app) return ctx.skip();
    const { sent, text } = await send("embeddings", "azure-openai-embed", { input: query });
    expect(sent).toHaveLength(1);
    expect(sent[0].path).toBe("/openai/deployments/text-embedding-deployment/embeddings?api-version=2024-10-21");
    expect(sent[0].headers["api-key"]).toBe("azure-embed-resource-key");
    expect(sent[0].headers.authorization).toBeUndefined();
    expect(JSON.parse(sent[0].body)).toEqual({ model: "text-embedding-deployment", input: query });
    expect(JSON.parse(text)).toEqual({ ...openAiEmbedResponse, model: "azure-openai-embed" });

    const rejected = await send("rerank", "azure-openai-embed", rerankRequest, 400);
    expect(rejected.sent).toHaveLength(0);
  });

  test("OpenRouter embeddings keep the documented input_type", async (ctx) => {
    if (!app) return ctx.skip();
    const { sent, text } = await send("embeddings", "openrouter-embed", {
      input: query,
      input_type: "search_query",
    });
    expect(sent).toHaveLength(1);
    expect(sent[0].path).toBe("/api/v1/embeddings");
    expect(sent[0].headers.authorization).toBe("Bearer openrouter-embed-test-key");
    expect(JSON.parse(sent[0].body)).toEqual({
      model: "cohere/embed-5-fast",
      input: query,
      input_type: "search_query",
    });
    expect(JSON.parse(text)).toEqual({ ...openAiEmbedResponse, model: "openrouter-embed" });
  });

  test("any other OpenAI-compatible upstream takes input_type and embedding_types from the caller, then from its key", async (ctx) => {
    if (!app) return ctx.skip();
    const own = { input_type: "query", embedding_types: ["float"] };
    const fromCaller = await send("embeddings", "nvidia-embed", { input: query, ...own });
    expect(JSON.parse(fromCaller.sent[0].body)).toEqual({ model: "nvidia/nv-embedqa-e5-v5", input: query, ...own });
    const fromKey = await send("embeddings", "nvidia-embed", { input: query });
    expect(JSON.parse(fromKey.sent[0].body).input_type).toBe("passage");
  });

  test.for(["float", "base64"])("Bedrock Cohere Embed v4 returns %s and forwards text parameters", async (encoding, ctx) => {
    if (!app) return ctx.skip();
    const { sent, text } = await send("embeddings", "bedrock-embed", {
      input: query,
      input_type: "search_query",
      encoding_format: encoding,
      dimensions: 1024,
      truncate: "NONE",
      max_tokens: 128,
    });
    expect(sent).toHaveLength(1);
    expect(decodeURIComponent(sent[0].path)).toBe("/model/cohere.embed-v4:0/invoke");
    expect(sent[0].headers.authorization).toBe("Bearer bedrock-embed-test-key");
    expect(JSON.parse(sent[0].body)).toEqual({
      texts: [query],
      input_type: "search_query",
      embedding_types: ["float"],
      output_dimension: 1024,
      truncate: "NONE",
      max_tokens: 128,
    });
    expect(JSON.parse(text).data).toEqual([
      { object: "embedding", index: 0, embedding: encoding === "float" ? VECTOR : VECTOR_BASE64 },
    ]);
  });

  test.for([
    { type: "float", model: "bedrock-embed", vector: VECTOR_BASE64 },
    { type: "int8", model: "bedrock-embed-int8", vector: [7, -3] },
  ])("Bedrock Cohere Embed v4 keeps native $type while applying the client encoding to floats", async (embedding, ctx) => {
    if (!app) return ctx.skip();
    const { sent, text } = await send("embeddings", embedding.model, {
      input: query,
      encoding_format: "base64",
      embedding_types: [embedding.type],
    });
    expect(sent).toHaveLength(1);
    expect(JSON.parse(sent[0].body)).toEqual({
      texts: [query],
      input_type: "search_document",
      embedding_types: [embedding.type],
    });
    expect(JSON.parse(text).data).toEqual([{ object: "embedding", index: 0, embedding: embedding.vector }]);
  });
});
