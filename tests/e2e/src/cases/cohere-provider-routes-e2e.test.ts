import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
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

describe("Cohere retrieval through provider keys", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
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

    for (const route of rerankCases) {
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
        request: { default_headers: { "x-operator-test": "applied" } },
      });
      await seed.createModel({
        display_name: route.name,
        provider: route.provider,
        model_name: route.model,
        provider_key_id: pk.id,
      });
    }

    const azureCases = [
      ["azure-embed-float", { embeddings: { float: [VECTOR, [1, 0.5]] }, meta: { billed_units: { input_tokens: 37 } } }, true],
      ["azure-embed-base64", { embeddings: { base64: [VECTOR_BASE64] }, meta: { billed_units: { input_tokens: 7 } } }, true],
      ["azure-openai-embed", openAiEmbedResponse, false],
    ] as const;
    for (const [name, body, cohere] of azureCases) {
      const upstream = await startOpenAiUpstream({ nonStreamBody: body });
      upstreams.set(name, upstream);
      const pk = await seed.createProviderKey({
        display_name: `${name}-key`,
        provider: "azure",
        adapter: "azure-openai",
        api_base: upstream.baseUrl,
        api_key: "azure-embed-resource-key",
        ...(cohere ? { azure_cohere: true, api_version: "v1" } : {}),
        request: { default_headers: { "x-operator-test": "applied" } },
      });
      await seed.createModel({
        display_name: name,
        provider: "azure",
        model_name: cohere ? "production-embedder" : "text-embedding-deployment",
        provider_key_id: pk.id,
      });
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

    const bedrockEmbed = await startOpenAiUpstream({
      nonStreamBody: { embeddings: [VECTOR], response_type: "embeddings_floats" },
    });
    upstreams.set("bedrock-embed", bedrockEmbed);
    const bedrockKey = await seed.createProviderKey({
      display_name: "bedrock-embed-key",
      provider: "bedrock",
      adapter: "bedrock",
      api_base: bedrockEmbed.baseUrl,
      api_key: JSON.stringify({ auth_type: "api_key", api_key: "bedrock-embed-test-key", region: REGION }),
    });
    await seed.createModel({
      display_name: "bedrock-embed",
      provider: "bedrock",
      model_name: "cohere.embed-v4:0",
      provider_key_id: bedrockKey.id,
    });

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
    await Promise.all([...upstreams.values()].map((server) => server.close()));
    await sls?.close();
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
});
