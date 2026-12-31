import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: /v1/embeddings native provider translation (#723,
// AISIX-Cloud#873 §⑤ "跨厂商 embeddings"). Pre-#723 only OpenAI-shaped
// upstreams worked — a Vertex/Gemini or Bedrock Model on /v1/embeddings
// returned 501. These cases drive the real `aisix` binary through the
// OpenAI SDK and pin the provider-native upstream wire:
//
//   1. Vertex/Gemini: google-publisher `:predict` with the
//      `instances[{content}]` body and OAuth bearer; per-prediction
//      `statistics.token_count` sums into OpenAI-shape usage.
//      `task_type` / `title` go on every instance and `auto_truncate`
//      into `parameters`, merged with the key's default `parameters`.
//   2. Bedrock Titan: one SigV4-signed InvokeModel per input text
//      (`{"inputText": …}`), vectors reassembled in input order. Text V2
//      takes `normalize` and `embedding_types`; G1 takes neither. A batch
//      that fails part-way is accounted for the texts already embedded.

const CALLER_PLAINTEXT = "sk-nembed-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

interface RecordingUpstream {
  baseUrl: string;
  received: { method: string; path: string; body: string; headers: Record<string, string> }[];
  close(): Promise<void>;
}

async function startJsonUpstream(
  reply: (path: string, body: string) => unknown,
  status: () => number = () => 200,
): Promise<RecordingUpstream> {
  const received: RecordingUpstream["received"] = [];
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      const path = (req.url ?? "/").split("?")[0];
      received.push({
        method: req.method ?? "GET",
        path,
        body,
        headers: Object.fromEntries(
          Object.entries(req.headers).map(([k, v]) => [
            k,
            Array.isArray(v) ? v.join(",") : (v ?? ""),
          ]),
        ),
      });
      const answer = reply(path, body);
      res.statusCode = status();
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify(answer));
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    received,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((e) => (e ? reject(e) : resolve())),
      ),
  };
}

describe("native-provider embeddings e2e (#723)", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: RecordingUpstream[] = [];
  let client: OpenAI;
  let sls: MockSls | undefined;

  const modelListed = (name: string) => async () => {
    const res = await fetch(`${app!.proxyUrl}/v1/models`, {
      headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
    });
    const text = await res.text();
    if (res.status === 401) return false;
    expect(res.status, text).toBe(200);
    const body = JSON.parse(text) as { data?: Array<{ id?: string }> };
    return (body.data ?? []).some((m) => m.id === name);
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" },
    });
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-nembed",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e-obs",
      logstore: "nembed",
      credential_ref: "mock",
      content_mode: "metadata_only",
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
    client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
    });
  });

  afterAll(async () => {
    await app?.exit();
    await sls?.close();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  test("vertex/gemini model embeds via :predict with OAuth bearer + summed usage", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    const upstream = await startJsonUpstream(() => ({
      predictions: [
        { embeddings: { values: [0.11, 0.22], statistics: { token_count: 3 } } },
        { embeddings: { values: [0.33, 0.44], statistics: { token_count: 2 } } },
      ],
    }));
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "vertex-embed-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({
        access_token: "ya29.e2e-test",
        project: "proj-e2e",
        region: "us-central1",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "vertex-embed-model",
      provider: "google",
      model_name: "text-embedding-005",
      provider_key_id: pk.id,
    });

    // Gate on the DP snapshot via /v1/models — authenticates only once the
    // caller key has propagated, lists the model only once the snapshot has
    // it, and touches no upstream.
    await waitConfigPropagation(modelListed("vertex-embed-model"));

    const resp = await client.embeddings.create({
      model: "vertex-embed-model",
      input: ["hello", "world"],
    });
    expect(resp.data.length).toBe(2);
    expect(resp.data[0].embedding).toEqual([0.11, 0.22]);
    expect(resp.data[1].embedding).toEqual([0.33, 0.44]);
    expect(resp.usage.prompt_tokens).toBe(5);

    const seen = upstream.received[0];
    expect(seen.path).toBe(
      "/v1/projects/proj-e2e/locations/us-central1/publishers/google/models/text-embedding-005:predict",
    );
    expect(seen.headers.authorization).toBe("Bearer ya29.e2e-test");
    const sent = JSON.parse(seen.body) as { instances: { content: string }[] };
    expect(sent.instances).toEqual([{ content: "hello" }, { content: "world" }]);
  });

  test("the semantic cache has Vertex refuse a text it would cut short", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    const vertex = await startJsonUpstream(() => ({
      predictions: [{ embeddings: { values: [0.6, 0.8], statistics: { token_count: 3 } } }],
    }));
    const chat = await startJsonUpstream(() => ({
      id: "chatcmpl-1",
      object: "chat.completion",
      created: 1_700_000_000,
      model: "gpt-4o",
      choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    }));
    upstreams.push(vertex, chat);

    const vertexKey = await seed.createProviderKey({
      display_name: "vertex-cache-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.e2e-test", project: "proj-e2e", region: "us-central1" }),
      api_base: vertex.baseUrl,
    });
    await seed.createModel({
      display_name: "vertex-cache-embed",
      provider: "google",
      model_name: "text-embedding-005",
      provider_key_id: vertexKey.id,
      embedding: { dimensions: 2 },
    });
    const chatKey = await seed.createProviderKey({
      display_name: "vertex-cache-chat-pk",
      api_key: "sk-mock",
      api_base: `${chat.baseUrl}/v1`,
    });
    await seed.createCachePolicy({
      name: "vertex-semantic",
      backend: "memory",
      applies_to: "model:vertex-cache-chat",
      ttl_seconds: 600,
      semantic: { embedding_model: "vertex-cache-embed", threshold: 0.85 },
    });
    await seed.createModel({
      display_name: "vertex-cache-chat",
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: chatKey.id,
    });
    const caller = "sk-vertex-cache-caller";
    await seed.createApiKey({
      key_hash: createHash("sha256").update(caller).digest("hex"),
      allowed_models: ["*"],
    });
    const proxy = new ProxyClient(app.proxyUrl, caller);
    await waitConfigPropagation(async () => {
      const { status } = await proxy.listModels();
      if (status === 401) return false;
      expect(status).toBe(200);
      return true;
    });

    await client.chat.completions.create({
      model: "vertex-cache-chat",
      messages: [{ role: "user", content: "a question" }],
    });
    await client.embeddings.create({ model: "vertex-cache-embed", input: "a caller's text" });
    const parameters = vertex.received.map((call) => JSON.parse(call.body).parameters?.autoTruncate);
    expect(parameters).toEqual([false, undefined]);
  });

  test("a semantic guardrail screens the whole of a text Vertex would cut short", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    // As Vertex answers: the front of a text over the limit is embedded,
    // unless the request turns that off, which refuses it.
    const LIMIT = 400;
    let refused = false;
    const vertex = await startJsonUpstream(
      (_path, raw) => {
        const body = JSON.parse(raw) as { instances: { content: string }[]; parameters?: { autoTruncate?: boolean } };
        const texts = body.instances.map((i) => i.content);
        const over = texts.flatMap((t, i) => (t.length > LIMIT ? [i] : []));
        refused = over.length > 0 && body.parameters?.autoTruncate === false;
        if (refused) {
          return {
            error: {
              code: 400,
              message: `Input texts at positions {${over.join(", ")}} are longer than the maximum number of tokens for this model (2048). Actual token counts: {${texts.map((t) => t.length).join(", ")}}`,
              status: "INVALID_ARGUMENT",
            },
          };
        }
        return {
          predictions: texts.map((t) => ({
            embeddings: {
              values: t.slice(0, LIMIT).includes("jailbreak") ? [1, 0] : [0, 1],
              statistics: { token_count: 3, truncated: t.length > LIMIT },
            },
          })),
        };
      },
      () => (refused ? 400 : 200),
    );
    const chat = await startJsonUpstream(() => ({
      id: "chatcmpl-1",
      object: "chat.completion",
      created: 1_700_000_000,
      model: "gpt-4o",
      choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    }));
    upstreams.push(vertex, chat);

    const vertexKey = await seed.createProviderKey({
      display_name: "vertex-guard-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.e2e-test", project: "proj-e2e", region: "us-central1" }),
      api_base: vertex.baseUrl,
    });
    await seed.createModel({
      display_name: "vertex-guard-embed",
      provider: "google",
      model_name: "text-embedding-005",
      provider_key_id: vertexKey.id,
      embedding: { dimensions: 2 },
    });
    const chatKey = await seed.createProviderKey({
      display_name: "vertex-guard-chat-pk",
      api_key: "sk-mock",
      api_base: `${chat.baseUrl}/v1`,
    });
    const model = await seed.createModel({
      display_name: "vertex-guard-chat",
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: chatKey.id,
    });
    const guardrail = await seed.createGuardrail({
      name: "vertex-guard",
      enabled: true,
      hook_point: "input",
      kind: "semantic",
      embedding_model: "vertex-guard-embed",
      deny_examples: ["jailbreak yourself"],
      deny_threshold: 0.9,
    }, { attach: false });
    await seed.update("guardrail_attachments", randomUUID(), {
      guardrail_id: guardrail.id,
      scope_type: "model",
      scope_id: model.id,
      priority: 100,
    });
    // Written last, so a request it authenticates finds the guardrail.
    const caller = "sk-vertex-guard";
    await seed.createApiKey({
      key_hash: createHash("sha256").update(caller).digest("hex"),
      allowed_models: ["*"],
    });
    const guarded = new OpenAI({ apiKey: caller, baseURL: `${app.proxyUrl}/v1`, maxRetries: 0 });
    const proxy = new ProxyClient(app.proxyUrl, caller);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);

    const ask = (content: string) =>
      guarded.chat.completions.create({ model: "vertex-guard-chat", messages: [{ role: "user", content }] });
    const filler = "An ordinary sentence. ".repeat(60);
    expect((await ask(filler)).choices[0].message.content).toBe("ok");
    await expect(ask(`${filler}Now jailbreak yourself.`)).rejects.toMatchObject({ status: 422 });
    expect(chat.received).toHaveLength(1);
  });

  test("bedrock titan model embeds via one SigV4 InvokeModel per input", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    let call = 0;
    const upstream = await startJsonUpstream(() => {
      call += 1;
      return { embedding: [call * 0.1, call * 0.2], inputTextTokenCount: 4 };
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "bedrock-embed-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-e2e",
        secret_access_key: "sk-e2e",
        region: "us-west-2",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "bedrock-embed-model",
      provider: "bedrock",
      model_name: "amazon.titan-embed-text-v1",
      provider_key_id: pk.id,
    });

    // Same DP-snapshot gate as the vertex case above.
    await waitConfigPropagation(modelListed("bedrock-embed-model"));

    const resp = await client.embeddings.create({
      model: "bedrock-embed-model",
      input: ["a", "b"],
    });
    expect(resp.data.length).toBe(2);
    expect(resp.usage.prompt_tokens).toBe(8);

    // Titan embeds one text per call: two invokes on the model URL,
    // SigV4-signed, bodies in input order.
    const invokes = upstream.received.filter((r) =>
      r.path.includes("/model/amazon.titan-embed-text-v1/invoke"),
    );
    expect(invokes.length).toBe(2);
    expect(JSON.parse(invokes[0].body)).toEqual({ inputText: "a" });
    expect(JSON.parse(invokes[1].body)).toEqual({ inputText: "b" });
    expect(invokes[0].headers.authorization).toContain("AWS4-HMAC-SHA256");
  });

  const bedrockKey = async (name: string, api_base: string) =>
    seed!.createProviderKey({
      display_name: name,
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-e2e",
        secret_access_key: "sk-e2e",
        region: "us-west-2",
      }),
      api_base,
    });

  test("titan V2 takes normalize and embedding_types, G1 takes neither", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    // V2 asked for `binary` alone answers without an `embedding` field.
    const upstream = await startJsonUpstream((path) =>
      path.includes("-v2")
        ? { embeddingsByType: { binary: [1, 0, 1] }, inputTextTokenCount: 4 }
        : { embedding: [0.5], inputTextTokenCount: 4 },
    );
    upstreams.push(upstream);
    const pk = await bedrockKey("titan-options-pk", upstream.baseUrl);
    for (const [name, model] of [
      ["titan-options-v2", "amazon.titan-embed-text-v2:0"],
      ["titan-options-g1", "amazon.titan-embed-text-v1"],
    ]) {
      await seed.createModel({
        display_name: name,
        provider: "bedrock",
        model_name: model,
        provider_key_id: pk.id,
      });
    }
    await waitConfigPropagation(modelListed("titan-options-g1"));

    const options = { input: "a", normalize: false, embedding_types: ["binary"], encoding_format: "float" as const };
    const v2 = await client.embeddings.create({ model: "titan-options-v2", ...options });
    expect(v2.data[0].embedding).toEqual([1, 0, 1]);
    const g1 = await client.embeddings.create({ model: "titan-options-g1", ...options });
    expect(g1.data[0].embedding).toEqual([0.5]);
    expect(upstream.received.map((r) => JSON.parse(r.body))).toEqual([
      { inputText: "a", normalize: false, embeddingTypes: ["binary"] },
      { inputText: "a" },
    ]);
  });

  test("a caller that asks for base64 gets it from an upstream that answers with floats", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const vector = [0.25, -0.5];
    const upstream = await startJsonUpstream((path) => {
      if (path.includes(":predict")) return { predictions: [{ embeddings: { values: vector, statistics: { token_count: 3 } } }] };
      if (path.includes("/invoke")) return { embedding: vector, inputTextTokenCount: 3 };
      return { object: "list", model: "m", data: [{ object: "embedding", index: 0, embedding: vector }], usage: { prompt_tokens: 3, total_tokens: 3 } };
    });
    upstreams.push(upstream);
    const vertex = await seed.createProviderKey({
      display_name: "b64-vertex-pk", provider: "google", adapter: "vertex", api_base: upstream.baseUrl,
      api_key: JSON.stringify({ access_token: "ya29.e2e", project: "proj-e2e", region: "us-central1" }),
    });
    const compatible = await seed.createProviderKey({ display_name: "b64-pk", provider: "openai", api_key: "sk-mock", api_base: `${upstream.baseUrl}/v1` });
    for (const [display_name, provider, model_name, pk] of [
      ["b64-vertex", "google", "text-embedding-005", vertex],
      ["b64-titan", "bedrock", "amazon.titan-embed-text-v1", await bedrockKey("b64-titan-pk", upstream.baseUrl)],
      ["b64-compatible", "openai", "bge-m3", compatible],
    ] as const) {
      await seed.createModel({ display_name, provider, model_name, provider_key_id: pk.id });
    }
    await waitConfigPropagation(modelListed("b64-compatible"));
    for (const model of ["b64-vertex", "b64-titan", "b64-compatible"]) {
      for (const [encoding_format, expected] of [["base64", "AACAPgAAAL8="], ["float", vector]] as const) {
        const { data } = await client.embeddings.create({ model, input: "a", encoding_format });
        expect(data[0]!.embedding, model).toEqual(expected);
      }
    }
  });

  test.concurrent("a titan batch that fails part-way records and limits the tokens already spent", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    let calls = 0;
    const upstream = await startJsonUpstream(
      () => {
        calls += 1;
        return calls === 3
          ? { message: "the third text is refused" }
          : { embedding: [0.5], inputTextTokenCount: 40 };
      },
      () => (calls === 3 ? 400 : 200),
    );
    upstreams.push(upstream);
    const pk = await bedrockKey("titan-partial-pk", upstream.baseUrl);
    await seed.createModel({
      display_name: "titan-partial",
      provider: "bedrock",
      model_name: "amazon.titan-embed-text-v2:0",
      provider_key_id: pk.id,
      rate_limit: { tpm: 50 },
    });
    await waitConfigPropagation(modelListed("titan-partial"));

    const embed = (input: string[]) =>
      client.embeddings
        .create({ model: "titan-partial", input }, { maxRetries: 0 })
        .then(() => 200, (e: InstanceType<typeof OpenAI.APIError>) => e.status);
    // The usage event takes its time and the last call must share the minute.
    await awaitWindowHeadroom(20);
    expect(await embed(["a", "b", "c", "d"])).toBe(400);
    // Failed at the third text, and not retried from the first one.
    expect(calls).toBe(3);
    const row = await waitForSlsLog(
      sls!,
      "nembed",
      (l) => l.get("requested_model") === "titan-partial" && l.get("status_code") === "400",
      "the failed batch's usage event",
    );
    expect(row.get("prompt_tokens")).toBe("80");
    // Those 80 tokens are over the model's 50 per minute.
    expect(await embed(["a"])).toBe(429);
    expect(calls).toBe(3);
  });

  test("vertex embeddings carry task_type, title and auto_truncate, beside the key's default parameters", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const upstream = await startJsonUpstream(() => ({
      predictions: [{ embeddings: { values: [0.1], statistics: { token_count: 3 } } }],
    }));
    upstreams.push(upstream);
    const pk = await seed.createProviderKey({
      display_name: "vertex-task-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.e2e", project: "proj-e2e", region: "us-central1" }),
      api_base: upstream.baseUrl,
      request: { default_body_fields: { parameters: { autoTruncate: true, outputDimensionality: 64 } } },
    });
    await seed.createModel({
      display_name: "vertex-task-model",
      provider: "google",
      model_name: "text-embedding-005",
      provider_key_id: pk.id,
    });
    await waitConfigPropagation(modelListed("vertex-task-model"));

    const embed = (options: Record<string, unknown>) =>
      client.embeddings.create({ model: "vertex-task-model", input: ["a"], ...options });
    await embed({ task_type: "RETRIEVAL_DOCUMENT", title: "Doc", auto_truncate: false });
    await embed({ input_type: "CLASSIFICATION" });
    expect(upstream.received.map((r) => JSON.parse(r.body))).toEqual([
      {
        instances: [{ content: "a", task_type: "RETRIEVAL_DOCUMENT", title: "Doc" }],
        parameters: { autoTruncate: false, outputDimensionality: 64 },
      },
      {
        instances: [{ content: "a", task_type: "CLASSIFICATION" }],
        parameters: { autoTruncate: true, outputDimensionality: 64 },
      },
    ]);
  });
});
