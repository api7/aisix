import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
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

// E2E: /v1/rerank against NVIDIA's ranking API, whose request and answer are
// not the ones `/v1/rerank` clients write and read:
//
//   { model, query: {text}, passages: [{text?, image?}], truncate? }
//   { rankings: [{index, logit}], usage: {prompt_tokens, total_tokens} }
//
// A self-hosted NIM serves it at `/v1/ranking` and refuses any field beyond
// those four; the hosted API serves it at a full per-model URL. `top_n` has
// no slot there, so the gateway applies it to the answer.
//
// References:
// <https://docs.nvidia.com/nim/nemo-retriever/reranking/latest/reference.html>,
// <https://build.nvidia.com/nvidia/nemotron-3_5-rerank-8b.md>

const CALLER = "sk-rerank-nvidia";
const headers = { authorization: `Bearer ${CALLER}`, "content-type": "application/json" };
const CREDENTIAL_REF = "rerank_nvidia";
const LOGSTORE = "rerank-nvidia";
const UPSTREAM_MODEL = "nvidia/nemotron-3.5-rerank-8b";
const HOSTED_PATH = `/v1/retrieval/${UPSTREAM_MODEL}/reranking`;
const IMAGE = "data:image/png;base64,AA==";

const SELF_HOSTED = "nim-self-hosted";
const HOSTED = "nim-hosted";
const MALFORMED = "nim-malformed";
const GROUP = "rerank-group";
const LIMITED = "nim-limited";
const GUARDED = "nim-guarded";
const GUARDED_RELAY = "jina-guarded";

describe("rerank e2e: NVIDIA ranking upstreams", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let nim: OpenAiUpstream;
  let malformed: OpenAiUpstream;
  let failing: OpenAiUpstream;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    nim = await startOpenAiUpstream({
      nonStreamBody: {
        // Out of order, so the answer's order is the gateway's.
        rankings: [
          { index: 0, logit: -2.783203125 },
          { index: 1, logit: 0.5 },
          { index: 2, logit: 6.25 },
        ],
        usage: { prompt_tokens: 161, total_tokens: 161 },
      },
    });
    malformed = await startOpenAiUpstream({ nonStreamBody: { usage: { prompt_tokens: 1 } } });
    failing = await startOpenAiUpstream({ status: 503, errorBody: { error: { message: "down" } } });
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-rerank-nvidia",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    const model = async (name: string, provider: string, apiBase: string, extra = {}) => {
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        api_key: "nvapi-mock",
        provider,
        adapter: "openai",
        api_base: apiBase,
      });
      return seed.createModel({
        display_name: name,
        provider,
        model_name: UPSTREAM_MODEL,
        provider_key_id: pk.id,
        ...extra,
      });
    };
    await model(SELF_HOSTED, "nvidia", `${nim.baseUrl}/v1`);
    await model(HOSTED, "nvidia", `${nim.baseUrl}${HOSTED_PATH}`);
    await model(MALFORMED, "nvidia", malformed.baseUrl);
    await model(LIMITED, "nvidia", nim.baseUrl, { rate_limit: { tpm: 100 } });
    await model("jina-failing", "jina", failing.baseUrl);
    const guarded = await model(GUARDED, "nvidia", nim.baseUrl);
    const relayed = await model(GUARDED_RELAY, "jina", nim.baseUrl);
    for (const guardrail of [
      {
        name: "rerank-mask",
        kind: "pii",
        custom_patterns: [
          { name: "badge", regex: "badge-\\d+", action: "mask", replacement: "***" },
        ],
      },
      { name: "rerank-block", kind: "keyword", patterns: ["forbidden", 'say "no"'].map((value) => ({ kind: "literal", value })) },
    ]) {
      const { id } = await seed.createGuardrail(
        { enabled: true, hook_point: "input", ...guardrail },
        { attach: false },
      );
      await seed.attachGuardrailToModel(id, guarded.id);
      await seed.attachGuardrailToModel(id, relayed.id);
    }
    await seed.createModel({
      display_name: GROUP,
      routing: {
        strategy: "failover",
        targets: [{ model: "jina-failing" }, { model: SELF_HOSTED }],
      },
    });
    // Seeded last: the key authenticating implies the whole set is live.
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
    await Promise.all([nim, malformed, failing].map((u) => u?.close()));
    await sls?.close();
  });

  const rerank = async (body: Record<string, unknown>) => {
    const res = await fetch(`${app!.proxyUrl}/v1/rerank`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });
    return {
      status: res.status,
      requestId: res.headers.get("x-aisix-request-id"),
      body: JSON.parse(await res.text()),
    };
  };

  test("a self-hosted NIM is sent only its own fields and answers as a rerank", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const before = nim.receivedRequests.length;
    const res = await rerank({
      model: SELF_HOSTED,
      query: "which way should i go?",
      documents: ["two roads", { text: "a wood", image: IMAGE, id: "d2" }, { title: "the road" }],
      top_n: 2,
      truncate: "END",
      return_documents: true,
      user: "u-1",
    });
    expect(res.status).toBe(200);
    expect(res.body).toEqual({
      results: [
        { index: 2, relevance_score: 6.25, document: { text: '{"title":"the road"}' } },
        { index: 1, relevance_score: 0.5, document: { text: "a wood" } },
      ],
      usage: { prompt_tokens: 161, total_tokens: 161 },
    });

    const sent = nim.receivedRequests.slice(before);
    expect(sent.map((r) => [r.method, r.path])).toEqual([["POST", "/v1/ranking"]]);
    expect(sent[0]!.headers["authorization"]).toBe("Bearer nvapi-mock");
    expect(JSON.parse(sent[0]!.body)).toEqual({
      model: UPSTREAM_MODEL,
      query: { text: "which way should i go?" },
      passages: [{ text: "two roads" }, { text: "a wood", image: IMAGE }, { text: '{"title":"the road"}' }],
      truncate: "END",
    });

    const row = await waitForSlsLog(
      sls,
      LOGSTORE,
      (log) => log.get("request_id") === res.requestId,
      "a usage row for the self-hosted rerank",
    );
    expect(row.get("requested_model")).toBe(SELF_HOSTED);
    expect(row.get("operation")).toBe("rerank");
    expect(Number(row.get("prompt_tokens"))).toBe(161);
    expect(Number(row.get("total_tokens"))).toBe(161);
  });

  test("a full hosted URL is called as configured", async (ctx) => {
    if (!app) return ctx.skip();
    const before = nim.receivedRequests.length;
    const res = await rerank({
      model: HOSTED,
      query: { text: "q" },
      documents: ["a", "b", "c"],
      return_documents: false,
    });
    expect(res.status).toBe(200);
    expect(res.body.results).toEqual([
      { index: 2, relevance_score: 6.25 },
      { index: 1, relevance_score: 0.5 },
      { index: 0, relevance_score: -2.783203125 },
    ]);
    const sent = nim.receivedRequests.slice(before);
    expect(sent.map((r) => r.path)).toEqual([HOSTED_PATH]);
    expect(JSON.parse(sent[0]!.body)).toEqual({
      model: UPSTREAM_MODEL,
      query: { text: "q" },
      passages: [{ text: "a" }, { text: "b" }, { text: "c" }],
    });
  });

  test("a group falls over from another rerank provider with the caller's own request", async (ctx) => {
    if (!app) return ctx.skip();
    const failed = failing.receivedRequests.length;
    const before = nim.receivedRequests.length;
    const res = await rerank({ model: GROUP, query: "q", documents: ["a", "b", "c"], top_n: 1 });
    expect(res.status).toBe(200);
    expect(res.body.results).toEqual([{ index: 2, relevance_score: 6.25, document: { text: "c" } }]);
    expect(JSON.parse(failing.receivedRequests[failed]!.body)).toEqual({
      model: UPSTREAM_MODEL,
      query: "q",
      documents: ["a", "b", "c"],
      top_n: 1,
    });
    expect(nim.receivedRequests.slice(before).map((r) => r.path)).toEqual(["/v1/ranking"]);
  });

  test("a top_n that is not a positive integer is refused before the upstream", async (ctx) => {
    if (!app) return ctx.skip();
    const before = nim.receivedRequests.length;
    const res = await rerank({ model: SELF_HOSTED, query: "q", documents: ["a"], top_n: 0 });
    expect(res.status).toBe(400);
    expect(res.body.error.type).toBe("invalid_request_error");
    expect(res.body.error.message).toContain("top_n");
    expect(nim.receivedRequests.length).toBe(before);
  });

  test("guardrails read everything the conversion sends as text", async (ctx) => {
    if (!app) return ctx.skip();
    const before = nim.receivedRequests.length;
    for (const refused of [
      { query: { text: "forbidden" }, documents: ["a"] },
      { query: { text: "q", note: "forbidden" }, documents: ["a"] },
      { query: "q", documents: [{ title: "forbidden" }] },
      // Neither a data URL prefix nor a JSON escape hides text.
      { query: "q", documents: [{ title: "data:;base64,forbidden" }] },
      { query: { text: 'say "no"', note: "" }, documents: ["a"] },
      // A key cannot be masked, so a mask rule refuses it.
      { query: "q", documents: [{ "badge-7": "clean" }] },
    ]) {
      expect((await rerank({ model: GUARDED, ...refused })).status, JSON.stringify(refused)).toBe(422);
    }
    expect(nim.receivedRequests.length).toBe(before);

    const res = await rerank({
      model: GUARDED,
      query: { text: "who is badge-1" },
      documents: [{ title: "badge-2" }, { image: IMAGE }, "clean"],
    });
    expect(res.status).toBe(200);
    expect(JSON.parse(nim.receivedRequests[before]!.body)).toEqual({
      model: UPSTREAM_MODEL,
      query: { text: "who is ***" },
      passages: [{ text: '{"title":"***"}' }, { image: IMAGE }, { text: "clean" }],
    });
  });

  test("guardrails read the fields beside a document's text or image, which other providers are sent", async (ctx) => {
    if (!app) return ctx.skip();
    const before = nim.receivedRequests.length;
    for (const document of [
      { text: "clean", title: "forbidden" },
      { image: IMAGE, title: "forbidden" },
      { text: "clean", meta: { tags: ["forbidden"] } },
    ]) {
      const res = await rerank({ model: GUARDED_RELAY, query: "q", documents: [document] });
      expect(res.status, JSON.stringify(document)).toBe(422);
    }
    expect(nim.receivedRequests.length).toBe(before);

    const res = await rerank({
      model: GUARDED_RELAY,
      query: "q",
      documents: [
        { text: "badge-1", title: "badge-2" },
        { image: IMAGE, title: "badge-3" },
      ],
    });
    expect(res.status).toBe(200);
    expect(JSON.parse(nim.receivedRequests[before]!.body).documents).toEqual([
      { text: "***", title: "***" },
      { image: IMAGE, title: "***" },
    ]);
  });

  test("a 200 without rankings is one failed call, not an empty answer", async (ctx) => {
    if (!app) return ctx.skip();
    const before = malformed.receivedRequests.length;
    const res = await rerank({ model: MALFORMED, query: "q", documents: ["a"] });
    expect(res.status).toBe(502);
    expect(malformed.receivedRequests.length).toBe(before + 1);
  });

  test("the reported tokens spend the model's token limit", async (ctx) => {
    if (!app) return ctx.skip();
    await awaitWindowHeadroom();
    const body = { model: LIMITED, query: "q", documents: ["a", "b", "c"] };
    expect((await rerank(body)).status).toBe(200);
    expect((await rerank(body)).status).toBe(429);
  });
});
