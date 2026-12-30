import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a JSON endpoint called without `Content-Type: application/json`. The
// gateway never parses such a body, so its 400 names the header the request
// lacks rather than calling the JSON invalid. A body that is not JSON is
// still reported as one.

const CALLER = "sk-json-content-type-caller";
const MODEL = "json-content-type";
const MESSAGES = [{ role: "user", content: "hi" }];

const ENDPOINTS: Array<[string, object]> = [
  ["/v1/chat/completions", { model: MODEL, messages: MESSAGES }],
  ["/v1/messages", { model: MODEL, max_tokens: 16, messages: MESSAGES }],
  ["/v1/messages/count_tokens", { model: MODEL, messages: MESSAGES }],
  ["/v1/responses", { model: MODEL, input: "hi" }],
  ["/v1/responses/input_tokens", { model: MODEL, input: "hi" }],
  ["/v1/completions", { model: MODEL, prompt: "hi" }],
  ["/v1/embeddings", { model: MODEL, input: "hi" }],
  ["/v1/rerank", { model: MODEL, query: "q", documents: ["a"] }],
  ["/v1/images/generations", { model: MODEL, prompt: "a cat" }],
  ["/v1/audio/speech", { model: MODEL, input: "hello", voice: "alloy" }],
  ["/v1/videos", { model: MODEL, prompt: "a boat" }],
  [`/v1beta/models/${MODEL}:generateContent`, { contents: [{ parts: [{ text: "hi" }] }] }],
];

describe("JSON endpoints name a missing or wrong Content-Type", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "json-content-type-pk",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
    });
    const probe = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  async function refusal(path: string, body: string, contentType?: string): Promise<string> {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        ...(contentType ? { "content-type": contentType } : {}),
      },
      // `fetch` labels a string body `text/plain`; bytes get no header.
      body: new TextEncoder().encode(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(400);
    return (JSON.parse(text) as { error: { message: string } }).error.message;
  }

  test.for(ENDPOINTS)("%s", async ([path, body], ctx) => {
    if (!app || !upstream) return ctx.skip();
    const json = JSON.stringify(body);
    for (const contentType of [undefined, "text/plain"]) {
      expect(await refusal(path, json, contentType)).toContain("Content-Type: application/json");
    }
    const invalid = await refusal(path, "{", "application/json");
    expect(invalid).toContain("invalid JSON request body");
    expect(invalid).not.toContain("Content-Type");
    expect(upstream.receivedRequests).toHaveLength(0);
  });
});
