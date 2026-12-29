import { createHash, generateKeyPairSync } from "node:crypto";
import { createServer, type Server } from "node:http";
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

// Exchanging a provider key's credential for an access token counts toward
// the model's `timeout`. The token endpoint here accepts every exchange and
// never answers, so a request that waited for it unbounded would sit out the
// gateway's own 30 s limit on an exchange.

const CALLER = "sk-token-exchange-timeout";
const AUTH = { authorization: `Bearer ${CALLER}` };
const JSON_HEADERS = { ...AUTH, "content-type": "application/json" };
const TIMEOUT_MS = 700;

const MESSAGES = [{ role: "user", content: "hi" }];
type Request = [name: string, model: string, path: string, body: Record<string, unknown> | FormData];

const form = (model: string, file: string, fields: Record<string, string> = {}) => {
  const out = new FormData();
  out.set("model", model);
  out.set(file, new Blob([Buffer.from("abc")]), "a.bin");
  for (const [k, v] of Object.entries(fields)) out.set(k, v);
  return out;
};

const REQUESTS: Request[] = [
  ...["azure-gpt", "vertex-gemini", "vertex-claude", "vertex-llama"].flatMap((model): Request[] => [
    ["chat", model, "/v1/chat/completions", { messages: MESSAGES }],
    ["streamed chat", model, "/v1/chat/completions", { messages: MESSAGES, stream: true }],
    ["messages", model, "/v1/messages", { messages: MESSAGES, max_tokens: 8 }],
    ["responses", model, "/v1/responses", { input: "hi" }],
    ["streamed responses", model, "/v1/responses", { input: "hi", stream: true }],
  ]),
  ["embeddings", "azure-gpt", "/v1/embeddings", { input: "hi" }],
  ["embeddings", "vertex-embed", "/v1/embeddings", { input: "hi" }],
  ["generateContent", "vertex-gemini", "/v1beta/models/vertex-gemini:generateContent", { contents: [{ role: "user", parts: [{ text: "hi" }] }] }],
  ["image generation", "azure-gpt", "/v1/images/generations", { prompt: "a cat" }],
  ["image edit", "azure-gpt", "/v1/images/edits", form("azure-gpt", "image", { prompt: "a cat" })],
  ["speech", "azure-gpt", "/v1/audio/speech", { input: "hi", voice: "alloy" }],
  ["transcription", "azure-gpt", "/v1/audio/transcriptions", form("azure-gpt", "file")],
];

describe("a token exchange that never answers", () => {
  let app: SpawnedApp | undefined;
  let tokens: Server | undefined;
  let healthy: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    tokens = createServer((req) => req.resume());
    await new Promise<void>((resolve) => tokens!.listen(0, "127.0.0.1", resolve));
    const addr = tokens.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const tokenUrl = `http://127.0.0.1:${addr.port}`;
    healthy = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-healthy",
        object: "chat.completion",
        created: 1,
        model: "gpt-4o-mini",
        choices: [{ index: 0, message: { role: "assistant", content: "served" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const { privateKey } = generateKeyPairSync("rsa", { modulusLength: 2048 });
    const azure = await seed.createProviderKey({
      display_name: "token-timeout-azure",
      provider: "azure",
      adapter: "azure-openai",
      api_base: tokenUrl,
      api_key: JSON.stringify({ tenant_id: "t", client_id: "c", client_secret: "s", authority_host: tokenUrl }),
    });
    const vertex = await seed.createProviderKey({
      display_name: "token-timeout-vertex",
      provider: "google",
      adapter: "vertex",
      api_base: tokenUrl,
      api_key: JSON.stringify({
        project: "p",
        region: "us-central1",
        service_account_json: {
          type: "service_account",
          client_email: "gw@p.iam.gserviceaccount.com",
          private_key: privateKey.export({ type: "pkcs8", format: "pem" }),
          token_uri: `${tokenUrl}/token`,
        },
      }),
    });
    const good = await seed.createProviderKey({
      display_name: "token-timeout-good",
      api_key: "sk-mock",
      api_base: `${healthy.baseUrl}/v1`,
    });
    await seed.createModel({ display_name: "good", provider: "openai", model_name: "gpt-4o-mini", provider_key_id: good.id });
    for (const [name, provider, model_name, key] of [
      ["azure-gpt", "azure", "gpt-deployment", azure.id],
      ["vertex-gemini", "google", "gemini-2.5-flash", vertex.id],
      ["vertex-claude", "google", "claude-sonnet-4-6", vertex.id],
      ["vertex-llama", "google", "meta/llama-4-maverick-17b-128e-instruct-maas", vertex.id],
      ["vertex-embed", "google", "text-embedding-005", vertex.id],
    ]) {
      await seed.createModel({
        display_name: name,
        provider,
        model_name,
        provider_key_id: key,
        timeout: TIMEOUT_MS,
        retries: 0,
      });
      await seed.createModel({
        display_name: `${name}-group`,
        routing: { strategy: "failover", targets: [{ model: name }, { model: "good" }] },
      });
    }
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: AUTH });
      await res.text();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await healthy?.close();
    tokens?.closeAllConnections();
    await new Promise<void>((resolve) => (tokens ? tokens.close(() => resolve()) : resolve()));
  });

  async function send(path: string, body: Record<string, unknown> | FormData) {
    const started = Date.now();
    const multipart = body instanceof FormData;
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: multipart ? AUTH : JSON_HEADERS,
      body: multipart ? body : JSON.stringify(body),
    });
    return { status: res.status, text: await res.text(), ms: Date.now() - started };
  }

  test.concurrent.for(REQUESTS)("%s to %s times out with the model", { timeout: 60_000 }, async ([, model, path, body], ctx) => {
    if (!app) return ctx.skip();
    const r = await send(path, body instanceof FormData ? body : { model, ...body });
    expect(r.status, r.text).toBe(504);
    expect(r.ms).toBeGreaterThanOrEqual(TIMEOUT_MS - 50);
    expect(r.ms).toBeLessThan(10_000);
  });

  test.concurrent.for(["azure-gpt", "vertex-gemini", "vertex-claude"])("a group moves past %s to its next target", { timeout: 60_000 }, async (model, ctx) => {
    if (!app) return ctx.skip();
    const r = await send("/v1/chat/completions", { model: `${model}-group`, messages: MESSAGES });
    expect(r.status, r.text).toBe(200);
    expect(r.text).toContain("served");
    expect(r.ms).toBeLessThan(10_000);
  });
});
