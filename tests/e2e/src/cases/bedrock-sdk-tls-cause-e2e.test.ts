import { execFileSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createServer as createHttpsServer, type Server } from "node:https";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a native Amazon Bedrock request whose upstream certificate the
// gateway rejects tells the caller why, and so does the log, as every
// other upstream does. The Bedrock endpoint serves a self-signed CA
// certificate as its own server certificate and `upstream.tls.ca_file`
// trusts that same certificate: it is still rejected, because a CA
// certificate cannot serve as the server certificate.
//
// Every Bedrock operation the gateway calls is exercised, plus the Bedrock
// guardrail, whose failure only reaches the log.

const CALLER = "sk-bedrock-sdk-tls-cause";
const EXPLANATION =
  "the upstream presented a CA certificate as its server certificate; " +
  "it needs a leaf certificate (CA:FALSE) signed by that CA";
const CALLER_MESSAGE = `upstream communication failed: TLS certificate verification failed: ${EXPLANATION}`;

const NOVA = "bedrock-tls-nova";
const CLAUDE = "bedrock-tls-claude";
const TITAN = "bedrock-tls-titan-embed";
const RERANK = "bedrock-tls-rerank";
const GUARDED = "bedrock-tls-guarded";

const HI = [{ role: "user", content: "hi" }];

/** route label → the request that reaches one Bedrock operation. */
const ROUTES: Array<[string, string, Record<string, unknown>]> = [
  ["chat completions via Converse", "/v1/chat/completions", { model: NOVA, messages: HI }],
  [
    "streamed chat completions via ConverseStream",
    "/v1/chat/completions",
    { model: NOVA, messages: HI, stream: true },
  ],
  ["chat completions via InvokeModel", "/v1/chat/completions", { model: CLAUDE, messages: HI }],
  ["messages via InvokeModel", "/v1/messages", { model: CLAUDE, max_tokens: 8, messages: HI }],
  [
    "streamed messages via InvokeModelWithResponseStream",
    "/v1/messages",
    { model: CLAUDE, max_tokens: 8, messages: HI, stream: true },
  ],
  ["count_tokens via CountTokens", "/v1/messages/count_tokens", { model: CLAUDE, messages: HI }],
  ["embeddings via InvokeModel", "/v1/embeddings", { model: TITAN, input: "hi" }],
  ["rerank via InvokeModel", "/v1/rerank", { model: RERANK, query: "q", documents: ["a", "b"] }],
];

function opensslAvailable(): boolean {
  try {
    execFileSync("openssl", ["version"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}

describe("native Bedrock upstream certificate rejection", () => {
  let app: SpawnedApp | undefined;
  let bedrock: Server | undefined;
  let openai: OpenAiUpstream | undefined;
  let ready = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping()) || !opensslAvailable()) return;

    const dir = mkdtempSync(join(tmpdir(), "aisix-bedrock-tls-cause-"));
    const keyPath = join(dir, "ca.key");
    const certPath = join(dir, "ca.crt");
    execFileSync("openssl", ["genrsa", "-out", keyPath, "2048"], { stdio: "ignore" });
    execFileSync(
      "openssl",
      [
        "req", "-x509", "-new", "-key", keyPath, "-out", certPath, "-days", "1",
        "-sha256", "-subj", "/CN=aisix-e2e-bedrock-ca-as-leaf",
        "-addext", "subjectAltName=IP:127.0.0.1",
        "-addext", "basicConstraints=critical,CA:TRUE",
      ],
      { stdio: "ignore" },
    );
    bedrock = createHttpsServer(
      { key: readFileSync(keyPath), cert: readFileSync(certPath) },
      (_req, res) => res.end(),
    );
    bedrock.keepAliveTimeout = 120_000;
    bedrock.headersTimeout = 125_000;
    bedrock.on("tlsClientError", () => {});
    const port = await new Promise<number>((resolve) =>
      bedrock!.listen(0, "127.0.0.1", () => {
        const addr = bedrock!.address();
        if (addr === null || typeof addr === "string") throw new Error("no port");
        resolve(addr.port);
      }),
    );
    const bedrockUrl = `https://127.0.0.1:${port}`;
    openai = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-guarded",
        object: "chat.completion",
        model: "gpt-4o-mini",
        choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });

    // A certificate the gateway cannot parse sits beside the trusted one. The
    // AWS client builds from the rest, so what fails below is still the
    // upstream's own certificate.
    const bundlePath = join(dir, "bundle.crt");
    writeFileSync(
      bundlePath,
      "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n" +
        readFileSync(certPath, "utf8"),
    );
    app = await spawnApp({
      extra: {
        upstream: { tls: { ca_file: bundlePath, post_quantum_key_exchange: false } },
        bedrock_endpoint_url: bedrockUrl,
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "bedrock-tls-cause-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-tls-cause",
        secret_access_key: "sk-tls-cause",
        region: "us-east-1",
      }),
      api_base: bedrockUrl,
    });
    for (const [model, upstreamModel] of [
      [NOVA, "amazon.nova-lite-v1:0"],
      [CLAUDE, "anthropic.claude-3-5-haiku-20241022-v1:0"],
      [TITAN, "amazon.titan-embed-text-v2:0"],
      [RERANK, "cohere.rerank-v3-5:0"],
    ]) {
      await seed.createModel({
        display_name: model,
        provider: "bedrock",
        model_name: upstreamModel,
        provider_key_id: pk.id,
      });
    }

    const openaiPk = await seed.createProviderKey({
      display_name: "bedrock-tls-cause-openai-pk",
      api_key: "sk-mock",
      api_base: `${openai.baseUrl}/v1`,
    });
    const guarded = await seed.createModel({
      display_name: GUARDED,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: openaiPk.id,
    });
    const gr = await seed.createGuardrail(
      {
        name: "bedrock-tls-cause-guardrail",
        enabled: true,
        hook_point: "input",
        fail_open: true,
        kind: "bedrock",
        guardrail_id: "tlscause0001",
        guardrail_version: "DRAFT",
        region: "us-east-1",
        aws_credentials: {
          kind: "static",
          access_key_id: "AKIDTLSCAUSE00000001",
          secret_access_key: "s",
        },
        latency_mode: { kind: "serial" },
      },
      { attach: false },
    );
    await seed.attachGuardrailToModel(gr.id, guarded.id);

    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: [NOVA, CLAUDE, TITAN, RERANK, GUARDED],
    });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      const body = await r.text();
      return r.status === 200 && [NOVA, CLAUDE, TITAN, RERANK, GUARDED].every((m) => body.includes(m));
    });
    ready = true;
  });

  afterAll(async () => {
    await app?.exit();
    await openai?.close();
    await new Promise<void>((r) => (bedrock ? bedrock.close(() => r()) : r()));
  });

  async function post(path: string, body: Record<string, unknown>, requestId: string) {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "content-type": "application/json",
        "x-aisix-request-id": requestId,
      },
      body: JSON.stringify(body),
    });
    return { status: res.status, body: await res.text() };
  }

  test.for(ROUTES)("%s tells the caller and the log why", async ([, path, body], ctx) => {
    if (!ready) {
      ctx.skip();
      return;
    }
    const requestId = `bedrock-tls-cause-${randomUUID()}`;
    const res = await post(path, body, requestId);
    expect(res.status, res.body).toBe(502);
    expect(JSON.parse(res.body).error.message).toBe(CALLER_MESSAGE);

    const line = await waitForLogLine(
      app!,
      (l) => l.includes("proxy request completed") && l.includes(requestId),
      `the access-log line for ${requestId}`,
    );
    expect(line).toContain(EXPLANATION);
  });

  test("the Bedrock guardrail's failure log names the cause", async (ctx) => {
    if (!ready) {
      ctx.skip();
      return;
    }
    const requestId = `bedrock-tls-guardrail-${randomUUID()}`;
    const res = await post("/v1/chat/completions", { model: GUARDED, messages: HI }, requestId);
    // fail_open: the guardrail is bypassed and the model still answers.
    expect(res.status, res.body).toBe(200);
    await waitForLogLine(
      app!,
      (l) => l.includes("bedrock ApplyGuardrail call failed") && l.includes(EXPLANATION),
      "the guardrail failure line naming the CA-as-leaf cause",
    );
  });
});
