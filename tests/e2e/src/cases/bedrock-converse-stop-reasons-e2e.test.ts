import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  eventStream,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: how a Converse `stopReason` ends the answer on every route that
// renders one, streamed and not, and the usage record's `finish_reason`.
//
// - `model_context_window_exceeded` (the model hit its context window
//   while generating) is running out of tokens: chat `length`, Messages
//   `max_tokens`, Responses `incomplete` with `max_output_tokens`.
// - `malformed_tool_use` / `malformed_model_output` end the answer
//   normally: chat `stop`, Messages `end_turn`, Responses `completed`.
//
// A non-Anthropic model id, so `/v1/messages` is translated through
// Converse rather than relayed to InvokeModel.

const CALLER_PLAINTEXT = "sk-bedrock-converse-stop-reasons";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const MODEL = "converse-stop-nova";
const CREDENTIAL_REF = "e2e";
const LOGSTORE = "converse-stop-store";

type Want = { chat: string; messages: string; responses: [string, string | null]; usage: string };
const CASES: Array<[string, Want]> = [
  [
    "model_context_window_exceeded",
    { chat: "length", messages: "max_tokens", responses: ["incomplete", "max_output_tokens"], usage: "length" },
  ],
  ["malformed_tool_use", { chat: "stop", messages: "end_turn", responses: ["completed", null], usage: "stop" }],
  ["malformed_model_output", { chat: "stop", messages: "end_turn", responses: ["completed", null], usage: "stop" }],
];

const USAGE = { inputTokens: 9, outputTokens: 2, totalTokens: 11 };

/** The stop reason a request asks the mock for: its first user text. */
function requestedStop(body: any): string {
  return body?.messages?.[0]?.content?.[0]?.text ?? "end_turn";
}

function sseEvents(text: string): any[] {
  return text
    .split("\n")
    .filter((l) => l.startsWith("data: ") && l !== "data: [DONE]")
    .map((l) => JSON.parse(l.slice(6)));
}

describe("Bedrock Converse stop reasons on every route", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let sls: MockSls | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      let raw = "";
      req.on("data", (c) => (raw += c));
      req.on("end", () => {
        const stop = requestedStop(JSON.parse(raw || "{}"));
        if (req.url?.endsWith("/converse-stream")) {
          res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream" });
          res.end(
            eventStream([
              ["messageStart", { role: "assistant" }],
              ["contentBlockDelta", { contentBlockIndex: 0, delta: { text: "partial" } }],
              ["contentBlockStop", { contentBlockIndex: 0 }],
              ["messageStop", { stopReason: stop }],
              ["metadata", { usage: USAGE, metrics: { latencyMs: 1 } }],
            ]),
          );
        } else {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              output: { message: { role: "assistant", content: [{ text: "partial" }] } },
              stopReason: stop,
              usage: USAGE,
              metrics: { latencyMs: 1 },
            }),
          );
        }
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");

    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-ak-id",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-ak-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "converse-stop-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "converse-stop-proj",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    const pk = await seed.createProviderKey({
      display_name: "converse-stop-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-converse-stop",
        secret_access_key: "sk-converse-stop",
        region: "us-east-1",
      }),
      api_base: `http://127.0.0.1:${addr.port}`,
    });
    await seed.createModel({
      display_name: MODEL,
      provider: "bedrock",
      model_name: "us.amazon.nova-lite-v1:0",
      provider_key_id: pk.id,
    });
    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: [MODEL] });
    const probe = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await sls?.close();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  async function call(path: string, body: unknown): Promise<{ text: string; requestId: string }> {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER_PLAINTEXT}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    const requestId = res.headers.get("x-aisix-request-id") ?? "";
    expect(requestId).not.toBe("");
    return { text, requestId };
  }

  async function usageFinishReason(requestId: string): Promise<string | undefined> {
    const log = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId,
      `usage row for ${requestId}`,
      15_000,
    );
    return log.get("finish_reason");
  }

  const cases = CASES.flatMap(([stop, want]) =>
    [false, true].map((stream) => [stop, stream, want] as [string, boolean, Want]),
  );

  test.concurrent.for(cases)("chat: %s stream=%s", async ([stop, stream, want], ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const { text, requestId } = await call("/v1/chat/completions", {
      model: MODEL,
      stream,
      messages: [{ role: "user", content: stop }],
    });
    const finish = stream
      ? sseEvents(text)
          .flatMap((e) => e.choices ?? [])
          .map((c: any) => c.finish_reason)
          .filter(Boolean)
      : [JSON.parse(text).choices[0].finish_reason];
    expect(finish).toEqual([want.chat]);
    expect(await usageFinishReason(requestId)).toBe(want.usage);
  });

  test.concurrent.for(cases)("messages: %s stream=%s", async ([stop, stream, want], ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const { text, requestId } = await call("/v1/messages", {
      model: MODEL,
      max_tokens: 64,
      stream,
      messages: [{ role: "user", content: stop }],
    });
    const stopReasons = stream
      ? sseEvents(text)
          .filter((e) => e.type === "message_delta")
          .map((e) => e.delta.stop_reason)
      : [JSON.parse(text).stop_reason];
    expect(stopReasons).toEqual([want.messages]);
    expect(await usageFinishReason(requestId)).toBe(want.usage);
  });

  test.concurrent.for(cases)("responses: %s stream=%s", async ([stop, stream, want], ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const { text, requestId } = await call("/v1/responses", {
      model: MODEL,
      stream,
      input: [{ role: "user", content: stop }],
    });
    const response = stream
      ? sseEvents(text).find((e) => e.type === "response.completed" || e.type === "response.incomplete")
          ?.response
      : JSON.parse(text);
    expect(response, text).toBeDefined();
    const [status, reason] = want.responses;
    expect(response.status).toBe(status);
    expect(response.incomplete_details?.reason ?? null).toBe(reason);
    expect(await usageFinishReason(requestId)).toBe(want.usage);
  });
});
