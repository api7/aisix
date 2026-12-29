import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `/v1/messages/count_tokens` for Claude on Bedrock. When
// bedrock-runtime CountTokens refuses the request (400/404), the gateway
// asks Bedrock Mantle's count_tokens instead. A Mantle count is the answer.
// A Mantle refusal (here: 403 for a principal without `bedrock-mantle`
// permissions) leaves CountTokens' own refusal as the answer, the error the
// same body gets from `/v1/messages`, and the usage record names CountTokens'
// request id rather than Mantle's. A transient Mantle failure (429, 5xx, a
// dropped connection) is the answer itself, so the caller can retry it.
//
// The mock CountTokens refuses as Bedrock does: a model it does not count,
// a `tool_choice` naming a missing tool, and a top-level field Claude does
// not take. Mantle denies any request whose first text is DENY_MANTLE,
// throttles THROTTLE_MANTLE (Retry-After: 1), fails UNAVAILABLE_MANTLE with a
// 503, closes the connection without answering DROP_MANTLE, and resets it
// (TCP RST) without answering RESET_MANTLE.

const CALLER = "sk-count-tokens-mantle-error";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const COUNTED = "ctm-haiku";
const NOT_COUNTED = "ctm-opus";
const WITH_DEFAULT_FIELD = "ctm-haiku-default-field";
const DENY_MANTLE = "deny-mantle";
const DROP_MANTLE = "drop-mantle";
const RESET_MANTLE = "reset-mantle";
const THROTTLE_MANTLE = "throttle-mantle";
const UNAVAILABLE_MANTLE = "unavailable-mantle";
const MANTLE_THROTTLED = "Too many requests, please wait before trying again.";
const MANTLE_UNAVAILABLE = "Mantle is temporarily unavailable.";

const NO_COUNT = "The provided model doesn't support counting tokens.";
const NO_TOOL = "Tool 'nope' not found in provided tools";
const EXTRA_FIELD = "qa_marker: Extra inputs are not permitted";
const RUNTIME_REQUEST_ID = "req-count-tokens-runtime";
const MANTLE_REQUEST_ID = "req-count-tokens-mantle";
const CREDENTIAL_REF = "e2e";
const LOGSTORE = "ctm-store";

describe("Bedrock count_tokens: a failed Mantle fallback reports CountTokens' error", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let sls: MockSls | undefined;
  let etcdReachable = false;
  const received: string[] = [];
  let mantleBody: Record<string, unknown> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const path = decodeURIComponent((req.url ?? "/").split("?")[0]);
        received.push(path);
        const raw = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
        const mantle = path === "/anthropic/v1/messages/count_tokens";
        if (mantle) mantleBody = raw;
        res.setHeader("x-amzn-requestid", mantle ? MANTLE_REQUEST_ID : RUNTIME_REQUEST_ID);
        const refuse = (status: number, type: string, message: string) => {
          res.writeHead(status, { "content-type": "application/json", "x-amzn-errortype": type });
          res.end(JSON.stringify({ message }));
        };
        const first = raw.messages?.[0]?.content;
        if (mantle && first === DROP_MANTLE) return req.socket.destroy();
        if (mantle && first === RESET_MANTLE) return req.socket.resetAndDestroy();
        if (mantle && first === THROTTLE_MANTLE) {
          res.writeHead(429, {
            "content-type": "application/json",
            "x-amzn-errortype": "ThrottlingException",
            "retry-after": "1",
          });
          return res.end(JSON.stringify({ message: MANTLE_THROTTLED }));
        }
        if (mantle && first === UNAVAILABLE_MANTLE) {
          return refuse(503, "ServiceUnavailableException", MANTLE_UNAVAILABLE);
        }
        if (mantle) {
          if (raw.messages?.[0]?.content === DENY_MANTLE) {
            return refuse(
              403,
              "AccessDeniedException",
              "User is not authorized to perform: bedrock-mantle:CountTokens",
            );
          }
          res.writeHead(200, { "content-type": "application/json" });
          return res.end(JSON.stringify({ input_tokens: 77 }));
        }
        if (path.endsWith("/count-tokens")) {
          const body = JSON.parse(Buffer.from(raw.input.invokeModel.body, "base64").toString("utf8"));
          if (path.includes("claude-opus-5-5")) return refuse(400, "ValidationException", NO_COUNT);
          if (body.tool_choice?.name === "nope") return refuse(400, "ValidationException", NO_TOOL);
          if ("qa_marker" in body) return refuse(400, "ValidationException", EXTRA_FIELD);
          res.writeHead(200, { "content-type": "application/json" });
          return res.end(JSON.stringify({ inputTokens: 42 }));
        }
        res.writeHead(404, { "content-type": "application/json" });
        res.end(JSON.stringify({ message: `no route ${path}` }));
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const base = `http://127.0.0.1:${addr.port}`;

    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-ak-id",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-ak-secret",
      },
      extra: { upstream: { bedrock: { mantle_endpoint: base } } },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "ctm-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "ctm-proj",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    const credentials = JSON.stringify({
      access_key_id: "AKIA-count-tokens-mantle",
      secret_access_key: "sk-count-tokens-mantle",
      region: "us-west-2",
    });
    const plainPk = await seed.createProviderKey({
      display_name: "ctm-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: credentials,
      api_base: base,
    });
    const overridePk = await seed.createProviderKey({
      display_name: "ctm-pk-default-field",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: credentials,
      api_base: base,
      request: { default_body_fields: { qa_marker: "x", max_tokens: 64, temperature: 0.2 } },
    });
    for (const [display_name, pk, model_name] of [
      [COUNTED, plainPk, "us.anthropic.claude-haiku-4-5-20251001-v1:0"],
      [NOT_COUNTED, plainPk, "global.anthropic.claude-opus-5-5"],
      [WITH_DEFAULT_FIELD, overridePk, "us.anthropic.claude-haiku-4-5-20251001-v1:0"],
    ] as const) {
      await seed.createModel({ display_name, provider: "bedrock", model_name, provider_key_id: pk.id });
    }
    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.text();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await sls?.close();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  async function count(body: Record<string, unknown>) {
    const before = received.length;
    const res = await fetch(`${app!.proxyUrl}/v1/messages/count_tokens`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    const requestId = res.headers.get("x-aisix-request-id") ?? "";
    expect(requestId).not.toBe("");
    return { status: res.status, text, paths: received.slice(before), requestId, headers: res.headers };
  }

  async function providerRequestId(requestId: string) {
    const log = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId,
      `usage row for ${requestId}`,
      15_000,
    );
    return log.get("provider_request_id");
  }

  const MANTLE = "/anthropic/v1/messages/count_tokens";

  test("an invalid body CountTokens refuses, with Mantle denied, gets CountTokens' 400", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await count({
      model: COUNTED,
      tools: [{ name: "get_weather", input_schema: { type: "object", properties: {} } }],
      tool_choice: { type: "tool", name: "nope" },
      messages: [{ role: "user", content: DENY_MANTLE }],
    });
    expect(sent.paths.at(-1)).toBe(MANTLE);
    expect(sent.status, sent.text).toBe(400);
    expect(JSON.parse(sent.text).error).toMatchObject({ type: "invalid_request_error", message: NO_TOOL });
    expect(await providerRequestId(sent.requestId)).toBe(RUNTIME_REQUEST_ID);
  });

  test("a provider key's default body field CountTokens refuses, with Mantle denied, gets CountTokens' 400", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await count({ model: WITH_DEFAULT_FIELD, messages: [{ role: "user", content: DENY_MANTLE }] });
    expect(sent.paths.at(-1)).toBe(MANTLE);
    expect(sent.status, sent.text).toBe(400);
    expect(JSON.parse(sent.text).error).toMatchObject({ type: "invalid_request_error", message: EXTRA_FIELD });
    expect(await providerRequestId(sent.requestId)).toBe(RUNTIME_REQUEST_ID);
  });

  test("a model CountTokens does not count, with Mantle throttling, gets Mantle's 429 and Retry-After", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await count({ model: NOT_COUNTED, messages: [{ role: "user", content: THROTTLE_MANTLE }] });
    expect(sent.paths.at(-1)).toBe(MANTLE);
    expect(sent.status, sent.text).toBe(429);
    expect(sent.headers.get("retry-after")).toBe("1");
    expect(JSON.parse(sent.text).error.message).toBe(MANTLE_THROTTLED);
    expect(await providerRequestId(sent.requestId)).toBe(MANTLE_REQUEST_ID);
  });

  test("a model CountTokens does not count, with Mantle unavailable, gets Mantle's 5xx", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await count({ model: NOT_COUNTED, messages: [{ role: "user", content: UNAVAILABLE_MANTLE }] });
    expect(sent.paths.at(-1)).toBe(MANTLE);
    expect(sent.status, sent.text).toBeGreaterThanOrEqual(500);
    expect(JSON.parse(sent.text).error.message).toBe(MANTLE_UNAVAILABLE);
    expect(await providerRequestId(sent.requestId)).toBe(MANTLE_REQUEST_ID);
  });

  test.for([
    ["closing", DROP_MANTLE],
    ["resetting", RESET_MANTLE],
  ])(
    "a model CountTokens does not count, with Mantle %s the connection, gets a 5xx rather than CountTokens' 400",
    async ([, marker], ctx) => {
      if (!etcdReachable || !app) return ctx.skip();
      const sent = await count({ model: NOT_COUNTED, messages: [{ role: "user", content: marker }] });
      expect(sent.paths.at(-1)).toBe(MANTLE);
      expect(sent.status, sent.text).toBeGreaterThanOrEqual(500);
      expect(JSON.parse(sent.text).error.message).not.toBe(NO_COUNT);
    },
  );

  test("a model CountTokens does not count is counted on Mantle", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await count({ model: NOT_COUNTED, messages: [{ role: "user", content: "hello" }] });
    expect(sent.paths.at(-1)).toBe(MANTLE);
    expect(sent.status, sent.text).toBe(200);
    expect(JSON.parse(sent.text)).toEqual({ input_tokens: 77 });
    expect(await providerRequestId(sent.requestId)).toBe(MANTLE_REQUEST_ID);
  });

  test("Mantle gets the fields counting reads, shaped as Bedrock takes them", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const schema = { type: "object", properties: {}, additionalProperties: false };
    const sent = await count({
      model: WITH_DEFAULT_FIELD,
      system: [{ type: "text", text: "s", cache_control: { type: "ephemeral", scope: "global" } }],
      messages: [{ role: "user", content: "hello" }],
      output_format: { type: "json_schema", schema },
    });
    expect(sent.status, sent.text).toBe(200);
    expect(mantleBody).toEqual({
      model: "anthropic.claude-haiku-4-5-20251001-v1:0",
      system: [{ type: "text", text: "s", cache_control: { type: "ephemeral" } }],
      messages: [{ role: "user", content: "hello" }],
      output_config: { format: { type: "json_schema", schema } },
      qa_marker: "x",
    });
  });

  test("a model CountTokens does not count, with Mantle denied, gets CountTokens' 400", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const sent = await count({ model: NOT_COUNTED, messages: [{ role: "user", content: DENY_MANTLE }] });
    expect(sent.paths.at(-1)).toBe(MANTLE);
    expect(sent.status, sent.text).toBe(400);
    expect(JSON.parse(sent.text).error).toMatchObject({ type: "invalid_request_error", message: NO_COUNT });
    expect(await providerRequestId(sent.requestId)).toBe(RUNTIME_REQUEST_ID);
    // The operator still learns why Mantle could not count it.
    await waitForLogLine(
      app,
      (l) => l.includes("Bedrock Mantle count_tokens failed") && l.includes("bedrock-mantle:CountTokens"),
      "the Mantle refusal in the gateway log",
    );
  });
});
