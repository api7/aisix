import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  invokeChunk,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a Provider Key's request body overrides reach Claude on Amazon
// Bedrock and Vertex AI when `/v1/messages` and `/v1/messages/count_tokens`
// go to the platform's own Anthropic Messages routes. Those routes keep
// only the top-level fields the platform takes; a field the operator names
// in the overrides — a `param_renames` target, a `default_body_fields` key —
// is one the operator asked for, so it stays. A rename moves the value to
// its new name instead of losing it, `param_constraints` clamps, and
// `drop_params` still has the last word. What the gateway itself owns
// stays as it is: no `model` in the body, the platform's
// `anthropic_version`, and no `stream` on Bedrock.

const CALLER = "sk-claude-platform-body-overrides";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const BEDROCK = "bo-bedrock-claude";
const BEDROCK_MANTLE = "bo-bedrock-mantle";
const VERTEX = "bo-vertex-claude";
const BEDROCK_ID = "global.anthropic.claude-sonnet-4-5-20250929-v1:0";
// A model bedrock-runtime CountTokens refuses, so Bedrock Mantle counts it.
const MANTLE_ID = "global.anthropic.claude-opus-5-5";
const VERTEX_ID = "claude-sonnet-4-5@20250929";

const OVERRIDES = {
  param_renames: { system: "system_renamed" },
  param_constraints: { temperature_max: 0.5 },
  default_body_fields: { qa_marker: "x", qa_dropped: 1, stream: true, metadata: { tenant: "t" } },
  drop_params: ["qa_dropped"],
};

const REPLY = {
  id: "msg_body_overrides",
  type: "message",
  role: "assistant",
  model: "claude-sonnet-4-5-20250929",
  content: [{ type: "text", text: "ok" }],
  stop_reason: "end_turn",
  stop_sequence: null,
  usage: { input_tokens: 5, output_tokens: 1 },
};
const STREAM_EVENTS = [
  { type: "message_start", message: { ...REPLY, content: [], stop_reason: null } },
  { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "ok" } },
  { type: "content_block_stop", index: 0 },
  { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 1 } },
  { type: "message_stop" },
];
const sse = STREAM_EVENTS.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join("");

interface Received {
  path: string;
  body: string;
}

function caller(model: string, stream = false): Record<string, unknown> {
  return {
    model,
    max_tokens: 64,
    stream,
    temperature: 0.9,
    system: "be brief",
    messages: [{ role: "user", content: "hi" }],
  };
}

describe("Provider Key body overrides on Claude's Bedrock and Vertex AI Messages routes", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  const received: Received[] = [];
  let etcdReachable = false;

  async function send(endpoint: string, body: unknown): Promise<Received[]> {
    const before = received.length;
    const res = await fetch(`${app!.proxyUrl}${endpoint}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    return received.slice(before);
  }

  /** The operator's overrides, applied as asked, on a body that went out. */
  function expectOverrides(body: any, { constrained = true } = {}): void {
    expect(body.qa_marker).toBe("x");
    expect(body.system_renamed).toBe("be brief");
    expect(body).not.toHaveProperty("system");
    expect(body).not.toHaveProperty("qa_dropped");
    if (constrained) expect(body.temperature).toBe(0.5);
    // `metadata` stays the gateway's to shape: it carries `user_id` only.
    expect(body.metadata?.tenant).toBeUndefined();
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const path = decodeURIComponent((req.url ?? "/").split("?")[0]);
        received.push({ path, body: Buffer.concat(chunks).toString("utf8") });
        const json = (status: number, body: unknown) => {
          res.writeHead(status, { "content-type": "application/json" });
          res.end(JSON.stringify(body));
        };
        if (path === "/anthropic/v1/messages/count_tokens") return json(200, { input_tokens: 77 });
        if (path.endsWith("/count-tokens") && path.includes("claude-opus-5-5")) {
          res.writeHead(400, { "content-type": "application/json", "x-amzn-errortype": "ValidationException" });
          res.end(JSON.stringify({ message: "The provided model doesn't support counting tokens." }));
          return;
        }
        if (path.endsWith("/count-tokens")) return json(200, { inputTokens: 42 });
        if (path.endsWith("/models/count-tokens:rawPredict")) return json(200, { input_tokens: 17 });
        if (path.endsWith("/invoke") || path.endsWith(":rawPredict")) return json(200, REPLY);
        if (path.endsWith(":streamRawPredict")) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(sse);
          return;
        }
        if (path.endsWith("/invoke-with-response-stream")) {
          res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream" });
          res.end(Buffer.concat(STREAM_EVENTS.map(invokeChunk)));
          return;
        }
        json(404, { message: `no route ${path}` });
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const base = `http://127.0.0.1:${addr.port}`;

    app = await spawnApp({ extra: { upstream: { bedrock: { mantle_endpoint: base } } } });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const bedrockPk = await seed.createProviderKey({
      display_name: "bo-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-body-overrides",
        secret_access_key: "sk-body-overrides",
        region: "us-west-2",
      }),
      api_base: base,
      request: OVERRIDES,
    });
    const vertexPk = await seed.createProviderKey({
      display_name: "bo-vertex-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.body-overrides", project: "proj-e2e", region: "us-east5" }),
      api_base: base,
      request: OVERRIDES,
    });
    for (const [display_name, pk, provider, model_name] of [
      [BEDROCK, bedrockPk, "bedrock", BEDROCK_ID],
      [BEDROCK_MANTLE, bedrockPk, "bedrock", MANTLE_ID],
      [VERTEX, vertexPk, "google", VERTEX_ID],
    ] as const) {
      await seed.createModel({ display_name, provider, model_name, provider_key_id: pk.id });
    }
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.text();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  const skip = (ctx: { skip: () => void }) => {
    if (!etcdReachable || !app || !upstream) ctx.skip();
  };

  test("Bedrock InvokeModel and InvokeModelWithResponseStream carry the overrides", async (ctx) => {
    skip(ctx);
    for (const [stream, suffix] of [
      [false, "/invoke"],
      [true, "/invoke-with-response-stream"],
    ] as const) {
      const [sent] = await send("/v1/messages", caller(BEDROCK, stream));
      expect(sent.path).toBe(`/model/${BEDROCK_ID}${suffix}`);
      const body = JSON.parse(sent.body);
      expectOverrides(body);
      expect(body.anthropic_version).toBe("bedrock-2023-05-31");
      expect(body).not.toHaveProperty("model");
      expect(body).not.toHaveProperty("stream");
    }
  });

  test("Bedrock CountTokens counts the body InvokeModel would get", async (ctx) => {
    skip(ctx);
    const [sent] = await send("/v1/messages/count_tokens", caller(BEDROCK));
    expect(sent.path).toBe("/model/anthropic.claude-sonnet-4-5-20250929-v1:0/count-tokens");
    const body = JSON.parse(Buffer.from(JSON.parse(sent.body).input.invokeModel.body, "base64").toString("utf8"));
    expectOverrides(body);
    expect(body).not.toHaveProperty("model");
  });

  test("the Bedrock Mantle count fallback carries the overrides", async (ctx) => {
    skip(ctx);
    const sent = await send("/v1/messages/count_tokens", caller(BEDROCK_MANTLE));
    expect(sent.map((r) => r.path)).toEqual([
      "/model/anthropic.claude-opus-5-5/count-tokens",
      "/anthropic/v1/messages/count_tokens",
    ]);
    const body = JSON.parse(sent[1].body);
    expectOverrides(body, { constrained: false });
    expect(body.model).toBe("anthropic.claude-opus-5-5");
    expect(body).not.toHaveProperty("stream");
    expect(body).not.toHaveProperty("metadata");
  });

  test("Vertex AI rawPredict and streamRawPredict carry the overrides", async (ctx) => {
    skip(ctx);
    for (const [stream, method] of [
      [false, "rawPredict"],
      [true, "streamRawPredict"],
    ] as const) {
      const [sent] = await send("/v1/messages", caller(VERTEX, stream));
      expect(sent.path).toBe(
        `/v1/projects/proj-e2e/locations/us-east5/publishers/anthropic/models/${VERTEX_ID}:${method}`,
      );
      const body = JSON.parse(sent.body);
      expectOverrides(body);
      expect(body.anthropic_version).toBe("vertex-2023-10-16");
      expect(body).not.toHaveProperty("model");
    }
  });

  test("Vertex AI's count-tokens model counts the body rawPredict would get", async (ctx) => {
    skip(ctx);
    const [sent] = await send("/v1/messages/count_tokens", caller(VERTEX));
    expect(sent.path).toBe(
      "/v1/projects/proj-e2e/locations/us-east5/publishers/anthropic/models/count-tokens:rawPredict",
    );
    const body = JSON.parse(sent.body);
    expectOverrides(body);
    expect(body.model).toBe("claude-sonnet-4-5");
  });
});
