import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { WebSocket as WsClient, WebSocketServer } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  signedJobId,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a `custom` guardrail script sees `ctx.model` on the input hook of
// every LLM endpoint. On `/v1/chat/completions`, `/v1/responses` and
// `/v1/messages` a custom script runs only through the segment pass, which
// used to hand it no model at all — so a policy that branches on the model
// silently never fired there.
//
// `ctx.model` is the model the request addressed: the name in the request
// body, not the upstream model it is served by. The aliases below differ
// from their `model_name` so the two cannot be confused.

const CALLER = "sk-custom-script-model-e2e";
const HASH = createHash("sha256").update(CALLER).digest("hex");

const BLOCKED = "csm-restricted";
const ALLOWED = "csm-open";
// Anthropic-backed pair, whose mock counts for `/v1/messages/count_tokens`.
const CT_BLOCKED = "csm-ct-restricted";
const CT_ALLOWED = "csm-ct-open";
// Routing parents. The script restricts ROUTER_BLOCKED, whose only target
// is the open model, and does not restrict ROUTER_ALLOWED, whose only
// target is the restricted one — so a script that saw the dispatched
// target instead of the addressed name gets both backwards.
const ROUTER_BLOCKED = "csm-router-restricted";
const ROUTER_ALLOWED = "csm-router-open";

// Two names one wildcard row serves.
const WILD_BLOCKED = "csm-wild/restricted";
const WILD_ALLOWED = "csm-wild/open";

const RESTRICTED = [BLOCKED, CT_BLOCKED, ROUTER_BLOCKED, WILD_BLOCKED];

const SCRIPT = `
export async function checkInput(ctx) {
  if (${JSON.stringify(RESTRICTED)}.indexOf(ctx.model) !== -1) {
    return { action: "block", reason_code: "MODEL-RESTRICTED" };
  }
  return { action: "none" };
}
`;

describe("custom guardrail script: ctx.model on the segment pass", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let realtime: WebSocketServer | undefined;
  let jobs: Server | undefined;
  const batchesCreated: { input_file_id: string }[] = [];
  let etcdReachable = false;
  let callerId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "csm-pk",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    const gr = await seed.createGuardrail(
      {
        name: "csm-model-policy",
        enabled: true,
        hook_point: "input",
        fail_open: false,
        kind: "custom",
        script: SCRIPT,
        timeout_ms: 5000,
      },
      { attach: false },
    );
    for (const alias of [BLOCKED, ALLOWED]) {
      const model = await seed.createModel({
        display_name: alias,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });
      await seed.attachGuardrailToModel(gr.id, model.id);
    }

    const anthropicPk = await seed.createProviderKey({
      display_name: "csm-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-mock",
      api_base: upstream.baseUrl,
    });
    for (const alias of [CT_BLOCKED, CT_ALLOWED]) {
      const model = await seed.createModel({
        display_name: alias,
        provider: "anthropic",
        model_name: "claude-3-5-haiku-20241022",
        provider_key_id: anthropicPk.id,
      });
      await seed.attachGuardrailToModel(gr.id, model.id);
    }

    for (const [alias, target] of [
      [ROUTER_BLOCKED, ALLOWED],
      [ROUTER_ALLOWED, BLOCKED],
    ]) {
      const model = await seed.createModel({
        display_name: alias,
        routing: { strategy: "failover", targets: [{ model: target }] },
      });
      await seed.attachGuardrailToModel(gr.id, model.id);
    }

    // Serves the wildcard's names: batch creation over HTTP, realtime over WebSocket.
    jobs = createServer(async (req, res) => {
      let body = "";
      for await (const chunk of req) body += chunk;
      if (req.method === "POST" && req.url === "/v1/batches") batchesCreated.push(JSON.parse(body));
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ id: "batch_1", object: "batch", status: "validating", input_file_id: "file-1" }));
    });
    realtime = new WebSocketServer({ server: jobs });
    realtime.on("connection", (socket) =>
      socket.on("message", () => socket.send(JSON.stringify({ type: "session.updated" }))),
    );
    await new Promise<void>((resolve) => jobs!.listen(0, "127.0.0.1", resolve));
    const realtimePk = await seed.createProviderKey({
      display_name: "csm-realtime-pk",
      api_key: "sk-mock",
      api_base: `http://127.0.0.1:${(jobs.address() as { port: number }).port}/v1`,
    });
    const wild = await seed.createModel({
      display_name: "csm-wild/*",
      provider: "openai",
      model_name: "*",
      provider_key_id: realtimePk.id,
    });
    await seed.attachGuardrailToModel(gr.id, wild.id);

    // Seeded last: this key authenticating implies everything above it is
    // in the gateway's snapshot.
    const caller = await seed.createApiKey({
      key_hash: HASH,
      allowed_models: [
        BLOCKED,
        ALLOWED,
        CT_BLOCKED,
        CT_ALLOWED,
        ROUTER_BLOCKED,
        ROUTER_ALLOWED,
        "csm-wild/*",
      ],
    });
    callerId = caller.id;
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    realtime?.close();
    await new Promise<void>((resolve) => (jobs ? jobs.close(() => resolve()) : resolve()));
  });

  const post = (path: string, body: unknown): Promise<Response> =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${CALLER}`,
        "x-api-key": CALLER,
      },
      body: JSON.stringify(body),
    });

  const send = {
    chat: (model: string) =>
      post("/v1/chat/completions", {
        model,
        messages: [{ role: "user", content: "hello" }],
      }),
    responses: (model: string) =>
      post("/v1/responses", { model, input: "hello" }),
    messages: (model: string) =>
      post("/v1/messages", {
        model,
        max_tokens: 16,
        messages: [{ role: "user", content: "hello" }],
      }),
    completions: (model: string) =>
      post("/v1/completions", { model, prompt: "hello", max_tokens: 16 }),
  };

  // The caller key is seeded after the guardrail and every model, so the
  // key authenticating means the policy is loaded too. Gated on
  // `GET /v1/models` so the wait never depends on the guardrail under test:
  // a guardrail failure shows up as a failed assertion, not a timeout.
  async function waitForPolicy(): Promise<void> {
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      await res.text();
      return res.status === 200;
    });
  }

  for (const endpoint of ["chat", "responses", "messages", "completions"] as const) {
    test(`${endpoint}: a script branching on ctx.model blocks only the addressed model`, async (ctx) => {
      if (!etcdReachable || !app || !upstream) {
        ctx.skip();
        return;
      }
      await waitForPolicy();

      const before = upstream.receivedRequests.length;
      const blocked = await send[endpoint](BLOCKED);
      const blockedBody = await blocked.text();
      expect(blocked.status, blockedBody).toBe(422);
      expect(
        upstream.receivedRequests.length - before,
        "a blocked request never reaches the upstream",
      ).toBe(0);

      const allowed = await send[endpoint](ALLOWED);
      const allowedBody = await allowed.text();
      expect(
        allowed.status,
        `the same script lets the other model through: ${allowedBody}`,
      ).not.toBe(422);
    });
  }

  test("realtime: a script branching on ctx.model sees the name the session asked for", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    await waitForPolicy();
    const firstReply = async (model: string) => {
      const ws = new WsClient(`${app!.proxyUrl.replace("http", "ws")}/v1/realtime?model=${encodeURIComponent(model)}`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      const reply = await new Promise<string>((resolve, reject) => {
        ws.on("open", () => ws.send(JSON.stringify({ type: "session.update", session: {} })));
        ws.on("message", (d) => resolve(d.toString()));
        ws.on("error", reject);
      });
      ws.terminate();
      return JSON.parse(reply);
    };
    expect(await firstReply(WILD_ALLOWED)).toEqual({ type: "session.updated" });
    expect(await firstReply(WILD_BLOCKED)).toMatchObject({ type: "error", error: { code: "content_filtered" } });
  });

  test("batches: a script branching on ctx.model sees the name the input file was uploaded under", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    await waitForPolicy();
    const create = async (model: string) => {
      const res = await post("/v1/batches", {
        input_file_id: signedJobId("file-1", model, callerId),
        endpoint: "/v1/chat/completions",
        completion_window: "24h",
      });
      return { status: res.status, body: await res.text() };
    };
    const blocked = await create(WILD_BLOCKED);
    expect(blocked.status, blocked.body).toBe(422);
    expect(batchesCreated).toEqual([]);
    const allowed = await create(WILD_ALLOWED);
    expect(allowed.status, allowed.body).toBe(200);
    expect(batchesCreated).toMatchObject([{ input_file_id: "file-1" }]);
  });

  test("count_tokens: a script branching on ctx.model blocks only the addressed model", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }
    await waitForPolicy();
    const count = (model: string) =>
      post("/v1/messages/count_tokens", {
        model,
        messages: [{ role: "user", content: "hello" }],
      });

    const before = upstream.receivedRequests.length;
    const blocked = await count(CT_BLOCKED);
    const blockedBody = await blocked.text();
    expect(blocked.status, blockedBody).toBe(422);
    expect(upstream.receivedRequests.length - before).toBe(0);

    const allowed = await count(CT_ALLOWED);
    const allowedBody = await allowed.text();
    expect(allowed.status, allowedBody).not.toBe(422);
    expect(
      upstream.receivedRequests.length - before,
      "the open model's count reached the upstream, so the 422 above was the policy",
    ).toBe(1);
  });

  test("routing: the script sees the routing model the caller addressed, not the dispatched target", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }
    await waitForPolicy();

    const blocked = await send.chat(ROUTER_BLOCKED);
    const blockedBody = await blocked.text();
    expect(
      blocked.status,
      `the restricted routing parent is refused although its target is open: ${blockedBody}`,
    ).toBe(422);

    const allowed = await send.chat(ROUTER_ALLOWED);
    const allowedBody = await allowed.text();
    expect(
      allowed.status,
      `the open routing parent is served although its target is restricted: ${allowedBody}`,
    ).toBe(200);
  });
});
