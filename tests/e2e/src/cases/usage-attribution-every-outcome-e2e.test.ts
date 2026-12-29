import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { WebSocket as WsClient } from "ws";
import {
  EtcdClient,
  metricDelta,
  ProxyClient,
  scrapeMetrics,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the usage row and the metrics of a request that did not go well name
// what it was about — its model, provider key and caller — and blame whoever
// was at fault, on the endpoints where some of that used to be missing.
//
// Every case tells its own row apart by request id and reads counters as a
// delta, so the cases share one gateway.

const CALLER = "sk-attribution-every-outcome";
const LIMITED = "sk-attribution-every-outcome-limited";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");
const TEAM = randomUUID();
const FORBIDDEN = "ueoforbiddenword";
const LOGSTORE = "ueo-logstore";
const CREDENTIAL_REF = "ueo";
const PARTIAL = "partial answer before the hang-up";

describe("usage rows and metrics name the request on every outcome", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let hangingMcp: Server | undefined;
  let halfBody: Server | undefined;
  let mcpCalls = 0;
  const upstreams: OpenAiUpstream[] = [];
  let stalling: OpenAiUpstream | undefined;
  let deadKeyId = "";
  let secondKeyId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    const mock = async (opts: Parameters<typeof startOpenAiUpstream>[0]) => {
      const upstream = await startOpenAiUpstream(opts);
      upstreams.push(upstream);
      return upstream;
    };
    const leakyChat = await mock({
      nonStreamBody: {
        id: "chatcmpl-ueo",
        object: "chat.completion",
        created: 1,
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: `here is ${FORBIDDEN}` },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 3, completion_tokens: 3, total_tokens: 6 },
      },
    });
    const response = {
      id: "resp_ueo",
      object: "response",
      status: "completed",
      model: "gpt-4o-mini",
      output: [
        {
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: `here is ${FORBIDDEN}` }],
        },
      ],
      usage: { input_tokens: 3, output_tokens: 3, total_tokens: 6 },
    };
    const event = (type: string, data: Record<string, unknown>) =>
      `event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`;
    const leakyResponses = await mock({ nonStreamBody: response });
    const leakyStream = await mock({
      rawStreamFrames: [
        event("response.created", { response: { ...response, status: "in_progress", output: [] } }),
        event("response.output_text.delta", { delta: `here is ${FORBIDDEN}` }),
        event("response.completed", { response }),
      ],
    });
    const failing = await mock({ status: 500, errorBody: { error: { message: "down" } } });
    // Sends one frame, then nothing: never a whole answer to hand over.
    stalling = await mock({
      eventDelayMs: 30_000,
      rawStreamFrames: [
        event("message_start", {
          message: {
            id: "msg_ueo",
            type: "message",
            role: "assistant",
            model: "claude-sonnet-4-5",
            content: [],
            stop_reason: null,
            usage: { input_tokens: 3, output_tokens: 1 },
          },
        }) + event("content_block_delta", { index: 0, delta: { type: "text_delta", text: PARTIAL } }),
        event("message_stop", {}),
      ],
    });
    // Answer whole, then keep the body open.
    const lingeringMessages = await mock({
      eventDelayMs: 30_000,
      rawStreamFrames: [
        event("message_start", {
          message: {
            id: "msg_ueo_whole",
            type: "message",
            role: "assistant",
            model: "claude-sonnet-4-5",
            content: [],
            stop_reason: null,
            usage: { input_tokens: 3, output_tokens: 1 },
          },
        }) +
          event("message_delta", {
            delta: { stop_reason: "end_turn" },
            usage: { output_tokens: 2 },
          }) +
          event("message_stop", {}),
        ": bye\n\n",
      ],
    });
    const lingeringResponses = await mock({
      eventDelayMs: 30_000,
      rawStreamFrames: [event("response.completed", { response }), ": bye\n\n"],
    });
    halfBody = createServer((req, res) => {
      req.resume();
      res.writeHead(200, { "content-type": "application/json", "content-length": "1000" });
      res.write('{"id":');
    });
    await new Promise<void>((r) => halfBody!.listen(0, "127.0.0.1", r));
    const halfAddr = halfBody.address();
    if (halfAddr === null || typeof halfAddr === "string") throw new Error("no port");
    hangingMcp = createServer((req) => {
      req.resume();
      mcpCalls += 1;
    });
    await new Promise<void>((r) => hangingMcp!.listen(0, "127.0.0.1", r));
    const mcpAddr = hangingMcp.address();
    if (mcpAddr === null || typeof mcpAddr === "string") throw new Error("no mcp port");
    const dead = "http://127.0.0.1:9";

    sls = await startMockSls();
    app = await spawnApp({
      logLevel: "info",
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "ueo-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "ueo-project",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "full",
    });
    const guard = await seed.createGuardrail(
      {
        name: "ueo-block",
        enabled: true,
        hook_point: "both",
        kind: "keyword",
        patterns: [{ kind: "literal", value: FORBIDDEN }],
      },
      { attach: false },
    );

    const model = async (
      name: string,
      base: string,
      over: { key?: Record<string, unknown>; model?: Record<string, unknown> } = {},
    ) => {
      const key = await seed.createProviderKey({
        display_name: `${name}-pk`,
        api_key: "sk-mock",
        api_base: base,
        telemetry_tags: { pk_label: `${name}-label` },
        ...over.key,
      });
      const row = await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: key.id,
        ...over.model,
      });
      return { key: key.id, id: row.id };
    };
    for (const [name, base] of [
      ["ueo-leaky-chat", `${leakyChat.baseUrl}/v1`],
      ["ueo-leaky-responses", `${leakyResponses.baseUrl}/v1`],
      ["ueo-leaky-stream", `${leakyStream.baseUrl}/v1`],
      ["ueo-guarded-audio", `${dead}/v1`],
    ]) {
      await seed.attachGuardrailToModel(guard.id, (await model(name, base)).id);
    }
    deadKeyId = (await model("ueo-dead", `${dead}/v1`)).key;
    await model("ueo-failing", `${failing.baseUrl}/v1`);
    await model("ueo-stalling", stalling.baseUrl, {
      key: { provider: "anthropic", adapter: "anthropic" },
      model: { provider: "anthropic", model_name: "claude-sonnet-4-5" },
    });
    await model("ueo-lingering-messages", lingeringMessages.baseUrl, {
      key: { provider: "anthropic", adapter: "anthropic" },
      model: { provider: "anthropic", model_name: "claude-sonnet-4-5" },
    });
    await model("ueo-lingering-responses", `${lingeringResponses.baseUrl}/v1`);
    await model("ueo-ok", `${(await mock({})).baseUrl}/v1`);
    // A vendor of its own, with no adapter to say what it speaks.
    await model("ueo-unusable", `${dead}/v1`, {
      key: { provider: "acme", adapter: undefined },
    });
    secondKeyId = (
      await model("ueo-limited", `${failing.baseUrl}/v1`, { model: { rate_limit: { rpm: 1 } } })
    ).key;
    const group = (name: string, targets: string[]) =>
      seed.createModel({
        display_name: name,
        routing: {
          strategy: "failover",
          retries: 0,
          targets: targets.map((target) => ({ model: target })),
        },
      });
    const toLeaky = await group("ueo-to-leaky", ["ueo-failing", "ueo-leaky-chat"]);
    await seed.attachGuardrailToModel(guard.id, toLeaky.id);
    await group("ueo-to-stalling", ["ueo-failing", "ueo-stalling"]);
    await group("ueo-unusable-first", ["ueo-unusable", "ueo-ok"]);
    await group("ueo-to-limited", ["ueo-failing", "ueo-limited"]);
    await seed.createPassthroughRoute({
      name: "ueo-route",
      path_prefix: "/passthrough/ueo",
      target_url: dead,
      provider_key_id: deadKeyId,
      identity_header: "x-end-user",
    });
    await seed.createPassthroughRoute({
      name: "ueo-half-body",
      path_prefix: "/passthrough/ueo-half",
      target_url: `http://127.0.0.1:${halfAddr.port}`,
      provider_key_id: deadKeyId,
      identity_header: "x-end-user",
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "ueo-agent",
      url: dead,
      protocol_version: "1.0",
      auth_type: "none",
      enabled: true,
    });
    await seed.update("mcp_servers", randomUUID(), {
      name: "ueomcp",
      url: `http://127.0.0.1:${mcpAddr.port}/mcp`,
      enabled: true,
    });
    for (const key of [LIMITED, CALLER]) {
      await seed.createApiKey({
        key_hash: hash(key),
        team_id: TEAM,
        tags: { department: "rnd" },
        allowed_models: ["*"],
        allowed_agents: ["*"],
        allowed_routes: ["*"],
        mcp_access: { allow: ["*"] },
      });
    }
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
    hangingMcp?.closeAllConnections();
    await new Promise<void>((r) => (hangingMcp ? hangingMcp.close(() => r()) : r()));
    halfBody?.closeAllConnections();
    await new Promise<void>((r) => (halfBody ? halfBody.close(() => r()) : r()));
    await sls?.close();
  });

  const post = async (
    path: string,
    body: Record<string, unknown> | FormData,
    headers: Record<string, string> = {},
  ) => {
    const json = !(body instanceof FormData);
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        ...(json ? { "content-type": "application/json" } : {}),
        ...headers,
      },
      body: json ? JSON.stringify(body) : body,
    });
    await res.text();
    return { status: res.status, requestId: res.headers.get("x-aisix-request-id") ?? "" };
  };
  const rowOf = (requestId: string) =>
    waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId,
      `the usage row of ${requestId}`,
    );
  const scrape = () => scrapeMetrics(app!.metricsUrl);

  test("an answer an output guardrail refused counts for the upstream that gave it", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const cases: Array<[string, Record<string, unknown>, string]> = [
      [
        "/v1/messages",
        { model: "ueo-to-leaky", max_tokens: 16, messages: [{ role: "user", content: "hi" }] },
        "ueo-leaky-chat",
      ],
      ["/v1/responses", { model: "ueo-leaky-responses", input: "hi" }, "ueo-leaky-responses"],
    ];
    for (const [path, body, target] of cases) {
      const before = await scrape();
      expect((await post(path, body)).status, path).toBe(422);
      const after = await scrape();
      const delta = (name: string, labels: Record<string, string>) =>
        metricDelta(before, after, name, labels);
      expect(delta("aisix_deployment_success_responses_total", { model: target }), path).toBe(1);
      expect(delta("aisix_deployment_failure_responses_total", { model: target }), path).toBe(0);
      if (path === "/v1/messages") {
        expect(delta("aisix_routing_successful_fallbacks_total", {})).toBe(1);
        expect(delta("aisix_routing_failed_fallbacks_total", {})).toBe(0);
      }
    }
  });

  test("a held-back Responses stream that was refused has no downstream first frame", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const before = await scrape();
    await post("/v1/responses", { model: "ueo-leaky-stream", input: "hi", stream: true });
    const after = await scrape();
    const frames = (side: string) =>
      metricDelta(before, after, "aisix_request_ttft_seconds_count", {
        endpoint: "/v1/responses",
        side,
      });
    expect(frames("upstream")).toBe(1);
    expect(frames("downstream")).toBe(0);
  });

  test("a failed passthrough request and realtime session name their caller", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const before = await scrape();
    const passthrough = await post(
      "/passthrough/ueo/v1/chat/completions",
      { model: "ueo-dead", messages: [{ role: "user", content: "hi" }] },
      { "x-end-user": "badge-7" },
    );
    expect(passthrough.status).toBe(502);
    const failed = await scrape();
    for (const name of ["aisix_proxy_requests_total", "aisix_llm_requests_total"]) {
      expect(
        metricDelta(before, failed, name, {
          endpoint: "/passthrough_route",
          model: "ueo-dead",
          provider: "openai",
          provider_key_id: deadKeyId,
          team_id: TEAM,
        }),
        name,
      ).toBe(1);
    }
    const route = await rowOf(passthrough.requestId);
    expect(route.get("team_id")).toBe(TEAM);
    expect(route.get("tags.department")).toBe("rnd");
    expect(route.get("pk_label")).toBe("ueo-dead-label");
    expect(route.get("client_identity")).toBe("badge-7");
    expect(
      metricDelta(before, await scrape(), "aisix_usage_events_emitted_total", {
        provider_key_id: deadKeyId,
      }),
    ).toBe(1);

    const status = await new Promise<number>((resolve, reject) => {
      const ws = new WsClient(
        `${app!.proxyUrl.replace("http://", "ws://")}/v1/realtime?model=ueo-ghost`,
        { headers: { authorization: `Bearer ${CALLER}` } },
      );
      ws.once("unexpected-response", (_req, res) => {
        res.resume();
        resolve(res.statusCode ?? 0);
      });
      ws.once("error", reject);
    });
    expect(status).toBe(404);
    const session = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("requested_model") === "ueo-ghost",
      "the refused realtime session",
    );
    expect(session.get("team_id")).toBe(TEAM);
    expect(session.get("tags.department")).toBe("rnd");
  });

  test("a caller that leaves while a passthrough body arrives is recorded once", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const before = await scrape();
    const controller = new AbortController();
    const requestId = randomUUID();
    const leaving = fetch(`${app!.proxyUrl}/passthrough/ueo-half/x`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "content-type": "application/json",
        "x-aisix-request-id": requestId,
        "x-end-user": "badge-8",
      },
      body: "{}",
      signal: controller.signal,
    });
    await new Promise((r) => setTimeout(r, 500));
    controller.abort();
    await expect(leaving).rejects.toThrow();
    const row = await rowOf(requestId);
    expect(row.get("status_code")).toBe("499");
    expect(row.get("passthrough_route_name")).toBe("ueo-half-body");
    expect(row.get("client_identity")).toBe("badge-8");
    await waitForLogLine(
      app!,
      (l) => l.includes("proxy request completed") && l.includes(requestId),
      "its access-log line",
    );
    const lines = app!
      .output()
      .split("\n")
      .filter((l) => l.includes("proxy request completed") && l.includes(requestId));
    expect(lines.length, lines.join("\n")).toBe(1);
    const labels = { endpoint: "/passthrough_route" };
    const after = await scrape();
    expect(metricDelta(before, after, "aisix_proxy_client_cancelled_requests_total", labels)).toBe(1);
    expect(metricDelta(before, after, "aisix_proxy_requests_total", labels)).toBe(0);
  });

  test("a caller that closes on the stream's last event received the whole answer", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    for (const [path, body, last] of [
      [
        "/v1/messages",
        {
          model: "ueo-lingering-messages",
          max_tokens: 16,
          messages: [{ role: "user", content: "hi" }],
        },
        "message_stop",
      ],
      ["/v1/responses", { model: "ueo-lingering-responses", input: "hi" }, "response.completed"],
    ] as const) {
      const res = await fetch(`${app!.proxyUrl}${path}`, {
        method: "POST",
        headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
        body: JSON.stringify({ ...body, stream: true }),
      });
      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let text = "";
      while (!text.includes(last)) {
        const { value, done } = await reader.read();
        expect(done, text).toBe(false);
        text += decoder.decode(value, { stream: true });
      }
      await reader.cancel();
      const row = await rowOf(res.headers.get("x-aisix-request-id") ?? "");
      expect(row.get("status_code"), path).toBe("200");
    }
  });

  test("a target its configuration keeps from being called is a failed attempt", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    for (const stream of [false, true]) {
      const { status, requestId } = await post("/v1/chat/completions", {
        model: "ueo-unusable-first",
        messages: [{ role: "user", content: "hi" }],
        stream,
      });
      expect(status).toBe(200);
      const rowsOf = () =>
        slsLogsFor(sls!, LOGSTORE).filter((l) => l.get("request_id") === requestId);
      await expect.poll(() => rowsOf().length).toBe(2);
      const [skipped, served] = rowsOf().sort(
        (a, b) => Number(a.get("attempt_index")) - Number(b.get("attempt_index")),
      );
      expect(skipped.get("error_class")).toBe("config");
      expect(skipped.get("error_message")).toContain("acme");
      expect(skipped.get("attempt_model")).toBe("ueo-unusable");
      expect(served.get("attempt_kind")).toBe("fallback");
      expect(served.get("status_code")).toBe("200");
    }
  });

  test("a failed upload names its model and key, in the row and in the metrics", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const form = (fields: Record<string, string>) => {
      const data = new FormData();
      for (const [name, value] of Object.entries(fields)) data.set(name, value);
      data.set("file", new Blob([new Uint8Array([1, 2, 3])]), "a.wav");
      return data;
    };
    const refused = await post(
      "/v1/audio/transcriptions",
      form({ model: "ueo-guarded-audio", prompt: `say ${FORBIDDEN}` }),
    );
    expect(refused.status).toBe(422);
    expect((await rowOf(refused.requestId)).get("requested_model")).toBe("ueo-guarded-audio");

    const before = await scrape();
    const upload = await post("/v1/files", form({ model: "ueo-dead", purpose: "batch" }));
    expect(upload.status).toBe(502);
    const row = await rowOf(upload.requestId);
    expect(row.get("requested_model")).toBe("ueo-dead");
    expect(row.get("model_id")).toBeTruthy();
    expect(row.get("pk_label")).toBe("ueo-dead-label");
    expect(
      metricDelta(before, await scrape(), "aisix_proxy_requests_total", {
        endpoint: "/v1/files",
        provider: "openai",
        model: "ueo-dead",
        provider_key_id: deadKeyId,
        status: "502",
      }),
    ).toBe(1);
  });

  test("a stream that never opened is still labelled as one, and an unreached agent counts no words", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const audio = new FormData();
    audio.set("model", "ueo-dead");
    audio.set("stream", "true");
    audio.set("file", new Blob([new Uint8Array([1, 2, 3])]), "a.wav");
    let before = await scrape();
    expect((await post("/v1/audio/transcriptions", audio)).status).toBe(502);
    let after = await scrape();
    expect(
      metricDelta(before, after, "aisix_proxy_requests_total", {
        endpoint: "/v1/audio/transcriptions",
        stream: "true",
      }),
    ).toBe(1);

    for (const [method, stream] of [
      ["message/send", "false"],
      ["message/stream", "true"],
    ]) {
      before = await scrape();
      const call = await post("/a2a/ueo-agent", {
        jsonrpc: "2.0",
        id: "1",
        method,
        params: {
          message: {
            role: "user",
            parts: [{ kind: "text", text: "how tall is the tower" }],
            messageId: "m-1",
          },
        },
      });
      expect(call.status, method).toBe(502);
      expect((await rowOf(call.requestId)).get("prompt_tokens") ?? "0", method).toBe("0");
      after = await scrape();
      expect(
        metricDelta(before, after, "aisix_proxy_requests_total", { endpoint: "/a2a", stream }),
        method,
      ).toBe(1);
      expect(metricDelta(before, after, "aisix_tokens_consumed_total"), method).toBe(0);
    }
  });

  test("a refused fallback target is the one the log and the metrics name", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    // Spend the target's one request, then find it full.
    await post("/v1/responses", { model: "ueo-limited", input: "hi" });
    const before = await scrape();
    const limited = await post("/v1/responses", { model: "ueo-to-limited", input: "hi" });
    expect(limited.status).toBe(429);
    const line = await waitForLogLine(
      app!,
      (l) => l.includes("proxy request completed") && l.includes(limited.requestId),
      "the access-log line of the refused request",
    );
    expect(line).toContain(secondKeyId);
    expect(
      metricDelta(before, await scrape(), "aisix_proxy_requests_total", {
        endpoint: "/v1/responses",
        status: "429",
        provider_key_id: secondKeyId,
      }),
    ).toBe(1);
  });

  test("a caller that leaves during a fallback gets a row with what that target had sent", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const requestId = `ueo-cancel-${randomUUID()}`;
    const controller = new AbortController();
    const inflight = fetch(`${app!.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "content-type": "application/json",
        "x-aisix-request-id": requestId,
      },
      body: JSON.stringify({
        model: "ueo-to-stalling",
        max_tokens: 16,
        messages: [{ role: "user", content: "hi" }],
      }),
      signal: controller.signal,
    });
    await expect.poll(() => stalling!.receivedRequests.length, { timeout: 10_000 }).toBe(1);
    await new Promise((r) => setTimeout(r, 500));
    controller.abort();
    await expect(inflight).rejects.toThrow();
    const row = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId && l.get("status_code") === "499",
      "the abandoned request's row",
    );
    expect(row.get("attempt_index")).toBe("1");
    expect(row.get("response")).toContain(PARTIAL);
  });

  test("an abandoned MCP discovery request files no usage, as a finished one does not", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const requestId = `ueo-mcp-${randomUUID()}`;
    const controller = new AbortController();
    const inflight = fetch(`${app!.proxyUrl}/mcp/ueomcp`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
        "x-aisix-request-id": requestId,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      signal: controller.signal,
    });
    const seen = mcpCalls;
    await expect.poll(() => mcpCalls, { timeout: 10_000 }).toBeGreaterThan(seen);
    controller.abort();
    await expect(inflight).rejects.toThrow();
    await waitForLogLine(
      app!,
      (l) => l.includes("proxy request completed") && l.includes(requestId),
      "the abandoned discovery request's access-log line",
    );
    // A later request's row is exported after anything the abandoned one filed.
    const later = await post("/v1/chat/completions", {
      model: "ueo-dead",
      messages: [{ role: "user", content: "hi" }],
    });
    await rowOf(later.requestId);
    expect(slsLogsFor(sls!, LOGSTORE).filter((l) => l.get("request_id") === requestId)).toEqual([]);
  });
});
