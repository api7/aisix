import { createHash, randomUUID } from "node:crypto";
import { createServer as createHttpServer, type Server as HttpServer } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  pickFreePort,
  scrapeMetrics,
  SeedClient,
  spawnApp,
  startA2aUpstream,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type A2aUpstream,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// An agent can refuse a call with a JSON-RPC error inside an HTTP 200. The caller
// gets that answer as it was sent; the telemetry records the failure.

const KEY = "sk-a2a-rpc-error";
const RESTRICTED_KEY = "sk-a2a-rpc-error-restricted";
const CREDENTIAL_REF = "mock";
const LOGSTORE = "a2a-rpc-error";
const FULL_LOGSTORE = "a2a-rpc-error-full";
const SENTINEL = "sentinel-agent-said-this-5c1d";
const URL_SENTINEL = "sentinel-agent-url-68ec";

describe("a JSON-RPC error from an agent inside a 200", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let agent: A2aUpstream | undefined;
  let holdingAgent: A2aUpstream | undefined;
  let brokenAgent: HttpServer | undefined;
  let sls: MockSls | undefined;
  let otlp: MockOtlp | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    agent = await startA2aUpstream({ rpcError: { code: -32004, message: SENTINEL } });
    holdingAgent = await startA2aUpstream({
      rpcError: { code: -32004, message: SENTINEL },
      holdStreamAfterRpcError: true,
    });
    const closedPort = await pickFreePort();
    brokenAgent = createHttpServer((req, res) => {
      req.resume();
      res.writeHead(200, { "content-type": "text/event-stream" });
      const socket = res.socket;
      const say = (result: unknown) =>
        res.write(`data: ${JSON.stringify({ jsonrpc: "2.0", id: 1, result })}\n\n`);
      if (req.url === "/a2a/message") {
        // The whole answer, on a stream the agent never closes.
        say({ message: { messageId: "m", role: "ROLE_AGENT", parts: [{ text: "done" }] } });
        return;
      }
      say({ status: { state: req.url === "/a2a/completed" ? "completed" : "working" } });
      setTimeout(() => socket?.destroy(), 100);
    });
    brokenAgent.keepAliveTimeout = 120_000;
    brokenAgent.headersTimeout = 125_000;
    await new Promise<void>((resolve) => brokenAgent!.listen(0, "127.0.0.1", resolve));
    const brokenPort = (brokenAgent.address() as { port: number }).port;
    sls = await startMockSls();
    otlp = await startMockOtlp();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "a2a-rpc-error-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "a2a-rpc-error",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    await seed.createObservabilityExporter({
      name: "a2a-rpc-error-sls-full",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "a2a-rpc-error",
      logstore: FULL_LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "full",
    });
    await seed.createObservabilityExporter({
      name: "a2a-rpc-error-otlp",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlp.url,
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "refuser",
      url: agent.url,
      protocol_version: "0.3",
      auth_type: "none",
      enabled: true,
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "offline",
      url: `http://127.0.0.1:${closedPort}/a2a?api_key=${URL_SENTINEL}`,
      protocol_version: "0.3",
      auth_type: "none",
      enabled: true,
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "truncated",
      url: `http://127.0.0.1:${brokenPort}/a2a`,
      protocol_version: "0.3",
      auth_type: "none",
      enabled: true,
    });
    for (const name of ["message", "completed"]) {
      await seed.update("a2a_agents", randomUUID(), {
        name,
        url: `http://127.0.0.1:${brokenPort}/a2a/${name}`,
        auth_type: "none",
        enabled: true,
      });
    }
    await seed.update("a2a_agents", randomUUID(), {
      name: "holder",
      url: holdingAgent.url,
      protocol_version: "0.3",
      auth_type: "none",
      enabled: true,
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "disabled",
      url: agent.url,
      enabled: false,
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(RESTRICTED_KEY).digest("hex"),
      allowed_models: [],
      allowed_agents: [],
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(KEY).digest("hex"),
      allowed_models: [],
      allowed_agents: ["*"],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${KEY}` },
      });
      await res.arrayBuffer();
      return res.status === 200;
    });
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await agent?.close();
    await holdingAgent?.close();
    if (brokenAgent) {
      await new Promise<void>((resolve) => brokenAgent!.close(() => resolve()));
    }
    await sls?.close();
    await otlp?.close();
  });

  const request = (name: string, method: string, token = KEY) =>
    fetch(`${app!.proxyUrl}/a2a/${encodeURIComponent(name)}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${token}`,
        "content-type": "application/json",
        accept: "text/event-stream, application/json",
      },
      body: JSON.stringify({
        jsonrpc: "2.0", id: 1, method, params: { message: { role: "user", parts: [] } },
      }),
    });

  const rowFor = (res: Response, logstore = LOGSTORE) => {
    const requestId = res.headers.get("x-aisix-request-id");
    return waitForSlsLog(sls!, logstore, (l) => l.get("request_id") === requestId, `row ${requestId}`);
  };

  test.for(["message/send", "message/stream"])("%s names an unreachable agent", async (method, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await request("offline", method);
    expect(res.status).toBe(502);
    const body = await res.json();
    expect(body).toMatchObject({ jsonrpc: "2.0", id: 1 });
    expect(body.error?.message).toBe("failed to connect to upstream A2A agent: connection refused");

    const row = await rowFor(res);
    expect(row.get("status_code")).toBe("502");
    expect(row.get("error_class")).toBe("transport");
    const diagnostic = row.get("error_message");
    expect(diagnostic).toMatch(/^failed to connect to upstream A2A agent: connection refused/);
    expect(diagnostic).toMatch(/http:\/\/127\.0\.0\.1:\d+\/a2a\?api_key=REDACTED/);
    expect(JSON.stringify(Object.fromEntries(row))).not.toContain(URL_SENTINEL);
    expect((await rowFor(res, FULL_LOGSTORE)).get("error_message")).toBe(row.get("error_message"));
  });

  test("reports a response read failure after an A2A stream starts", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await request("truncated", "message/stream");
    expect(res.status).toBe(200);
    const body = await res.text();
    expect(body).toContain('"state":"working"');
    expect(body).toContain("failed to read upstream A2A response");

    const row = await rowFor(res);
    expect(row.get("status_code")).toBe("502");
    expect(row.get("error_class")).toBe("upstream_decode");
    expect(row.get("error_message")).toMatch(/^failed to read upstream A2A response(?:$|: )/);
  });

  test.concurrent("a connection cut after the task completed is not a failed call", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await request("completed", "message/stream");
    const body = await res.text();
    expect(body).toContain('"state":"completed"');
    expect(body).not.toContain("error");

    const row = await rowFor(res);
    expect(row.get("status_code")).toBe("200");
    expect(row.get("error_class") ?? "").toBe("");
  });

  test.concurrent("a caller that leaves with the agent's one Message has not abandoned the stream", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await request("message", "message/stream");
    const reader = res.body!.getReader();
    let seen = "";
    while (!seen.includes("done")) {
      const { value, done } = await reader.read();
      if (done) break;
      seen += new TextDecoder().decode(value);
    }
    expect(seen).toContain("done");
    await reader.cancel();

    const row = await rowFor(res);
    expect(row.get("status_code")).toBe("200");
    expect(row.get("error_class") ?? "").toBe("");
  });

  test.for([
    ["unknown", KEY, 404, "invalid_request_error", "unknown A2A agent"],
    ["disabled", KEY, 404, "invalid_request_error", "unknown A2A agent"],
    ["missing\u2028agent", KEY, 404, "invalid_request_error", "unknown A2A agent", "missingagent"],
    ["refuser", RESTRICTED_KEY, 403, "permission_denied", "this key may not reach A2A agent"],
  ] as const)("records an undispatched call to %s", async ([agent, token, status, errorClass, message, diagnosticName], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const metricCounts = async () => {
      const samples = await scrapeMetrics(app!.metricsUrl);
      return {
        agent: samples.filter(
          (sample) => sample.name === "aisix_a2a_requests_total" && sample.labels.agent === agent,
        ),
        generic: samples.filter(
          (sample) => sample.name === "aisix_requests_total" &&
            sample.labels.provider === "a2a" && sample.labels.status === String(status),
        ).reduce((sum, sample) => sum + sample.value, 0),
      };
    };
    const before = await metricCounts();
    const res = await request(agent, "message/send", token);
    expect(res.status).toBe(status);
    const reply = await res.text();
    expect(reply).toBe(`${message}: ${agent}`);

    const row = await rowFor(res);
    expect(row.get("status_code")).toBe(String(status));
    expect(row.get("error_class")).toBe(errorClass);
    expect(row.get("error_message")).toBe(message);
    expect(row.get("a2a_agent_name")).toBe(diagnosticName ?? agent);
    expect(row.get("total_tokens") ?? "0").toBe("0");
    expect(row.get("cost") ?? "0").toBe("0");
    expect(row.get("prompt")).toBeUndefined();
    const full = await rowFor(res, FULL_LOGSTORE);
    expect(JSON.parse(full.get("prompt") ?? "null")).toEqual({
      jsonrpc: "2.0", id: 1, method: "message/send", params: { message: { role: "user", parts: [] } },
    });
    expect(full.get("response")).toBe(reply);

    const after = await metricCounts();
    expect(after.generic - before.generic).toBe(1);
    if (status === 404) {
      expect(after.agent).toEqual(before.agent);
    } else {
      const denied = ({ agent }: typeof before) => agent
        .filter((sample) => sample.labels.status === "4xx")
        .reduce((sum, sample) => sum + sample.value, 0);
      expect(denied(after) - denied(before)).toBe(1);
    }
  });

  test.for([
    ["message/send", "application/json"],
    ["message/stream", "text/event-stream"],
  ] as const)("%s", async ([method, contentType], ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await fetch(`${app!.proxyUrl}/a2a/refuser`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${KEY}`,
        "content-type": "application/json",
        accept: `${contentType}, application/json`,
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method,
        params: { message: { role: "user", parts: [] } },
      }),
    });
    const body = await res.text();
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toContain(contentType);
    expect(body).toContain(SENTINEL);
    expect(body).toContain("-32004");

    const requestId = res.headers.get("x-aisix-request-id");
    const row = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId,
      `row ${requestId}`,
    );
    expect(row.get("status_code")).toBe("200");
    expect(row.get("error_class")).toBe("upstream_in_band");
    expect(row.get("error_message")).toBe("upstream agent returned JSON-RPC error -32004");
    expect(JSON.stringify(Object.fromEntries(row))).not.toContain(SENTINEL);

    // A full-content export carries what the agent actually answered.
    const fullRow = await waitForSlsLog(
      sls!,
      FULL_LOGSTORE,
      (l) => l.get("request_id") === requestId,
      `full row ${requestId}`,
    );
    expect(fullRow.get("error_message")).toBe("upstream agent returned JSON-RPC error -32004");
    expect(fullRow.get("response")).toContain(SENTINEL);

    const traceId = row.get("trace_id");
    await expect
      .poll(() => otlp!.spans.filter((s) => s.traceId === traceId && s.kind === 3).length, {
        timeout: 10_000,
      })
      .toBeGreaterThan(0);
    const spans = otlp!.spans.filter((s) => s.traceId === traceId);
    const carrier = spans.find((s) => s.attributes["gen_ai.operation.name"] === "invoke_agent")!;
    expect(carrier.kind).toBe(3);
    expect(carrier.statusCode).toBe(2);
    expect(carrier.attributes["error.type"]).toBe("upstream_in_band");
    expect(spans.find((s) => s.kind === 2)?.statusCode ?? 0).toBe(0);
  });

  test("a caller that stops reading at the error has not abandoned the stream", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await fetch(`${app!.proxyUrl}/a2a/holder`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${KEY}`,
        "content-type": "application/json",
        accept: "text/event-stream, application/json",
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "message/stream",
        params: { message: { role: "user", parts: [] } },
      }),
    });
    expect(res.status).toBe(200);
    const reader = res.body!.getReader();
    let seen = "";
    while (!seen.includes(SENTINEL)) {
      const { value, done } = await reader.read();
      if (done) break;
      seen += new TextDecoder().decode(value);
    }
    expect(seen).toContain(SENTINEL);
    await reader.cancel();

    const requestId = res.headers.get("x-aisix-request-id");
    const row = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId,
      `row ${requestId}`,
    );
    expect(row.get("status_code")).toBe("200");
    expect(row.get("error_class")).toBe("upstream_in_band");
  });
});
