import { createHash, randomUUID } from "node:crypto";
import { createServer as createHttpServer, type Server as HttpServer } from "node:http";
import { createServer as createTcpServer } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  metricDelta,
  SeedClient,
  scrapeMetrics,
  slsLogsFor,
  spawnApp,
  startMcpUpstream,
  startMockSls,
  startRestUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type McpUpstream,
  type MockSls,
  type RestUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type CapturedSpan, type MockOtlp } from "../harness/otlp-mock.js";

// A tool call can fail behind a `200`: the tool says so with `isError`, or the
// gateway turns an upstream failure into a JSON-RPC error. The caller's answer
// stays as it was. The telemetry names the failure with safe detail, marks the
// tool span as failed, and carries what the tool said only where the exporter's
// content mode and the output guardrails allow it.

const CALLER = "sk-mcp-tool-failure";
const RESTRICTED = "sk-mcp-tool-failure-restricted";
const CREDENTIAL_REF = "mock";
const LOGSTORE = "tool-failure";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

/** What a failing tool or upstream said. It must never reach `error_message`. */
const SENTINEL = "sentinel-tool-output-7f3a";
const EMAIL = "alice@example.com";
const TOOL_TEXT = `${SENTINEL} for ${EMAIL}`;
const TOKEN_SENTINEL = "sentinel-oauth-response-92dc";
const TOKEN_QUERY_SENTINEL = "sentinel-oauth-query-49b2";
const OAUTH_SECRET = "sentinel-oauth-secret-032d";

interface RpcAnswer {
  status: number;
  requestId: string;
  body: {
    result?: { isError?: boolean; content?: Array<{ text?: string }>; tools?: unknown[] };
    error?: { code: number; message: string };
  };
}

interface Failure {
  errorClass: string;
  errorMessage: string;
}

describe.each(["full", "metadata_only"] as const)(
  "tool call failures under content_mode=%s",
  (mode) => {
    let etcdReachable = false;
    let app: SpawnedApp | undefined;
    let sls: MockSls | undefined;
    let otlp: MockOtlp | undefined;
    let faulty: McpUpstream | undefined;
    let rejectsToken: McpUpstream | undefined;
    let rest: RestUpstream | undefined;
    let tokenEndpoint: HttpServer | undefined;
    const tokenRequests: string[] = [];

    beforeAll(async () => {
      const etcd = new EtcdClient();
      etcdReachable = await etcd.ping();
      if (!etcdReachable) return;
      sls = await startMockSls();
      otlp = await startMockOtlp();
      rest = await startRestUpstream();
      tokenEndpoint = createHttpServer((req, res) => {
        tokenRequests.push(req.method ?? "");
        req.resume();
        if (req.url === "/issue") {
          res.writeHead(200, { "content-type": "application/json" }).end(
            JSON.stringify({ access_token: "issued-token", expires_in: 3600 }),
          );
          return;
        }
        res.writeHead(401, { "content-type": "application/json" }).end(
          JSON.stringify({ error: "invalid_client", error_description: TOKEN_SENTINEL }),
        );
      });
      tokenEndpoint.keepAliveTimeout = 120_000;
      tokenEndpoint.headersTimeout = 125_000;
      await new Promise<void>((resolve) => tokenEndpoint!.listen(0, "127.0.0.1", resolve));
      const tokenPort = (tokenEndpoint.address() as { port: number }).port;
      const oauth = {
        auth_type: "oauth2",
        client_id: "tool-failure",
        secret: OAUTH_SECRET,
        token_url: `http://127.0.0.1:${tokenPort}/token?private=${TOKEN_QUERY_SENTINEL}`,
      };
      faulty = await startMcpUpstream("faulty", {
        mediaResult: { content: [{ type: "text", text: TOOL_TEXT }] },
        toolFaults: {
          http500: { kind: "http", status: 500, body: TOOL_TEXT },
          html: { kind: "http", status: 200, body: `<html>${TOOL_TEXT}</html>`, contentType: "text/html" },
          rpcerror: { kind: "jsonrpc", code: -32000, message: TOOL_TEXT },
          hangs: { kind: "hang" },
        },
      });
      rejectsToken = await startMcpUpstream("rejects-token", {
        rejectAuthorization: () => true,
      });
      app = await spawnApp({
        extraEnv: {
          [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
          [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
        },
      });
      const seed = new SeedClient(etcd, app.etcdPrefix);
      await seed.createObservabilityExporter({
        name: "tool-failure-sls",
        enabled: true,
        kind: "aliyun_sls",
        endpoint: sls.url,
        project: "tool-failure",
        logstore: LOGSTORE,
        credential_ref: CREDENTIAL_REF,
        content_mode: mode,
      });
      await seed.createObservabilityExporter({
        name: "tool-failure-otlp",
        enabled: true,
        kind: "otlp_http",
        endpoint: otlp.url,
        content_mode: mode,
      });
      await seed.createGuardrail({
        name: "tool-failure-mask",
        enabled: true,
        hook_point: "output",
        kind: "pii",
        detectors: [{ type: "email", action: "mask" }],
      });
      await seed.update("mcp_servers", randomUUID(), {
        name: "faulty",
        url: faulty.url,
        enabled: true,
      });
      await seed.update("mcp_servers", randomUUID(), {
        name: "slow",
        url: faulty.url,
        enabled: true,
        timeout_ms: 500,
      });
      const closedPort = await unusedPort();
      await seed.update("mcp_servers", randomUUID(), {
        name: "gone",
        url: `http://127.0.0.1:${closedPort}/mcp`,
        enabled: true,
      });
      await seed.update("mcp_servers", randomUUID(), {
        name: "signedout",
        url: faulty.url,
        enabled: true,
        auth_type: "oauth2",
        client_id: oauth.client_id,
        secret: oauth.secret,
        token_url: `http://127.0.0.1:${closedPort}/token?private=${TOKEN_QUERY_SENTINEL}`,
      });
      await seed.update("mcp_servers", randomUUID(), {
        name: "oauthnative",
        url: faulty.url,
        enabled: true,
        ...oauth,
      });
      await seed.update("mcp_servers", randomUUID(), {
        name: "rejectstoken",
        url: rejectsToken.url,
        enabled: true,
        ...oauth,
        token_url: `http://127.0.0.1:${tokenPort}/issue`,
      });
      const erp = {
        type: "openapi",
        url: rest.baseUrl,
        enabled: true,
        spec: {
          openapi: "3.0.0",
          info: { title: "ERP", version: "1.0.0" },
          paths: {
            "/fail": { get: { operationId: "failAlways" } },
            "/items/{id}": {
              get: { operationId: "getItem", parameters: [
                { in: "path", name: "id", required: true, schema: { type: "string" } },
              ] },
            },
          },
        },
      };
      await seed.update("mcp_servers", randomUUID(), { name: "erp", ...erp });
      await seed.update("mcp_servers", randomUUID(), {
        name: "oauthopenapi",
        ...erp,
        ...oauth,
      });
      await seed.update("mcp_servers", randomUUID(), {
        name: "erpclosed",
        ...erp,
        url: `http://127.0.0.1:${closedPort}/v1`,
      });
      await seed.createApiKey({
        key_hash: hash(RESTRICTED),
        allowed_models: ["*"],
        mcp_access: { allow: ["faulty__echo"] },
      });
      await seed.createApiKey({
        key_hash: hash(CALLER),
        allowed_models: ["*"],
        mcp_access: { allow: ["*"] },
      });
      await waitConfigPropagation(async () => {
        const res = await fetch(`${app!.proxyUrl}/v1/models`, {
          headers: { authorization: `Bearer ${CALLER}` },
        });
        await res.arrayBuffer();
        return res.status === 200;
      });
    }, 120_000);

    afterAll(async () => {
      await app?.exit();
      await sls?.close();
      await otlp?.close();
      await faulty?.close();
      await rejectsToken?.close();
      await rest?.close();
      if (tokenEndpoint) {
        await new Promise<void>((resolve) => tokenEndpoint!.close(() => resolve()));
      }
    });

    async function rpc(
      method: string,
      params: Record<string, unknown>,
      token = CALLER,
      path = "/mcp",
    ): Promise<RpcAnswer> {
      const res = await fetch(`${app!.proxyUrl}${path}`, {
        method: "POST",
        headers: {
          authorization: `Bearer ${token}`,
          "content-type": "application/json",
          accept: "application/json, text/event-stream",
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
      });
      return {
        status: res.status,
        requestId: res.headers.get("x-aisix-request-id") ?? "",
        body: (await res.json()) as RpcAnswer["body"],
      };
    }

    const callTool = (name: string, args: Record<string, unknown> = {}, token = CALLER) =>
      rpc("tools/call", { name, arguments: args }, token);

    const rowOf = (requestId: string) =>
      waitForSlsLog(sls!, LOGSTORE, (l) => l.get("request_id") === requestId, `row ${requestId}`);

    async function spansOf(row: Map<string, string>): Promise<CapturedSpan[]> {
      const traceId = row.get("trace_id");
      expect(traceId, "the row names its trace").toBeTruthy();
      const deadline = Date.now() + 10_000;
      while (Date.now() < deadline) {
        const spans = otlp!.spans.filter((s) => s.traceId === traceId);
        if (spans.some((s) => s.kind === 2)) {
          return spans;
        }
        await new Promise((r) => setTimeout(r, 100));
      }
      throw new Error(`no SERVER span in trace ${traceId}`);
    }

    /** The row and the tool span say the same thing about how the call ended. */
    async function expectTelemetry(answer: RpcAnswer, failure: Failure | null, dispatched = true) {
      const row = await rowOf(answer.requestId);
      expect(row.get("status_code")).toBe("200");
      expect(row.get("error_class")).toBe(failure?.errorClass);
      expect(row.get("error_message")).toBe(failure?.errorMessage);

      const spans = await spansOf(row);
      const toolSpans = spans.filter((s) =>
        s.kind === 3 && s.attributes["gen_ai.operation.name"] === "execute_tool"
      );
      expect(toolSpans).toHaveLength(dispatched ? 1 : 0);
      const tool = toolSpans[0];
      if (dispatched) {
        expect(tool!.statusCode).toBe(failure ? 2 : 0);
        expect(tool!.attributes["error.type"]).toBe(failure?.errorClass);
        expect(tool!.attributes["aisix.error_class"]).toBe(failure?.errorClass);
        expect(tool!.attributes["aisix.error_message"]).toBe(failure?.errorMessage);
        expect(tool!.attributes["http.response.status_code"]).toBe(200);
      } else {
        expect(row.get("upstream_latency_ms")).toBe("0");
      }
      const server = spans.find((s) => s.kind === 2);
      expect(server, "the request has a SERVER span").toBeDefined();
      expect(server!.statusCode, "a 200 leaves the SERVER span unset").toBe(0);
      expect(server!.attributes["error.type"]).toBeUndefined();
      return { row, tool, spans };
    }

    function expectJsonRpcFailure(answer: RpcAnswer, server: string) {
      expect(answer.status).toBe(200);
      expect(answer.body.result).toBeUndefined();
      expect(answer.body.error?.code).toBe(-32603);
      expect(answer.body.error?.message).toBe(
        `upstream MCP server '${server}' failed to call tool`,
      );
    }

    test("isError: the result reaches the caller and the row says the tool failed", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const answer = await callTool("faulty__media", { failed: true });
      expect(answer.status).toBe(200);
      expect(answer.body.error).toBeUndefined();
      expect(answer.body.result?.isError).toBe(true);
      expect(answer.body.result?.content?.[0]?.text).toBe(
        `${SENTINEL} for [EMAIL_REDACTED]`,
      );

      const { row, tool } = await expectTelemetry(answer, {
        errorClass: "tool_error",
        errorMessage: "MCP tool returned isError",
      });

      const exported = JSON.stringify(Object.fromEntries(row)) + JSON.stringify(tool!.attributes);
      expect(exported, "the output mask holds on a failure row").not.toContain(EMAIL);
      if (mode === "full") {
        expect(row.get("response")).toContain(SENTINEL);
        expect(row.get("response")).toContain("[EMAIL_REDACTED]");
        expect(String(tool!.attributes["gen_ai.tool.call.result"])).toContain(SENTINEL);
      } else {
        expect(exported, "metadata_only exports nothing the tool said").not.toContain(SENTINEL);
        expect(row.get("response")).toBeUndefined();
        expect(tool!.attributes["gen_ai.tool.call.result"]).toBeUndefined();
      }
    });

    test.for([
      [
        "upstream 500",
        "faulty__http500",
        "faulty",
        "upstream_status",
        "upstream MCP server returned HTTP 500",
      ],
      [
        "upstream timeout",
        "slow__hangs",
        "slow",
        "timeout",
        "upstream MCP tools/call timed out",
      ],
      [
        "connection failure",
        "gone__echo",
        "gone",
        "transport",
        "upstream MCP session startup failed: connection refused",
      ],
      [
        "OpenAPI connection failure",
        "erpclosed__failalways",
        "erpclosed",
        "transport",
        "upstream OpenAPI request failed: connection refused",
      ],
      [
        "an answer the MCP client cannot read",
        "faulty__html",
        "faulty",
        "upstream_decode",
        "upstream MCP tools/call returned an unsupported response content type",
      ],
      [
        "the OAuth token endpoint cannot be reached",
        "signedout__echo",
        "signedout",
        "credential_error",
        "upstream OAuth token endpoint connection failed: connection refused",
        false,
      ],
      [
        "an openapi tool that does not exist",
        "erp__nosuchtool",
        "erp",
        "tool_not_found",
        "MCP tool not found",
        false,
      ],
      [
        "JSON-RPC error inside a 200",
        "faulty__rpcerror",
        "faulty",
        "upstream_in_band",
        "upstream MCP server returned JSON-RPC error -32000",
      ],
    ] as const)("%s", async ([, tool, server, errorClass, errorMessage, dispatched], ctx) => {
      if (!etcdReachable) return ctx.skip();
      const answer = await callTool(tool, { text: "hi" });
      expectJsonRpcFailure(answer, server);

      const { row, tool: span } = await expectTelemetry(answer, { errorClass, errorMessage }, dispatched);
      const exported = JSON.stringify([Object.fromEntries(row), span?.attributes]);
      expect(exported, "what the upstream said stays out").not.toContain(SENTINEL);
      expect(exported).not.toContain(TOKEN_QUERY_SENTINEL);
    });

    test.for([
      [
        "/mcp", "echo",
        "tool name 'echo' is missing a 'server__tool' prefix",
        "invalid_request_error", "MCP tool name is missing a 'server__tool' prefix",
      ],
      [
        "/mcp", "unknown__echo",
        "unknown MCP server 'unknown'",
        "invalid_request_error", "unknown MCP server",
      ],
      [
        "/mcp/faulty", "erp__failalways",
        "tool 'erp__failalways' is not available",
        "permission_denied", "MCP tool access denied",
      ],
    ] as const)("invalid tool namespace %s %s", async ([path, name, message, errorClass, errorMessage], ctx) => {
      if (!etcdReachable) return ctx.skip();
      const answer = await rpc("tools/call", { name, arguments: {} }, CALLER, path);
      expect(answer.status).toBe(200);
      expect(answer.body.error).toMatchObject({ code: -32602, message });
      await expectTelemetry(answer, { errorClass, errorMessage }, false);
    });

    test.for([
      [{}, "missing required path parameter 'id'"],
      [{ id: [] }, "path parameter 'id' must be a string, number, or boolean"],
    ] as const)("OpenAPI path argument %j is attributed to the gateway", async ([args, message], ctx) => {
      if (!etcdReachable) return ctx.skip();
      const before = await scrapeMetrics(app!.metricsUrl);
      const answer = await callTool("erp__getitem", { ...args });
      expect(answer.status).toBe(200);
      expect(answer.body.error).toBeUndefined();
      expect(answer.body.result?.isError).toBe(true);
      expect(answer.body.result?.content?.[0]?.text).toBe(message);
      await expectTelemetry(answer, {
        errorClass: "invalid_request_error",
        errorMessage: message,
      }, false);
      expect(metricDelta(before, await scrapeMetrics(app!.metricsUrl), "aisix_proxy_requests_total", {
        provider: "mcp",
        status: "200",
        error_source: "aisix",
      })).toBe(1);
    });

    test.for([
      ["native aggregate", "/mcp", "oauthnative", "oauthnative__echo"],
      ["native scoped", "/mcp/oauthnative", "oauthnative", "echo"],
      ["OpenAPI aggregate", "/mcp", "oauthopenapi", "oauthopenapi__failalways"],
      ["OpenAPI scoped", "/mcp/oauthopenapi", "oauthopenapi", "failalways"],
    ] as const)("%s names the OAuth token endpoint's HTTP 401", async ([, path, server, name], ctx) => {
      if (!etcdReachable) return ctx.skip();
      const before = tokenRequests.length;
      const nativeCalls = faulty!.received.length;
      const answer = await rpc("tools/call", { name, arguments: {} }, CALLER, path);
      expectJsonRpcFailure(answer, server);
      expect(tokenRequests.slice(before)).toEqual(["POST"]);
      expect(faulty!.received.length).toBe(nativeCalls);

      const { row, spans } = await expectTelemetry(answer, {
        errorClass: "credential_error",
        errorMessage: "upstream OAuth token endpoint returned HTTP 401 Unauthorized",
      }, false);
      const exported = JSON.stringify([answer.body, Object.fromEntries(row), spans]);
      for (const sentinel of [TOKEN_SENTINEL, TOKEN_QUERY_SENTINEL, OAUTH_SECRET]) {
        expect(exported).not.toContain(sentinel);
      }
    });

    test("the MCP upstream's own HTTP 401 records a dispatched attempt", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const before = tokenRequests.length;
      const requests = rejectsToken!.received.length;
      const answer = await callTool("rejectstoken__echo");
      expectJsonRpcFailure(answer, "rejectstoken");
      expect(tokenRequests.slice(before)).toEqual(["POST"]);
      expect(rejectsToken!.received.length - requests).toBe(1);
      await expectTelemetry(answer, {
        errorClass: "upstream_status",
        errorMessage: "upstream MCP server returned HTTP 401",
      });
    });

    test("missing a required OpenAPI path argument records no upstream span", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const answer = await callTool("erp__getitem");
      expect(answer.status).toBe(200);
      expect(answer.body.result?.isError).toBe(true);
      await expectTelemetry(answer, {
        errorClass: "invalid_request_error",
        errorMessage: "missing required path parameter 'id'",
      }, false);
    });

    test("an openapi tool whose API answers 500 reports the status", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const answer = await callTool("erp__failalways");
      expect(answer.status).toBe(200);
      expect(answer.body.result?.isError).toBe(true);
      await expectTelemetry(answer, {
        errorClass: "upstream_status",
        errorMessage: "upstream MCP server returned HTTP 500",
      });
    });

    test("a successful tools/call is not marked failed", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const answer = await callTool("faulty__echo", { text: "hi" });
      expect(answer.status).toBe(200);
      expect(answer.body.result?.isError).toBe(false);
      expect(answer.body.result?.content?.[0]?.text).toBe("faulty:hi");
      await expectTelemetry(answer, null);
    });

    test("tools/list files no row and no failure", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const answer = await rpc("tools/list", {});
      expect(answer.status).toBe(200);
      expect(answer.body.result?.tools?.length).toBeGreaterThan(0);
      // A later call's row proves the exporter has passed this request.
      await rowOf((await callTool("faulty__echo", { text: "barrier" })).requestId);
      expect(slsLogsFor(sls!, LOGSTORE).filter((l) => l.get("request_id") === answer.requestId)).toEqual([]);
    });

    test("an ACL refusal keeps its answer and is named on the row", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const answer = await callTool("faulty__reverse", { text: "hi" }, RESTRICTED);
      expect(answer.status).toBe(200);
      expect(answer.body.error?.code).toBe(-32602);
      expect(answer.body.error?.message).toBe("tool 'faulty__reverse' is not available");
      await expectTelemetry(answer, {
        errorClass: "permission_denied",
        errorMessage: "MCP tool access denied",
      }, false);
    });

    test("the access log and the request counters name the failure as the upstream's", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const answer = await callTool("faulty__media", { failed: true });
      await rowOf(answer.requestId);
      const line = await waitForLogLine(
        app!,
        (l) => l.includes(answer.requestId) && l.includes("status_code"),
        "the tool call's access-log line",
      );
      expect(line).toContain("tool_error");
      expect(line).toContain("MCP tool returned isError");
      expect(line).not.toContain(SENTINEL);

      const samples = await scrapeMetrics(app!.metricsUrl);
      const upstreamFailures = samples.filter(
        (s) =>
          s.labels.provider === "mcp" &&
          s.labels.status === "200" &&
          s.labels.error_source === "upstream",
      );
      expect(upstreamFailures.length, "a counter names the upstream").toBeGreaterThan(0);
    });
  },
);

async function unusedPort(): Promise<number> {
  const server = createTcpServer();
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const port = (server.address() as { port: number }).port;
  await new Promise((r) => server.close(r));
  return port;
}
