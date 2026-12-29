import { createHash } from "node:crypto";
import { createServer, request, type IncomingHttpHeaders, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  scrapeMetrics,
  spawnApp,
  startMockSls,
  sumMetric,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: what a passthrough route tells the client and its own records about an
// upstream that breaks off, fails, or is refused by a guardrail.

const CALLER = "sk-pt-exchange";
const LOGSTORE = "pt-exchange";
const CREDENTIAL_REF = "mock-pt-exchange";
const BLOCK = "FORBIDDEN";
const MODERATION_MS = 700;
const data = (event: unknown) => `data: ${JSON.stringify(event)}\n\n`;
const chat = (content: string, finish_reason: string | null = null) =>
  data({ id: "c", object: "chat.completion.chunk", model: "m", choices: [{ index: 0, delta: { content }, finish_reason }] });
const SSE_ERROR = data({ error: { message: "bad input", type: "invalid_request_error" } });

type Ending = "break" | "stall" | "end";
/** Frames, then how the upstream leaves the connection. */
const STREAMS: Record<string, [string, Ending]> = {
  "breaks-between-events": [chat("one ") + chat("two"), "break"],
  "breaks-inside-an-event": [chat("one ") + chat("two") + chat("three").slice(0, 40), "break"],
  "breaks-inside-its-last-event": [chat("one ") + chat("two") + "data: [DONE]", "break"],
  "stalls-inside-an-event": [chat("one ") + chat("two") + chat("three").slice(0, 40), "stall"],
  "breaks-after-its-finish-reason": [chat("one ") + chat("two", "stop"), "break"],
  "breaks-after-its-stop-reason": [
    data({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "two" } }) +
      data({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 1 } }),
    "break",
  ],
  "stalls-after-done": [chat("one ") + chat("two", "stop") + "data: [DONE]\n\n", "stall"],
  "refused-responses": [
    [
      { type: "response.created", sequence_number: 0, response: { id: "resp_1", object: "response", status: "in_progress", output: [] } },
      { type: "response.output_text.delta", sequence_number: 1, item_id: "i", output_index: 0, content_index: 0, delta: BLOCK },
    ]
      .map((event) => `event: ${event.type}\n${data(event)}`)
      .join(""),
    "end",
  ],
  "failed-completions": [data({ error: { message: "engine died", type: "internal_error" } }) + "data: [DONE]\n\n", "end"],
};

describe("passthrough upstream exchanges", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let upstream: Server | undefined;
  let moderation: Server | undefined;
  const requests: Array<{ url: string; headers: IncomingHttpHeaders }> = [];

  const listen = async (answer: (name: string, res: ServerResponse) => void) => {
    const server = createServer((req, res) => {
      requests.push({ url: req.url!, headers: req.headers });
      req.resume().on("end", () => answer(req.url!.split("?")[0]!.split("/").pop()!, res));
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    return [server, `http://127.0.0.1:${(server.address() as AddressInfo).port}`] as const;
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    let upstreamUrl: string;
    let moderationUrl: string;
    [upstream, upstreamUrl] = await listen((name, res) => {
      const stream = STREAMS[name];
      if (stream) {
        const [frames, ending] = stream;
        res.writeHead(200, { "content-type": "text/event-stream" }).write(frames);
        if (ending === "break") setTimeout(() => res.destroy(), 50);
        if (ending === "end") res.end();
      } else if (name === "sized-error") {
        res.writeHead(400, { "content-type": "text/event-stream", "content-length": SSE_ERROR.length }).end(SSE_ERROR);
      } else if (name === "count_tokens") {
        res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ input_tokens: 7 }));
      } else {
        res.writeHead(200, { "content-type": "application/json" }).end(
          JSON.stringify({
            choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
            usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
          }),
        );
      }
    });
    [moderation, moderationUrl] = await listen((_, res) => {
      setTimeout(() => {
        res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ blocklistsMatch: [], categoriesAnalysis: [] }));
      }, MODERATION_MS);
    });
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-pt-exchange",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    const pk = await seed.createProviderKey({ display_name: "exchange", api_key: "sk-mock", api_base: upstreamUrl });
    const keyword = { kind: "keyword", patterns: [{ kind: "literal", value: BLOCK }] };
    const rules: Record<string, Record<string, unknown> | undefined> = {
      plain: undefined,
      guarded: keyword,
      moderated: { kind: "azure_content_safety_text_moderation", endpoint: moderationUrl, api_key: "mock" },
    };
    for (const [name, rule] of Object.entries(rules)) {
      const route = await seed.createPassthroughRoute({
        name,
        path_prefix: `/${name}`,
        target_url: upstreamUrl,
        provider_key_id: pk.id,
        timeout_ms: 1500,
      });
      if (!rule) continue;
      const guardrail = await seed.createGuardrail({ name, enabled: true, hook_point: "output", ...rule }, { attach: false });
      await seed.attachGuardrailToRoute(guardrail.id, route.id);
    }
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
      allowed_routes: ["*"],
    });
    await waitConfigPropagation(async () => {
      const res = await send("plain/ready", {});
      return res.status === 200;
    });
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    upstream?.closeAllConnections();
    upstream?.close();
    moderation?.close();
    await sls?.close();
  });

  /** What a client reads, and whether the body ended or was broken off. */
  const send = (path: string, body: unknown, headers: Record<string, string> = { authorization: `Bearer ${CALLER}` }) =>
    new Promise<{ status: number; id: string; text: string; whole: boolean }>((resolve, reject) => {
      const req = request(`${app!.proxyUrl}/${path}`, { method: "POST", headers: { "content-type": "application/json", ...headers } }, (res) => {
        let text = "";
        res.setEncoding("utf8").on("data", (chunk: string) => (text += chunk));
        res.on("error", () => {});
        res.on("close", () =>
          resolve({ status: res.statusCode!, id: res.headers["x-aisix-request-id"] as string, text, whole: res.complete }),
        );
      });
      req.on("error", reject);
      req.end(body === undefined ? undefined : JSON.stringify(body));
    });
  const usage = (id: string) => waitForSlsLog(sls!, LOGSTORE, (log) => log.get("request_id") === id, "usage");
  const CHAT = { model: "m", stream: true, messages: [{ role: "user", content: "go" }] };

  // The client sees the answer break off where the upstream did, with what
  // arrived whole before it, unless the answer was already complete.
  test.for([
    ["breaks-between-events", false, "502"],
    ["breaks-inside-an-event", false, "502"],
    ["breaks-inside-its-last-event", false, "502"],
    ["stalls-inside-an-event", false, "504"],
    ["breaks-after-its-finish-reason", true, "200"],
    ["breaks-after-its-stop-reason", true, "200"],
    ["stalls-after-done", true, "200"],
  ] as const)("a stream that %s", async ([name, whole, status], ctx) => {
    if (!app || !sls) return ctx.skip();
    for (const route of ["plain", "guarded"]) {
      const res = await send(`${route}/${name}`, CHAT);
      expect(res.status).toBe(200);
      expect(res.text).toContain('"two"');
      expect(res.text).not.toContain("guardrail");
      expect(res.whole).toBe(whole);
      const row = await usage(res.id);
      expect(row.get("status_code")).toBe(status);
      expect(row.get("guardrail_blocked") ?? "false").toBe("false");
    }
  });

  test("a refused Responses stream ends on response.failed", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await send("guarded/refused-responses", { model: "m", stream: true, input: "go" });
    expect(res.text).not.toContain(BLOCK);
    const events = res.text.split("\n").filter((l) => l.startsWith("data: ")).map((l) => JSON.parse(l.slice(6)));
    expect(events.map((e) => e.type)).toEqual(["error", "response.failed"]);
    expect(events[0].code).toBe("content_filter");
    expect(events[1].response).toMatchObject({ id: "resp_1", status: "failed", error: { code: "invalid_prompt" } });
  });

  test("an upstream error in a completions stream reaches the client under an output rule", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await send("guarded/failed-completions", { model: "m", stream: true, prompt: "go" });
    expect(res.text).toBe(STREAMS["failed-completions"]![0]);
  });

  test("an SSE error with a Content-Length is recorded as the upstream's", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const res = await send("plain/sized-error", CHAT);
    expect([res.status, res.text]).toEqual([400, SSE_ERROR]);
    const row = await usage(res.id);
    expect(row.get("status_code")).toBe("400");
    expect(row.get("error_message")).toContain("bad input");
  });

  test("a POST without a body tells the upstream its length", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await send("plain/batches/b_1/cancel", undefined, { authorization: `Bearer ${CALLER}`, "content-length": "0" });
    expect(res.status).toBe(200);
    expect(requests.find((r) => r.url === "/batches/b_1/cancel")!.headers["content-length"]).toBe("0");
  });

  test("the upstream latency leaves out the output rule's check", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const res = await send("moderated/chat", { ...CHAT, stream: false });
    expect(res.status).toBe(200);
    const row = await usage(res.id);
    expect(Number(row.get("downstream_latency_ms"))).toBeGreaterThanOrEqual(MODERATION_MS);
    expect(Number(row.get("upstream_latency_ms"))).toBeLessThan(MODERATION_MS);
  });

  test("a token count is no LLM request, and the access log names the provider", async (ctx) => {
    if (!app) return ctx.skip();
    const total = async () => sumMetric(await scrapeMetrics(app!.metricsUrl), "aisix_llm_requests_total", { endpoint: "/passthrough_route" });
    const before = await total();
    const res = await send("plain/v1/messages/count_tokens", { ...CHAT, stream: false });
    expect(res.text).toBe('{"input_tokens":7}');
    const line = await waitForLogLine(app, (l) => l.includes(res.id) && l.includes("/plain/v1/messages/count_tokens"), "access log");
    expect(line).toContain("openai");
    expect(line).not.toContain('"provider":"plain"');
    expect(await total()).toBe(before);
  });

  test("a request without a credential counts as a denied authentication", async (ctx) => {
    if (!app) return ctx.skip();
    const denied = async () =>
      sumMetric(await scrapeMetrics(app!.metricsUrl), "aisix_auth_decisions_total", { reason: "missing_credentials" });
    const before = await denied();
    expect((await send("plain/chat", CHAT, {})).status).toBe(401);
    expect(await denied()).toBe(before + 1);
  });
});
