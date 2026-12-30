import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a verbatim `/v1/responses` stream under a `window` output PII row,
// whose aggregate events (`response.output_text.done`,
// `response.content_part.done`, `response.output_item.done`,
// `response.completed`) carry text the deltas did not: an upstream that
// streams no deltas at all, and one whose aggregates add to what the deltas
// said. That text is scanned as its own before it goes out: masked in every
// aggregate and counted once, or refused by a blocking row. The same holds
// for a tool call whose arguments no delta streamed.

const KEY = "sk-responses-aggregate-mask-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const CREDENTIAL_REF = "mock";
const LOGSTORE = "responses-aggregate-mask";

const EMAIL = "jane.doe@example.com";
const MASKED = "[EMAIL_REDACTED]";
const FILL = "The quarterly report covers revenue and staffing. ";

const responseFrames = (deltas: string[], full: string, toolArgs?: string): string[] => {
  let seq = 0;
  const ev = (type: string, body: Record<string, unknown>) =>
    `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: seq++, ...body })}\n\n`;
  const at = { item_id: "msg_1", output_index: 0, content_index: 0 };
  const message = {
    id: "msg_1",
    type: "message",
    role: "assistant",
    status: "completed",
    content: [{ type: "output_text", text: full, annotations: [] }],
  };
  const response = (status: string, output: unknown[]) => ({
    id: "resp_agg",
    object: "response",
    created_at: 1,
    status,
    model: "gpt-4o-mini",
    output,
    ...(status === "completed" ? { usage: { input_tokens: 5, output_tokens: 20, total_tokens: 25 } } : {}),
  });
  const call = toolArgs && {
    id: "fc_1",
    type: "function_call",
    status: "completed",
    call_id: "call_1",
    name: "send_mail",
    arguments: toolArgs,
  };
  return [
    ev("response.created", { response: response("in_progress", []) }),
    ev("response.output_item.added", {
      output_index: 0,
      item: { id: "msg_1", type: "message", role: "assistant", status: "in_progress", content: [] },
    }),
    ev("response.content_part.added", { ...at, part: { type: "output_text", text: "", annotations: [] } }),
    ...deltas.map((delta) => ev("response.output_text.delta", { ...at, delta })),
    ev("response.output_text.done", { ...at, text: full }),
    ev("response.content_part.done", { ...at, part: { type: "output_text", text: full, annotations: [] } }),
    ev("response.output_item.done", { output_index: 0, item: message }),
    ...(call
      ? [
          ev("response.output_item.added", { output_index: 1, item: { ...call, status: "in_progress", arguments: "" } }),
          ev("response.function_call_arguments.delta", { item_id: "fc_1", output_index: 1, delta: toolArgs }),
          ev("response.function_call_arguments.done", { item_id: "fc_1", output_index: 1, arguments: toolArgs }),
          ev("response.output_item.done", { output_index: 1, item: call }),
        ]
      : []),
    ev("response.completed", { response: response("completed", call ? [message, call] : [message]) }),
  ];
};

/** A call the upstream streams no argument deltas for, in the events that
 * carry it whole. */
const wholeCallFrames = (item: Record<string, unknown>, doneEvent?: Record<string, unknown>): string[] => {
  const ev = (type: string, body: Record<string, unknown>) =>
    `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;
  const call = { id: "call_item", call_id: "call_1", status: "completed", ...item };
  const response = { id: "resp_call", object: "response", created_at: 1, model: "gpt-4o-mini" };
  return [
    ev("response.created", { response: { ...response, status: "in_progress", output: [] } }),
    ...(doneEvent ? [ev(doneEvent.type as string, { item_id: "call_item", output_index: 0, ...doneEvent })] : []),
    ev("response.output_item.done", { output_index: 0, item: call }),
    ev("response.completed", {
      response: { ...response, status: "completed", output: [call], usage: { input_tokens: 5, output_tokens: 20, total_tokens: 25 } },
    }),
  ];
};
const MAIL_ARGS = JSON.stringify({ to: EMAIL });
const WHOLE_CALLS: Record<string, string[]> = {
  function_call: wholeCallFrames(
    { type: "function_call", name: "send_mail", arguments: MAIL_ARGS },
    { type: "response.function_call_arguments.done", arguments: MAIL_ARGS },
  ),
  "function_call-item-only": wholeCallFrames({ type: "function_call", name: "send_mail", arguments: MAIL_ARGS }),
  custom_tool_call: wholeCallFrames(
    { type: "custom_tool_call", name: "mail", input: `to ${EMAIL}` },
    { type: "response.custom_tool_call_input.done", input: `to ${EMAIL}` },
  ),
  mcp_call: wholeCallFrames(
    { type: "mcp_call", server_label: "mail", name: "send_mail", arguments: MAIL_ARGS },
    { type: "response.mcp_call_arguments.done", arguments: MAIL_ARGS },
  ),
  "mcp_call-item-only": wholeCallFrames({ type: "mcp_call", server_label: "mail", name: "send_mail", arguments: MAIL_ARGS }),
  mcp_approval_request: wholeCallFrames({ type: "mcp_approval_request", server_label: "mail", name: "send_mail", arguments: MAIL_ARGS }),
  tool_search_call: wholeCallFrames({ type: "tool_search_call", execution: "client", arguments: { query: EMAIL } }),
};

const STREAMS: Record<string, string[]> = {
  ...WHOLE_CALLS,
  "aggregates-only": responseFrames([], `Contact ${EMAIL} for access.`),
  "aggregates-differ": responseFrames([FILL, FILL], `${FILL}${FILL}Contact ${EMAIL} for access.`),
  "aggregates-with-tool": responseFrames([], `Contact ${EMAIL} for access.`, JSON.stringify({ to: EMAIL })),
};

const MODELS: Record<string, [string, "mask" | "block" | "held"]> = {
  "resp-agg-only-mask": ["aggregates-only", "mask"],
  "resp-agg-differ-mask": ["aggregates-differ", "mask"],
  "resp-agg-only-block": ["aggregates-only", "block"],
  "resp-agg-tool-mask": ["aggregates-with-tool", "mask"],
  ...Object.fromEntries(
    Object.keys(WHOLE_CALLS).flatMap((call) => [
      [`resp-${call}-mask`, [call, "mask"]],
      [`resp-${call}-block`, [call, "block"]],
      [`resp-${call}-held`, [call, "held"]],
    ]),
  ),
};

type Ev = Record<string, unknown>;
const events = (body: string): Ev[] =>
  body
    .split("\n\n")
    .map((f) => f.split("\n").find((l) => l.startsWith("data: "))?.slice(6))
    .filter((p): p is string => !!p && p !== "[DONE]")
    .map((p) => JSON.parse(p) as Ev);

describe("aggregate events of a windowed /v1/responses stream", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let sls: MockSls | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      let body = "";
      req.on("data", (c: Buffer) => (body += c.toString()));
      req.on("end", () => {
        const stream = STREAMS[(JSON.parse(body) as { model: string }).model];
        if (!req.url?.startsWith("/v1/responses") || !stream) {
          res.writeHead(404, { "content-type": "application/json" });
          res.end("{}");
          return;
        }
        res.writeHead(200, { "content-type": "text/event-stream" });
        void (async () => {
          for (const f of stream) {
            res.write(f);
            await new Promise((r) => setTimeout(r, 5));
          }
          res.end();
        })();
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const port = (upstream.address() as { port: number }).port;
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });

    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-responses-aggregate-mask",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "full",
    });
    const pk = await seed.createProviderKey({
      display_name: "responses-aggregate-up",
      api_key: "sk-mock-upstream",
      api_base: `http://127.0.0.1:${port}/v1`,
    });
    const guards: Record<string, string> = {};
    for (const [guardName, action, mode] of [
      ["mask", "mask", { window_size: 24, window_overlap_size: 4 }],
      ["block", "block", { window_size: 24, window_overlap_size: 4 }],
      ["held", "mask", { stream_processing_mode: "buffer_full" }],
    ] as const) {
      const guard = await seed.createGuardrail(
        {
          name: `responses-aggregate-pii-${guardName}`,
          enabled: true,
          hook_point: "output",
          kind: "pii",
          detectors: [{ type: "email", action }],
          ...mode,
        },
        { attach: false },
      );
      guards[guardName] = guard.id;
    }
    for (const [name, [upstreamModel, action]] of Object.entries(MODELS)) {
      const model = await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: upstreamModel,
        provider_key_id: pk.id,
      });
      await seed.attachGuardrailToModel(guards[action]!, model.id);
    }

    // Seeded last: this key authenticating implies the whole seed set landed.
    await seed.createApiKey({ key_hash: sha256(KEY), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
    await sls?.close();
  });

  const respond = (model: string) =>
    fetch(`${app!.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: { authorization: `Bearer ${KEY}`, "content-type": "application/json" },
      body: JSON.stringify({ model, stream: true, input: "report" }),
    });

  test.for([
    ["resp-agg-only-mask", `Contact ${MASKED} for access.`],
    ["resp-agg-differ-mask", `${FILL}${FILL}Contact ${MASKED} for access.`],
  ])("%s: the aggregates' own text is masked in every aggregate, counted once", async ([model, masked], ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();

    const res = await respond(model!);
    expect(res.status).toBe(200);
    const body = await res.text();
    expect(body, "no aggregate reaches the caller unmasked").not.toContain(EMAIL);
    const ev = events(body);
    expect(ev.find((e) => e.type === "response.output_text.done")?.text).toBe(masked);
    const part = ev.find((e) => e.type === "response.content_part.done")?.part as Ev | undefined;
    expect(part?.text).toBe(masked);
    const completed = ev.find((e) => e.type === "response.completed")?.response as
      | { output: { content: { text: string }[] }[] }
      | undefined;
    expect(completed?.output[0]?.content[0]?.text).toBe(masked);

    const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("requested_model") === model, model!);
    expect(row.get("status_code")).toBe("200");
    expect(JSON.parse(row.get("redacted_entity_counts") ?? "{}")).toEqual({ email: 1 });
  });

  test("a tool call beside an aggregate's own text stays masked in response.completed", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();

    const res = await respond("resp-agg-tool-mask");
    expect(res.status).toBe(200);
    const body = await res.text();
    expect(body, "no event reaches the caller unmasked").not.toContain(EMAIL);
    const completed = events(body).find((e) => e.type === "response.completed")?.response as
      | { output: { content?: { text: string }[]; arguments?: string }[] }
      | undefined;
    expect(completed?.output[0]?.content?.[0]?.text).toBe(`Contact ${MASKED} for access.`);
    expect(completed?.output[1]?.arguments).toContain(MASKED);
  });

  test.for(Object.keys(WHOLE_CALLS))("%s: arguments no delta streamed are checked", async (call, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();

    for (const mode of ["mask", "held"]) {
      const masked = await (await respond(`resp-${call}-${mode}`)).text();
      expect(masked, mode).not.toContain(EMAIL);
      expect(masked, mode).toContain(MASKED);
      expect(events(masked).at(-1)?.type, mode).toBe("response.completed");
    }
    const refused = await (await respond(`resp-${call}-block`)).text();
    expect(refused).not.toContain(EMAIL);
    expect(events(refused).some((e) => e.type === "error" && e.code === "content_filter")).toBe(true);
  });

  test("an aggregate's own text is refused by a blocking row", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();

    const res = await respond("resp-agg-only-block");
    const body = await res.text();
    expect(body).not.toContain(EMAIL);
    const ev = events(body);
    expect(ev.some((e) => e.type === "error" && e.code === "content_filter")).toBe(true);
    expect(ev.some((e) => e.type === "response.completed")).toBe(false);
  });
});
