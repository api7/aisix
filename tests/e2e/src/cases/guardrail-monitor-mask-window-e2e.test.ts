import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// A monitored guardrail that masks, beside an enforcing guardrail in its
// `window` streaming mode, on a response long enough to be released window by
// window: monitor mode reports what enforcing would have done, a mask of a
// string as `would_mask` and a mask of a number, which cannot be rewritten,
// as `would_mask_unsupported`. The response reaches the caller as the upstream sent it.
//
// Two enforcing guardrails: a `custom` script holds tool calls until the
// response ends, `aliyun_text_moderation` lets them go once it read them.

const CALLER = "sk-monitor-mask-window";
const LOGSTORE = "monitor-mask-window";
const TOOL = "lookup_order";
const NUMBER = 4711;
const ARGS = JSON.stringify({ note: "ask jane", account_ref: NUMBER });
const CLEAN_ARGS = JSON.stringify({ note: "ask nobody" });
const FILLER = "The report covers revenue, staffing and the plan. ";

// Where the masked value is, in what the upstream answers.
const TEXTS = {
  text: { before: `${FILLER}Ask jane about it. ${FILLER.repeat(4)}`, after: FILLER.repeat(6) },
  call: { before: FILLER.repeat(4), after: FILLER.repeat(6) },
  // A first call lacks it; the second has it and ends the response.
  "last-call": { before: FILLER.repeat(4), after: FILLER.repeat(6) },
} as const;
// Arguments past the cap on tool calls, in many pieces, with the masked value
// before the cap and after it.
const LONG_PIECES = ['{"note":"', ...Array.from({ length: 300 }, (_, i) => (i === 5 || i === 200 ? "ask jane " : "ask nobody ")), '"}'];
type Case = keyof typeof TEXTS;
const CASES = Object.keys(TEXTS) as Case[];
/** The arguments of the calls amid and after the text. */
const calls = (which: Case) => ({
  amid: which === "text" ? undefined : which === "call" ? ARGS : CLEAN_ARGS,
  last: which === "last-call" ? ARGS : undefined,
});

const ENFORCING = ["custom", "aliyun", "aliyun-wide"] as const;
const mask = (from: string) =>
  `export function checkOutput(ctx) {
     const segments = ctx.segments.map((s) => s.replaceAll("${from}", "[X]"));
     return segments.join() === ctx.segments.join() ? { action: "none" } : { action: "mask", segments };
   }`;
const MONITORS = ["custom", "custom-wide", "custom-prefix", "custom-tool", "presidio", "custom-number", "pii", "pii-tool", "pii-number"] as const;

const pieces = (text: string) => text.match(/.{1,20}/gs)!;
const sse = (events: unknown[]) => events.map((e) => `data: ${typeof e === "string" ? e : JSON.stringify(e)}\n\n`).join("");

const chatReply = (which: Case) => {
  const chunk = (delta: unknown, finish_reason: string | null = null) => ({ id: "chatcmpl-1", object: "chat.completion.chunk", created: 1, model: "gpt-4o", choices: [{ index: 0, delta, finish_reason }] });
  const { before, after } = TEXTS[which];
  const { amid, last } = calls(which);
  const call = (index: number, args?: string) =>
    args === undefined ? [] : [chunk({ tool_calls: [{ index, id: `call_${index}`, type: "function", function: { name: TOOL, arguments: args } }] })];
  return sse([
    ...pieces(before).map((content) => chunk({ content })),
    ...call(0, amid),
    ...pieces(after).map((content) => chunk({ content })),
    ...call(1, last),
    chunk({}, "stop"),
    "[DONE]",
  ]);
};
const messagesReply = (which: Case) => {
  const { before, after } = TEXTS[which];
  const { amid, last } = calls(which);
  const call = (index: number, args?: string) =>
    args === undefined
      ? []
      : [
          { type: "content_block_start", index, content_block: { type: "tool_use", id: `toolu_${index}`, name: TOOL, input: {} } },
          { type: "content_block_delta", index, delta: { type: "input_json_delta", partial_json: args } },
          { type: "content_block_stop", index },
        ];
  const text = (index: number, body: string) => [
    { type: "content_block_start", index, content_block: { type: "text", text: "" } },
    ...pieces(body).map((t) => ({ type: "content_block_delta", index, delta: { type: "text_delta", text: t } })),
    { type: "content_block_stop", index },
  ];
  return sse([
    { type: "message_start", message: { id: "msg_1", type: "message", role: "assistant", model: "claude-sonnet-4-5", content: [], stop_reason: null, usage: { input_tokens: 1, output_tokens: 1 } } },
    ...text(0, before),
    ...call(1, amid),
    ...text(2, after),
    ...call(3, last),
    { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 1 } },
    { type: "message_stop" },
  ]);
};
const responsesReply = (which: Case) => {
  const { before, after } = TEXTS[which];
  const { amid, last } = calls(which);
  const text = (i: number, body: string) =>
    pieces(body).map((delta) => ({ type: "response.output_text.delta", item_id: `msg_${i}`, output_index: i, content_index: 0, delta }));
  const call = (i: number, args?: string) => {
    if (args === undefined) return [];
    const item = { type: "function_call", id: `fc_${i}`, call_id: `call_${i}`, name: TOOL, arguments: args, status: "completed" };
    return [
      { type: "response.output_item.added", output_index: i, item: { ...item, arguments: "", status: "in_progress" } },
      { type: "response.function_call_arguments.delta", item_id: `fc_${i}`, output_index: i, delta: args },
    ];
  };
  const events = [...text(0, before), ...call(1, amid), ...text(2, after), ...call(3, last)];
  const response = { id: "resp_1", object: "response", model: "gpt-4o", output: [] };
  return sse([
    { type: "response.created", response: { ...response, status: "in_progress" } },
    ...events,
    { type: "response.completed", response: { ...response, status: "completed", usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 } } },
  ]);
};

/** The events of `reply` with those of its one tool call in many pieces. */
const inPieces = (reply: string) =>
  reply
    .split("\n\n")
    .flatMap((event) => {
      const args = JSON.stringify(ARGS);
      if (!event.includes(args)) return [event];
      return LONG_PIECES.map((piece, i) => {
        const e = event.replace(args, JSON.stringify(piece));
        return i === 0 ? e : e.replace(`"id":"call_0","type":"function",`, "").replace(`"name":"${TOOL}",`, "");
      });
    })
    .join("\n\n");

const SURFACES = [
  {
    name: "chat",
    path: "/v1/chat/completions",
    body: (model: string) => ({ model, stream: true, messages: [{ role: "user", content: "hi" }] }),
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    read: (e: any) => [e.choices?.[0]?.delta?.content, e.choices?.[0]?.delta?.tool_calls?.[0]?.function?.arguments],
  },
  {
    name: "messages",
    path: "/v1/messages",
    body: (model: string) => ({ model, stream: true, max_tokens: 64, messages: [{ role: "user", content: "hi" }] }),
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    read: (e: any) => [e.delta?.text, e.delta?.partial_json],
  },
  // An Anthropic client in front of a chat upstream.
  {
    name: "messages-over-chat",
    path: "/v1/messages",
    body: (model: string) => ({ model, stream: true, max_tokens: 64, messages: [{ role: "user", content: "hi" }] }),
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    read: (e: any) => [e.delta?.text, e.delta?.partial_json],
  },
  {
    name: "responses",
    path: "/v1/responses",
    body: (model: string) => ({ model, stream: true, input: "hi" }),
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    read: (e: any) => (e.type === "response.output_text.delta" ? [e.delta] : [undefined, e.type === "response.function_call_arguments.delta" ? e.delta : undefined]),
  },
];

describe("a monitored mask beside an enforcing window guardrail", () => {
  let app: SpawnedApp | undefined;
  let server: Server | undefined;
  let sls: MockSls | undefined;
  let analyzed = 0;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    server = createServer((req, res) => {
      let raw = "";
      req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
      req.on("end", () => {
        const path = req.url ?? "/";
        if (/\/(chat\/completions|messages|responses)$/.test(path)) {
          const kind = (JSON.parse(raw).model as string).split(".")[1]!;
          const which = (kind === "capped" ? "call" : kind) as Case;
          const reply = path.endsWith("/messages") ? messagesReply(which) : path.endsWith("/responses") ? responsesReply(which) : chatReply(which);
          res.setHeader("content-type", "text/event-stream");
          return res.end(kind === "capped" ? inPieces(reply) : reply);
        }
        res.setHeader("content-type", "application/json");
        if (path === "/analyze") {
          analyzed += 1;
          const start = String(JSON.parse(raw).text).indexOf("jane");
          return res.end(JSON.stringify(start < 0 ? [] : [{ entity_type: "WHO", start, end: start + 4, score: 0.9 }]));
        }
        if (path === "/anonymize") {
          return res.end(JSON.stringify({ text: String(JSON.parse(raw).text).replace("jane", "[X]"), items: [{ entity_type: "WHO" }] }));
        }
        // Aliyun text moderation finds nothing.
        return res.end(JSON.stringify({ Code: 200, Data: { RiskLevel: "none", Result: [] }, RequestId: "mock" }));
      });
    });
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    await new Promise<void>((resolve) => server!.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${(server.address() as { port: number }).port}`;

    sls = await startMockSls();
    app = await spawnApp({ extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" } });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-monitor-mask-window",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: "mock",
      content_mode: "metadata_only",
    });
    const openai = await seed.createProviderKey({ display_name: "mw-openai", api_key: "sk-mock", api_base: `${base}/v1` });
    const anthropic = await seed.createProviderKey({ display_name: "mw-anthropic", provider: "anthropic", adapter: "anthropic", api_key: "sk-mock", api_base: base });

    const window = { stream_processing_mode: "window", window_size: 40, window_overlap_size: 0 };
    const custom = { kind: "custom", timeout_ms: 5000 };
    const pii = { kind: "pii", ...window };
    const enforcing = {
      custom: { ...custom, ...window, script: `export function checkOutput() { return { action: "none" }; }` },
      aliyun: { kind: "aliyun_text_moderation", ...window, region: "cn-shanghai", endpoint: base, access_key_id: "ak", access_key_secret: "sk", risk_level_threshold: "high" },
      // Holds the whole response, which the monitored windows are shorter than.
      "aliyun-wide": { kind: "aliyun_text_moderation", ...window, window_size: 10_000, region: "cn-shanghai", endpoint: base, access_key_id: "ak", access_key_secret: "sk", risk_level_threshold: "high" },
    };
    const monitors = {
      custom: { ...custom, script: mask("jane") },
      // Its own window is never due: it reads the response once it ended.
      "custom-wide": { ...custom, ...window, window_size: 10_000, script: mask("jane") },
      // Adds text ahead of what it was given, which a window cannot place.
      "custom-prefix": {
        ...custom,
        ...window,
        script: `export function checkOutput(ctx) { return ctx.text.includes("jane") ? { action: "mask", segments: ctx.segments.map((s) => "[checked] " + s) } : { action: "none" }; }`,
      },
      presidio: { kind: "presidio", analyzer_url: base, anonymizer_url: base, entities: [{ type: "WHO", action: "mask" }], operator: "replace" },
      "custom-tool": { ...custom, script: mask(TOOL) },
      "custom-number": { ...custom, script: mask(String(NUMBER)) },
      pii: { ...pii, custom_patterns: [{ name: "WHO", regex: "jane", action: "mask" }] },
      "pii-tool": { ...pii, custom_patterns: [{ name: "TOOL", regex: TOOL, action: "mask" }] },
      "pii-number": { ...pii, custom_patterns: [{ name: "NUM", regex: String(NUMBER), action: "mask" }] },
    };
    const create = async (rows: Record<string, Record<string, unknown>>, extra: Record<string, unknown>) =>
      Object.fromEntries(
        await Promise.all(
          Object.entries(rows).map(async ([id, config]) => {
            const row = { name: `${extra.enforcement_mode ?? "block"}-${id}`, enabled: true, hook_point: "output", ...extra, ...config };
            return [id, (await seed.createGuardrail(row, { attach: false })).id] as const;
          }),
        ),
      );
    const enforcingIds = await create(enforcing, {});
    const capped = await create({ capped: { ...enforcing.aliyun, max_buffer_bytes: 1024, on_buffer_exceeded: "fail_open" } }, {});
    const monitorIds = await create(monitors, { enforcement_mode: "monitor" });

    const aliases: string[] = [];
    for (const surface of SURFACES) {
      const native = surface.name === "messages";
      const alias = `${surface.name}.capped`;
      const model = await seed.createModel({
        display_name: alias,
        provider: native ? "anthropic" : "openai",
        model_name: alias,
        provider_key_id: (native ? anthropic : openai).id,
      });
      await seed.attachGuardrailToModel(capped.capped!, model.id);
      await seed.attachGuardrailToModel(monitorIds.presidio!, model.id);
      aliases.push(alias);
      for (const which of CASES) {
        for (const e of ENFORCING) {
          for (const m of MONITORS) {
            const alias = `${surface.name}.${which}.${e}.${m}`;
            const native = surface.name === "messages";
            const model = await seed.createModel({
              display_name: alias,
              provider: native ? "anthropic" : "openai",
              model_name: alias,
              provider_key_id: (native ? anthropic : openai).id,
            });
            await seed.attachGuardrailToModel(enforcingIds[e]!, model.id);
            await seed.attachGuardrailToModel(monitorIds[m]!, model.id);
            aliases.push(alias);
          }
        }
      }
    }
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: aliases });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await sls?.close();
    await new Promise<void>((resolve) => (server ? server.close(() => resolve()) : resolve()));
  });

  async function monitorHits(model: string) {
    const deadline = Date.now() + 10_000;
    for (;;) {
      const log = slsLogsFor(sls!, LOGSTORE).find((l) => l.get("requested_model") === model);
      if (log) return JSON.parse(log.get("guardrail_monitor_hits") || "[]") as Array<{ action: string; counts?: Record<string, number> }>;
      if (Date.now() > deadline) throw new Error(`no usage event for ${model}`);
      await new Promise((r) => setTimeout(r, 100));
    }
  }

  /** What the row would have done to the one value in the response. */
  function expected(which: Case, enforcing: (typeof ENFORCING)[number], monitor: (typeof MONITORS)[number]) {
    // Neither a tool's name nor a number can be rewritten.
    if (monitor.endsWith("-tool") || monitor.endsWith("-number")) return which === "text" ? [] : ["would_mask_unsupported"];
    // Whether a window reads the text, or the check of what is still held.
    if (monitor === "custom-prefix" && which === "text") return [enforcing === "aliyun-wide" ? "would_mask" : "would_mask_unsupported"];
    // Beside the argument it changes the names and the number.
    if (monitor === "custom-prefix") return ["would_mask", "would_mask_unsupported"];
    return ["would_mask"];
  }

  for (const surface of SURFACES) {
    for (const enforcing of ENFORCING) {
      test(`${surface.name}, beside ${enforcing}`, async (ctx) => {
        if (!app) return ctx.skip();
        const runs = MONITORS.flatMap((monitor) => CASES.map((which) => ({ monitor, which })));
        const seen = await Promise.all(
          runs.map(async ({ monitor, which }) => {
            const model = `${surface.name}.${which}.${enforcing}.${monitor}`;
            const res = await fetch(`${app!.proxyUrl}${surface.path}`, {
              method: "POST",
              headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
              body: JSON.stringify(surface.body(model)),
            });
            const body = await res.text();
            expect(res.status, body).toBe(200);
            const read = body
              .split("\n")
              .filter((l) => l.startsWith("data: {"))
              .map((l) => surface.read(JSON.parse(l.slice(6))));
            const { before, after } = TEXTS[which];
            const { amid, last } = calls(which);
            expect(read.map(([text]) => text ?? "").join(""), model).toBe(before + after);
            expect(read.map(([, args]) => args ?? "").join(""), model).toBe(`${amid ?? ""}${last ?? ""}`);
            const hits = await monitorHits(model);
            // `custom` counts the texts it changed, and the prefix is on all.
            const counts = hits.flatMap((h) => (h.action === "would_mask" && monitor !== "custom-prefix" ? Object.values(h.counts ?? {}) : []));
            // Two calls may be read apart, and each has the tool's name.
            return { monitor, which, actions: monitor.endsWith("-tool") ? [...new Set(hits.map((h) => h.action))] : hits.map((h) => h.action), counts };
          }),
        );
        // The value is there once, so it is reported once.
        expect(seen).toEqual(
          runs.map(({ monitor, which }) => {
            const actions = expected(which, enforcing, monitor);
            return { monitor, which, actions, counts: actions.includes("would_mask") && monitor !== "custom-prefix" ? [1] : [] };
          }),
        );
      });
    }
  }

  // Past the cap an enforcing row reads no more of the call, and the pieces
  // go out as they arrive. The monitored row reads as much, not each piece.
  test.each(SURFACES)("$name, past the cap on tool calls", async (surface) => {
    if (!app) return;
    const before = analyzed;
    const res = await fetch(`${app.proxyUrl}${surface.path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(surface.body(`${surface.name}.capped`)),
    });
    const body = await res.text();
    expect(res.status, body).toBe(200);
    const args = body
      .split("\n")
      .filter((l) => l.startsWith("data: {"))
      .map((l) => surface.read(JSON.parse(l.slice(6)))[1] ?? "")
      .join("");
    expect(args).toBe(LONG_PIECES.join(""));
    // The text, a window at a time and once more at its end, and the call.
    const hits = await monitorHits(`${surface.name}.capped`);
    expect(hits.map((h) => [h.action, h.counts])).toEqual([["would_mask", { WHO: 1 }]]);
    const windows = Math.ceil((TEXTS.call.before.length + TEXTS.call.after.length) / 40);
    expect(analyzed - before).toBeLessThan(windows + 10);
  });
});
