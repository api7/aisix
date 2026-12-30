import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  scrapeMetrics,
  startMockSls,
  slsLogsFor,
  sumMetric,
  waitConfigPropagation,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: a caller that hangs up while the output checks at the end of a stream
// still run. Whether it abandoned the request depends on what it had by then:
// an answer the checks were holding back never reached it, so the request is
// a 499 with what the checks had found; an answer relayed live was already
// delivered whole, so the request stays a 200. On the chat, messages and
// responses APIs the checks of a live answer outlive the response: it ends
// without them, and the usage event has what they found, while its durations
// and its trace end where the response did.

// One key a case: its guardrails and its usage event are found by the key.
const keyOf = (name: string) => `sk-${name}`;
const LOGSTORE = "end-check-disconnect";
/** How long a check goes on after a caller that read its answer out. */
const CHECK_MS = 3_000;
const sha256 = (value: string) => createHash("sha256").update(value).digest("hex");
const textOf = (name: string) => `write to ${name}@example.com`;

const frame = (value: Record<string, unknown>, event = false) =>
  `${event ? `event: ${String(value.type)}\n` : ""}data: ${JSON.stringify(value)}\n\n`;

const chatStream = (text: string) => {
  const chunk = (delta: object, finish: string | null) =>
    frame({
      id: "chatcmpl-ec",
      object: "chat.completion.chunk",
      model: "m",
      choices: [{ index: 0, delta, finish_reason: finish }],
    });
  return chunk({ role: "assistant", content: text }, null) + chunk({}, "stop");
};

/** What the upstream streams on each of its APIs. */
const STREAMS: Record<string, (text: string) => string> = {
  chat: (text) => `${chatStream(text)}data: [DONE]\n\n`,
  chatNoSentinel: chatStream,
  messages: (text) =>
    [
      {
        type: "message_start",
        message: {
          id: "msg_ec", type: "message", role: "assistant", model: "m", content: [],
          stop_reason: null, usage: { input_tokens: 3, output_tokens: 0 },
        },
      },
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text } },
      { type: "content_block_stop", index: 0 },
      { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 4 } },
      { type: "message_stop" },
    ]
      .map((value) => frame(value, true))
      .join(""),
  responses: (text) => {
    const response = (status: string, output: unknown[]) => ({
      id: "resp_ec", object: "response", status, model: "m", output,
      usage: { input_tokens: 3, output_tokens: 4, total_tokens: 7 },
    });
    const item = {
      type: "message", id: "item_ec", role: "assistant", status: "completed",
      content: [{ type: "output_text", text, annotations: [] }],
    };
    return [
      { type: "response.created", response: response("in_progress", []) },
      { type: "response.output_text.delta", item_id: "item_ec", output_index: 0, content_index: 0, delta: text },
      { type: "response.completed", response: response("completed", [item]) },
    ]
      .map((value) => frame(value, true))
      .join("");
  },
  gemini: (text) =>
    frame({
      responseId: "gem_ec",
      modelVersion: "m",
      candidates: [{ index: 0, content: { role: "model", parts: [{ text }] }, finishReason: "STOP" }],
      usageMetadata: { promptTokenCount: 3, candidatesTokenCount: 4, totalTokenCount: 7 },
    }),
  // All of the first candidate, and nothing of the second yet.
  geminiTwo: (text) =>
    frame({
      responseId: "gem_ec",
      modelVersion: "m",
      candidates: [
        { index: 0, content: { role: "model", parts: [{ text }] }, finishReason: "STOP" },
      ],
    }),
  // A lone message ends no task, so only the connection closing ends it.
  a2a: (text) =>
    frame({
      jsonrpc: "2.0",
      id: 1,
      result: { kind: "message", role: "agent", messageId: "m1", parts: [{ kind: "text", text }] },
    }),
  transcript: (text) =>
    frame({ type: "transcript.text.delta", delta: text }) + frame({ type: "transcript.text.done", text }),
};

interface Route {
  /** What the upstream streams, and the provider that asks for it. */
  stream: keyof typeof STREAMS;
  provider: "openai" | "anthropic" | "gemini";
  path: (name: string) => string;
  body: (name: string) => Record<string, unknown> | FormData;
}
const messages = [{ role: "user", content: "hello" }];
const chatBody = (model: string) => ({ model, messages, stream: true });
const messagesBody = (model: string) => ({ model, max_tokens: 16, messages, stream: true });
const responsesBody = (model: string) => ({ model, input: "hello", stream: true });

const ROUTES: Record<string, Route> = {
  chat: { stream: "chat", provider: "openai", path: () => "/v1/chat/completions", body: chatBody },
  "messages-native": { stream: "messages", provider: "anthropic", path: () => "/v1/messages", body: messagesBody },
  "messages-converted": { stream: "chat", provider: "openai", path: () => "/v1/messages", body: messagesBody },
  "responses-native": { stream: "responses", provider: "openai", path: () => "/v1/responses", body: responsesBody },
  "responses-converted": { stream: "messages", provider: "anthropic", path: () => "/v1/responses", body: responsesBody },
  "gemini-native": {
    stream: "gemini",
    provider: "gemini",
    path: (name) => `/v1beta/models/${name}:streamGenerateContent?alt=sse`,
    body: () => ({ contents: [{ role: "user", parts: [{ text: "hello" }] }] }),
  },
  transcription: {
    stream: "transcript",
    provider: "openai",
    path: () => "/v1/audio/transcriptions",
    body: (model) => {
      const form = new FormData();
      form.set("model", model);
      form.set("stream", "true");
      form.set("file", new Blob([new Uint8Array([0x52, 0x49, 0x46, 0x46])]), "a.wav");
      return form;
    },
  },
  // Its upstream never finishes: see [HALF].
  "gemini-two-candidates": {
    stream: "geminiTwo",
    provider: "gemini",
    path: (name) => `/v1beta/models/${name}:streamGenerateContent?alt=sse`,
    body: () => ({
      contents: [{ role: "user", parts: [{ text: "hello" }] }],
      generationConfig: { candidateCount: 2 },
    }),
  },
  passthrough: {
    stream: "chat",
    provider: "openai",
    path: (name) => `/passthrough/${name}/chat/completions`,
    body: chatBody,
  },
  // Without the sentinel, nothing in the stream names its last frame.
  "passthrough-no-sentinel": {
    stream: "chatNoSentinel",
    provider: "openai",
    path: (name) => `/passthrough/${name}/chat/completions`,
    body: chatBody,
  },
  a2a: {
    stream: "a2a",
    provider: "openai",
    path: (name) => `/a2a/${name}`,
    body: () => ({
      jsonrpc: "2.0",
      id: 1,
      method: "message/stream",
      params: { message: { role: "user", messageId: "u1", parts: [{ kind: "text", text: "hello" }] } },
    }),
  },
};

const MODES = {
  // Longer than any answer here, so the one scan is at the end of the stream.
  window: { status: "499", row: { stream_processing_mode: "window", window_size: 1000 } },
  buffer_full: { status: "499", row: { stream_processing_mode: "buffer_full" } },
  monitor: { status: "200", row: { enforcement_mode: "monitor" } },
  monitor_read_out: { status: "200", row: { enforcement_mode: "monitor" } },
};
/** The routes whose checks go on once the response is over. */
const OUTLIVING = [
  "chat", "messages-native", "messages-converted", "responses-native", "responses-converted", "gemini-native",
  "transcription",
];
/** One candidate is finished, the other still being written. */
const HALF = { name: "ec-gemini-half", route: "gemini-two-candidates", mode: "monitor" as const };
const CASES = Object.keys(ROUTES).filter((route) => route !== HALF.route).flatMap((route) =>
  (Object.keys(MODES) as (keyof typeof MODES)[])
    .filter((mode) => mode !== "monitor_read_out" || OUTLIVING.includes(route))
    .map((mode) => ({ name: `ec-${route}-${mode.replaceAll("_", "-")}`, route, mode })),
);

describe("a caller that leaves during the checks at the end of a stream", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let otlp: MockOtlp | undefined;
  let upstream: Server | undefined;
  let service: Server | undefined;
  /** What the screening service was asked, and the answers it still owes. */
  const asked: { text: string; answer: () => void }[] = [];
  const keyIds: Record<string, string> = {};

  const listen = async (reply: (path: string, res: ServerResponse, body: string) => void) => {
    const server = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => reply(req.url ?? "", res, Buffer.concat(chunks).toString()));
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    return { server, url: `http://127.0.0.1:${(server.address() as AddressInfo).port}` };
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    otlp = await startMockOtlp();
    // Keyed on the case, which the provider key's base path names.
    const up = await listen((path, res) => {
      const found = [...CASES, HALF].find(({ name }) => path.startsWith(`/${name}/`));
      if (!found) return void res.writeHead(404).end();
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write(STREAMS[ROUTES[found.route].stream](textOf(found.name)));
      if (found !== HALF) res.end();
    });
    upstream = up.server;
    const silent = await listen((_path, res, text) => void asked.push({ text, answer: () => res.end() }));
    service = silent.server;

    app = await spawnApp({
      extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-akid", SLS_CRED_MOCK_AK_SECRET: "mock-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-end-check",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: "mock",
      content_mode: "metadata_only",
    });

    await seed.createObservabilityExporter({
      name: "otlp-end-check",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlp.url,
      content_mode: "metadata_only",
    });

    // A local check that finds the address, then the service that answers
    // only when the case says so.
    const found = await seed.createGuardrail(
      {
        name: "ec-found",
        enabled: true,
        hook_point: "output",
        enforcement_mode: "monitor",
        kind: "pii",
        detectors: [{ type: "email", action: "mask" }],
      },
      { attach: false },
    );
    const screens: Record<string, string> = {};
    for (const [mode, { row }] of Object.entries(MODES)) {
      const screen = await seed.createGuardrail(
        {
          name: `ec-screen-${mode}`,
          enabled: true,
          hook_point: "output",
          kind: "custom",
          script: `
export async function checkOutput(ctx) {
  await fetch(${JSON.stringify(silent.url)}, { method: "POST", body: ctx.text });
  return { action: "block" };
}
`,
          timeout_ms: 60_000,
          ...row,
        },
        { attach: false },
      );
      screens[mode] = screen.id;
    }

    for (const { name, route, mode } of [...CASES, HALF]) {
      const { provider } = ROUTES[route];
      const base = `${up.url}/${name}`;
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        provider: provider === "gemini" ? "openai" : provider,
        adapter: provider === "gemini" ? "openai" : provider,
        api_key: "sk-mock",
        api_base: provider === "anthropic" ? base : `${base}/v1`,
        ...(provider === "gemini" ? { apis: { gemini: { base: `${base}/v1beta` } } } : {}),
      });
      if (route.startsWith("passthrough")) {
        await seed.createPassthroughRoute({
          name,
          path_prefix: `/passthrough/${name}`,
          target_url: `${base}/v1`,
          provider_key_id: pk.id,
        });
      } else if (route === "a2a") {
        await seed.update("a2a_agents", randomUUID(), {
          name,
          url: `${base}/a2a`,
          protocol_version: "0.3",
          auth_type: "none",
          enabled: true,
        });
      } else {
        await seed.createModel({
          display_name: name,
          provider: provider === "gemini" ? "openai" : provider,
          model_name: "m",
          provider_key_id: pk.id,
        });
      }
      const key = await seed.createApiKey({
        key_hash: sha256(keyOf(name)),
        allowed_models: ["*"],
        allowed_routes: ["*"],
        allowed_agents: ["*"],
      });
      keyIds[name] = key.id;
      // The higher number runs first.
      for (const [guardrail_id, priority] of [
        [found.id, 200],
        [screens[mode], 100],
      ]) {
        await seed.update("guardrail_attachments", randomUUID(), {
          guardrail_id,
          scope_type: "api_key",
          scope_id: key.id,
          priority,
        });
      }
    }

    const gate = "sk-end-check-gate";
    await seed.createApiKey({ key_hash: sha256(gate), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, gate);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    for (const server of [upstream, service]) {
      server?.closeAllConnections();
      await new Promise<void>((resolve) => (server ? server.close(() => resolve()) : resolve()));
    }
    await sls?.close();
    await otlp?.close();
  });

  for (const { name, route, mode } of CASES) {
    const { status } = MODES[mode];
    test.concurrent(`${route}, ${mode}: ${status}`, async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const { path, body } = ROUTES[route];
      const payload = body(name);
      const controller = new AbortController();
      // A relay may hold the response head back with the answer, so the
      // response is read on the side.
      let received = "";
      let failure: unknown;
      const reading = (async () => {
        const res = await fetch(`${app!.proxyUrl}${path(name)}`, {
          method: "POST",
          headers: {
            authorization: `Bearer ${keyOf(name)}`,
            ...(payload instanceof FormData ? {} : { "content-type": "application/json" }),
          },
          body: payload instanceof FormData ? payload : JSON.stringify(payload),
          signal: controller.signal,
        });
        if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
        const decoder = new TextDecoder();
        for await (const bytes of res.body!) received += decoder.decode(bytes, { stream: true });
      })().catch((e: unknown) => {
        if (!controller.signal.aborted) failure = e;
      });
      const until = (condition: () => boolean) =>
        waitConfigPropagation(async () => {
          if (failure) throw failure;
          return condition();
        });
      try {
        await until(() => asked.some(({ text }) => text.includes(textOf(name))));
        if (status === "200") await until(() => received.includes(textOf(name)));
        expect(received.includes(textOf(name))).toBe(status === "200");
        if (mode === "monitor_read_out") {
          await reading;
          expect(failure).toBeUndefined();
          await new Promise((resolve) => setTimeout(resolve, CHECK_MS));
        }
      } finally {
        controller.abort();
        await reading;
      }
      if (status === "200") {
        for (const { text, answer } of asked) if (text.includes(textOf(name))) answer();
      }

      const rows = () =>
        slsLogsFor(sls!, LOGSTORE).filter((row) => row.get("api_key_id") === keyIds[name]);
      await waitConfigPropagation(async () => rows().length > 0);
      const [row, ...surplus] = rows();
      expect(surplus).toEqual([]);
      expect(row.get("status_code")).toBe(status);
      expect(row.get("error_class") || "").toBe(status === "499" ? "client_disconnected" : "");
      expect(JSON.parse(row.get("guardrail_monitor_hits") || "null")).toMatchObject([
        { guardrail_name: "ec-found", hook: "output", counts: { email: 1 } },
        ...(status === "200" && OUTLIVING.includes(route)
          ? [{ guardrail_name: `ec-screen-${mode}`, hook: "output", action: "would_block" }]
          : []),
      ]);
      if (mode === "monitor_read_out") {
        // What the caller waited for, which the check is no part of.
        const labels = { side: "downstream", model: name };
        const latency = async (suffix: string) =>
          sumMetric(await scrapeMetrics(app!.metricsUrl), `aisix_request_e2e_latency_seconds_${suffix}`, labels);
        await waitConfigPropagation(async () => (await latency("count")) > 0);
        expect(await latency("count")).toBe(1);
        expect(await latency("sum")).toBeLessThan(CHECK_MS / 1000);
        expect(Number(row.get("upstream_latency_ms"))).toBeLessThan(CHECK_MS);
        const spans = () => otlp!.spans.filter((span) => span.traceId === row.get("trace_id"));
        await waitConfigPropagation(async () => spans().some((span) => span.kind === 2));
        for (const span of spans()) {
          const took = Number(BigInt(span.endTimeUnixNano) - BigInt(span.startTimeUnixNano)) / 1e6;
          expect(took, span.name).toBeLessThan(CHECK_MS);
        }
      }
    });
  }

  test.concurrent("gemini, one candidate of two finished: 499", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { path, body } = ROUTES[HALF.route];
    const controller = new AbortController();
    const res = await fetch(`${app!.proxyUrl}${path(HALF.name)}`, {
      method: "POST",
      headers: { authorization: `Bearer ${keyOf(HALF.name)}`, "content-type": "application/json" },
      body: JSON.stringify(body(HALF.name)),
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(10_000)]),
    });
    try {
      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let received = "";
      while (!received.includes(textOf(HALF.name))) {
        const { done, value } = await reader.read();
        expect(done, received).toBe(false);
        received += decoder.decode(value, { stream: true });
      }
    } finally {
      controller.abort();
    }

    const rows = () =>
      slsLogsFor(sls!, LOGSTORE).filter((row) => row.get("api_key_id") === keyIds[HALF.name]);
    await waitConfigPropagation(async () => rows().length > 0);
    expect(rows().map((row) => row.get("status_code"))).toEqual(["499"]);
  });
});
