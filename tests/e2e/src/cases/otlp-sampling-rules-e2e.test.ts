import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type CapturedSpan, type MockOtlp } from "../harness/otlp-mock.js";
import { surfaces } from "../harness/surfaces.js";
import type { OpenAiUpstreamOptions, OpenAiUpstreamStep } from "../harness/upstream-openai.js";

// E2E (#1626): an OTLP exporter with a low `sample_rate` still gets every
// request that ends with a status in `sample_on_statuses` or runs for at
// least `sample_on_min_duration_ms`.
//
// Several exporters watch the same traffic, each at its own receiver:
//   all     rate 1 and both rules: the reference, every trace exactly once
//   failed  rate 0, statuses 500-599, with content
//   left    rate 0, status 499
//   slow    rate 0, at least SLOW_MS
//   none    rate 0 and no rule
// A trace is kept whole or not at all, so what a rule keeps has to be, span
// for span, what `all` has of the same request. An SLS exporter beside them
// has no rate and gets a row for every attempt.

const CALLER = "sk-otlp-sampling-rules";
const SLOW_MS = 1_500;
const LOGSTORE = "otlp-sampling-rules";
const RULES = {
  all: { sample_rate: 1, sample_on_statuses: ["500-599", "499"], sample_on_min_duration_ms: SLOW_MS },
  failed: { sample_rate: 0, sample_on_statuses: ["500-599"], content_mode: "full" },
  left: { sample_rate: 0, sample_on_statuses: ["499"] },
  slow: { sample_rate: 0, sample_on_min_duration_ms: SLOW_MS },
  none: { sample_rate: 0 },
} as const;
type Rule = keyof typeof RULES;

const SERVER = 2;
const BROKEN = { status: 500, errorBody: { error: { message: "the upstream is down" } } };

const chunk = (content: string, finish_reason: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-rules", object: "chat.completion.chunk", created: 1, model: "m",
    choices: [{ index: 0, delta: { content }, finish_reason }],
  });
const STREAM = [chunk("one "), chunk("two "), chunk("three", "stop"), "[DONE]"];
const ANSWER = {
  id: "chatcmpl-rules", object: "chat.completion", created: 1, model: "m",
  choices: [{ index: 0, message: { role: "assistant", content: "fine" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
};
const requestId = (span: CapturedSpan) => String(span.attributes["aisix.request_id"]);

interface Case {
  label: string;
  /** The exporters besides `all` that have to get the trace. */
  kept: Rule[];
  /** Upstream attempts and sub-calls, so rows at the exporter without a rate. */
  attempts: number;
  status?: number;
  send: () => Promise<Response>;
}

describe("otlp exporter: requests kept by status and by duration (#1626)", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let seed: SeedClient;
  let sls: MockSls | undefined;
  const receivers = {} as Record<Rule, MockOtlp>;
  const upstreams: OpenAiUpstream[] = [];

  const auth = { authorization: `Bearer ${CALLER}` };
  const post = (path: string, body: unknown, init: RequestInit = {}) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { ...auth, "content-type": "application/json" },
      body: JSON.stringify(body),
      ...init,
    });
  const chat = (model: string, stream = false, init: RequestInit = {}) =>
    post("/v1/chat/completions", { model, stream, messages: [{ role: "user", content: `ask ${model}` }] }, init);

  /** A model of its own on an upstream of its own. */
  async function model(
    name: string,
    upstream: OpenAiUpstreamOptions,
    { row = {}, key = {}, root = false }: { row?: object; key?: object; root?: boolean } = {},
  ): Promise<{ id: string; upstream: OpenAiUpstream }> {
    const up = await startOpenAiUpstream(upstream);
    upstreams.push(up);
    const pk = await seed.createProviderKey({
      display_name: `${name}-pk`,
      api_key: "sk-mock",
      api_base: root ? up.baseUrl : `${up.baseUrl}/v1`,
      ...key,
    });
    const created = await seed.createModel({
      display_name: name, provider: "openai", model_name: "m", provider_key_id: pk.id, retries: 0, ...row,
    });
    return { id: created.id, upstream: up };
  }

  /** Every write before this is live once it returns. */
  async function live(): Promise<void> {
    const canary = `sk-canary-${Date.now()}-${Math.random()}`;
    await seed.createApiKey({
      key_hash: createHash("sha256").update(canary).digest("hex"),
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${canary}` } });
      await res.arrayBuffer();
      return res.status === 200;
    });
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: { SLS_CRED_RULES_AK_ID: "id", SLS_CRED_RULES_AK_SECRET: "secret" },
    });
    seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [name, rule] of Object.entries(RULES)) {
      const receiver = await startMockOtlp();
      receivers[name as Rule] = receiver;
      await seed.createObservabilityExporter({ name, enabled: true, kind: "otlp_http", endpoint: receiver.url, ...rule });
    }
    await seed.createObservabilityExporter({
      name: "sls", enabled: true, kind: "aliyun_sls", endpoint: sls.url, project: "p", logstore: LOGSTORE,
      credential_ref: "rules", content_mode: "metadata_only",
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"], allowed_routes: ["*"],
    });
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
    await Promise.all(Object.values(receivers).map((r) => r.close()));
    await sls?.close();
  });

  const spansOf = (rule: Rule, id: string) => receivers[rule].spans.filter((s) => requestId(s) === id);

  /** Send every case at once and check who got which trace. */
  async function check(cases: Case[]): Promise<void> {
    const ids = await Promise.all(
      cases.map(async (c) => {
        const res = await c.send();
        await res.text().catch(() => undefined);
        if (c.status !== undefined) expect(res.status, c.label).toBe(c.status);
        const id = res.headers.get("x-aisix-request-id") ?? "";
        expect(id, c.label).not.toBe("");
        return id;
      }),
    );
    const complete = (id: string) => spansOf("all", id).some((s) => s.kind === SERVER);
    await expect.poll(() => cases.filter((_, i) => !complete(ids[i])).map((c) => c.label), { timeout: 15_000 }).toEqual([]);
    // Every pipeline flushes once a second; a span too many comes with it.
    await new Promise((r) => setTimeout(r, 2_500));
    const problems: string[] = [];
    for (const [i, c] of cases.entries()) {
      const whole = spansOf("all", ids[i]).map((s) => s.spanId).sort();
      if (new Set(whole).size !== whole.length) problems.push(`${c.label}: all has a span twice`);
      for (const rule of ["failed", "left", "slow", "none"] as const) {
        const got = spansOf(rule, ids[i]).map((s) => s.spanId).sort();
        const want = c.kept.includes(rule) ? whole : [];
        if (got.join() !== want.join()) problems.push(`${c.label}: ${rule} has ${got.length} of ${want.length} spans`);
      }
      const rows = slsLogsFor(sls!, LOGSTORE).filter((l) => l.get("request_id") === ids[i]).length;
      if (rows !== c.attempts) problems.push(`${c.label}: ${rows} rows instead of ${c.attempts}`);
    }
    expect(problems).toEqual([]);
  }

  test("every endpoint: failures are kept, answers and rescued requests are not", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const cases: Case[] = [];
    for (const s of surfaces) {
      const outcomes: Array<[string, OpenAiUpstreamOptions, Partial<Case>]> = [
        ["ok", s.ok, { kept: [], attempts: 1, status: 200 }],
        ["down", BROKEN, { kept: ["failed"], attempts: 2, status: 502 }],
        ["rescued", { ...s.ok, scriptedResponses: [BROKEN as OpenAiUpstreamStep, s.ok as OpenAiUpstreamStep] },
          { kept: [], attempts: 2, status: 200 }],
      ];
      for (const [outcome, upstream, expected] of outcomes) {
        const name = `rules-${s.label}-${outcome}`;
        await model(name, upstream, { ...s.model, row: { ...s.model.row, retries: 1 } });
        cases.push({ label: name, send: () => s.call(app!.proxyUrl, auth, name), ...expected } as Case);
      }
    }
    await live();
    await check(cases);
  }, 90_000);

  test("a kept failure has the content of every attempt", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const steps = ["first answer", "second answer"].map(
      (message) => ({ status: 503, errorBody: { error: { message } } }) as OpenAiUpstreamStep,
    );
    await model("rules-two-answers", { scriptedResponses: steps }, { row: { retries: 1 } });
    await live();
    const res = await chat("rules-two-answers");
    await res.text();
    const id = res.headers.get("x-aisix-request-id")!;
    const content = () =>
      spansOf("failed", id).map((s) => JSON.stringify(s.attributes)).filter((a) => a.includes("gen_ai.") || a.includes("aisix.content"));
    await expect.poll(() => content().join("\n"), { timeout: 15_000 }).toContain("second answer");
    const all = content().join("\n");
    expect(all).toContain("first answer");
    expect(all).toContain("ask rules-two-answers");
  }, 60_000);

  test("a stream that breaks off counts as failed, a caller that leaves does not", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    await model("rules-cut", { streamEvents: STREAM, disconnectAfterEvents: 2 });
    let finish!: () => void;
    const held = new Promise<void>((resolve) => (finish = resolve));
    await model("rules-abandoned", { streamEvents: STREAM, afterFirstEvent: held });
    await live();
    const leave = async () => {
      const abort = new AbortController();
      const res = await chat("rules-abandoned", true, { signal: abort.signal });
      await res.body!.getReader().read();
      abort.abort();
      return new Response("", { status: res.status, headers: res.headers });
    };
    await check([
      { label: "cut", kept: ["failed"], attempts: 1, status: 200, send: () => chat("rules-cut", true) },
      { label: "abandoned", kept: ["left"], attempts: 1, status: 200, send: leave },
    ]).finally(finish);
  }, 60_000);

  test("a request is slow by the time to its last byte", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    await model("rules-quick", { nonStreamBody: ANSWER, responseDelayMs: SLOW_MS / 3 });
    await model("rules-late", { nonStreamBody: ANSWER, responseDelayMs: SLOW_MS + 200 });
    // The head comes at once, the last byte after the limit.
    await model("rules-drawn-out", { streamEvents: STREAM, eventDelayMs: (SLOW_MS + 600) / STREAM.length });
    await live();
    await check([
      { label: "quick", kept: [], attempts: 1, status: 200, send: () => chat("rules-quick") },
      { label: "late", kept: ["slow"], attempts: 1, status: 200, send: () => chat("rules-late") },
      { label: "drawn out", kept: ["slow"], attempts: 1, status: 200, send: () => chat("rules-drawn-out", true) },
    ]);
  }, 60_000);

  test("sub-calls follow the request, not their own status", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    await model("rules-member-a", { nonStreamBody: ANSWER });
    await model("rules-member-b", { nonStreamBody: ANSWER });
    await model("rules-member-down", BROKEN);
    const council = (display_name: string, panel: string[], judge: string, min_responses: number) =>
      seed.createModel({
        display_name, ensemble: { panel: panel.map((m) => ({ model: m })), judge: { model: judge }, min_responses },
      });
    const [a, b, down] = ["rules-member-a", "rules-member-b", "rules-member-down"];
    await council("rules-council-ok", [a, b, down], a, 2);
    await council("rules-council-down", [a, b], down, 2);

    // A guardrail whose own model call fails, and which lets the request pass.
    await model("rules-embedding-down", BROKEN, { row: { embedding: { dimensions: 2 } } });
    const guarded = await model("rules-guarded", { nonStreamBody: ANSWER });
    const guardrail = await seed.createGuardrail(
      {
        name: "rules-guardrail", enabled: true, kind: "semantic", hook_point: "input", fail_open: true,
        embedding_model: "rules-embedding-down", deny_examples: ["attack"], deny_threshold: 0.9,
      },
      { attach: false },
    );
    await seed.attachGuardrailToModel(guardrail.id, guarded.id);
    await live();
    await check([
      { label: "council", kept: [], attempts: 4, status: 200, send: () => chat("rules-council-ok") },
      { label: "council without a judge", kept: ["failed"], attempts: 4, status: 502, send: () => chat("rules-council-down") },
      { label: "guarded", kept: [], attempts: 2, status: 200, send: () => chat("rules-guarded") },
    ]);
  }, 60_000);

  test("what is held leaves by the exporter as it is at the end", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const [before, after] = [await startMockOtlp(), await startMockOtlp()];
    let finish!: () => void;
    const held = new Promise<void>((resolve) => (finish = resolve));
    const attempt = { status: 503, errorBody: { error: { message: "held answer" } } } as OpenAiUpstreamStep;
    try {
      await model(
        "rules-edited",
        { scriptedResponses: [attempt, { ...attempt, respondAfter: held }] },
        { row: { retries: 1 } },
      );
      const row = (name: string) => ({
        name, enabled: true, kind: "otlp_http", endpoint: before.url, ...RULES.failed,
      });
      const moved = await seed.createObservabilityExporter(row("moved"));
      const closed = await seed.createObservabilityExporter(row("closed"));
      const deleted = await seed.createObservabilityExporter(row("deleted"));
      await live();

      const pending = chat("rules-edited");
      const upstream = upstreams.at(-1)!;
      await expect.poll(() => upstream.receivedRequests.length, { timeout: 10_000 }).toBe(2);
      await seed.update("observability_exporters", moved.id, { ...moved.value, endpoint: after.url });
      await seed.update("observability_exporters", closed.id, {
        ...closed.value, endpoint: after.url, content_mode: "metadata_only",
      });
      await seed.delete("observability_exporters", deleted.id);
      await live();
      finish();
      const res = await pending;
      await res.text();
      const id = res.headers.get("x-aisix-request-id")!;

      const got = (receiver: MockOtlp, name: string) =>
        receiver.spans.filter((s) => requestId(s) === id && s.attributes["aisix.exporter_name"] === name);
      const answers = (spans: CapturedSpan[]) =>
        spans.filter((s) => JSON.stringify(s.attributes).includes('"aisix.content.response"') && JSON.stringify(s.attributes).includes("held answer")).length;
      await expect.poll(() => got(after, "moved").some((s) => s.kind === SERVER), { timeout: 15_000 }).toBe(true);
      await expect.poll(() => got(after, "closed").some((s) => s.kind === SERVER), { timeout: 15_000 }).toBe(true);
      await new Promise((r) => setTimeout(r, 2_500));
      expect(answers(got(after, "moved"))).toBe(2);
      expect(got(after, "closed").length).toBe(got(after, "moved").length);
      expect(JSON.stringify(got(after, "closed"))).not.toContain("aisix.content.");
      expect(JSON.stringify(got(after, "closed"))).not.toContain("ask rules-edited");
      expect(got(after, "deleted").concat(before.spans.filter((s) => requestId(s) === id))).toEqual([]);
    } finally {
      finish();
      await before.close();
      await after.close();
    }
  }, 60_000);
});
