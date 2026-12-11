import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  scrapeMetrics,
  signedJobId,
  spawnApp,
  startMockControlPlane,
  startMockSls,
  startOpenAiUpstream,
  sumMetric,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockControlPlane,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import type { TelemetryAdmissionRequest } from "../harness/managed-cp.js";

const KEY = "sk-telemetry-admission";
const LOGSTORE = "telemetry-admission";
const GRACE_SECONDS = 2;

interface RecordedEvent {
  request_id: string;
  usage_request_id?: string;
  occurred_at: string;
  operation: string;
  requested_model: string;
  status_code: number;
}

interface Stack {
  app: SpawnedApp;
  cp: MockControlPlane;
  sls: MockSls;
  primary: OpenAiUpstream;
  secondary: OpenAiUpstream;
  batch: OpenAiUpstream;
  keyId: string;
}

/** A managed gateway of its own, so admission state never carries between tests. */
async function startStack(): Promise<Stack | undefined> {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) return undefined;

  const started: Partial<Stack> = {};
  try {
    return await seedStack(etcd, started);
  } catch (error) {
    await stopStack(started);
    throw error;
  }
}

async function seedStack(etcd: EtcdClient, started: Partial<Stack>): Promise<Stack> {
  const cp = started.cp = await startMockControlPlane({ requireClientCert: true });
  const sls = started.sls = await startMockSls();
  const primary = started.primary = await startOpenAiUpstream({ status: 502 });
  const secondary = started.secondary = await startOpenAiUpstream();
  const batch = started.batch = await startOpenAiUpstream({
    scriptedResponses: [
      { nonStreamBody: { id: "batch-quota", object: "batch", status: "completed", output_file_id: "file-quota" } },
      { rawBody: ["gpt-4o-mini", "gpt-4o"].map((model, i) => JSON.stringify({
        id: `request-${i}`, custom_id: `line-${i}`,
        response: { status_code: 200, body: { model, usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 } } },
      })).join("\n"), rawContentType: "application/jsonl" },
    ],
  });
  const app = started.app = await spawnApp({
    extra: { managed: cp.managed },
    extraEnv: { SLS_CRED_TRIAL_LOGS_AK_ID: "mock-id", SLS_CRED_TRIAL_LOGS_AK_SECRET: "mock-key" },
    awaitProxyListener: false,
  });
  const seed = new SeedClient(etcd, `${app.etcdPrefix}/${cp.envId}`);
  for (const [model, upstream] of [["admission-primary", primary], ["admission-secondary", secondary], ["admission-batch", batch]] as const) {
    const pk = await seed.createProviderKey({ display_name: model, api_key: "sk-mock", api_base: `${upstream.baseUrl}/v1` });
    await seed.createModel({ display_name: model, provider: "openai", model_name: "gpt-4o-mini", provider_key_id: pk.id });
  }
  await seed.createModel({
    display_name: "admission-group",
    routing: {
      strategy: "failover",
      targets: [{ model: "admission-primary" }, { model: "admission-secondary" }],
      retries: 0,
      max_fallbacks: 1,
    },
  });
  await seed.createObservabilityExporter({
    name: "trial-logs",
    enabled: true,
    kind: "aliyun_sls",
    endpoint: sls.url,
    project: "test",
    logstore: LOGSTORE,
    credential_ref: "trial_logs",
  });
  const keyId = randomUUID();
  await seed.update("budget_policy", cp.envId, { fail_mode: "closed", closed_grace_seconds: GRACE_SECONDS });
  await seed.update("budgets", randomUUID(), { scope: "api_key", scope_ref: keyId, period: "month" });
  await seed.update("api_keys", keyId, { key_hash: createHash("sha256").update(KEY).digest("hex"), allowed_models: ["*"] });
  const proxy = new ProxyClient(app.proxyUrl, KEY);
  await waitConfigPropagation(async () => {
    try {
      return (await proxy.listModels()).status === 200;
    } catch (error) {
      if ((error as { cause?: { code?: string } }).cause?.code === "ECONNREFUSED") return false;
      throw error;
    }
  });
  return { app, cp, sls, primary, secondary, batch, keyId };
}

async function stopStack(stack: Partial<Stack> | undefined): Promise<void> {
  await stack?.app?.exit();
  await stack?.cp?.close();
  await stack?.sls?.close();
  await stack?.primary?.close();
  await stack?.secondary?.close();
  await stack?.batch?.close();
}

describe("control-plane usage admission", () => {
  let app: SpawnedApp | undefined;
  let cp: MockControlPlane | undefined;
  let sls: MockSls | undefined;
  let stack: Stack | undefined;

  const readRaw = (manager: MockControlPlane) => manager.telemetryBodies.flatMap(
    (body) => (JSON.parse(body) as { events: RecordedEvent[] }).events,
  );

  beforeAll(async () => {
    stack = await startStack();
    ({ app, cp, sls } = stack ?? {});
  });

  afterAll(async () => {
    await stopStack(stack);
  });

  test("groups streamed failover, keeps exporting after cutoff and recovers real delivery failures", async (ctx) => {
    if (!app || !cp || !sls) return ctx.skip();
    const gateway = app;
    const manager = cp;
    const exported = sls;
    const admissions: TelemetryAdmissionRequest[] = [];
    let mode: "first-only" | "unavailable" | "unrestricted" = "first-only";
    manager.telemetryAdmission = (body) => {
      admissions.push(body);
      switch (mode) {
        case "unavailable": return { status: 503, body: {} };
        case "unrestricted": return { status: 200, body: { limited: false, admitted: [] } };
        case "first-only": return { status: 200, body: {
          limited: true,
          admitted: body.requests.map((request) => request.usage_request_id)
            .filter((id) => id === admissions[0]?.requests[0]?.usage_request_id),
        } };
      }
    };
    const rawEvents = () => readRaw(manager);
    const metrics = () => scrapeMetrics(gateway.metricsUrl);
    const unhealthy = async () => sumMetric(await metrics(), "aisix_usage_delivery_unhealthy_seconds");
    const proxyRequest = async (path: string, model: string, requestId: string, options = {}) => {
      const response = await fetch(`${gateway.proxyUrl}${path}`, {
        method: "POST",
        headers: {
          "authorization": `Bearer ${KEY}`,
          "x-api-key": KEY,
          "anthropic-version": "2023-06-01",
          "content-type": "application/json",
          "x-aisix-request-id": requestId,
        },
        body: JSON.stringify({ model, messages: [{ role: "user", content: "hello" }], ...options }),
      });
      return { status: response.status, text: await response.text() };
    };

    const sameCallerId = "caller-reused-id";
    const first = await proxyRequest("/v1/chat/completions", "admission-group", sameCallerId, { stream: true });
    expect(first.status).toBe(200);
    expect(first.text).toContain("data: [DONE]");
    await waitConfigPropagation(async () => rawEvents().length >= 2 && (await unhealthy()) === 0);
    const recorded = rawEvents();
    expect(recorded.map((row) => row.status_code)).toEqual([502, 200]);
    expect(recorded.map((row) => row.request_id)).toEqual([sameCallerId, sameCallerId]);
    const id = recorded[0]!.usage_request_id;
    expect(id).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect(recorded[1]!.usage_request_id).toBe(id);
    expect(admissions.length).toBeGreaterThan(0);
    for (const admission of admissions) {
      expect(admission).toEqual({ requests: [{ usage_request_id: id, occurred_at: recorded[0]!.occurred_at }] });
    }
    const afterFirst = admissions.length;

    const second = await proxyRequest("/v1/messages", "admission-secondary", sameCallerId, { max_tokens: 64 });
    expect(second.status).toBe(200);
    const external = await waitForSlsLog(exported, LOGSTORE, (row) =>
      row.get("request_id") === sameCallerId && row.get("operation") === "messages", "suppressed message usage");
    expect(external.has("usage_request_id")).toBe(false);
    await waitConfigPropagation(async () => {
      const samples = await metrics();
      return admissions.length > afterFirst
        && sumMetric(samples, "aisix_usage_event_drops_total", { reason: "quota_suppressed" }) === 1
        && sumMetric(samples, "aisix_usage_delivery_unhealthy_seconds") === 0;
    });
    expect(admissions).toHaveLength(afterFirst + 1);
    expect(admissions[afterFirst]!.requests).toHaveLength(1);
    expect(admissions[afterFirst]!.requests[0]!.usage_request_id).toMatch(/^[0-9a-f-]{36}$/);
    expect(admissions[afterFirst]!.requests[0]!.usage_request_id).not.toBe(id);
    expect(rawEvents()).toEqual(recorded);
    expect(sumMetric(await metrics(), "aisix_usage_event_drops_total", { reason: "quota_suppressed" })).toBe(1);

    mode = "unavailable";
    const outageStart = admissions.length;
    const outageId = "request-before-admission-outage";
    expect((await proxyRequest("/v1/chat/completions", "admission-secondary", outageId)).status).toBe(200);
    await waitConfigPropagation(async () => admissions.length > outageStart && (await unhealthy()) >= GRACE_SECONDS);
    await waitForLogLine(gateway, (line) => /\bWARN\b.+aisix::telemetry: telemetry batch failed; re-sending admission request/.test(line), "telemetry retry warning");
    const refused = await proxyRequest("/v1/chat/completions", "admission-secondary", "strict-budget-check");
    expect(refused.status).toBe(503);
    expect(JSON.parse(refused.text).error.code).toBe("budget_unverified");
    expect(rawEvents()).toEqual(recorded);

    mode = "unrestricted";
    await waitConfigPropagation(async () => rawEvents().some((event) => event.request_id === outageId));
    expect(admissions[outageStart + 1]).toEqual(admissions[outageStart]);
    const recovered = rawEvents().filter((event) => event.request_id === outageId);
    expect(recovered).toHaveLength(1);
    expect(recovered[0]).not.toHaveProperty("usage_request_id");

    // An unlimited answer stands for a while: the next batch is delivered
    // without asking again.
    const unrestrictedAdmissions = admissions.length;
    const unrestrictedId = "request-while-unrestricted";
    expect((await proxyRequest("/v1/chat/completions", "admission-secondary", unrestrictedId)).status).toBe(200);
    await waitConfigPropagation(async () => rawEvents().some((event) => event.request_id === unrestrictedId));
    expect(admissions).toHaveLength(unrestrictedAdmissions);
    expect(rawEvents().find((event) => event.request_id === unrestrictedId)).not.toHaveProperty("usage_request_id");
  });

  test("detached batch-completion rows share the triggering request's admission", async (ctx) => {
    // The test above leaves an unlimited admission answer standing.
    const own = await startStack();
    if (!own) return ctx.skip();
    try {
      await batchAdmission(own);
    } finally {
      await stopStack(own);
    }
  });

  async function batchAdmission({ app, cp, batch, keyId }: Stack): Promise<void> {
    const manager = cp;
    const admissions: TelemetryAdmissionRequest[] = [];
    manager.telemetryAdmission = (body) => {
      admissions.push(body);
      return { status: 200, body: { limited: true, admitted: body.requests.map((request) => request.usage_request_id) } };
    };
    await waitConfigPropagation(async () => sumMetric(await scrapeMetrics(app!.metricsUrl), "aisix_usage_delivery_unhealthy_seconds") === 0);

    const requestId = "retrieve-batch";
    const reply = await fetch(`${app.proxyUrl}/v1/batches/${signedJobId("batch-quota", "admission-batch", keyId)}`, {
      headers: { authorization: `Bearer ${KEY}`, "x-aisix-request-id": requestId },
    });
    expect(reply.status).toBe(200);
    expect((await reply.json()).status).toBe("completed");
    const related = () => readRaw(manager).filter((row) => row.request_id === requestId || row.operation === "batch_completion");
    await waitConfigPropagation(async () => related().length >= 3);
    expect(batch.receivedRequests.map((request) => request.path)).toEqual(["/v1/batches/batch-quota", "/v1/files/file-quota/content"]);
    const rows = related();
    expect(rows).toHaveLength(3);
    const poll = rows.find((row) => row.request_id === requestId)!;
    expect(poll.operation).toBe("batches");
    expect(poll.usage_request_id).toMatch(/^[0-9a-f-]{36}$/);
    expect(rows.map((row) => row.usage_request_id)).toEqual(Array(3).fill(poll.usage_request_id));
    expect(new Set(rows.map((row) => row.request_id)).size).toBe(3);
    expect(admissions.some(({ requests }) => requests.some((request) => request.usage_request_id === poll.usage_request_id))).toBe(true);
  }
});
