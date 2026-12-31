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
  waitForLogLine,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { surfaces } from "../harness/surfaces.js";
import type { OpenAiUpstreamOptions, OpenAiUpstreamStep } from "../harness/upstream-openai.js";

// E2E for AISIX-Cloud#1136: a request whose first attempt ends in a 504 and
// whose same-target retry succeeds must leave BOTH attempts in the usage
// export, under the one request id — the failed attempt with its 504, the
// retry with its 200. Driven for both shapes of 504: one the upstream
// answers itself, and one the gateway raises when the upstream outlives the
// model's timeout. Observed through the SLS exporter, which receives the
// usage rows as the control plane does, and in the plain log, whose
// failed-attempt line must carry the same request id even at `warn`.

const CALLER_PLAINTEXT = "sk-retried-attempt-1136";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CREDENTIAL_REF = "mock";
const LOGSTORE = "retried-attempt-store";

// Long enough past the model's timeout that the gateway gives up first.
// Also bounds the retry that must succeed, while other cases run beside it.
const TIMEOUT_MS = 2_000;
const SLOW_MS = 6_000;

const auth = { authorization: `Bearer ${CALLER_PLAINTEXT}` };

describe("a retried 504 attempt stays in the usage export (AISIX-Cloud#1136)", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  const upstreams: OpenAiUpstream[] = [];

  // The first attempt's two shapes of 504.
  // The first attempt's two shapes of 504, and the status its row carries.
  // An upstream's own 5xx reaches the caller as a 502, whatever its code,
  // so that is the attempt's status too; the gateway's own deadline is a 504.
  const failures: Array<[string, string, (ok: OpenAiUpstreamOptions) => OpenAiUpstreamStep]> = [
    [
      "upstream-504",
      "502",
      () => ({ status: 504, errorBody: { error: { message: "upstream gateway timeout" } } }),
    ],
    ["gateway-timeout", "504", (ok) => ({ ...(ok as OpenAiUpstreamStep), responseDelayMs: SLOW_MS })],
  ];

  const cases = surfaces.flatMap((s) =>
    failures.map(([failure, failedStatus, step]) => ({
      ...s,
      needs: s.model,
      failure,
      failedStatus,
      step,
      model: `r1136-${s.label}-${failure}`,
    })),
  );

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    sls = await startMockSls();
    // The line has to carry the request id as its own field, not only
    // through the request span written ahead of the message.
    app = await spawnApp({
      logLevel: "warn",
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-retried-attempt",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "retried-attempt-proj",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    for (const c of cases) {
      // First request fails, every later one is served.
      const upstream = await startOpenAiUpstream({ ...c.ok, scriptedResponses: [c.step(c.ok)] });
      upstreams.push(upstream);
      const pk = await seed.createProviderKey({
        display_name: `${c.model}-pk`,
        api_key: "sk-mock",
        api_base: c.needs.root ? upstream.baseUrl : `${upstream.baseUrl}/v1`,
        ...c.needs.key,
      });
      await seed.createModel({
        display_name: c.model,
        provider: "openai",
        model_name: "upstream-echo",
        provider_key_id: pk.id,
        ...c.needs.row,
        retries: 1,
        timeout: TIMEOUT_MS,
        stream_timeout: TIMEOUT_MS,
      });
    }
    // Seeded last: the key authenticating implies the whole set is live.
    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: auth });
      await res.arrayBuffer();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    for (const u of upstreams) await u.close();
    await sls?.close();
  });

  async function rowsFor(requestId: string, count: number): Promise<Map<string, string>[]> {
    const matching = () =>
      slsLogsFor(sls!, LOGSTORE)
        .filter((l) => l.get("request_id") === requestId)
        .sort((a, b) => Number(a.get("attempt_index") ?? 0) - Number(b.get("attempt_index") ?? 0));
    const deadline = Date.now() + 15_000;
    while (Date.now() < deadline && matching().length < count) {
      await new Promise((r) => setTimeout(r, 100));
    }
    // Settle past the count: a surplus row would ride the same export.
    await new Promise((r) => setTimeout(r, 500));
    return matching();
  }

  test.concurrent.for(cases)("$label, first attempt $failure: both attempts are exported", { timeout: 60_000 }, async (c, ctx) => {
    if (!etcdReachable || !app || !sls) return ctx.skip();
    const res = await c.call(app.proxyUrl, auth, c.model);
    const text = await res.text();
    expect(res.status, `${c.label}: ${text}`).toBe(200);
    const requestId = res.headers.get("x-aisix-request-id") ?? "";
    expect(requestId).not.toBe("");

    const rows = await rowsFor(requestId, 2);
    const summary = rows.map((r) => `${r.get("attempt_index")}/${r.get("attempt_kind")}/${r.get("status_code")}`);
    expect(rows, `${c.label}: exported rows ${JSON.stringify(summary)}`).toHaveLength(2);
    const [failed, retry] = rows;
    expect(failed.get("attempt_index") ?? "0").toBe("0");
    expect(failed.get("status_code")).toBe(c.failedStatus);
    expect(failed.get("error_class") ?? "", "the failed attempt names its failure").not.toBe("");
    expect(retry.get("attempt_index")).toBe("1");
    expect(retry.get("attempt_kind")).toBe("retry");
    expect(retry.get("status_code")).toBe("200");

    // The plain log names the failed attempt under the same request id.
    await waitForLogLine(
      app,
      (l) => l.split("routing target attempt failed")[1]?.includes(`request_id=${requestId}`) ?? false,
      `${c.label}: the failed-attempt log line of ${requestId}`,
    );
  });
});
