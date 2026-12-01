import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockControlPlane,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MockControlPlane,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const SINGAPORE = { name: "Asia/Singapore", offset: 8 * 3600_000, suffix: "+08:00" };
const HONOLULU = { name: "Pacific/Honolulu", offset: -10 * 3600_000, suffix: "-10:00" };

function quarterWindow(now: number, zone: typeof SINGAPORE) {
  const local = new Date(now + zone.offset);
  const year = local.getUTCFullYear();
  const startMonth = Math.floor(local.getUTCMonth() / 3) * 3;
  const start = Date.UTC(year, startMonth, 1) - zone.offset;
  const end = Date.UTC(year, startMonth + 3, 1) - zone.offset;
  const previousStart = Date.UTC(year, startMonth - 3, 1) - zone.offset;
  const localEnd = new Date(end + zone.offset).toISOString().slice(0, 19) + zone.suffix;
  return { start, end, previousStart, localEnd, timezone: zone.name };
}

const callers = {
  active: "sk-quarter-active",
  expired: "sk-quarter-expired",
  clear: "sk-quarter-clear",
  zero: "sk-quarter-zero",
  member: "sk-quarter-member",
  teammate: "sk-quarter-teammate",
  sentinel: "sk-quarter-sentinel",
};

describe("calendar-quarter budget documents", () => {
  let app: SpawnedApp | undefined;
  let cp: MockControlPlane | undefined;
  let upstream: OpenAiUpstream | undefined;
  let quarter: ReturnType<typeof quarterWindow>;
  let etcdReachable = false;

  const chat = (key: string, model = "quarter-plain") =>
    fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify({ model, messages: [{ role: "user", content: "hello" }] }),
    });

  const expectExhausted = async (key: string, scope: string, message: string, model?: string) => {
    const before = Date.now();
    const res = await chat(key, model);
    const after = Date.now();
    expect(res.status).toBe(429);
    const { error } = (await res.json()) as { error: { retry_after_seconds: number } };
    expect(error).toMatchObject({
      type: "billing_error",
      code: "budget_exceeded",
      scope,
      message,
      period: "quarter",
      period_resets_at: quarter.localEnd,
    });
    // Date.now() truncates sub-millisecond time at response receipt.
    expect(error.retry_after_seconds).toBeGreaterThanOrEqual(Math.floor((quarter.end - after - 1) / 1000));
    expect(error.retry_after_seconds).toBeLessThanOrEqual(Math.floor((quarter.end - before) / 1000));
    expect(res.headers.get("retry-after")).toBe(String(error.retry_after_seconds));
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    cp = await startMockControlPlane();
    app = await spawnApp({ extra: { managed: cp.managed }, awaitProxyListener: false });
    const seed = new SeedClient(etcd, `${app.etcdPrefix}/${cp.envId}`);

    const now = Date.now();
    quarter = quarterWindow(now, SINGAPORE);
    // Keep the seeded interval current even if the spec starts just before midnight on quarter end.
    if (quarter.end - now < 3_600_000) quarter = quarterWindow(now, HONOLULU);
    await seed.update("budget_policy", cp.envId, {
      fail_mode: "sticky",
      closed_grace_seconds: 300,
      timezone: quarter.timezone,
    });
    const provider = await seed.createProviderKey({
      display_name: "quarter-provider",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    const model = (display_name: string, tags?: Record<string, string>) =>
      seed.createModel({
        display_name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: provider.id,
        tags,
      });
    await model("quarter-plain");
    await model("quarter-tagged", { department: "research" });
    const teamId = randomUUID();
    const memberId = randomUUID();
    const teammateId = randomUUID();
    await seed.update("teams", teamId, { name: "quarterly-team" });
    await seed.update("users", memberId, { name: "quarterly-member" });
    await seed.update("users", teammateId, { name: "quarterly-teammate" });

    const ids = Object.fromEntries(Object.keys(callers).map((name) => [name, randomUUID()]));
    const budget = (doc: Record<string, unknown>) => seed.update("budgets", randomUUID(), doc);
    const fallback = { reason: { message: "Quarterly budget requires a newer gateway." } };
    const mark = (message: string, start: number, end: number) => ({
      period_start: new Date(start).toISOString(),
      period_end: new Date(end).toISOString(),
      reason: { message, limit: "10", spent: "10" },
    });
    const projected = (scopeRef: string, quarterly: Record<string, unknown>) =>
      budget({ scope: "api_key", scope_ref: scopeRef, period: "month", exhausted: fallback, quarterly });

    await projected(ids.active, {
      exhausted: mark("Quarter exhausted.", quarter.start, quarter.end),
    });
    await projected(ids.expired, {
      exhausted: mark("Prior quarter exhausted.", quarter.previousStart, quarter.start),
    });
    await projected(ids.clear, {});
    await budget({
      scope: "api_key", scope_ref: ids.zero, period: "quarter",
      exhausted: { reason: { message: "Zero limit.", limit: "0" } },
    });
    await budget({
      scope: "team_member", scope_ref: teamId, period: "month",
      exhausted: fallback,
      quarterly: {
        exhausted_members: { [memberId]: mark("Member share exhausted.", quarter.start, quarter.end) },
      },
    });
    await budget({
      scope: "org", scope_ref: randomUUID(), period: "month",
      exhausted: fallback,
      quarterly: {},
      resource_tag: {
        kind: "model", key: "department", value: "research",
        exhausted: { reason: { message: "Research budget exhausted.", limit: "0" } },
      },
    });

    const createCaller = (id: string, plaintext: string, extra?: Record<string, unknown>) =>
      seed.update("api_keys", id, {
        key_hash: createHash("sha256").update(plaintext).digest("hex"),
        allowed_models: ["*"],
        ...extra,
      });
    for (const name of ["active", "expired", "clear", "zero"] as const) {
      await createCaller(ids[name], callers[name]);
    }
    await createCaller(ids.member, callers.member, { team_id: teamId, user_id: memberId });
    await createCaller(ids.teammate, callers.teammate, { team_id: teamId, user_id: teammateId });
    await createCaller(ids.sentinel, callers.sentinel);
    const client = new ProxyClient(app.proxyUrl, callers.sentinel);
    await waitConfigPropagation(async () => {
      try {
        return (await client.listModels()).status === 200;
      } catch (error) {
        const err = error as { code?: string; cause?: { code?: string } };
        if ((err.code ?? err.cause?.code) === "ECONNREFUSED") return false;
        throw error;
      }
    });
  });

  afterAll(async () => {
    await app?.exit();
    await cp?.close();
    await upstream?.close();
  });

  test("uses the projected quarter and admits traffic when the mark is absent or from the prior quarter", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const before = upstream!.receivedRequests.length;
    await expectExhausted(callers.active, "api_key", "Quarter exhausted.");
    expect(upstream!.receivedRequests.length).toBe(before);
    expect((await chat(callers.expired)).status).toBe(200);
    expect((await chat(callers.clear)).status).toBe(200);
  });

  test("a native zero-limit budget reports the next quarter boundary", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    await expectExhausted(callers.zero, "api_key", "Zero limit.");
  });

  test("only the teammate with an exhausted quarterly share is refused", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    await expectExhausted(callers.member, "team_member", "Member share exhausted.");
    expect((await chat(callers.teammate)).status).toBe(200);
  });

  test("the resource tag keeps its own exhaustion mark and reports a quarterly reset", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    await expectExhausted(callers.sentinel, "model_tag", "Research budget exhausted.", "quarter-tagged");
    expect((await chat(callers.sentinel)).status).toBe(200);
  });
});
