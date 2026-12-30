import { createHash } from "node:crypto";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  AdminClient,
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER_PLAINTEXT = "sk-background-health-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("background health e2e", () => {
  let app: SpawnedApp | undefined;
  let admin: AdminClient | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let unhealthyUpstream: OpenAiUpstream | undefined;
  let ignoredUpstream: OpenAiUpstream | undefined;
  let stableUpstream: OpenAiUpstream | undefined;
  let unhealthyModelID = "";
  let ignoredModelID = "";
  let stableModelID = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    unhealthyUpstream = await startOpenAiUpstream({
      status: 503,
      errorBody: { error: { message: "background unhealthy", type: "server_error" } },
    });
    ignoredUpstream = await startOpenAiUpstream({
      status: 429,
      errorBody: { error: { message: "background ignore", type: "rate_limit_error" } },
    });
    stableUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-stable-bg",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "healthy target" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });

    // The admin listener is off; `admin` here is used only for
    // listModelStatuses, which reads GET /status/models on the metrics
    // listener. Resources are seeded straight to etcd via `seed`.
    app = await spawnApp({ admin: false });
    admin = new AdminClient(app.adminUrl, app.adminKey, app.metricsUrl);
    seed = new SeedClient(etcd, app.etcdPrefix);

    const unhealthyPk = await seed.createProviderKey({
      display_name: "bg-unhealthy-pk",
      api_key: "sk-mock",
      api_base: `${unhealthyUpstream.baseUrl}/v1`,
    });
    const ignoredPk = await seed.createProviderKey({
      display_name: "bg-ignored-pk",
      api_key: "sk-mock",
      api_base: `${ignoredUpstream.baseUrl}/v1`,
    });
    const stablePk = await seed.createProviderKey({
      display_name: "bg-stable-pk",
      api_key: "sk-mock",
      api_base: `${stableUpstream.baseUrl}/v1`,
    });

    unhealthyModelID = (
      await seed.createModel({
        display_name: "bg-unhealthy",
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: unhealthyPk.id,
        background_model_check: {
          enabled: true,
          interval_seconds: 5,
          timeout_seconds: 10,
          prompt: "Respond with OK",
          max_tokens: 8,
          ignore_statuses: [408, 429],
          stale_after_seconds: 90,
        },
      })
    ).id;

    ignoredModelID = (
      await seed.createModel({
        display_name: "bg-ignored",
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: ignoredPk.id,
        background_model_check: {
          enabled: true,
          interval_seconds: 5,
          timeout_seconds: 10,
          prompt: "Respond with OK",
          max_tokens: 8,
          ignore_statuses: [408, 429],
          stale_after_seconds: 90,
        },
      })
    ).id;

    stableModelID = (
      await seed.createModel({
        display_name: "bg-stable",
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: stablePk.id,
      })
    ).id;

    await seed.createModel({
      display_name: "bg-router",
      routing: {
        strategy: "failover",
        targets: [
          { model: "bg-unhealthy" },
          { model: "bg-stable" },
        ],
        max_fallbacks: 1,
      },
    });

    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["bg-router", "bg-stable"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await unhealthyUpstream?.close();
    await ignoredUpstream?.close();
    await stableUpstream?.close();
  });

  test("background unhealthy is surfaced and ignored 429 stays visible but healthy", async (ctx) => {
    if (!etcdReachable || !app || !admin || !unhealthyUpstream || !ignoredUpstream || !stableUpstream) {
      ctx.skip();
      return;
    }

    const client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
      maxRetries: 0,
    });

    let lastStatuses: Array<Record<string, unknown>> = [];
    try {
      await waitConfigPropagation(async () => {
        lastStatuses = await admin!.listModelStatuses();
        const unhealthy = lastStatuses.find((row) => row.id === unhealthyModelID);
        const ignored = lastStatuses.find((row) => row.id === ignoredModelID);
        return unhealthy?.status === "unhealthy" && ignored?.last_check_status === 429;
      });
    } catch (err) {
      throw new Error(
        `${(err as Error).message}\nlast model statuses: ${JSON.stringify(lastStatuses, null, 2)}`,
      );
    }

    const statuses = await admin.listModelStatuses();
    const unhealthy = statuses.find((row) => row.id === unhealthyModelID)!;
    const ignored = statuses.find((row) => row.id === ignoredModelID)!;
    const stable = statuses.find((row) => row.id === stableModelID)!;

    expect(unhealthy.status).toBe("unhealthy");
    expect(unhealthy.last_check_status).toBe(503);
    expect(unhealthy.status_reason).toBe("background_check_failed");

    const warned = await waitForLogLine(
      app,
      (l) => l.includes("background check failed") && l.includes("bg-unhealthy"),
      "the unhealthy model named in the log",
    );
    expect(warned).toContain("WARN");
    expect(warned).toContain("503");

    expect(ignored.status).toBe("healthy");
    expect(ignored.last_check_status).toBe(429);
    expect(ignored.status_reason).toBe("ignored_transient_error");

    expect(stable.status).toBe("healthy");

    await waitConfigPropagation(async () => {
      try {
        const probe = await client.chat.completions.create({
          model: "bg-router",
          messages: [{ role: "user", content: "ready-bg-router" }],
        });
        return probe.choices[0]?.message.content === "healthy target";
      } catch {
        return false;
      }
    });

    const unhealthyBaseline = unhealthyUpstream.receivedRequests.length;
    const stableBaseline = stableUpstream.receivedRequests.length;

    const completion = await client.chat.completions.create({
      model: "bg-router",
      messages: [{ role: "user", content: "skip background unhealthy" }],
    });
    expect(completion.choices[0]?.message.content).toBe("healthy target");
    expect(unhealthyUpstream.receivedRequests.length - unhealthyBaseline).toBe(0);
    expect(stableUpstream.receivedRequests.length - stableBaseline).toBe(1);
  });

  test("active background checks keep unhealthy state fresh even with a short stale window", async (ctx) => {
    if (!etcdReachable || !app || !admin || !seed || !unhealthyUpstream) {
      ctx.skip();
      return;
    }

    const shortStalePk = await seed.createProviderKey({
      display_name: "bg-stale-short-pk",
      api_key: "sk-mock",
      api_base: `${unhealthyUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "bg-stale-short",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: shortStalePk.id,
      background_model_check: {
        enabled: true,
        interval_seconds: 5,
        timeout_seconds: 10,
        prompt: "Respond with OK",
        max_tokens: 8,
        ignore_statuses: [],
        // Stale window must be > probe interval so a successful
        // probe at t≈interval refreshes last_checked_at into the
        // future — keeping the unhealthy entry "fresh" across the
        // wait below. If stale_after < interval, the entry could
        // expire between probes and the test would race.
        stale_after_seconds: 8,
      },
    });

    // Config propagation is asynchronous: the model seeded above reaches
    // the status listing only after the snapshot refresh. Poll for the
    // row instead of asserting eagerly — on a loaded CI runner the
    // immediate read raced the watch and failed with `undefined`.
    await waitConfigPropagation(async () => {
      const rows = await admin!.listModelStatuses();
      return rows.some((row) => row.display_name === "bg-stale-short");
    });

    await waitConfigPropagation(async () => {
      const rows = await admin!.listModelStatuses();
      const row = rows.find((item) => item.display_name === "bg-stale-short");
      return row?.status === "unhealthy";
    });

    // Wait longer than one probe interval but well within the
    // stale window — an active probe must fire and re-mark the
    // entry unhealthy, keeping the state fresh.
    await new Promise((r) => setTimeout(r, 6500));

    const rows = await admin.listModelStatuses();
    const row = rows.find((item) => item.display_name === "bg-stale-short")!;
    expect(row.status).toBe("unhealthy");
  });

  test("each model is checked at its own interval, whatever the others do", async (ctx) => {
    if (!etcdReachable || !app || !admin || !seed) return ctx.skip();
    const received = { silent: 0, quick: 0, hourly: 0 };
    const server = createServer((req, res) => {
      const which = (req.url ?? "").split("/")[1] as keyof typeof received;
      received[which] += 1;
      req.resume();
      if (which === "silent") return;
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({
        id: "c", object: "chat.completion", created: 0, model: "m",
        choices: [{ index: 0, message: { role: "assistant", content: "OK" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }));
    });
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const { port } = server.address() as AddressInfo;
    const ids: string[] = [];
    try {
      for (const [which, interval_seconds, timeout_seconds] of [
        ["silent", 5, 60],
        ["quick", 5, 10],
        ["hourly", 3600, 10],
      ] as const) {
        const pk = await seed.createProviderKey({
          display_name: `bg-own-${which}-pk`,
          api_key: "sk-mock",
          api_base: `http://127.0.0.1:${port}/${which}/v1`,
        });
        const { id } = await seed.createModel({
          display_name: `bg-own-${which}`,
          provider: "openai",
          model_name: "m",
          provider_key_id: pk.id,
          background_model_check: {
            enabled: true, interval_seconds, timeout_seconds, prompt: "OK", max_tokens: 8, stale_after_seconds: 90,
          },
        });
        ids.push(id);
      }
      await waitConfigPropagation(async () => Object.values(received).every((n) => n > 0));
      await new Promise((r) => setTimeout(r, 12_000));
      expect(received.quick).toBeGreaterThanOrEqual(3);
      expect(received.quick).toBeLessThanOrEqual(4);
      expect(received).toMatchObject({ silent: 1, hourly: 1 });
    } finally {
      for (const id of ids) await seed.delete("models", id);
      server.closeAllConnections();
      server.close();
    }
  }, 60_000);

  test("a model that is no longer checked, or that a chat probe cannot check, is not unhealthy", async (ctx) => {
    if (!etcdReachable || !app || !admin || !seed || !unhealthyUpstream) {
      ctx.skip();
      return;
    }

    const pk = await seed.createProviderKey({
      display_name: "bg-dropped-pk",
      api_key: "sk-mock",
      api_base: `${unhealthyUpstream.baseUrl}/v1`,
    });
    const base = {
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    };
    const background_model_check = {
      enabled: true,
      interval_seconds: 5,
      timeout_seconds: 10,
      prompt: "Respond with OK",
      max_tokens: 8,
      ignore_statuses: [],
      stale_after_seconds: 90,
    };
    const embedding = await seed.createModel({
      ...base,
      display_name: "bg-embedding",
      embedding: { dimensions: 3, normalize: true },
      background_model_check,
    });
    const dropped = await seed.createModel({
      ...base,
      display_name: "bg-dropped",
      background_model_check,
    });
    const status = async (id: string) =>
      (await admin!.listModelStatuses()).find((row) => row.id === id)?.status;

    await waitConfigPropagation(async () => (await status(dropped.id)) === "unhealthy");
    // Seeded first, so the round that checked `bg-dropped` covered it too.
    expect(await status(embedding.id)).toBe("healthy");

    await seed.update("models", dropped.id, { ...base, display_name: "bg-dropped" });
    await waitConfigPropagation(async () => (await status(dropped.id)) === "healthy");
  });
});

test("shutdown does not wait for a background check that is not answered", async (ctx) => {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) return ctx.skip();
  let probed!: () => void;
  const arrived = new Promise<void>((resolve) => (probed = resolve));
  const silent = createServer((req) => {
    req.resume();
    probed();
  });
  await new Promise<void>((resolve) => silent.listen(0, "127.0.0.1", resolve));
  let app: SpawnedApp | undefined;
  try {
    app = await spawnApp({ admin: false });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "bg-silent-pk",
      api_key: "sk-mock",
      api_base: `http://127.0.0.1:${(silent.address() as AddressInfo).port}/v1`,
    });
    await seed.createModel({
      display_name: "bg-silent",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
      background_model_check: {
        enabled: true,
        interval_seconds: 5,
        timeout_seconds: 60,
        prompt: "Respond with OK",
        max_tokens: 8,
        ignore_statuses: [],
        stale_after_seconds: 90,
      },
    });
    await arrived;
    const exited = app.waitForExit(15_000);
    app.signal("SIGTERM");
    await exited;
    expect(app.exitCode()).toBe(0);
  } finally {
    silent.closeAllConnections();
    silent.close();
    await app?.exit();
  }
}, 60_000);
