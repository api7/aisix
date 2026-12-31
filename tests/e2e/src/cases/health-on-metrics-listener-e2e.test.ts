import { createHash, randomUUID } from "node:crypto";
import { afterEach, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startEtcdRelay,
  startMockControlPlane,
  waitConfigPropagation,
  type EtcdRelay,
  type MockControlPlane,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `/livez` and `/readyz` on the metrics listener, which is there from the
// start and stays until the proxy listener is closed too. A platform can probe
// it all that time, and no client traffic is in its way.
//
//   - `/livez` answers 503 when a proxy worker has hung for a minute. A gateway
//     that waits for its configuration or finishes its requests is not to be
//     restarted, so it answers 200.
//   - `/readyz` answers 503 until the proxy listener can serve, again from
//     SIGTERM on, and when `/livez` does.

const DRAIN_WINDOW_SECS = 3;

async function probe(app: SpawnedApp, path: string): Promise<[number, string]> {
  const answer = await fetch(`${app.metricsUrl}${path}`);
  return [answer.status, await answer.text()];
}

async function eventually(pred: () => Promise<boolean>, timeoutMs: number): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (!(await pred())) {
    if (Date.now() >= deadline) return false;
    await new Promise((r) => setTimeout(r, 50));
  }
  return true;
}

describe("health checks on the metrics listener", () => {
  let etcdReachable = false;
  let cp: MockControlPlane | undefined;
  let relay: EtcdRelay | undefined;
  let app: SpawnedApp | undefined;

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
  });

  afterEach(async () => {
    await app?.exit();
    await relay?.stop();
    await cp?.close();
    app = relay = cp = undefined;
  });

  test.for(["standalone", "managed"])("from start to exit in %s mode", { timeout: 90_000 }, async (mode, ctx) => {
    if (!etcdReachable) return ctx.skip();
    const prefix = `/aisix-e2e-health-${randomUUID()}`;
    // The first configuration does not arrive until the test lets it.
    if (mode === "managed") {
      cp = await startMockControlPlane();
      cp.holdEtcdConnection(1);
    } else {
      relay = await startEtcdRelay();
      await relay.hold();
    }
    app = await spawnApp({
      etcdPrefix: prefix,
      awaitProxyListener: false,
      extra: {
        shutdown: { min_drain_secs: DRAIN_WINDOW_SECS },
        ...(cp ? { managed: cp.managed } : { etcd: { endpoints: [relay!.endpoint], prefix } }),
      },
    });

    expect(await probe(app, "/livez")).toEqual([200, "ok"]);
    const [starting, why] = await probe(app, "/readyz");
    expect(starting).toBe(503);
    expect(why).toContain("[-]config failed");
    expect(why).toContain("[-]listeners failed");
    expect(why).toContain("[+]shutdown ok");
    await expect(fetch(`${app.proxyUrl}/livez`)).rejects.toThrow();

    cp?.releaseEtcdConnection();
    await relay?.release();
    expect(await eventually(async () => (await probe(app!, "/readyz"))[0] === 200, 60_000)).toBe(true);
    expect(await probe(app, "/readyz")).toEqual([200, "ok"]);
    // From then on the proxy listener takes connections.
    expect((await fetch(`${app.proxyUrl}/readyz`)).status).toBe(200);

    app.signal("SIGTERM");
    expect(await eventually(async () => (await probe(app!, "/readyz"))[0] === 503, 2_000)).toBe(true);
    expect((await probe(app, "/readyz"))[1]).toContain("[-]shutdown failed: draining");
    expect(await probe(app, "/livez")).toEqual([200, "ok"]);
    expect(await eventually(async () => app!.exitCode() !== null, 15_000)).toBe(true);
    expect(app.exitCode()).toBe(0);
  });

  // A guardrail script that never stops computing holds the worker that runs it.
  test("fails while a worker hangs", { timeout: 120_000 }, async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    app = await spawnApp({ workers: 2 });
    const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
    const pk = await seed.createProviderKey({ display_name: "hang", api_key: "sk-mock", api_base: "http://127.0.0.1:9/v1" });
    await seed.createModel({ display_name: "hang", provider: "openai", model_name: "m", provider_key_id: pk.id });
    await seed.createGuardrail({
      name: "hang",
      enabled: true,
      hook_point: "input",
      fail_open: false,
      kind: "custom",
      script: "export function checkInput() { for (;;) {} }",
      timeout_ms: 75_000,
    });
    const key = "sk-hang";
    await seed.createApiKey({ key_hash: createHash("sha256").update(key).digest("hex"), allowed_models: ["hang"] });
    const caller = new ProxyClient(app.proxyUrl, key);
    await waitConfigPropagation(async () => (await caller.listModels()).status === 200);

    const began = Date.now();
    const answer = fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${key}` },
      body: JSON.stringify({ model: "hang", messages: [{ role: "user", content: "hello" }] }),
    }).then((r) => r.status);
    expect(await eventually(async () => (await probe(app!, "/livez"))[0] === 503, 72_000)).toBe(true);
    expect(Date.now() - began).toBeGreaterThan(55_000);
    const [ready, why] = await probe(app, "/readyz");
    expect(ready).toBe(503);
    expect(why).toContain("[-]workers failed");

    // The script's time is over, and the worker goes on.
    expect(await answer).toBe(422);
    expect(await probe(app, "/livez")).toEqual([200, "ok"]);
    expect(await probe(app, "/readyz")).toEqual([200, "ok"]);
    expect(app.output().split("a proxy worker hangs").length - 1).toBe(1);
  });
});
