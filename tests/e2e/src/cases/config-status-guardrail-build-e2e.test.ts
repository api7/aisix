import { randomUUID } from "node:crypto";
import { afterEach, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startEtcdRelay,
  waitConfigPropagation,
  type EtcdRelay,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `GET /status/config` tells an operator about a guardrail the gateway
// loaded but cannot build — here a regular expression it cannot compile — on
// a gateway that receives no traffic: at startup, after a later change
// breaks one, and no longer once it is repaired.
//
// These specs NEVER send a proxied request. One would hide the defect: the
// report used to be completed by the first request to arrive.

interface StatusConfig {
  state: string;
  applied?: { resource_counts: Record<string, number> } | null;
  rejected: Array<{ resource_kind: string; resource_id: string; serving_stale_since?: string }>;
}

async function statusConfig(app: SpawnedApp): Promise<StatusConfig> {
  const res = await fetch(`${app.metricsUrl}/status/config`);
  expect(res.status).toBe(200);
  return (await res.json()) as StatusConfig;
}

const guardrail = (name: string, pattern: string) => ({
  name,
  enabled: true,
  hook_point: "input",
  kind: "keyword",
  patterns: [{ kind: "regex", value: pattern }],
});

const VALID = "forbidden-[0-9]+";
const UNCOMPILABLE = "forbidden-[(";

// `inForce` is how many of the two rules serve: a rule broken by a later
// change stays in force as it was before it.
function expectReported(status: StatusConfig, id: string, inForce: number) {
  expect(status.state, JSON.stringify(status)).toBe("degraded");
  expect(status.rejected.map((r) => [r.resource_kind, r.resource_id])).toEqual([
    ["guardrails", id],
  ]);
  expect(status.rejected[0].serving_stale_since !== undefined).toBe(inForce === 2);
  expect(status.applied?.resource_counts.guardrails).toBe(inForce);
}

describe("config status: a guardrail that cannot be built, on an idle gateway", () => {
  let etcd: EtcdClient;
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let relay: EtcdRelay | undefined;

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
  });

  afterEach(async () => {
    await app?.exit();
    app = undefined;
    await relay?.stop();
    relay = undefined;
  });

  test("is reported with the first configuration applied after startup", async (ctx) => {
    if (!etcdReachable) ctx.skip();
    const etcdPrefix = `/aisix-e2e-idle-status-${randomUUID()}`;
    const seed = new SeedClient(etcd, etcdPrefix);
    await seed.createGuardrail(guardrail("idle-good", VALID));
    const broken = await seed.createGuardrail(guardrail("idle-broken", UNCOMPILABLE));

    // Hold the first configuration read back until the gateway has otherwise
    // started. Left to itself the read races the rest of the startup, and
    // which of the two wins used to decide whether the row was reported.
    relay = await startEtcdRelay();
    await relay.hold();
    app = await spawnApp({
      etcdPrefix,
      awaitProxyListener: false,
      extra: { etcd: { endpoints: [relay.endpoint], prefix: etcdPrefix } },
    });
    expect((await statusConfig(app)).applied ?? null).toBeNull();
    await relay.release();

    // The first status that reports an applied configuration at all.
    let first: StatusConfig | undefined;
    await waitConfigPropagation(async () => {
      first = await statusConfig(app!);
      return (first.applied ?? null) !== null;
    });
    expectReported(first!, broken.id, 1);
  });

  test("is reported when a later change breaks it, and cleared by the repair", async (ctx) => {
    if (!etcdReachable) ctx.skip();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createGuardrail(guardrail("idle-good", VALID));
    const edited = await seed.createGuardrail(guardrail("idle-edited", VALID));

    // etcd delivers in revision order, so once a model written after a change
    // is counted, that change has been applied, whatever the status says
    // about it.
    const pk = await seed.createProviderKey({
      display_name: "idle-pk",
      api_key: "sk-mock",
      api_base: "http://127.0.0.1:9/v1",
    });
    let models = 0;
    const statusAfterChange = async (): Promise<StatusConfig> => {
      models += 1;
      await seed.createModel({
        display_name: `idle-marker-${models}`,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });
      let status: StatusConfig | undefined;
      await waitConfigPropagation(async () => {
        status = await statusConfig(app!);
        return status.applied?.resource_counts.models === models;
      });
      return status!;
    };

    const healthy = await statusAfterChange();
    expect(healthy.state, JSON.stringify(healthy)).toBe("synced");
    expect(healthy.applied?.resource_counts.guardrails).toBe(2);

    await seed.update("guardrails", edited.id, guardrail("idle-edited", UNCOMPILABLE));
    expectReported(await statusAfterChange(), edited.id, 2);

    await seed.update("guardrails", edited.id, guardrail("idle-edited", VALID));
    const repaired = await statusAfterChange();
    expect(repaired.state, JSON.stringify(repaired)).toBe("synced");
    expect(repaired.rejected).toEqual([]);
    expect(repaired.applied?.resource_counts.guardrails).toBe(2);
  });
});
