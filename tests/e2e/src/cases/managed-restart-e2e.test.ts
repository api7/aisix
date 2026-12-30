import { createHash, randomUUID } from "node:crypto";
import { readFileSync, readdirSync, rmSync } from "node:fs";
import { join } from "node:path";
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

// E2E: a managed gateway starting again with a certificate bundle on disk.
//
//   - With no certificate settings it uses that bundle, and takes its id
//     from the certificate when `dp_id_file` is gone.
//   - With certificate settings that are incomplete or cannot work it does
//     not start, and the bundle stays as it was.
//   - Without `cp_base_url` it serves traffic but cannot report usage, which
//     a budget in strict mode refuses to run on.

const BUDGETED = "sk-managed-restart-budgeted";
const PLAIN = "sk-managed-restart-plain";
const hash = (plaintext: string) => createHash("sha256").update(plaintext).digest("hex");
const GRACE_SECONDS = 3;

describe("managed gateway: starting on the bundle on disk", () => {
  let etcdReachable = false;
  let cp: MockControlPlane | undefined;
  let upstream: OpenAiUpstream | undefined;
  let app: SpawnedApp | undefined;
  let etcdPrefix = "";
  let onDisk: Record<string, unknown> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream();
    cp = await startMockControlPlane();
    app = await spawnApp({ extra: { managed: cp.managed }, awaitProxyListener: false });
    etcdPrefix = app.etcdPrefix;
    onDisk = { ...cp.managed, cp_cert_file: undefined, cp_key_file: undefined, cp_ca_file: undefined };

    const seed = new SeedClient(etcd, `${etcdPrefix}/${cp.envId}`);
    const pk = await seed.createProviderKey({
      display_name: "mr-pk",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({ display_name: "mr", provider: "openai", model_name: "gpt-4o-mini", provider_key_id: pk.id });
    await seed.update("budget_policy", cp.envId, { fail_mode: "closed", closed_grace_seconds: GRACE_SECONDS });
    const budgeted = randomUUID();
    await seed.update("budgets", randomUUID(), { scope: "api_key", scope_ref: budgeted, period: "month" });
    await seed.update("api_keys", budgeted, { key_hash: hash(BUDGETED), allowed_models: ["*"] });
    await seed.createApiKey({ key_hash: hash(PLAIN), allowed_models: ["*"] });
    await waitConfigPropagation(async () => cp!.heartbeatBodies.length > 0);
    await app.stop();
  });

  afterAll(async () => {
    await app?.exit();
    await cp?.close();
    await upstream?.close();
  });

  const chat = (key: string) =>
    new ProxyClient(app!.proxyUrl, key).chat({ model: "mr", messages: [{ role: "user", content: "hi" }] });
  const bundle = () => {
    const dir = cp!.managed.mtls_dir as string;
    return Object.fromEntries(readdirSync(dir).map((name) => [name, readFileSync(join(dir, name), "utf8")]));
  };

  test("unusable certificate settings stop the start and leave the bundle alone", async (ctx) => {
    if (!etcdReachable || !cp) return ctx.skip();
    const before = bundle();
    const refusal = async (managed: Record<string, unknown>) => {
      // Under its own prefix: a spawn that fails clears the one it was given.
      const outcome = await spawnApp({ extra: { managed } }).catch((e: unknown) => e as Error);
      if (outcome instanceof Error) return outcome.message;
      await outcome.exit();
      throw new Error("the gateway started");
    };
    expect(await refusal({ ...cp.managed, cp_key_file: undefined })).toContain("AISIX_MANAGED__CP_KEY_FILE");
    expect(
      await refusal({ ...cp.managed, cp_key_file: undefined, cp_key_pem: "inline" }),
    ).toMatch(/mixes inline and file/);
    const caKey = join(cp.managed.cp_ca_file as string, "..", "ca.key");
    expect(await refusal({ ...cp.managed, cp_key_file: caKey })).toMatch(/private key/);
    expect(bundle()).toEqual(before);
  }, 60_000);

  test("a lost dp_id file does not stop heartbeats", async (ctx) => {
    if (!etcdReachable || !cp) return ctx.skip();
    const dpId = (JSON.parse(cp.heartbeatBodies[0]) as { dp_id: string }).dp_id;
    rmSync(cp.managed.dp_id_file as string);
    const seen = cp.heartbeatBodies.length;
    app = await spawnApp({ etcdPrefix, extra: { managed: onDisk } });
    await waitConfigPropagation(async () => cp!.heartbeatBodies.length > seen);
    expect((JSON.parse(cp.heartbeatBodies[seen]) as { dp_id: string }).dp_id).toBe(dpId);
    await app.stop();
  }, 60_000);

  test("without a control-plane URL strict budgets stop trusting their spend, and SIGHUP changes nothing", async (ctx) => {
    if (!etcdReachable || !cp) return ctx.skip();
    app = await spawnApp({ etcdPrefix, extra: { managed: { ...onDisk, cp_base_url: undefined } } });
    expect(app.output()).toContain("cannot report to the control plane");
    await waitConfigPropagation(async () => (await chat(BUDGETED)).status === 503, 15_000);
    expect(((await chat(BUDGETED)).body as { error: { code: string } }).error.code).toBe("budget_unverified");
    expect((await chat(PLAIN)).status).toBe(200);

    app.signal("SIGHUP");
    await waitConfigPropagation(async () => app!.output().includes("SIGHUP ignored"));
    expect((await chat(PLAIN)).status).toBe(200);
    expect(app.exitCode()).toBeNull();
  }, 60_000);
});
