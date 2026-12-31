import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, rename, rm, symlink, writeFile } from "node:fs/promises";
import { createServer, type IncomingMessage, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  fileId,
  keyHash,
  outputUpTo,
  scrapeMetrics,
  SeedClient,
  spawnApp,
  startA2aUpstream,
  startEtcdRelay,
  startMcpUpstream,
  startMockControlPlane,
  startOpenAiUpstream,
  sumMetric,
  VaultClient,
  waitConfigPropagation,
  waitForLogLine,
  type A2aUpstream,
  type EtcdRelay,
  type McpUpstream,
  type MockControlPlane,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: credential fields that hold `$secret://<store>/<name>#<key>`, read from
// a real HashiCorp Vault and from files. What is asserted is what the services
// behind the gateway receive, and that they receive nothing while a credential
// is missing.

const CALLER = "sk-secret-stores-e2e";
/** The shortest `refresh_interval_seconds` there is, its jitter and a margin. */
const REFRESHED_MS = 60_000;

const json = (body: unknown, headers: Record<string, string> = {}): RequestInit => ({
  method: "POST",
  headers: {
    authorization: `Bearer ${CALLER}`,
    "content-type": "application/json",
    accept: "application/json, text/event-stream",
    ...headers,
  },
  body: JSON.stringify(body),
});

const chat = (app: SpawnedApp, model: string, messages: unknown[] = [{ role: "user", content: "hello" }]) =>
  fetch(`${app.proxyUrl}/v1/chat/completions`, json({ model, messages }));

/** A conversation with something in it to compress. */
const TOOL_TURN = [
  { role: "user", content: "check the log" },
  {
    role: "assistant",
    content: null,
    tool_calls: [{ id: "c1", type: "function", function: { name: "read_log", arguments: "{}" } }],
  },
  { role: "tool", tool_call_id: "c1", content: "an unusual record\n".repeat(200) },
  { role: "assistant", content: "it has one" },
  { role: "user", content: "which one?" },
];

async function errorText(res: Response): Promise<string> {
  const text = await res.text();
  expect(res.ok, text).toBe(false);
  expect(text).not.toContain("$secret");
  return text;
}

const ready = async (app: SpawnedApp) => {
  const res = await fetch(`${app.metricsUrl}/status/ready`);
  return { status: res.status, text: await res.text() };
};

/** Wait for a condition on the metrics, which say when a read has happened. */
const waitMetric = (app: SpawnedApp, name: string, labels: Record<string, string>, pred: (n: number) => boolean) =>
  waitConfigPropagation(async () => pred(sumMetric(await scrapeMetrics(app.metricsUrl), name, labels)), REFRESHED_MS);

const vault = new VaultClient();
const etcd = new EtcdClient();
let reachable = false;
beforeAll(async () => {
  reachable = (await etcd.ping()) && (await vault.ping());
});

const store = (name: string, address = vault.address, auth: unknown = { type: "token", token: vault.token }) => ({
  name,
  type: "vault",
  refresh_interval_seconds: 30,
  vault: { address, auth },
});

describe("credentials read from Vault", () => {
  const base = `e2e-${randomUUID()}`;
  const v1 = {
    api_key: `sk-one-${randomUUID()}`,
    tenant: `tenant-one-${randomUUID()}`,
    moderation: `mod-one-${randomUUID()}`,
    agent: `agent-${randomUUID()}`,
  };
  const v2 = { ...v1, api_key: `sk-two-${randomUUID()}`, tenant: `tenant-two-${randomUUID()}`, moderation: `mod-two-${randomUUID()}` };
  const ref = (key: string, name = "main") => `$secret://main/${base}/${name}#${key}`;

  let app: SpawnedApp;
  let seed: SeedClient;
  let upstream: OpenAiUpstream;
  let moderation: OpenAiUpstream;
  let collector: OpenAiUpstream;
  let mcp: McpUpstream;
  let a2a: A2aUpstream;
  let secretDir: string;

  beforeAll(async () => {
    if (!reachable) return;
    await vault.write(`${base}/main`, v1);
    // The same value under KV version 1, read with an AppRole login whose
    // SecretID is itself a file.
    await vault.call("POST", `sys/mounts/${base}-kv1`, { type: "kv", options: { version: "1" } });
    await vault.call("POST", `${base}-kv1/team/openai`, { api_key: "sk-kv1" });
    await vault.call("POST", `sys/auth/${base}-approle`, { type: "approle" });
    await vault.call("PUT", `sys/policies/acl/${base}`, {
      policy: `path "${base}-kv1/team/*" { capabilities = ["read"] }`,
    });
    await vault.call("POST", `auth/${base}-approle/role/gateway`, { token_policies: base, token_ttl: "1h" });
    const roleId = (await vault.call("GET", `auth/${base}-approle/role/gateway/role-id`)).data.role_id;
    const secretId = (await vault.call("POST", `auth/${base}-approle/role/gateway/secret-id`)).data.secret_id;
    secretDir = await mkdtemp(join(tmpdir(), "aisix-e2e-secrets-"));
    await writeFile(join(secretDir, "secret-id"), `${secretId}\n`);

    upstream = await startOpenAiUpstream();
    moderation = await startOpenAiUpstream({
      nonStreamBody: { id: "m", model: "omni", results: [{ flagged: false, categories: {}, category_scores: {} }] },
    });
    collector = await startOpenAiUpstream();
    mcp = await startMcpUpstream("secrets");
    a2a = await startA2aUpstream();
    app = await spawnApp({ extra: { secrets: { file_dir: secretDir } }, logLevel: "info" });
    seed = new SeedClient(etcd, app.etcdPrefix);

    await seed.update("secret_stores", randomUUID(), store("main"));
    await seed.update("secret_stores", randomUUID(), {
      name: "legacy",
      type: "vault",
      vault: {
        address: vault.address,
        mount: `${base}-kv1`,
        kv_version: 1,
        path_prefix: "team",
        auth: { type: "approle", role_id: roleId, secret_id: "$secret://file/secret-id", mount: `${base}-approle` },
      },
    });

    const model = async (name: string, key: Record<string, unknown>, extra: Record<string, unknown> = {}) => {
      const pk = await seed.createProviderKey({ display_name: name, api_base: `${upstream.baseUrl}/v1`, ...key });
      const row = await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
        ...extra,
      });
      return { id: row.id, key: pk.id };
    };
    await model("main", {
      api_key: ref("api_key"),
      request: {
        default_headers: { "x-tenant": ref("tenant") },
        default_body_fields: { metadata: { tenant: ref("tenant") } },
      },
    });
    await model("kv1", { api_key: "$secret://legacy/openai#api_key" });
    const absent = await model("absent", { api_key: ref("k", "absent") });
    await model("wrong-key", { api_key: ref("api-key") });
    await model("embedded", { api_key: `Bearer ${ref("api_key")}` });
    await model("spare", { api_key: "sk-spare" });
    await seed.createModel({
      display_name: "falls-back",
      routing: { strategy: "failover", targets: [{ model: "absent" }, { model: "spare" }] },
    });
    await seed.createPassthroughRoute({
      name: "absent-route",
      path_prefix: "/absent",
      target_url: upstream.baseUrl,
      provider_key_id: absent.key,
    });

    for (const [name, secret, extra] of [
      ["moderated", ref("moderation"), {}],
      ["unmoderated", ref("k", "absent"), {}],
      ["bypassed", ref("k", "absent"), { fail_open: true }],
      ["monitored", ref("k", "absent"), { enforcement_mode: "monitor" }],
    ] as const) {
      const { id } = await model(name, { api_key: "sk-spare" });
      const guardrail = await seed.createGuardrail(
        {
          name,
          enabled: true,
          hook_point: "input",
          kind: "openai_moderation",
          endpoint: moderation.baseUrl,
          api_key: secret,
          ...extra,
        },
        { attach: false },
      );
      await seed.attachGuardrailToModel(guardrail.id, id);
    }

    for (const [name, fail_open] of [["uncompressed", false], ["compression-optional", true]] as const) {
      const { id } = await model(name, { api_key: "sk-spare" });
      const guardrail = await seed.createGuardrail(
        { name, enabled: true, hook_point: "input", kind: "headroom", api_base: moderation.baseUrl, api_key: ref("k", "absent"), fail_open },
        { attach: false },
      );
      await seed.attachGuardrailToModel(guardrail.id, id);
    }

    for (const [name, secret] of [["good", ref("agent")], ["bad", ref("k", "absent")]]) {
      await seed.update("mcp_servers", randomUUID(), {
        name,
        url: mcp.url,
        auth_type: "bearer",
        secret,
        enabled: true,
      });
      await seed.update("a2a_agents", randomUUID(), {
        name,
        url: a2a.url,
        auth_type: "bearer",
        secret,
        enabled: true,
      });
      await seed.createObservabilityExporter({
        name: `traces-${name}`,
        enabled: true,
        kind: "otlp_http",
        endpoint: `${collector.baseUrl}/${name}`,
        headers: { "x-collector": secret },
      });
    }

    await seed.createApiKey({
      key_hash: keyHash(CALLER),
      allowed_models: [
        "main", "kv1", "absent", "wrong-key", "embedded", "spare", "falls-back",
        "moderated", "unmoderated", "bypassed", "monitored", "uncompressed", "compression-optional",
      ],
      mcp_access: { allow: ["*"] },
      allowed_agents: ["*"],
      allowed_routes: ["*"],
    });
    await waitConfigPropagation(
      async () => (await fetch(`${app.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } })).status === 200,
    );
    // Every read there is to make has been made once.
    for (const [name, result] of [["main", "ok"], ["main", "not_found"], ["legacy", "ok"]]) {
      await waitMetric(app, "aisix_secret_fetches_total", { store: name, result }, (n) => n > 0);
    }
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await Promise.all([upstream, moderation, collector, mcp, a2a].map((s) => s?.close()));
    if (secretDir) await rm(secretDir, { recursive: true });
  });

  const rpc = async (path: string, method: string, params: unknown) => {
    const res = await fetch(`${app.proxyUrl}${path}`, json({ jsonrpc: "2.0", id: "1", method, params }));
    return { status: res.status, text: await res.text() };
  };
  const callTool = (server: string) => rpc("/mcp", "tools/call", { name: `${server}__echo`, arguments: { text: "hi" } });
  const callAgent = (agent: string) =>
    rpc(`/a2a/${agent}`, "message/send", {
      message: { role: "user", parts: [{ kind: "text", text: "hi" }], messageId: "m" },
    });

  test("a provider key's credential, headers and body fields reach the upstream as values", async (ctx) => {
    if (!reachable) return ctx.skip();
    const res = await chat(app, "main");
    expect(res.status, await res.text()).toBe(200);
    const sent = upstream.receivedRequests.find((r) => r.headers.authorization === `Bearer ${v1.api_key}`)!;
    expect(sent.headers["x-tenant"]).toBe(v1.tenant);
    expect((JSON.parse(sent.body) as { metadata: unknown }).metadata).toEqual({ tenant: v1.tenant });
  });

  test("KV version 1 is read with an AppRole login whose SecretID is a file", async (ctx) => {
    if (!reachable) return ctx.skip();
    const res = await chat(app, "kv1");
    expect(res.status, await res.text()).toBe(200);
    expect(upstream.receivedRequests.some((r) => r.headers.authorization === "Bearer sk-kv1")).toBe(true);
  });

  test("guardrails, MCP servers, A2A agents and exporters use the value too", async (ctx) => {
    if (!reachable) return ctx.skip();
    const res = await chat(app, "moderated");
    expect(res.status, await res.text()).toBe(200);
    expect(moderation.receivedRequests.map((r) => r.headers.authorization)).toContain(`Bearer ${v1.moderation}`);

    const tool = await callTool("good");
    expect(tool.text).toContain("hi");
    expect(mcp.receivedHeaders.map((h) => h.authorization)).toContain(`Bearer ${v1.agent}`);

    const agent = await callAgent("good");
    expect(agent.status, agent.text).toBe(200);
    expect(a2a.requests.map((r) => r.authorization)).toContain(`Bearer ${v1.agent}`);

    await waitConfigPropagation(async () =>
      collector.receivedRequests.some((r) => r.path.startsWith("/good") && r.headers["x-collector"] === v1.agent),
    );
  });

  test("a call without its credential fails naming the store, before anything is sent", async (ctx) => {
    if (!reachable) return ctx.skip();
    for (const [model, reason] of [["absent", "not_found"], ["wrong-key", "key_missing"]]) {
      const text = await errorText(await chat(app, model));
      expect(text).toContain("secret store");
      expect(text).toContain("main");
      expect(text).toContain(reason);
    }
    expect(await errorText(await chat(app, "embedded"))).toContain("not a valid secret reference");

    const headers = { authorization: `Bearer ${CALLER}` };
    for (const [path, init] of [
      ["/v1/embeddings", json({ model: "absent", input: "hi" })],
      ["/v1/messages", json({ model: "absent", max_tokens: 5, messages: [{ role: "user", content: "hi" }] })],
      ["/v1/messages/count_tokens", json({ model: "absent", messages: [{ role: "user", content: "hi" }] })],
      ["/v1/responses", json({ model: "absent", input: "hi" })],
      ["/v1/completions", json({ model: "absent", prompt: "hi" })],
      ["/v1/rerank", json({ model: "absent", query: "q", documents: ["d"] })],
      ["/v1/images/generations", json({ model: "absent", prompt: "p" })],
      ["/v1/audio/speech", json({ model: "absent", input: "hi", voice: "alloy" })],
      ["/absent/v1/anything", { headers }],
    ] as const) {
      const text = await errorText(await fetch(`${app.proxyUrl}${path}`, init));
      expect(text, path).toContain("secret store");
    }

    expect((await callTool("bad")).text).toContain("secret store");
    const agent = await callAgent("bad");
    expect(agent.status, agent.text).toBe(502);
    expect(agent.text).toContain("secret store");

    const sent = [
      ...[upstream, moderation, collector].flatMap((s) => s.receivedRequests.map((r) => JSON.stringify([r.headers, r.body]))),
      ...mcp.receivedHeaders.map((h) => JSON.stringify(h)),
      ...a2a.requests.map((r) => JSON.stringify([r.headers, r.body])),
    ].join("\n");
    expect(sent).not.toContain("$secret");
    expect(collector.receivedRequests.filter((r) => r.path.startsWith("/bad"))).toEqual([]);
  });

  test("a routing group moves past the target without a credential", async (ctx) => {
    if (!reachable) return ctx.skip();
    const res = await chat(app, "falls-back");
    expect(res.status, await res.text()).toBe(200);
    expect(upstream.receivedRequests.some((r) => r.headers.authorization === "Bearer sk-spare")).toBe(true);
  });

  test("a guardrail without its credential follows its failure policy", async (ctx) => {
    if (!reachable) return ctx.skip();
    const refused = await chat(app, "unmoderated");
    expect(await errorText(refused)).toContain("guardrail_unavailable");
    const before = moderation.receivedRequests.length;
    await errorText(await chat(app, "uncompressed", TOOL_TURN));
    for (const model of ["bypassed", "monitored", "compression-optional"]) {
      const res = await chat(app, model, TOOL_TURN);
      expect(res.status, await res.text()).toBe(200);
    }
    expect(moderation.receivedRequests.length).toBe(before);
    const samples = await scrapeMetrics(app.metricsUrl);
    expect(sumMetric(samples, "aisix_guardrail_bypasses_total", { reason: "secret_unresolved" })).toBeGreaterThan(0);
  });

  test("the metrics count reads and failing references by store", async (ctx) => {
    if (!reachable) return ctx.skip();
    const samples = await scrapeMetrics(app.metricsUrl);
    expect(sumMetric(samples, "aisix_secret_fetches_total", { store: "main", result: "ok" })).toBeGreaterThan(0);
    // absent, wrong-key, five guardrails, one MCP server, one agent, one exporter.
    expect(sumMetric(samples, "aisix_secret_references_failing", { store: "main" })).toBe(10);
    expect(sumMetric(samples, "aisix_secret_references_failing", { store: "legacy" })).toBe(0);
    expect(sumMetric(samples, "aisix_secret_references_failing", { store: "unknown" })).toBe(1);
  });

  test("a guardrail that does not build once its credential is there is reported, not refused for it", async (ctx) => {
    if (!reachable) return ctx.skip();
    const id = randomUUID();
    // Only an attached guardrail is built.
    const attachment = await seed.attachGuardrailToModel(id, randomUUID());
    await seed.update("guardrails", id, {
      name: "misbuilt",
      enabled: true,
      hook_point: "input",
      kind: "openai_moderation",
      endpoint: moderation.baseUrl,
      api_key: ref("moderation"),
      category_thresholds: { hate: 2 },
    });
    // Nothing is written after it: the read alone must bring the report.
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app.metricsUrl}/status/config`);
      return (await res.text()).includes(id);
    });
    await seed.delete("guardrails", id);
    await seed.delete("guardrail_attachments", attachment.id);
  });

  test("a new version reaches requests and guardrail clients with no configuration change, and never half of it", async (ctx) => {
    if (!reachable) return ctx.skip();
    const from = upstream.receivedRequests.length;
    const first = await chat(app, "main");
    expect(first.status, await first.text()).toBe(200);
    await vault.write(`${base}/main`, v2);
    await waitConfigPropagation(async () => {
      for (const model of ["main", "moderated"]) {
        const res = await chat(app, model);
        expect(res.status, await res.text()).toBe(200);
      }
      return (
        upstream.receivedRequests.some((r) => r.headers.authorization === `Bearer ${v2.api_key}`) &&
        moderation.receivedRequests.some((r) => r.headers.authorization === `Bearer ${v2.moderation}`)
      );
    }, REFRESHED_MS);
    const pairs = new Set(
      upstream.receivedRequests
        .slice(from)
        .filter((r) => r.headers["x-tenant"])
        .map((r) => `${r.headers.authorization} ${r.headers["x-tenant"]}`),
    );
    expect(pairs).toEqual(new Set([`Bearer ${v1.api_key} ${v1.tenant}`, `Bearer ${v2.api_key} ${v2.tenant}`]));

    // Nothing the gateway wrote quotes a value, of either version.
    const output = await outputUpTo(app, await chat(app, "main"));
    expect(output).toContain("key_missing");
    for (const value of [...Object.values(v1), ...Object.values(v2), vault.token]) {
      expect(output).not.toContain(value);
    }
  }, REFRESHED_MS + 20_000);
});

describe("a store that is down", () => {
  let relay: EtcdRelay;
  let upstream: OpenAiUpstream;
  let dir: string;
  const apps: SpawnedApp[] = [];

  afterAll(async () => {
    for (const app of apps) await app.exit();
    await relay?.stop();
    await upstream?.close();
    if (dir) await rm(dir, { recursive: true });
  });

  test("holds a starting gateway back until it answers, and does not disturb one that has the value", async (ctx) => {
    if (!reachable) return ctx.skip();
    const name = `e2e-${randomUUID()}`;
    const value = `sk-${randomUUID()}`;
    await vault.write(name, { api_key: value });
    relay = await startEtcdRelay(vault.address);
    upstream = await startOpenAiUpstream();
    dir = await mkdtemp(join(tmpdir(), "aisix-e2e-snapshot-"));
    const snapshotCachePath = join(dir, "snapshot.json");
    const etcdPrefix = `/aisix-e2e-${randomUUID()}`;
    const seed = new SeedClient(etcd, etcdPrefix);
    await seed.update("secret_stores", randomUUID(), store("main", relay.endpoint));
    const key = await seed.createProviderKey({
      display_name: "k",
      api_base: `${upstream.baseUrl}/v1`,
      api_key: `$secret://main/${name}#api_key`,
    });
    await seed.createModel({ display_name: "m", provider: "openai", model_name: "gpt", provider_key_id: key.id });
    await seed.createApiKey({ key_hash: keyHash(CALLER), allowed_models: ["m"] });

    const app = await spawnApp({ etcdPrefix, snapshotCachePath, awaitProxyListener: false, logLevel: "info" });
    apps.push(app);
    await waitMetric(app, "aisix_secret_fetches_total", { store: "main", result: "unreachable" }, (n) => n > 0);
    expect(await ready(app)).toEqual({ status: 503, text: "waiting for a referenced secret store" });
    await expect(fetch(`${app.proxyUrl}/livez`)).rejects.toThrow();
    const waiting = await waitForLogLine(app, (l) => l.includes("waiting for secret stores"), "the wait for the store");
    expect(waiting).toMatch(/references\W+1\b/);
    expect(waiting).toMatch(/stores\W+main\b/);
    expect(waiting).toMatch(/at_most_seconds\W+60\b/);
    const binding = (l: string) => /(?<!before )binding the proxy listener/.test(l);
    expect(app.output().split("\n").filter(binding)).toEqual([]);

    await relay.release();
    await waitForLogLine(app, binding, "the proxy listener being bound");
    await waitConfigPropagation(async () => (await ready(app)).status === 200);
    await waitConfigPropagation(async () => (await chat(app, "m")).status === 200);
    expect(upstream.receivedRequests.at(-1)!.headers.authorization).toBe(`Bearer ${value}`);

    // Once read, the value outlives the store.
    await relay.refuse();
    await waitMetric(app, "aisix_secret_references_failing", { store: "main" }, (n) => n === 1);
    const res = await chat(app, "m");
    expect(res.status, await res.text()).toBe(200);
    expect((await ready(app)).status).toBe(200);

    const cached = (JSON.parse(await readFile(snapshotCachePath, "utf8")) as { entries: { value_b64: string }[] }).entries
      .map((e) => Buffer.from(e.value_b64, "base64").toString("utf8"))
      .join("\n");
    expect(cached).toContain("$secret://main/");
    expect(cached).not.toContain(value);

    // The wait is bounded: past it the gateway serves what it can.
    const late = await spawnApp({ etcdPrefix, extra: { secrets: { startup_wait_seconds: 1 } } });
    apps.push(late);
    expect(await errorText(await chat(late, "m"))).toContain("unreachable");
    expect((await ready(late)).status).toBe(200);
  }, REFRESHED_MS + 60_000);

  test("keeps the events of an exporter until its credential is there", async (ctx) => {
    if (!reachable) return ctx.skip();
    const name = `e2e-${randomUUID()}`;
    await vault.write(name, { key: "collector-key" });
    const outage = await startEtcdRelay(vault.address);
    const collector = await startOpenAiUpstream();
    upstream ??= await startOpenAiUpstream();
    try {
      const app = await spawnApp({ extra: { secrets: { startup_wait_seconds: 1 } } });
      apps.push(app);
      const seed = new SeedClient(etcd, app.etcdPrefix);
      await seed.update("secret_stores", randomUUID(), store("main", outage.endpoint));
      await seed.createObservabilityExporter({
        name: "traces",
        enabled: true,
        kind: "otlp_http",
        endpoint: collector.baseUrl,
        headers: { "x-collector": `$secret://main/${name}#key` },
      });
      const key = await seed.createProviderKey({ display_name: "k", api_base: `${upstream.baseUrl}/v1`, api_key: "sk" });
      await seed.createModel({ display_name: "m", provider: "openai", model_name: "gpt", provider_key_id: key.id });
      await seed.createApiKey({ key_hash: keyHash(CALLER), allowed_models: ["m"] });
      const models = () => fetch(`${app.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await waitConfigPropagation(async () => (await models()).status === 200);

      const requests: string[] = [];
      for (let i = 0; i < 4; i++) {
        const res = await chat(app, "m");
        expect(res.status, await res.text()).toBe(200);
        requests.push(res.headers.get("x-aisix-request-id")!);
        // Past the flush interval, so that each would be a batch of its own.
        await new Promise((done) => setTimeout(done, 1_200));
      }
      expect(requests.every(Boolean)).toBe(true);
      expect(collector.receivedRequests).toEqual([]);

      // No request follows: the credential alone sends them.
      await outage.release();
      const received = () => collector.receivedRequests.map((r) => r.body).join("\n");
      await waitConfigPropagation(async () => requests.every((id) => received().includes(id)), REFRESHED_MS);
      expect(new Set(collector.receivedRequests.map((r) => r.headers["x-collector"]))).toEqual(new Set(["collector-key"]));
      await waitForLogLine(app, (l) => l.includes("the sink has no credential yet"), "the warning");
      const output = app.output().split("\n");
      expect(output.filter((l) => l.includes("the sink has no credential yet"))).toHaveLength(1);
      expect(output.filter((l) => l.includes("dropped"))).toEqual([]);
    } finally {
      await outage.stop();
      await collector.close();
    }
  }, REFRESHED_MS + 60_000);
});

describe("an AppRole login that Vault refuses", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let dir: string | undefined;

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    if (dir) await rm(dir, { recursive: true });
  });

  test("is not repeated until the store or the file with its SecretID changes, and a locked role is retried", async (ctx) => {
    if (!reachable) return ctx.skip();
    const base = `e2e-${randomUUID()}`;
    const value = `sk-${randomUUID()}`;
    await vault.write(base, { k: value });
    await vault.call("PUT", `sys/policies/acl/${base}`, { policy: `path "secret/data/${base}" { capabilities = ["read"] }` });
    const { accessor } = await (async () => {
      await vault.call("POST", `sys/auth/${base}`, { type: "approle" });
      return (await vault.call("GET", `sys/auth/${base}`)).data as { accessor: string };
    })();
    await vault.call("POST", `auth/${base}/role/gateway`, { token_policies: base, token_ttl: "1h" });
    // Shorter than the defaults, so that a lock ends within the test.
    const LOCKED_MS = 20_000;
    await vault.call("POST", `sys/auth/${base}/tune`, {
      user_lockout_config: {
        lockout_threshold: "3",
        lockout_duration: `${LOCKED_MS / 1000}s`,
        lockout_counter_reset_duration: "15m",
      },
    });
    const role_id = (await vault.call("GET", `auth/${base}/role/gateway/role-id`)).data.role_id as string;
    const secretId = async () => (await vault.call("POST", `auth/${base}/role/gateway/secret-id`)).data.secret_id as string;
    const locked = async () => {
      const { by_namespace } = (await vault.call("GET", "sys/locked-users")).data as {
        by_namespace: { mount_accessors: { mount_accessor: string }[] | null }[] | null;
      };
      return (by_namespace ?? []).some((n) => (n.mount_accessors ?? []).some((m) => m.mount_accessor === accessor));
    };
    const refusedLogin = () =>
      fetch(`${vault.address}/v1/auth/${base}/login`, { method: "POST", body: JSON.stringify({ role_id, secret_id: "wrong" }) });

    dir = await mkdtemp(join(tmpdir(), "aisix-e2e-approle-"));
    await writeFile(join(dir, "secret-id"), "destroyed");
    upstream = await startOpenAiUpstream();
    app = await spawnApp({ extra: { secrets: { file_dir: dir } }, logLevel: "info" });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    // Refreshed so rarely that every further read of a store has a cause here.
    const approle = (name: string, secret_id: string, extra: Record<string, unknown> = {}) => ({
      ...store(name, vault.address, { type: "approle", role_id, secret_id, mount: base }),
      refresh_interval_seconds: 3600,
      ...extra,
    });
    const one = randomUUID();
    await seed.update("secret_stores", one, approle("one", "$secret://file/secret-id"));
    await seed.update("secret_stores", randomUUID(), approle("two", "$secret://file/secret-id"));
    for (const name of ["one", "two", "good"]) {
      const key = await seed.createProviderKey({
        display_name: name,
        api_base: `${upstream.baseUrl}/v1`,
        api_key: `$secret://${name}/${base}#k`,
      });
      await seed.createModel({ display_name: name, provider: "openai", model_name: "gpt", provider_key_id: key.id });
    }
    await seed.createApiKey({ key_hash: keyHash(CALLER), allowed_models: ["one", "two", "good"] });

    for (const name of ["one", "two"]) {
      await waitForLogLine(app, (l) => l.includes("secret_id is wrong") && l.includes(name), `the refused login of ${name}`);
    }
    // On the schedule of other failures each store would have tried again
    // three times by now.
    await new Promise((done) => setTimeout(done, 9_000));
    expect(await locked()).toBe(false);

    // Any edit of the store tries once more, which makes two refusals; the
    // third, made here, locks the role.
    await seed.update("secret_stores", one, approle("one", "$secret://file/secret-id", { refresh_interval_seconds: 3000 }));
    await waitMetric(app, "aisix_secret_fetches_total", { store: "one", result: "auth_failed" }, (n) => n === 2);
    expect(await locked()).toBe(false);
    expect((await refusedLogin()).status).toBe(400);
    expect(await locked()).toBe(true);
    const since = Date.now();

    // Valid credentials are refused as well now, and work once the lock ends.
    await seed.update("secret_stores", randomUUID(), approle("good", await secretId()));
    await waitForLogLine(app, (l) => l.includes("role may be locked"), "the login refused by the lock");
    const works = async (model: string) => (await chat(app!, model)).status === 200;
    expect(await works("good")).toBe(false);
    await waitConfigPropagation(() => works("good"), REFRESHED_MS);
    const waited = Date.now() - since;
    expect(waited).toBeGreaterThan(LOCKED_MS - 2_000);
    expect(waited).toBeLessThan(LOCKED_MS + 40_000);
    expect(await works("one")).toBe(false);

    // The file is all that changes.
    await writeFile(join(dir, "secret-id"), await secretId());
    await waitConfigPropagation(async () => (await works("one")) && (await works("two")), 20_000);
    expect(upstream.receivedRequests.at(-1)!.headers.authorization).toBe(`Bearer ${value}`);
  }, 3 * REFRESHED_MS);
});

describe("a guardrail that is switched on with a credential that cannot be read", () => {
  let moderation: OpenAiUpstream | undefined;
  let upstream: OpenAiUpstream | undefined;
  const apps: SpawnedApp[] = [];

  afterAll(async () => {
    for (const app of apps) await app.exit();
    await moderation?.close();
    await upstream?.close();
  });

  test("refuses requests under fail_open: false, in the gateway that saw it off as in one started later", async (ctx) => {
    if (!(await etcd.ping())) return ctx.skip();
    upstream = await startOpenAiUpstream();
    moderation = await startOpenAiUpstream();
    const etcdPrefix = `/aisix-e2e-${randomUUID()}`;
    const seed = new SeedClient(etcd, etcdPrefix);
    const key = await seed.createProviderKey({ display_name: "k", api_base: `${upstream.baseUrl}/v1`, api_key: "sk" });
    const model = await seed.createModel({ display_name: "m", provider: "openai", model_name: "g", provider_key_id: key.id });
    await seed.createApiKey({ key_hash: keyHash(CALLER), allowed_models: ["m"] });
    const id = randomUUID();
    const guardrail = (enabled: boolean, api_key: string) =>
      seed.update("guardrails", id, {
        name: "moderated",
        enabled,
        hook_point: "input",
        kind: "openai_moderation",
        endpoint: moderation!.baseUrl,
        api_key,
        fail_open: false,
      });
    await guardrail(false, "sk-moderation");
    await seed.attachGuardrailToModel(id, model.id);

    const running = await spawnApp({ etcdPrefix });
    apps.push(running);
    await waitConfigPropagation(async () => (await chat(running, "m")).status === 200);

    // No gateway here has a `secrets.file_dir`.
    await guardrail(true, "$secret://file/moderation");
    await waitConfigPropagation(async () => (await chat(running, "m")).status !== 200);
    const started = await spawnApp({ etcdPrefix });
    apps.push(started);
    await waitConfigPropagation(async () => (await errorText(await chat(started, "m"))).includes("guardrail"));
    const answers = [];
    for (const app of apps) {
      const res = await chat(app, "m");
      answers.push({ status: res.status, text: await errorText(res) });
    }
    expect(answers[0].text).toContain("guardrail_unavailable");
    expect(answers[0]).toEqual(answers[1]);
    expect(moderation.receivedRequests).toEqual([]);
  }, 60_000);
});

describe("what the control plane is told about the stores", () => {
  let cp: MockControlPlane | undefined;
  let relay: EtcdRelay | undefined;
  let elsewhere: Server | undefined;
  const apps: SpawnedApp[] = [];

  afterAll(async () => {
    for (const app of apps) await app.exit();
    await relay?.stop();
    await cp?.close();
    elsewhere?.close();
  });

  interface Reported {
    name: string;
    id: string | null;
    state: string;
    last_success_unix_secs?: number;
    last_error_unix_secs?: number;
    last_error_class?: string;
    last_error?: string;
    failing_count: number;
    failing_references?: Array<{
      kind: string;
      resource_id: string;
      field: string;
      error_class: string;
      error: string;
      last_value_unix_secs?: number;
    }>;
  }
  interface Beat {
    instance_id: string;
    secret_stores?: Reported[];
  }

  test("each store's state, what fails and why, and that it works again", async (ctx) => {
    if (!reachable) return ctx.skip();
    const base = `e2e-${randomUUID()}`;
    const value = `sk-${randomUUID()}`;
    await vault.write(`${base}/there`, { k: value });
    relay = await startEtcdRelay(vault.address);
    await relay.release();
    let asked = 0;
    elsewhere = createServer((_, res) => {
      asked += 1;
      res.writeHead(200).end("{}");
    });
    await new Promise<void>((done) => elsewhere!.listen(0, "127.0.0.1", done));
    const elsewhereUrl = `http://127.0.0.1:${(elsewhere.address() as AddressInfo).port}`;

    cp = await startMockControlPlane();
    const prefix = `/aisix-e2e-${randomUUID()}`;
    const seed = new SeedClient(etcd, `${prefix}/${cp.envId}`);
    const ids = { main: randomUUID(), idle: randomUUID(), identity: randomUUID() };
    await seed.update("secret_stores", ids.main, store("main", relay.endpoint));
    await seed.update("secret_stores", ids.idle, store("idle"));
    await seed.update("secret_stores", ids.identity, {
      name: "identity",
      type: "azure",
      azure: { vault_url: elsewhereUrl, auth: { type: "default_chain" } },
    });
    const key = async (name: string, api_key: string) =>
      (await seed.createProviderKey({ display_name: name, api_key })).id;
    const there = await key("there", `$secret://main/${base}/there#k`);
    const later = await key("later", `$secret://main/${base}/later#k`);
    const identity = await key("identity", "$secret://identity/openai");
    const nowhere = await key("nowhere", "$secret://nowhere/openai#k");
    const malformed = await key("malformed", "Bearer $secret://main/openai#k");
    const file = await key("file", "$secret://file/openai");

    const start = async () => {
      const app = await spawnApp({
        etcdPrefix: prefix,
        awaitProxyListener: false,
        logLevel: "info",
        extraEnv: {
          AZURE_TENANT_ID: "tenant",
          AZURE_CLIENT_ID: "app",
          AZURE_CLIENT_SECRET: "s",
          AZURE_AUTHORITY_HOST: elsewhereUrl,
        },
        extra: { managed: { ...cp!.managed, heartbeat_interval_secs: 5 } },
      });
      apps.push(app);
      return app;
    };
    const latest = () => JSON.parse(cp!.heartbeatBodies.at(-1) ?? "{}") as Beat;
    const reported = (name: string) => latest().secret_stores?.find((s) => s.name === name);
    const until = (pred: () => boolean) => waitConfigPropagation(async () => pred(), REFRESHED_MS);
    const failing = (id: string, error_class: string) =>
      expect.objectContaining({ kind: "provider_keys", resource_id: id, field: "api_key", error_class });

    const first = await start();
    await until(() => reported("main")?.last_success_unix_secs !== undefined && reported("main")!.failing_count > 0);
    const main = reported("main")!;
    expect(main).toMatchObject({ id: ids.main, state: "error", last_error_class: "not_found", failing_count: 1 });
    expect(Math.abs(main.last_error_unix_secs! - Date.now() / 1000)).toBeLessThan(120);
    expect(main.last_error).toBeTruthy();
    expect(main.failing_references).toEqual([failing(later, "not_found")]);
    expect(main.failing_references![0]).not.toHaveProperty("last_value_unix_secs");
    expect(reported("idle")).toEqual({ name: "idle", id: ids.idle, state: "unused", failing_count: 0 });
    expect(reported("identity")).toMatchObject({
      id: ids.identity,
      state: "error",
      failing_references: [failing(identity, "not_configured")],
    });
    expect(reported("identity")!.failing_references![0].error).toContain("Azure Key Vault domain");
    expect(reported("nowhere")).toMatchObject({ id: null, state: "error", failing_references: [failing(nowhere, "not_configured")] });
    expect(reported("")).toMatchObject({ id: null, state: "error", failing_references: [failing(malformed, "invalid_reference")] });
    expect(reported("file")).toMatchObject({ id: null, state: "error", failing_references: [failing(file, "not_configured")] });

    // It works again: said by the state, with the last error still there.
    await vault.write(`${base}/later`, { k: value });
    await until(() => reported("main")?.state === "ok");
    expect(reported("main")).toMatchObject({ last_error_class: "not_found", failing_count: 0 });
    expect(reported("main")).not.toHaveProperty("failing_references");

    // Down: what was read stays in use.
    await relay.refuse();
    await until(() => reported("main")?.failing_count === 2);
    expect(reported("main")!.state).toBe("error");
    const kept = reported("main")!.failing_references!;
    expect(kept).toHaveLength(2);
    for (const id of [there, later]) expect(kept).toContainEqual(failing(id, "unreachable"));
    for (const reference of kept) expect(Date.now() / 1000 - reference.last_value_unix_secs!).toBeLessThan(120);

    // A restarted gateway is another instance and carries no old failure over.
    const before = latest().instance_id;
    // Not `exit()`, which takes the configuration along.
    first.signal("SIGKILL");
    await relay.release();
    await start();
    await until(() => latest().instance_id !== before && reported("main")?.last_success_unix_secs !== undefined);
    expect(reported("main")).toMatchObject({ state: "ok", failing_count: 0 });
    expect(reported("main")).not.toHaveProperty("last_error");

    expect(asked).toBe(0);
    expect(cp.heartbeatBodies.join("\n")).not.toContain(value);
    expect(cp.heartbeatBodies.join("\n")).not.toContain(vault.token);
  }, 3 * REFRESHED_MS + 60_000);
});

type Received = { path: string; headers: IncomingMessage["headers"]; body: string };

/** A server that answers with a status and a JSON or XML text, and keeps what it received. */
async function listen(servers: Server[], answer: (r: Received) => [number, string]) {
  const received: Received[] = [];
  const server = createServer((req, res) => {
    let body = "";
    req.on("data", (chunk: Buffer) => (body += chunk.toString()));
    req.on("end", () => {
      const request = { path: req.url ?? "", headers: req.headers, body };
      received.push(request);
      const [status, text] = answer(request);
      res.writeHead(status, text.startsWith("{") ? { "content-type": "application/json" } : {}).end(text);
    });
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  servers.push(server);
  return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, received };
}

describe("AWS Secrets Manager", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  const servers: Server[] = [];

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    for (const server of servers) await new Promise((done) => server.close(done));
  });

  test("is read as an assumed role, and a new value is followed", async () => {
    let version = "one";
    const denied = (code: string) => JSON.stringify({ __type: code, Message: "leaked detail" });
    const manager = await listen(servers, ({ headers, body }) => {
      const { SecretId } = JSON.parse(body) as { SecretId: string };
      if (!headers.authorization?.includes("Credential=ASSUMED/")) return [400, denied("UnrecognizedClientException")];
      if (SecretId !== "/ai//openai") return [400, denied("AccessDeniedException")];
      return [200, JSON.stringify({ SecretString: JSON.stringify({ key: `sk-aws-${version}` }) })];
    });
    const sts = await listen(servers, ({ body }) => {
      const form = new URLSearchParams(body);
      if (form.get("Action") !== "AssumeRole") return [403, ""];
      if (form.get("RoleArn") !== "arn:aws:iam::1:role/r" || form.get("ExternalId") !== "ext") return [403, ""];
      const expires = new Date(Date.now() + 3600_000).toISOString();
      return [
        200,
        `<AssumeRoleResponse><AssumeRoleResult><Credentials><AccessKeyId>ASSUMED</AccessKeyId>` +
          `<SecretAccessKey>s</SecretAccessKey><SessionToken>t</SessionToken><Expiration>${expires}</Expiration>` +
          `</Credentials></AssumeRoleResult></AssumeRoleResponse>`,
      ];
    });
    upstream = await startOpenAiUpstream();

    const models = {
      aws: "$secret://aws//ai//openai#key",
      denied: "$secret://aws/other",
    };
    app = await spawnApp({
      logLevel: "info",
      extraEnv: { AWS_ENDPOINT_URL_STS: sts.url },
      resourcesFile: JSON.stringify({
        _format_version: "2",
        secret_stores: [
          {
            id: fileId("aws"),
            name: "aws",
            type: "aws",
            refresh_interval_seconds: 30,
            aws: {
              region: "us-west-2",
              endpoint_url: manager.url,
              auth: {
                type: "static",
                access_key_id: "BASE",
                secret_access_key: "s",
                role_arn: "arn:aws:iam::1:role/r",
                external_id: "ext",
              },
            },
          },
        ],
        provider_keys: Object.entries(models).map(([name, api_key]) => ({
          id: fileId(`${name}-pk`),
          display_name: name,
          provider: "openai",
          api_base: `${upstream!.baseUrl}/v1`,
          api_key,
        })),
        models: Object.keys(models).map((name) => ({
          id: fileId(name),
          display_name: name,
          provider: "openai",
          model_name: "g",
          provider_key_id: fileId(`${name}-pk`),
        })),
        api_keys: [{ id: fileId("caller"), key_hash: keyHash(CALLER), allowed_models: ["*"] }],
      }),
    });

    const sent = async (model: string) => {
      const res = await chat(app!, model);
      expect(res.status, await res.text()).toBe(200);
      return upstream!.receivedRequests.at(-1)!.headers.authorization;
    };
    expect(await sent("aws")).toBe("Bearer sk-aws-one");
    expect(await errorText(await chat(app, "denied"))).toContain("permission_denied");
    // The endpoint of the store is not the login's.
    expect(manager.received.every((r) => r.headers["x-amz-target"] === "secretsmanager.GetSecretValue")).toBe(true);

    version = "two";
    await waitConfigPropagation(async () => (await sent("aws")) === "Bearer sk-aws-two", REFRESHED_MS);
    const output = await outputUpTo(app, await chat(app, "aws"));
    expect(output).toContain("no permission, or the secret does not exist");
    expect(output).not.toContain("leaked detail");
    expect(output).not.toContain("sk-aws-");
  }, REFRESHED_MS + 40_000);
});

describe("files, with resources.yaml", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream;
  let root: string;

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    if (root) await rm(root, { recursive: true });
  });

  test("a mounted secret is followed when it is replaced, and never out of its directory", async () => {
    upstream = await startOpenAiUpstream();
    root = await mkdtemp(join(tmpdir(), "aisix-e2e-files-"));
    const mount = join(root, "mount");
    // As kubelet lays a Secret volume out: files are links through `..data`.
    const publish = async (version: string, value: string) => {
      await mkdir(join(mount, version), { recursive: true });
      await writeFile(join(mount, version, "openai"), `${value}\n`);
      await symlink(version, join(mount, "..data_tmp"));
      await rename(join(mount, "..data_tmp"), join(mount, "..data"));
    };
    await publish("..one", "sk-file-one");
    await symlink("..data/openai", join(mount, "openai"));
    await writeFile(join(root, "outside"), "sk-outside");
    await symlink("../outside", join(mount, "escape"));

    const row = (id: string, name: string, ref: string) => ({
      provider_key: {
        id: fileId(`${id}-pk`),
        display_name: name,
        provider: "openai",
        api_base: `${upstream.baseUrl}/v1`,
        api_key: ref,
      },
      model: { id: fileId(id), display_name: name, provider: "openai", model_name: "g", provider_key_id: fileId(`${id}-pk`) },
    });
    const rows = [row("in", "inside", "$secret://file/openai"), row("out", "escaped", "$secret://file/escape")];
    // JSON is YAML, and `$secret` needs no escaping in it.
    const resources = {
      _format_version: "2",
      provider_keys: rows.map((r) => r.provider_key),
      models: rows.map((r) => r.model),
      api_keys: [{ id: fileId("caller"), key_hash: keyHash(CALLER), allowed_models: ["*"] }],
    };
    app = await spawnApp({
      admin: true,
      logLevel: "info",
      resourcesFile: JSON.stringify(resources),
      extra: { secrets: { file_dir: mount } },
    });

    const sent = async () => {
      const res = await chat(app!, "inside");
      expect(res.status, await res.text()).toBe(200);
      return upstream.receivedRequests.at(-1)!.headers.authorization;
    };
    expect(await sent()).toBe("Bearer sk-file-one");
    expect(await errorText(await chat(app, "escaped"))).toContain("secret store");

    // What the Admin API shows is the reference.
    const shown = await fetch(`${app.adminUrl}/admin/v1/provider_keys`, {
      headers: { authorization: `Bearer ${app.adminKey}` },
    });
    const listed = await shown.text();
    expect(shown.status, listed).toBe(200);
    expect(listed).toContain("$secret://file/openai");
    expect(listed).not.toContain("sk-file-one");

    await publish("..two", "sk-file-two");
    await waitConfigPropagation(async () => (await sent()) === "Bearer sk-file-two");

    // A reload that refers to a store the file does not define is refused.
    resources.provider_keys[0].api_key = "$secret://nowhere/openai#k";
    await writeFile(app.resourcesPath!, JSON.stringify(resources));
    app.signal("SIGHUP");
    await waitForLogLine(app, (l) => l.includes("nowhere"), "the refused reload");
    expect(await sent()).toBe("Bearer sk-file-two");
    const output = await outputUpTo(app, await chat(app, "escaped"));
    for (const value of ["sk-outside", "sk-file-one", "sk-file-two"]) expect(output).not.toContain(value);
  }, 60_000);
});

describe("a credential behind a byte order mark", () => {
  let app: SpawnedApp | undefined;
  let dir: string | undefined;
  const servers: Server[] = [];

  afterAll(async () => {
    await app?.exit();
    for (const server of servers) await new Promise((done) => server.close(done));
    if (dir) await rm(dir, { recursive: true });
  });

  test("is the credential, from a file and from the environment, and a JSON one is never sent as a key", async () => {
    const entra = await listen(servers, () => [200, JSON.stringify({ access_token: "entra-token", expires_in: 3600 })]);
    const upstream = await listen(servers, () => [
      200,
      JSON.stringify({
        id: "c",
        object: "chat.completion",
        created: 1,
        model: "g",
        choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    ]);
    // Each its own secret, so that each has to sign in.
    const application = (client_secret: string) =>
      JSON.stringify({ tenant_id: "tenant", client_id: "client", client_secret, authority_host: entra.url });
    dir = await mkdtemp(join(tmpdir(), "aisix-e2e-bom-"));
    for (const [name, text] of Object.entries({
      entra: application("canary-file"),
      "cut-off": application("canary-cut-off").slice(0, -1),
      plain: "sk-plain",
      members: JSON.stringify({ key: "\ufeff\u00a0sk-member\u200b" }),
    })) {
      await writeFile(join(dir, name), `\ufeff${text}\n`);
    }

    const azure = { provider: "azure", adapter: "azure-openai", api_base: upstream.url };
    const openai = { provider: "openai", api_base: `${upstream.url}/v1` };
    const keys = {
      "entra-file": { ...azure, api_key: "$secret://file/entra" },
      "entra-env": { ...azure, api_key: "${ENTRA}" },
      "entra-cut-off": { ...azure, api_key: "$secret://file/cut-off" },
      "plain-file": { ...openai, api_key: "$secret://file/plain" },
      "plain-env": { ...openai, api_key: "${PLAIN}" },
      member: { ...openai, api_key: "$secret://file/members#key" },
    };
    const injected = ["entra-file", "entra-env", "entra-cut-off"] as const;
    app = await spawnApp({
      logLevel: "info",
      extra: { secrets: { file_dir: dir } },
      extraEnv: { ENTRA: `\ufeff${application("canary-env")}`, PLAIN: "\u200bsk-env\ufeff" },
      resourcesFile: JSON.stringify({
        _format_version: "2",
        provider_keys: Object.entries(keys).map(([name, key]) => ({ id: fileId(`${name}-pk`), display_name: name, ...key })),
        models: Object.entries(keys).map(([name, { provider }]) => ({
          id: fileId(name),
          display_name: name,
          provider,
          model_name: "g",
          provider_key_id: fileId(`${name}-pk`),
        })),
        passthrough_routes: injected.map((name) => ({
          id: fileId(`${name}-route`),
          name,
          path_prefix: `/${name}`,
          target_url: upstream.url,
          provider_key_id: fileId(`${name}-pk`),
        })),
        api_keys: [
          { id: fileId("caller"), key_hash: keyHash(CALLER), allowed_models: ["*"], allowed_routes: ["*"] },
        ],
      }),
    });

    for (const [model, value] of [
      ["entra-file", "entra-token"],
      ["entra-env", "entra-token"],
      ["plain-file", "sk-plain"],
      ["plain-env", "sk-env"],
      ["member", "sk-member"],
    ]) {
      const res = await chat(app, model);
      expect(res.status, `${model}: ${await res.text()}`).toBe(200);
      expect(upstream.received.at(-1)!.headers.authorization, model).toBe(`Bearer ${value}`);
    }
    expect(entra.received.map((r) => new URLSearchParams(r.body).get("client_secret"))).toEqual(["canary-file", "canary-env"]);

    const served = upstream.received.length;
    const refused = await chat(app, "entra-cut-off");
    expect(refused.status).toBe(401);
    expect(await errorText(refused)).not.toContain("canary");
    for (const name of injected) {
      const res = await fetch(`${app.proxyUrl}/${name}/files`, { headers: { authorization: `Bearer ${CALLER}` } });
      expect(res.status, name).toBe(400);
      expect(await errorText(res), name).toContain("structured credential");
    }
    expect(upstream.received).toHaveLength(served);
    expect(JSON.stringify(upstream.received)).not.toContain("canary");
    expect(await outputUpTo(app, await chat(app, "entra-cut-off"))).not.toContain("canary");
  }, 60_000);
});
