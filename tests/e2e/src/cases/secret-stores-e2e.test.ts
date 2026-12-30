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
  scrapeMetrics,
  SeedClient,
  spawnApp,
  startA2aUpstream,
  startEtcdRelay,
  startMcpUpstream,
  startOpenAiUpstream,
  sumMetric,
  VaultClient,
  waitConfigPropagation,
  waitForLogLine,
  type A2aUpstream,
  type EtcdRelay,
  type McpUpstream,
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
        .filter((r) => r.headers["x-tenant"])
        .map((r) => `${r.headers.authorization} ${r.headers["x-tenant"]}`),
    );
    expect(pairs).toEqual(new Set([`Bearer ${v1.api_key} ${v1.tenant}`, `Bearer ${v2.api_key} ${v2.tenant}`]));

    // Nothing the gateway wrote quotes a value, of either version.
    await waitForLogLine(app, (l) => l.includes("key_missing"), "the failing reference");
    for (const value of [...Object.values(v1), ...Object.values(v2), vault.token]) {
      expect(app.output()).not.toContain(value);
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

    const app = await spawnApp({ etcdPrefix, snapshotCachePath, awaitProxyListener: false });
    apps.push(app);
    await waitMetric(app, "aisix_secret_fetches_total", { store: "main", result: "unreachable" }, (n) => n > 0);
    expect(await ready(app)).toEqual({ status: 503, text: "waiting for a referenced secret store" });
    await expect(fetch(`${app.proxyUrl}/livez`)).rejects.toThrow();

    await relay.release();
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
});

describe("AWS Secrets Manager and Azure Key Vault", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  const servers: Server[] = [];
  let dir: string | undefined;

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    for (const server of servers) await new Promise((done) => server.close(done));
    if (dir) await rm(dir, { recursive: true });
  });

  type Received = { path: string; headers: IncomingMessage["headers"]; body: string };
  const listen = async (answer: (r: Received) => [number, string]) => {
    const received: Received[] = [];
    const server = createServer((req, res) => {
      let body = "";
      req.on("data", (chunk: Buffer) => (body += chunk.toString()));
      req.on("end", () => {
        const request = { path: req.url!, headers: req.headers, body };
        received.push(request);
        const [status, text] = answer(request);
        res.writeHead(status).end(text);
      });
    });
    await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
    servers.push(server);
    return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, received };
  };

  test("are read as an assumed role and as the pod's workload identity, and a new value is followed", async () => {
    let version = "one";
    const denied = (code: string) => JSON.stringify({ __type: code, Message: "leaked detail" });
    const manager = await listen(({ headers, body }) => {
      const { SecretId } = JSON.parse(body) as { SecretId: string };
      if (!headers.authorization?.includes("Credential=ASSUMED/")) return [400, denied("UnrecognizedClientException")];
      if (SecretId !== "/ai//openai") return [400, denied("AccessDeniedException")];
      return [200, JSON.stringify({ SecretString: JSON.stringify({ key: `sk-aws-${version}` }) })];
    });
    const sts = await listen(({ body }) => {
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
    const entra = await listen(({ path, body }) => {
      const form = new URLSearchParams(body);
      const asked = path === "/tenant/oauth2/v2.0/token" && form.get("client_assertion") === "pod-token";
      if (!asked || form.get("scope") !== "https://vault.azure.net/.default") return [401, "{}"];
      return [200, JSON.stringify({ access_token: "entra", expires_in: 3600 })];
    });
    const keyVault = await listen(({ path, headers }) =>
      headers.authorization === "Bearer entra" && path.startsWith("/secrets/openai?api-version=")
        ? [200, JSON.stringify({ value: `sk-azure-${version}` })]
        : [403, JSON.stringify({ error: { code: "Forbidden", message: "leaked detail" } })],
    );
    upstream = await startOpenAiUpstream();
    dir = await mkdtemp(join(tmpdir(), "aisix-e2e-clouds-"));
    await writeFile(join(dir, "token"), "pod-token");

    const models = {
      aws: "$secret://aws//ai//openai#key",
      azure: "$secret://azure/openai",
      "aws-denied": "$secret://aws/other",
      "azure-denied": "$secret://azure/other",
    };
    app = await spawnApp({
      logLevel: "info",
      extraEnv: {
        AWS_ENDPOINT_URL_STS: sts.url,
        AZURE_TENANT_ID: "tenant",
        AZURE_CLIENT_ID: "app",
        AZURE_FEDERATED_TOKEN_FILE: join(dir, "token"),
        AZURE_AUTHORITY_HOST: entra.url,
      },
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
          {
            id: fileId("azure"),
            name: "azure",
            type: "azure",
            refresh_interval_seconds: 30,
            azure: { vault_url: keyVault.url, auth: { type: "default_chain" } },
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
    expect(await sent("azure")).toBe("Bearer sk-azure-one");
    for (const model of ["aws-denied", "azure-denied"]) {
      expect(await errorText(await chat(app, model))).toContain("permission_denied");
    }
    // The endpoint of the store is not the login's.
    expect(manager.received.every((r) => r.headers["x-amz-target"] === "secretsmanager.GetSecretValue")).toBe(true);

    version = "two";
    for (const model of ["aws", "azure"]) {
      await waitConfigPropagation(async () => (await sent(model)) === `Bearer sk-${model}-two`, REFRESHED_MS);
    }
    await waitForLogLine(app, (l) => l.includes("no permission, or the secret does not exist"), "the denied secret");
    expect(app.output()).not.toContain("leaked detail");
    expect(app.output()).not.toContain("sk-aws-");
    expect(app.output()).not.toContain("sk-azure-");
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
    expect(app.output()).not.toContain("sk-outside");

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
  }, 60_000);
});
