import { execFile, execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { connect as tlsConnect, createServer as createTlsServer, type Server as TlsServer, type ConnectionOptions } from "node:tls";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { stringify as yamlStringify } from "yaml";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `min_version` and `key_exchange_groups` on the gateway's TLS blocks.
//
// Inbound, a listener restricted to TLS 1.3 and X25519MLKEM768 refuses a
// classical-only client and a TLS 1.2 client, and serves a post-quantum
// one. The post-quantum client is a second gateway dialling the first as
// its upstream — the test runner's own TLS stack offers no ML-KEM group.
//
// Outbound, `upstream.tls` set the same way refuses a classical-only
// provider endpoint and a classical-only Redis, and reaches the
// post-quantum listener above. `min_version` alone refuses a TLS 1.2-only
// provider and restricts nothing else.
//
// With neither key set, every one of those peers is served as before.

const REPLY = {
  id: "cmpl-tls-policy",
  object: "chat.completion",
  created: 1,
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
};

const PQ = "X25519MLKEM768";

interface Pki {
  caCertPath: string;
  serverKeyPath: string;
  serverCertPath: string;
  serverKey: string;
  serverCert: string;
}

/** A throwaway CA and a leaf it signs for 127.0.0.1. */
function makePki(): Pki {
  const dir = mkdtempSync(join(tmpdir(), "aisix-tls-policy-"));
  const p = (name: string) => join(dir, name);
  const openssl = (args: string[]) => execFileSync("openssl", args, { stdio: ["ignore", "pipe", "pipe"] });
  openssl(["genrsa", "-out", p("ca.key"), "2048"]);
  openssl(["req", "-x509", "-new", "-key", p("ca.key"), "-out", p("ca.crt"), "-days", "1", "-sha256", "-subj", "/CN=aisix-e2e-tls-policy-ca"]);
  openssl(["genrsa", "-out", p("server.key"), "2048"]);
  openssl(["req", "-new", "-key", p("server.key"), "-out", p("server.csr"), "-subj", "/CN=127.0.0.1"]);
  writeFileSync(p("ext.cnf"), "subjectAltName=IP:127.0.0.1\n", "utf8");
  openssl(["x509", "-req", "-in", p("server.csr"), "-CA", p("ca.crt"), "-CAkey", p("ca.key"), "-CAcreateserial", "-out", p("server.crt"), "-days", "1", "-sha256", "-extfile", p("ext.cnf")]);
  return {
    caCertPath: p("ca.crt"),
    serverKeyPath: p("server.key"),
    serverCertPath: p("server.crt"),
    serverKey: readFileSync(p("server.key"), "utf8"),
    serverCert: readFileSync(p("server.crt"), "utf8"),
  };
}

/** Whether a TLS handshake from this runner's own stack completes. */
function handshake(port: number, opts: ConnectionOptions): Promise<{ ok: boolean; detail: string }> {
  return new Promise((resolve) => {
    const sock = tlsConnect({ host: "127.0.0.1", port, rejectUnauthorized: false, ...opts });
    sock.once("secureConnect", () => {
      const detail = `${sock.getProtocol()}`;
      sock.destroy();
      resolve({ ok: true, detail });
    });
    sock.once("error", (e) => resolve({ ok: false, detail: String(e) }));
  });
}

const CLASSICAL_CLIENT: ConnectionOptions = { ecdhCurve: "X25519", minVersion: "TLSv1.3" };
const TLS12_CLIENT: ConnectionOptions = { maxVersion: "TLSv1.2" };

/** A TLS server standing in for Redis: counts completed and refused handshakes. */
async function startTlsCounter(pki: Pki, ecdhCurve: string): Promise<{ server: TlsServer; port: number; completed: () => number; refused: () => number }> {
  let completed = 0;
  let refused = 0;
  const server = createTlsServer({ key: pki.serverKey, cert: pki.serverCert, ecdhCurve }, (sock) => {
    completed += 1;
    sock.on("error", () => {});
    sock.destroy();
  });
  server.on("tlsClientError", () => {
    refused += 1;
  });
  const port = await pickFreePort();
  await new Promise<void>((r) => server.listen(port, "127.0.0.1", r));
  return { server, port, completed: () => completed, refused: () => refused };
}

function keyHash(plaintext: string): string {
  return createHash("sha256").update(plaintext).digest("hex");
}

async function chat(app: SpawnedApp, caller: string, model: string): Promise<{ status: number; body: string }> {
  const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: { authorization: `Bearer ${caller}`, "content-type": "application/json" },
    body: JSON.stringify({ model, messages: [{ role: "user", content: "hello" }] }),
  });
  return { status: res.status, body: await res.text() };
}

/** Seed one model per `apiBase`, then the caller key, and wait until the key authenticates. */
async function seedRoutes(app: SpawnedApp, caller: string, routes: Record<string, { apiBase: string; apiKey: string; modelName: string }>): Promise<void> {
  const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
  for (const [model, route] of Object.entries(routes)) {
    const pk = await seed.createProviderKey({
      display_name: `${model}-pk`,
      api_key: route.apiKey,
      api_base: route.apiBase,
    });
    await seed.createModel({ display_name: model, provider: "openai", model_name: route.modelName, provider_key_id: pk.id });
  }
  await seed.createApiKey({ key_hash: keyHash(caller), allowed_models: Object.keys(routes) });
  // Seeded last, so the key authenticating implies every model has
  // reached the gateway's snapshot.
  await waitConfigPropagation(async () => {
    const res = await fetch(`${app.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${caller}` } });
    await res.text();
    return res.status === 200;
  });
}

describe("TLS handshake policy", () => {
  let etcdReachable = false;
  let pki: Pki;
  const apps: SpawnedApp[] = [];
  const upstreams: OpenAiUpstream[] = [];
  const servers: TlsServer[] = [];

  // The gateway whose listeners are under test, and its upstream.
  let inbound: SpawnedApp;
  let mock: OpenAiUpstream;
  const INBOUND_CALLER = "sk-tls-policy-inbound";
  const INBOUND_MODEL = "tls-policy-mock";
  /** Listener URLs: [plaintext, TLS with no policy, TLSv1.3 only, TLSv1.3 + PQ only]. */
  let listenerPorts: number[] = [];

  let classicalUpstream: OpenAiUpstream;
  let tls12Upstream: OpenAiUpstream;

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    pki = makePki();

    mock = await startOpenAiUpstream({ nonStreamBody: REPLY });
    classicalUpstream = await startOpenAiUpstream({
      nonStreamBody: REPLY,
      tls: { key: pki.serverKey, cert: pki.serverCert, ecdhCurve: "X25519" },
    });
    tls12Upstream = await startOpenAiUpstream({
      nonStreamBody: REPLY,
      tls: { key: pki.serverKey, cert: pki.serverCert, maxVersion: "TLSv1.2" },
    });
    upstreams.push(mock, classicalUpstream, tls12Upstream);

    const cert = { cert_file: pki.serverCertPath, key_file: pki.serverKeyPath };
    inbound = await spawnApp({
      proxyListeners: [
        {},
        { tls: { ...cert } },
        { tls: { ...cert, min_version: "TLSv1.3" } },
        { tls: { ...cert, min_version: "TLSv1.3", key_exchange_groups: [PQ] } },
      ],
    });
    apps.push(inbound);
    listenerPorts = inbound.proxyUrls.map((u) => Number(new URL(u).port));
    await seedRoutes(inbound, INBOUND_CALLER, {
      [INBOUND_MODEL]: { apiBase: mock.baseUrl, apiKey: "sk-mock", modelName: "gpt-4o-mini" },
    });
  }, 120_000);

  afterAll(async () => {
    await Promise.all(apps.map((a) => a.exit()));
    await Promise.all(upstreams.map((u) => u.close()));
    await Promise.all(servers.map((s) => new Promise<void>((r) => s.close(() => r()))));
  });

  test("a TLSv1.3 + X25519MLKEM768 listener refuses classical-only and TLS 1.2 clients", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const port = listenerPorts[3];
    const classical = await handshake(port, CLASSICAL_CLIENT);
    expect(classical.ok, `classical client: ${classical.detail}`).toBe(false);
    const tls12 = await handshake(port, TLS12_CLIENT);
    expect(tls12.ok, `TLS 1.2 client: ${tls12.detail}`).toBe(false);
  });

  test("a TLSv1.3-only listener refuses TLS 1.2 and still serves classical TLS 1.3", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const port = listenerPorts[2];
    const tls12 = await handshake(port, TLS12_CLIENT);
    expect(tls12.ok, `TLS 1.2 client: ${tls12.detail}`).toBe(false);
    const classical = await handshake(port, CLASSICAL_CLIENT);
    expect(classical.ok, `classical TLS 1.3 client: ${classical.detail}`).toBe(true);
  });

  test("a listener without the keys serves TLS 1.2 and classical clients as before", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const port = listenerPorts[1];
    const tls12 = await handshake(port, TLS12_CLIENT);
    expect(tls12.ok, `TLS 1.2 client: ${tls12.detail}`).toBe(true);
    expect(tls12.detail).toBe("TLSv1.2");
    const classical = await handshake(port, CLASSICAL_CLIENT);
    expect(classical.ok, `classical client: ${classical.detail}`).toBe(true);
  });

  describe("upstream.tls with TLSv1.3 + X25519MLKEM768", () => {
    const CALLER = "sk-tls-policy-outbound";
    let outbound: SpawnedApp;
    let redis: Awaited<ReturnType<typeof startTlsCounter>>;

    beforeAll(async () => {
      if (!etcdReachable) return;
      redis = await startTlsCounter(pki, "X25519");
      servers.push(redis.server);
      outbound = await spawnApp({
        extra: {
          upstream: {
            tls: { ca_file: pki.caCertPath, min_version: "TLSv1.3", key_exchange_groups: [PQ] },
          },
          ratelimit: {
            backend: "redis",
            redis: { url: `rediss://127.0.0.1:${redis.port}`, timeout_secs: 1, tls: { ca_file: pki.caCertPath } },
          },
        },
      });
      apps.push(outbound);
      await seedRoutes(outbound, CALLER, {
        "via-pq-gateway": { apiBase: `https://127.0.0.1:${listenerPorts[3]}/v1`, apiKey: INBOUND_CALLER, modelName: INBOUND_MODEL },
        "classical-upstream": { apiBase: classicalUpstream.baseUrl, apiKey: "sk-mock", modelName: "gpt-4o-mini" },
      });
    }, 120_000);

    test("reaches a post-quantum upstream, which sees TLSv1.3 and X25519MLKEM768", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const res = await chat(outbound, CALLER, "via-pq-gateway");
      expect(res.status, res.body).toBe(200);
      expect(JSON.parse(res.body).choices[0].message.content).toBe("ok");
      // The inbound gateway's access line for the hop records the handshake.
      await waitForLogLine(
        inbound,
        (l) => l.includes("proxy request completed") && l.includes(PQ) && l.includes("TLSv1.3"),
        "the inbound access-log line recording an X25519MLKEM768 handshake",
      );
    });

    test("refuses a classical-only provider endpoint", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const res = await chat(outbound, CALLER, "classical-upstream");
      expect(res.status, res.body).toBe(502);
    });

    test("refuses a classical-only Redis", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const deadline = Date.now() + 20_000;
      while (redis.refused() < 2 && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 100));
      }
      expect(redis.refused(), "the gateway kept dialling the Redis").toBeGreaterThanOrEqual(2);
      expect(redis.completed(), "no Redis handshake may complete").toBe(0);
    });
  });

  describe("upstream.tls with only min_version TLSv1.3", () => {
    const CALLER = "sk-tls-policy-min-version";
    let outbound: SpawnedApp;

    beforeAll(async () => {
      if (!etcdReachable) return;
      outbound = await spawnApp({
        extra: { upstream: { tls: { ca_file: pki.caCertPath, min_version: "TLSv1.3" } } },
      });
      apps.push(outbound);
      await seedRoutes(outbound, CALLER, {
        "tls12-upstream": { apiBase: tls12Upstream.baseUrl, apiKey: "sk-mock", modelName: "gpt-4o-mini" },
        "classical-upstream": { apiBase: classicalUpstream.baseUrl, apiKey: "sk-mock", modelName: "gpt-4o-mini" },
      });
    }, 120_000);

    test("refuses a TLS 1.2-only provider endpoint", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const res = await chat(outbound, CALLER, "tls12-upstream");
      expect(res.status, res.body).toBe(502);
    });

    test("still reaches a classical TLS 1.3 provider endpoint", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      const res = await chat(outbound, CALLER, "classical-upstream");
      expect(res.status, res.body).toBe(200);
    });
  });

  describe("upstream.tls without the keys", () => {
    const CALLER = "sk-tls-policy-default";
    let outbound: SpawnedApp;
    let redis: Awaited<ReturnType<typeof startTlsCounter>>;

    beforeAll(async () => {
      if (!etcdReachable) return;
      redis = await startTlsCounter(pki, "X25519");
      servers.push(redis.server);
      outbound = await spawnApp({
        extra: {
          upstream: { tls: { ca_file: pki.caCertPath } },
          ratelimit: {
            backend: "redis",
            redis: { url: `rediss://127.0.0.1:${redis.port}`, timeout_secs: 1, tls: { ca_file: pki.caCertPath } },
          },
        },
      });
      apps.push(outbound);
      await seedRoutes(outbound, CALLER, {
        "tls12-upstream": { apiBase: tls12Upstream.baseUrl, apiKey: "sk-mock", modelName: "gpt-4o-mini" },
        "classical-upstream": { apiBase: classicalUpstream.baseUrl, apiKey: "sk-mock", modelName: "gpt-4o-mini" },
      });
    }, 120_000);

    test("reaches TLS 1.2-only and classical-only endpoints, Redis included", async (ctx) => {
      if (!etcdReachable) return ctx.skip();
      expect((await chat(outbound, CALLER, "tls12-upstream")).status).toBe(200);
      expect((await chat(outbound, CALLER, "classical-upstream")).status).toBe(200);
      const deadline = Date.now() + 20_000;
      while (redis.completed() < 1 && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 100));
      }
      expect(redis.completed(), "the Redis handshake completes").toBeGreaterThanOrEqual(1);
    });
  });
});

const execFileP = promisify(execFile);
const BIN_PATH = process.env.AISIX_BIN ?? join(process.cwd(), "..", "..", "target", "debug", "aisix");

/** Boot with `extra` merged into a minimal config; return exit code and output. */
async function boot(extra: Record<string, unknown>): Promise<{ code: number | null; logs: string }> {
  const dir = await mkdtemp(join(tmpdir(), "aisix-tls-policy-cfg-"));
  try {
    const cfgPath = join(dir, "config.yaml");
    await writeFile(
      cfgPath,
      yamlStringify({
        etcd: { endpoints: ["http://127.0.0.1:1"], prefix: "/aisix" },
        proxy: { addr: "127.0.0.1:0" },
        admin: { enabled: false },
        shutdown: { min_drain_secs: 0 },
        ...extra,
      }),
      "utf8",
    );
    const env: Record<string, string> = {};
    for (const [k, v] of Object.entries(process.env)) {
      if (v !== undefined && !k.startsWith("AISIX_")) env[k] = v;
    }
    try {
      const ok = await execFileP(BIN_PATH, ["--config", cfgPath], { env, timeout: 5_000 });
      return { code: 0, logs: `${ok.stdout}${ok.stderr}` };
    } catch (e) {
      const err = e as Error & { code?: number | string; stdout?: string; stderr?: string };
      return { code: typeof err.code === "number" ? err.code : null, logs: `${err.stdout ?? ""}${err.stderr ?? ""}` };
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

describe("an invalid TLS handshake policy stops the boot and names the key", () => {
  const listenerTls = { cert_file: "/nonexistent/cert.pem", key_file: "/nonexistent/key.pem" };

  test("an unknown group name", async () => {
    const { code, logs } = await boot({ upstream: { tls: { key_exchange_groups: ["x25519", "nonsense-group"] } } });
    expect(code).toBe(1);
    expect(logs).toContain("upstream.tls.key_exchange_groups: unknown key-exchange group");
    expect(logs).toContain("nonsense-group");
  });

  test("a group this build's crypto provider does not offer", async () => {
    const { code, logs } = await boot({ proxy: { addr: "127.0.0.1:0", tls: { ...listenerTls, key_exchange_groups: ["ffdhe2048"] } } });
    expect(code).toBe(1);
    expect(logs).toContain("proxy.tls.key_exchange_groups");
    expect(logs).toContain('"ffdhe2048" is not offered');
  });

  test("an empty list", async () => {
    const { code, logs } = await boot({
      proxy: { addr: "127.0.0.1:0", listeners: [{ addr: "127.0.0.1:0", tls: { ...listenerTls, key_exchange_groups: [] } }] },
    });
    expect(code).toBe(1);
    expect(logs).toContain("proxy.listeners[0].tls.key_exchange_groups: the list is empty");
  });

  test("groups together with post_quantum_key_exchange: false", async () => {
    const { code, logs } = await boot({
      admin: { enabled: true, addr: "127.0.0.1:65530", admin_keys: ["k"], tls: { ...listenerTls, post_quantum_key_exchange: false, key_exchange_groups: ["x25519"] } },
    });
    expect(code).toBe(1);
    expect(logs).toContain(
      "admin.tls.key_exchange_groups cannot be combined with admin.tls.post_quantum_key_exchange: false",
    );
  });

  test("a min_version that is not TLSv1.2 or TLSv1.3", async () => {
    const { code, logs } = await boot({ upstream: { tls: { min_version: "TLSv1.1" } } });
    expect(code).toBe(1);
    expect(logs).toContain("deserialize: upstream.tls.min_version");
    expect(logs).toContain("TLSv1.1");
  });
});
