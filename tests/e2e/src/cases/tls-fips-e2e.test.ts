import { execFile, execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, writeFileSync } from "node:fs";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { connect as tlsConnect, type ConnectionOptions } from "node:tls";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { stringify as yamlStringify } from "yaml";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the FIPS build (`--features fips`). Runs only where the binary under
// test is that build, which CI's `fips` job arranges with AISIX_E2E_FIPS=1.
//
// The gateway says at startup that FIPS 140-3 mode is on, at the default log
// level, and `--version` names the module; a TLS listener
// with no policy negotiates X25519MLKEM768 with a post-quantum client; a
// listener set to TLSv1.3 + X25519MLKEM768 refuses classical-only clients;
// and a non-approved group in the configuration stops the boot. The
// post-quantum client is a second FIPS gateway dialling the first as its
// upstream — the test runner's own TLS stack offers no ML-KEM group.

const FIPS = process.env.AISIX_E2E_FIPS === "1";
const PQ = "X25519MLKEM768";

const REPLY = {
  id: "cmpl-fips",
  object: "chat.completion",
  created: 1,
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
};

interface Pki {
  caCertPath: string;
  serverKeyPath: string;
  serverCertPath: string;
}

/** A throwaway CA and a leaf it signs for 127.0.0.1. */
function makePki(): Pki {
  const dir = mkdtempSync(join(tmpdir(), "aisix-fips-"));
  const p = (name: string) => join(dir, name);
  const openssl = (args: string[]) => execFileSync("openssl", args, { stdio: ["ignore", "pipe", "pipe"] });
  openssl(["genrsa", "-out", p("ca.key"), "2048"]);
  openssl(["req", "-x509", "-new", "-key", p("ca.key"), "-out", p("ca.crt"), "-days", "1", "-sha256", "-subj", "/CN=aisix-e2e-fips-ca"]);
  openssl(["genrsa", "-out", p("server.key"), "2048"]);
  openssl(["req", "-new", "-key", p("server.key"), "-out", p("server.csr"), "-subj", "/CN=127.0.0.1"]);
  writeFileSync(p("ext.cnf"), "subjectAltName=IP:127.0.0.1\n", "utf8");
  openssl(["x509", "-req", "-in", p("server.csr"), "-CA", p("ca.crt"), "-CAkey", p("ca.key"), "-CAcreateserial", "-out", p("server.crt"), "-days", "1", "-sha256", "-extfile", p("ext.cnf")]);
  return { caCertPath: p("ca.crt"), serverKeyPath: p("server.key"), serverCertPath: p("server.crt") };
}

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

async function seedRoute(app: SpawnedApp, caller: string, model: string, apiBase: string, apiKey: string, modelName: string): Promise<void> {
  const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
  const pk = await seed.createProviderKey({ display_name: `${model}-pk`, api_key: apiKey, api_base: apiBase });
  await seed.createModel({ display_name: model, provider: "openai", model_name: modelName, provider_key_id: pk.id });
  await seed.createApiKey({ key_hash: createHash("sha256").update(caller).digest("hex"), allowed_models: [model] });
  await waitConfigPropagation(async () => {
    const res = await fetch(`${app.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${caller}` } });
    await res.text();
    return res.status === 200;
  });
}

async function chat(app: SpawnedApp, caller: string, model: string): Promise<{ status: number; body: string }> {
  const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: { authorization: `Bearer ${caller}`, "content-type": "application/json" },
    body: JSON.stringify({ model, messages: [{ role: "user", content: "hello" }] }),
  });
  return { status: res.status, body: await res.text() };
}

describe.skipIf(!FIPS)("the FIPS build", () => {
  let etcdReachable = false;
  let pki: Pki;
  let mock: OpenAiUpstream;
  let inbound: SpawnedApp;
  let outbound: SpawnedApp;
  /** [TLS with no policy, TLSv1.3 + X25519MLKEM768 only] */
  let ports: number[] = [];
  const INBOUND_CALLER = "sk-fips-inbound";
  const OUTBOUND_CALLER = "sk-fips-outbound";

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    pki = makePki();
    mock = await startOpenAiUpstream({ nonStreamBody: REPLY });
    const cert = { cert_file: pki.serverCertPath, key_file: pki.serverKeyPath };
    inbound = await spawnApp({
      binaryDefaultLogLevel: true,
      proxyListeners: [{}, { tls: { ...cert } }, { tls: { ...cert, min_version: "TLSv1.3", key_exchange_groups: [PQ] } }],
    });
    ports = inbound.proxyUrls.slice(1).map((u) => Number(new URL(u).port));
    await seedRoute(inbound, INBOUND_CALLER, "fips-mock", mock.baseUrl, "sk-mock", "gpt-4o-mini");

    outbound = await spawnApp({ extra: { upstream: { tls: { ca_file: pki.caCertPath } } } });
    await seedRoute(outbound, OUTBOUND_CALLER, "via-fips-gateway", `https://127.0.0.1:${ports[0]}/v1`, INBOUND_CALLER, "fips-mock");
  }, 120_000);

  afterAll(async () => {
    await Promise.all([inbound, outbound].filter(Boolean).map((a) => a.exit()));
    await mock?.close();
  });

  test("--version names the FIPS module", async () => {
    const { stdout } = await execFileP(BIN_PATH, ["--version"]);
    expect(stdout).toMatch(/^aisix \S+ \(AWS-LC FIPS \d+\.\d+\.\d+\)\n$/);
  });

  test("says at startup, at the default log level, that FIPS 140-3 mode is on, and on which module", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    await waitForLogLine(
      inbound,
      (l) => l.includes("FIPS 140-3 mode is on") && l.includes("AWS-LC FIPS"),
      "the startup line stating FIPS mode and the module",
    );
  });

  test("a listener with no policy negotiates X25519MLKEM768 with a post-quantum client", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const res = await chat(outbound, OUTBOUND_CALLER, "via-fips-gateway");
    expect(res.status, res.body).toBe(200);
    expect(JSON.parse(res.body).choices[0].message.content).toBe("ok");
    await waitForLogLine(
      inbound,
      (l) => l.includes("proxy request completed") && l.includes(PQ) && l.includes("TLSv1.3"),
      "the inbound access-log line recording an X25519MLKEM768 handshake",
    );
  });

  test("a TLSv1.3 + X25519MLKEM768 listener refuses classical-only clients", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    for (const ecdhCurve of ["X25519", "P-256", "P-384"]) {
      const classical = await handshake(ports[1], { ecdhCurve, minVersion: "TLSv1.3" });
      expect(classical.ok, `${ecdhCurve} client: ${classical.detail}`).toBe(false);
    }
    // The same classical P-256 client is served where no policy is set: the
    // refusal above is the policy's, not the FIPS build's.
    const served = await handshake(ports[0], { ecdhCurve: "P-256", minVersion: "TLSv1.3" });
    expect(served.ok, served.detail).toBe(true);
  });

  test("a key-exchange group outside the FIPS module stops the boot and names the key", async () => {
    const { code, logs } = await boot({ upstream: { tls: { key_exchange_groups: ["x25519"] } } });
    expect(code).toBe(1);
    expect(logs).toContain("upstream.tls.key_exchange_groups");
    expect(logs).toContain('"x25519" is not offered');
  });
});

describe.skipIf(FIPS)("the default build", () => {
  test("--version reports the version alone", async () => {
    const { stdout } = await execFileP(BIN_PATH, ["--version"]);
    expect(stdout).toMatch(/^aisix \S+\n$/);
  });
});

const execFileP = promisify(execFile);
const BIN_PATH = process.env.AISIX_BIN ?? join(process.cwd(), "..", "..", "target", "debug", "aisix");

/** Boot with `extra` merged into a minimal config; return exit code and output. */
async function boot(extra: Record<string, unknown>): Promise<{ code: number | null; logs: string }> {
  const dir = await mkdtemp(join(tmpdir(), "aisix-fips-cfg-"));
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
