import { execFileSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdtempSync, readFileSync } from "node:fs";
import { createServer as createHttpsServer, type Server } from "node:https";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { WebSocket as WsClient } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a `/v1/realtime` upstream whose certificate the gateway rejects is
// logged with the reason, as the HTTP routes are. The upstream serves a
// self-signed CA certificate (what `openssl req -x509` makes by default) as
// its own server certificate, and `upstream.tls.ca_file` trusts that same
// certificate: it is still rejected, because a CA certificate cannot serve
// as the server certificate, and the access-log line says so.

const CALLER = "sk-realtime-upstream-tls-cause";
const MODEL = "rt-ca-as-leaf";
const EXPLANATION =
  "the upstream presented a CA certificate as its server certificate; " +
  "it needs a leaf certificate (CA:FALSE) signed by that CA";

function opensslAvailable(): boolean {
  try {
    execFileSync("openssl", ["version"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}

describe("realtime upstream certificate rejection", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let ready = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping()) || !opensslAvailable()) return;

    const dir = mkdtempSync(join(tmpdir(), "aisix-rt-tls-cause-"));
    const keyPath = join(dir, "ca.key");
    const certPath = join(dir, "ca.crt");
    execFileSync("openssl", ["genrsa", "-out", keyPath, "2048"], { stdio: "ignore" });
    execFileSync(
      "openssl",
      [
        "req", "-x509", "-new", "-key", keyPath, "-out", certPath, "-days", "1",
        "-sha256", "-subj", "/CN=aisix-e2e-rt-ca-as-leaf",
        "-addext", "subjectAltName=IP:127.0.0.1",
        "-addext", "basicConstraints=critical,CA:TRUE",
      ],
      { stdio: "ignore" },
    );
    upstream = createHttpsServer(
      { key: readFileSync(keyPath), cert: readFileSync(certPath) },
      (_req, res) => res.end(),
    );
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    upstream.on("tlsClientError", () => {});
    const port = await new Promise<number>((resolve) =>
      upstream!.listen(0, "127.0.0.1", () => {
        const addr = upstream!.address();
        if (addr === null || typeof addr === "string") throw new Error("no port");
        resolve(addr.port);
      }),
    );

    app = await spawnApp({ extra: { upstream: { tls: { ca_file: certPath } } } });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "rt-ca-as-leaf-pk",
      api_key: "sk-upstream-realtime",
      api_base: `https://127.0.0.1:${port}/v1`,
    });
    await seed.createModel({
      display_name: MODEL,
      provider: "openai",
      model_name: "gpt-realtime-mock",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
    });
    const client = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await client.listModels()).status === 200);
    ready = true;
  });

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((r) => (upstream ? upstream.close(() => r()) : r()));
  });

  test("the access log names a CA certificate served as the server certificate", async (ctx) => {
    if (!ready) {
      ctx.skip();
      return;
    }
    const requestId = `rt-tls-cause-${randomUUID()}`;
    const url = `${app!.proxyUrl.replace("http://", "ws://")}/v1/realtime?model=${MODEL}`;
    const frame = await new Promise<{ type: string }>((resolve, reject) => {
      const c = new WsClient(url, {
        headers: { authorization: `Bearer ${CALLER}`, "x-aisix-request-id": requestId },
      });
      c.on("message", (d) => {
        resolve(JSON.parse(d.toString()));
        c.terminate();
      });
      c.on("unexpected-response", (_q, res) => reject(new Error(`upgrade refused: ${res.statusCode}`)));
      c.on("error", reject);
    });
    expect(frame.type).toBe("error");

    const line = await waitForLogLine(
      app!,
      (l) => l.includes("proxy request completed") && l.includes(requestId),
      `the access-log line for ${requestId}`,
    );
    expect(line).toContain(EXPLANATION);
  });
});
