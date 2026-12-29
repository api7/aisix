import { execFile as execFileCb } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterAll, afterEach, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  etcdEndpoint,
  pickFreePort,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// Several etcd endpoints, of which some are not usable: a member that is
// down, one cut off from the rest of the cluster but still answering on its
// client port, and members whose certificates each carry their own host
// name. Also a client certificate renewed on disk under a running gateway.

const execFile = promisify(execFileCb);
const docker = async (...args: string[]) => (await execFile("docker", args)).stdout.trim();
const openssl = (...args: string[]) => execFile("openssl", args);

const IMAGE = "ghcr.io/api7/etcd:v3.5.15";
const hasDocker = await docker("version", "--format", "{{.Server.Version}}").then(
  () => true,
  () => false,
);
if (!hasDocker && process.env.CI) throw new Error("this spec needs a docker daemon, and CI has one");

/** Write one caller key straight to etcd and wait for `app` to count it. */
async function seedKeyAndWait(
  app: SpawnedApp,
  etcd: { put(key: string, value: string): Promise<unknown> },
): Promise<void> {
  const count = async () => {
    const res = await fetch(`${app.metricsUrl}/status/config`);
    if (!res.ok) return -1;
    const body = (await res.json()) as { applied?: { resource_counts?: Record<string, number> } };
    return body.applied?.resource_counts?.api_keys ?? 0;
  };
  const id = randomUUID();
  const before = await count();
  expect(before).toBeGreaterThanOrEqual(0);
  await etcd.put(
    `${app.etcdPrefix}/api_keys/${id}`,
    JSON.stringify({ key_hash: createHash("sha256").update(id).digest("hex"), allowed_models: ["*"] }),
  );
  await waitConfigPropagation(async () => (await count()) === before + 1, 45_000);
}

describe("etcd endpoints that refuse the connection", () => {
  let app: SpawnedApp | undefined;
  afterEach(async () => {
    await app?.exit();
  });

  test("the one that answers is used, without a failed attempt in between", async (ctx) => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return ctx.skip();
    const prefix = `/aisix-e2e-dead-members-${randomUUID()}`;
    app = await spawnApp({
      etcdPrefix: prefix,
      extra: {
        etcd: {
          endpoints: ["http://127.0.0.1:1", "http://127.0.0.1:2", "http://127.0.0.1:3", etcdEndpoint()],
          prefix,
        },
      },
    });
    await seedKeyAndWait(app, etcd);
    expect(app.output()).not.toContain("etcd watch failed");
  }, 90_000);
});

describe.skipIf(!hasDocker)("etcd cluster members that stop serving", () => {
  const id = randomUUID().slice(0, 8);
  const peers = `aisix-e2e-etcd-peers-${id}`;
  const names = [1, 2, 3].map((n) => `aisix-e2e-etcd-${id}-${n}`);
  const endpoints: string[] = [];
  let app: SpawnedApp | undefined;

  beforeAll(async () => {
    // Client ports are published through the default network and the members
    // talk to each other over a second one, so a member can be cut off from
    // its peers while the gateway still reaches it.
    await docker("network", "create", peers);
    const cluster = names.map((n) => `${n}=http://${n}:2380`).join(",");
    for (const name of names) {
      const port = await pickFreePort();
      endpoints.push(`http://127.0.0.1:${port}`);
      await docker(
        "create", "--name", name, "-p", `127.0.0.1:${port}:2379`, IMAGE,
        "etcd", "--name", name,
        "--listen-client-urls", "http://0.0.0.0:2379",
        "--advertise-client-urls", "http://0.0.0.0:2379",
        "--listen-peer-urls", "http://0.0.0.0:2380",
        "--initial-advertise-peer-urls", `http://${name}:2380`,
        "--initial-cluster", cluster,
      );
      await docker("network", "connect", peers, name);
    }
    await docker("start", ...names);
    await waitConfigPropagation(async () => new EtcdClient(endpoints[0]).put("/ready", "1").then(() => true, () => false), 60_000);
  }, 180_000);

  afterAll(async () => {
    await app?.exit();
    await docker("rm", "-fv", ...names).catch(() => undefined);
    await docker("network", "rm", peers).catch(() => undefined);
  }, 60_000);

  test("changes keep arriving whichever member is isolated, and after one dies", async () => {
    const prefix = `/aisix-e2e-cluster-${randomUUID()}`;
    app = await spawnApp({ etcdPrefix: prefix, extra: { etcd: { endpoints, prefix } } });
    const members = endpoints.map((e) => new EtcdClient(e));

    for (const [i, name] of names.entries()) {
      // Still accepting connections, but no longer part of a cluster.
      await docker("network", "disconnect", peers, name);
      await seedKeyAndWait(app, members[(i + 1) % 3]);
      await docker("network", "connect", peers, name);
      await waitConfigPropagation(async () => members[i].put("/ready", "2").then(() => true, () => false), 60_000);
    }

    await docker("kill", names[0]);
    await seedKeyAndWait(app, members[1]);
  }, 360_000);
});

describe.skipIf(!hasDocker)("etcd over TLS", () => {
  const name = `aisix-e2e-etcd-tls-${randomUUID().slice(0, 8)}`;
  let dir = "";
  let app: SpawnedApp | undefined;
  const at = (file: string) => join(dir, file);

  async function ca(file: string): Promise<void> {
    await openssl(
      "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-sha256",
      "-subj", `/CN=${file}`, "-keyout", at(`${file}.key`), "-out", at(`${file}.crt`),
    );
  }

  async function issue(file: string, by: string, extension: string): Promise<void> {
    await openssl(
      "req", "-new", "-newkey", "rsa:2048", "-nodes", "-subj", `/CN=${file}`,
      "-keyout", at(`${file}.key`), "-out", at(`${file}.csr`),
    );
    await writeFile(at("ext.cnf"), `${extension}\n`);
    await openssl(
      "x509", "-req", "-in", at(`${file}.csr`), "-CA", at(`${by}.crt`), "-CAkey", at(`${by}.key`),
      "-CAcreateserial", "-days", "1", "-sha256", "-extfile", at("ext.cnf"), "-out", at(`${file}.crt`),
    );
  }

  afterAll(async () => {
    await app?.exit();
    await docker("rm", "-fv", name).catch(() => undefined);
    if (dir) await rm(dir, { recursive: true, force: true });
  }, 60_000);

  test("each member is verified by its own host name, and a renewed client certificate is used", async () => {
    dir = await mkdtemp(join(tmpdir(), "aisix-e2e-etcd-tls-"));
    await ca("server-ca");
    await ca("client-ca");
    await issue("server", "server-ca", "subjectAltName=DNS:localhost");
    await issue("client", "client-ca", "extendedKeyUsage=clientAuth");

    const tlsPort = await pickFreePort();
    await docker(
      "run", "-d", "--name", name, "-v", `${dir}:/tls:ro`,
      "-p", `127.0.0.1:${tlsPort}:2379`, IMAGE,
      "etcd",
      // The plaintext listener is the test's own way in, through etcdctl:
      // etcd's JSON API dials whichever listener it picks, and is refused on
      // the TLS one.
      "--listen-client-urls", "https://0.0.0.0:2379,http://127.0.0.1:2378",
      "--advertise-client-urls", "https://etcd:2379",
      "--cert-file", "/tls/server.crt", "--key-file", "/tls/server.key",
      "--client-cert-auth", "--trusted-ca-file", "/tls/client-ca.crt",
    );
    const etcd = {
      put: (key: string, value: string) =>
        docker("exec", name, "etcdctl", "--endpoints", "http://127.0.0.1:2378", "put", key, value),
    };
    const ready = () => etcd.put("/ready", "1").then(() => true, () => false);
    await waitConfigPropagation(ready, 60_000);

    const prefix = `/aisix-e2e-etcd-tls-${randomUUID()}`;
    app = await spawnApp({
      etcdPrefix: prefix,
      extra: {
        etcd: {
          // The first member is down; the second one's certificate names
          // `localhost`, not the first member's host.
          endpoints: ["https://127.0.0.1:1", `https://localhost:${tlsPort}`],
          prefix,
          tls: {
            ca_cert_file: at("server-ca.crt"),
            client_cert_file: at("client.crt"),
            client_key_file: at("client.key"),
          },
        },
      },
    });
    await seedKeyAndWait(app, etcd);

    // The client certificate is replaced in place, and from its next start
    // etcd accepts only the replacement.
    await ca("client-ca");
    await issue("client", "client-ca", "extendedKeyUsage=clientAuth");
    await docker("restart", name);
    await waitConfigPropagation(ready, 60_000);
    await seedKeyAndWait(app, etcd);
  }, 240_000);
});
