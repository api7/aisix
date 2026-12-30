import { execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { createServer as createHttpsServer, type Server as HttpsServer } from "node:https";
import { connect, createServer as createNetServer, type Server as NetServer, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer as createTlsServer, type Server as TlsServer } from "node:tls";

import { etcdEndpoint } from "./etcd.js";

/**
 * A stand-in for the control plane a managed gateway talks to: dp-manager's
 * REST surface (`/dp/heartbeat`, `/dp/telemetry`) over HTTPS, and its etcd
 * endpoint as a TLS front for this fork's own etcd.
 *
 * Everything managed mode needs comes with it: a throwaway CA, the server
 * certificate both listeners present, and the gateway's client certificate
 * whose URI SANs carry the environment and data-plane ids (the shape the
 * control plane's issuer mints). Spread `managed` into `spawnApp`'s `extra`;
 * the gateway then reads its configuration under `<etcdPrefix>/<envId>/`.
 *
 * Specs can override usage delivery with `telemetryStatus` and opt into
 * the admission endpoint with `telemetryAdmission`.
 */
export interface MockControlPlane {
  envId: string;
  /** The `managed` block for `spawnApp({ extra: { managed } })`. */
  managed: Record<string, unknown>;
  /** Status every `/dp/telemetry` POST is answered with; `200` to start. */
  telemetryStatus: number;
  /** Telemetry POSTs received, by the status they were answered with. */
  telemetryAnswers: number[];
  /** Every request path seen on the REST surface, in arrival order. */
  calls: string[];
  /** The `/dp/store/v1` records, by `<namespace>/<key>`. */
  store: Map<string, StoreRecord>;
  /** Answer every `/dp/store/v1` request with this status instead of serving it. */
  storeStatusOverride: number | undefined;
  /** `<method> <namespace>/<key>` of every store write served, in arrival order. */
  storeWrites: string[];
  /** Every `/dp/telemetry` body, in arrival order. */
  telemetryBodies: string[];
  /** The `X-Aisix-Usage-Batch-Id` of every `/dp/telemetry` POST, beside `telemetryBodies`. */
  telemetryBatchIds: string[];
  /** While set, `/dp/telemetry` POSTs are recorded on arrival and answered once it resolves. */
  telemetryHold: Promise<void> | undefined;
  telemetryAdmission?: (body: TelemetryAdmissionRequest) => { status: number; body: unknown };
  /**
   * How the etcd endpoint treats NEW TCP connections from now on: `pass`
   * serves them; `reset` answers each with an RST; `blackhole` accepts it,
   * reads and discards whatever arrives and never answers or closes — a
   * middlebox that ACKs and then goes silent, so a TLS handshake started
   * there never completes. Switching to `reset` also resets every
   * connection already open, blackholed ones included; otherwise a
   * blackholed connection stays dead after the mode changes, as a dead
   * network flow would.
   */
  setEtcdPath(mode: "pass" | "reset" | "blackhole"): void;
  /** TCP connections the etcd endpoint has accepted into the blackhole so far. */
  etcdBlackholed(): number;
  /**
   * Hold the `n`th TCP connection the etcd endpoint accepts (1-based,
   * counted from startup) unanswered until `releaseEtcdConnection()`,
   * then serve it as usual.
   */
  holdEtcdConnection(n: number): void;
  /** Whether the connection `holdEtcdConnection` named has arrived and is held. */
  etcdConnectionHeld(): boolean;
  releaseEtcdConnection(): void;
  /**
   * Stop delivering etcd's replies on the `n`th accepted connection (same
   * numbering) while the gateway's requests still reach etcd, until
   * `resumeEtcdConnection(n)` delivers everything withheld.
   */
  stallEtcdConnection(n: number): void;
  resumeEtcdConnection(n: number): void;
  /** Every `/dp/heartbeat` body, in arrival order. */
  heartbeatBodies: string[];
  close(): Promise<void>;
}

export interface TelemetryAdmissionRequest {
  requests: Array<{ usage_request_id: string; occurred_at: string }>;
}

export interface StoreRecord {
  value: string;
  version: number;
  ttlSeconds: number;
  labels: Record<string, string>;
  /** Unix milliseconds. */
  expiresAt: number;
}

/** The dp-manager's store API: create-only, compare-and-set, idempotent delete. */
function serveStore(cp: MockControlPlane, req: IncomingMessage, raw: string, res: ServerResponse): void {
  const id = (req.url ?? "").slice("/dp/store/v1/".length);
  const json = (status: number, body?: unknown) =>
    res.writeHead(status, { "content-type": "application/json" }).end(body === undefined ? undefined : JSON.stringify(body));
  if (cp.storeStatusOverride !== undefined) return void json(cp.storeStatusOverride, {});
  const current = cp.store.get(id);
  const ifMatch = req.headers["if-match"];
  if (req.method === "GET") {
    if (current === undefined || current.expiresAt <= Date.now()) return void json(404, {});
    return void json(200, {
      value: current.value,
      version: current.version,
      expires_at: new Date(current.expiresAt).toISOString(),
    });
  }
  if (req.method === "DELETE") {
    cp.storeWrites.push(`DELETE ${id}`);
    if (ifMatch === undefined || current?.version === Number(ifMatch)) cp.store.delete(id);
    return void json(204);
  }
  if (req.method === "PUT") {
    cp.storeWrites.push(`PUT ${id}`);
    const createOnly = req.headers["if-none-match"] === "*";
    if (createOnly === (ifMatch !== undefined)) return void json(400, { error: "exactly one precondition" });
    const holds = createOnly ? current === undefined : current?.version === Number(ifMatch);
    if (!holds) return void json(412, {});
    const body = JSON.parse(raw) as { value: string; ttl_seconds: number; labels: Record<string, string> };
    const version = (current?.version ?? 0) + 1;
    cp.store.set(id, {
      value: body.value,
      version,
      ttlSeconds: body.ttl_seconds,
      labels: body.labels,
      expiresAt: Date.now() + body.ttl_seconds * 1000,
    });
    return void json(200, { version });
  }
  json(405, {});
}

function openssl(args: string[], cwd: string): void {
  execFileSync("openssl", args, { cwd, stdio: "pipe" });
}

/** Issue a leaf certificate under `ca` with the given extensions. */
function issue(dir: string, name: string, subject: string, extensions: string): void {
  openssl(
    [
      "req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
      "-keyout", `${name}.key`, "-out", `${name}.csr`, "-subj", subject,
    ],
    dir,
  );
  writeFileSync(join(dir, `${name}.ext`), extensions);
  openssl(
    [
      "x509", "-req", "-in", `${name}.csr`, "-CA", "ca.crt", "-CAkey", "ca.key",
      "-CAcreateserial", "-days", "2", "-out", `${name}.crt`, "-extfile", `${name}.ext`,
    ],
    dir,
  );
}

export async function startMockControlPlane({ requireClientCert = false } = {}): Promise<MockControlPlane> {
  const envId = randomUUID();
  const dpId = randomUUID();
  const dir = mkdtempSync(join(tmpdir(), "aisix-e2e-cp-"));
  openssl(
    [
      "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
      "-keyout", "ca.key", "-out", "ca.crt", "-days", "2", "-subj", "/CN=aisix-e2e-ca",
      "-addext", "basicConstraints=critical,CA:TRUE",
      "-addext", "keyUsage=critical,keyCertSign,cRLSign",
    ],
    dir,
  );
  issue(
    dir,
    "server",
    "/CN=127.0.0.1",
    "basicConstraints=CA:FALSE\nsubjectAltName=IP:127.0.0.1,DNS:localhost\nextendedKeyUsage=serverAuth\n",
  );
  issue(
    dir,
    "client",
    `/CN=dp-${dpId}`,
    `basicConstraints=CA:FALSE\nsubjectAltName=URI:x-aisix://env/${envId},URI:x-aisix://dp/${dpId}\nextendedKeyUsage=clientAuth\n`,
  );
  const tlsMaterial = {
    key: readFileSync(join(dir, "server.key")),
    cert: readFileSync(join(dir, "server.crt")),
  };

  const cp: MockControlPlane = {
    envId,
    managed: {},
    telemetryStatus: 200,
    telemetryAnswers: [],
    calls: [],
    store: new Map(),
    storeStatusOverride: undefined,
    storeWrites: [],
    telemetryBodies: [],
    telemetryBatchIds: [],
    telemetryHold: undefined,
    setEtcdPath: () => {},
    etcdBlackholed: () => 0,
    holdEtcdConnection: () => {},
    etcdConnectionHeld: () => false,
    stallEtcdConnection: () => {},
    resumeEtcdConnection: () => {},
    releaseEtcdConnection: () => {},
    heartbeatBodies: [],
    close: async () => {},
  };

  const rest: HttpsServer = createHttpsServer({
    ...tlsMaterial,
    requestCert: requireClientCert,
    ca: readFileSync(join(dir, "ca.crt")),
  }, (req, res) => {
    const path = (req.url ?? "").split("?")[0];
    cp.calls.push(path);
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => {
      if (path.startsWith("/dp/store/v1/")) {
        serveStore(cp, req, Buffer.concat(chunks).toString("utf8"), res);
      } else if (req.method === "POST" && path === "/dp/heartbeat") {
        cp.heartbeatBodies.push(Buffer.concat(chunks).toString("utf8"));
        res.writeHead(200, { "content-type": "application/json" });
        res.end("{}");
      } else if (req.method === "POST" && path === "/dp/telemetry/admission" && cp.telemetryAdmission) {
        const answer = cp.telemetryAdmission(JSON.parse(Buffer.concat(chunks).toString("utf8")));
        res.writeHead(answer.status, { "content-type": "application/json" });
        res.end(JSON.stringify(answer.body));
      } else if (req.method === "POST" && path === "/dp/telemetry") {
        cp.telemetryBodies.push(Buffer.concat(chunks).toString("utf8"));
        cp.telemetryBatchIds.push(String(req.headers["x-aisix-usage-batch-id"] ?? ""));
        void (cp.telemetryHold ?? Promise.resolve()).then(() => {
          const status = cp.telemetryStatus;
          cp.telemetryAnswers.push(status);
          res.writeHead(status, { "content-type": "application/json" });
          res.end(status < 300 ? '{"accepted":0,"rejected":0}' : '{"error":"unavailable"}');
        });
      } else {
        res.writeHead(404);
        res.end();
      }
    });
  });
  rest.keepAliveTimeout = 120_000;
  rest.headersTimeout = 125_000;
  rest.listen(0, "127.0.0.1");
  await once(rest, "listening");

  // gRPC over TLS in front of the plain etcd every spec shares.
  const target = new URL(etcdEndpoint());
  const sockets = new Set<Socket>();
  // Accepted connection number by the gateway's source port, and the
  // etcd-side socket and gateway-side socket of each served one.
  const connectionByPort = new Map<number, number>();
  const served = new Map<number, { client: Socket; upstream: Socket }>();
  const etcdFront: TlsServer = createTlsServer({ ...tlsMaterial, ALPNProtocols: ["h2"] }, (client) => {
    const upstream = connect(Number(target.port), target.hostname);
    const n = connectionByPort.get(client.remotePort ?? -1);
    if (n !== undefined) served.set(n, { client, upstream });
    for (const s of [client, upstream]) {
      sockets.add(s);
      s.on("close", () => sockets.delete(s));
      s.on("error", () => s.destroy());
    }
    client.on("close", () => upstream.destroy());
    upstream.on("close", () => client.destroy());
    client.pipe(upstream);
    upstream.pipe(client);
  });
  // TCP in front of the TLS front, so a connection can be faulted before
  // its TLS handshake starts.
  let etcdPath: "pass" | "reset" | "blackhole" = "pass";
  let blackholed = 0;
  let accepted = 0;
  let holdNth = 0;
  let heldSocket: Socket | undefined;
  const tcpSockets = new Set<Socket>();
  const etcdTcp: NetServer = createNetServer((socket) => {
    tcpSockets.add(socket);
    socket.on("close", () => tcpSockets.delete(socket));
    socket.on("error", () => socket.destroy());
    accepted += 1;
    if (socket.remotePort !== undefined) connectionByPort.set(socket.remotePort, accepted);
    if (accepted === holdNth) {
      heldSocket = socket;
      socket.on("close", () => {
        if (heldSocket === socket) heldSocket = undefined;
      });
    } else if (etcdPath === "reset") {
      socket.resetAndDestroy();
    } else if (etcdPath === "blackhole") {
      blackholed += 1;
      socket.resume();
    } else {
      etcdFront.emit("connection", socket);
    }
  });
  etcdTcp.listen(0, "127.0.0.1");
  await once(etcdTcp, "listening");
  cp.setEtcdPath = (mode) => {
    etcdPath = mode;
    if (mode === "reset") for (const s of tcpSockets) s.resetAndDestroy();
  };
  cp.etcdBlackholed = () => blackholed;
  cp.holdEtcdConnection = (n) => {
    holdNth = n;
  };
  cp.etcdConnectionHeld = () => heldSocket !== undefined && !heldSocket.destroyed;
  cp.stallEtcdConnection = (n) => {
    const pair = served.get(n);
    if (!pair) throw new Error(`etcd connection ${n} is not being served`);
    pair.upstream.unpipe(pair.client);
    pair.upstream.pause();
  };
  cp.resumeEtcdConnection = (n) => {
    const pair = served.get(n);
    if (pair) pair.upstream.pipe(pair.client);
  };
  cp.releaseEtcdConnection = () => {
    const socket = heldSocket;
    heldSocket = undefined;
    if (socket && !socket.destroyed) etcdFront.emit("connection", socket);
  };

  const port = (server: HttpsServer | NetServer) => (server.address() as { port: number }).port;
  cp.managed = {
    enabled: true,
    cp_base_url: `https://127.0.0.1:${port(rest)}`,
    cp_etcd_endpoint: `127.0.0.1:${port(etcdTcp)}`,
    cp_cert_file: join(dir, "client.crt"),
    cp_key_file: join(dir, "client.key"),
    cp_ca_file: join(dir, "ca.crt"),
    mtls_dir: join(dir, "mtls"),
    dp_id_file: join(dir, "mtls", "dp_id"),
  };
  cp.close = async () => {
    for (const s of sockets) s.destroy();
    for (const s of tcpSockets) s.destroy();
    rest.closeAllConnections();
    await Promise.all([
      new Promise<void>((resolve) => rest.close(() => resolve())),
      new Promise<void>((resolve) => etcdTcp.close(() => resolve())),
    ]);
    rmSync(dir, { recursive: true, force: true });
  };
  return cp;
}
