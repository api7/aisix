import { execFileSync } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { connect, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { connect as tlsConnect } from "node:tls";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { spawnApp, type SpawnedApp } from "../harness/index.js";

// E2E: a newly accepted connection that never starts a request is closed,
// with `downstream.idle_timeout_secs` left at its default `0` (no idle
// timeout between requests).
//
//   - a TCP connection that sends nothing,
//   - a TLS connection whose handshake stalls part-way,
//   - a TLS connection that completes its handshake and sends nothing,
//
// are each closed after 60 seconds, while a keep-alive connection that has
// completed a request and then sits idle for longer is left open — that one
// remains the client's to close. A configured `idle_timeout_secs` longer
// than 60 seconds does not lengthen the window for a silent new connection.

const NEW_CONNECTION_TIMEOUT_MS = 60_000;
const SHORT_IDLE_S = 3;
/** How long past the timeout the probes keep watching. */
const OBSERVE_MS = NEW_CONNECTION_TIMEOUT_MS + 15_000;

interface Closed {
  /** Milliseconds from connect until the server closed it, or null if it was still open. */
  closedAfterMs: number | null;
  /** What the server sent before closing. */
  received: string;
  /** Whether the socket reached its ready event (TCP connect, or a completed TLS handshake). */
  ready: boolean;
}

/** Watch `socket` for up to `OBSERVE_MS` after `startedAt`; `onOpen` runs once it is usable. */
function watch(socket: Socket, startedAt: number, ready: string, onOpen: (s: Socket) => void): Promise<Closed> {
  return new Promise((resolve, reject) => {
    let received = "";
    let opened = false;
    let settled = false;
    const settle = (closedAfterMs: number | null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      socket.destroy();
      resolve({ closedAfterMs, received, ready: opened });
    };
    const timer = setTimeout(() => settle(null), OBSERVE_MS);
    socket.once(ready, () => {
      opened = true;
      onOpen(socket);
    });
    socket.on("data", (d: Buffer) => (received += d.toString("latin1")));
    socket.on("close", () => settle(Date.now() - startedAt));
    socket.on("error", (e: NodeJS.ErrnoException) => {
      // A reset is the server closing it too.
      if (e.code === "ECONNRESET") settle(Date.now() - startedAt);
      else if (!settled) reject(e);
    });
  });
}

describe("downstream: a connection that never starts a request is closed", () => {
  let app: SpawnedApp | undefined;
  let longIdleApp: SpawnedApp | undefined;
  let shortIdleApp: SpawnedApp | undefined;
  let dir: string | undefined;

  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), "aisix-new-conn-timeout-"));
    const certFile = join(dir, "server.crt");
    const keyFile = join(dir, "server.key");
    execFileSync("openssl", [
      "req", "-x509", "-newkey", "rsa:2048",
      "-keyout", keyFile, "-out", certFile,
      "-days", "1", "-nodes",
      "-subj", "/CN=127.0.0.1",
      "-addext", "subjectAltName=IP:127.0.0.1",
    ]);
    app = await spawnApp({
      resourcesFile: '_format_version: "2"\n',
      // The harness needs a plaintext listener for its own readiness check.
      proxyListeners: [{}, { tls: { cert_file: certFile, key_file: keyFile } }],
    });
    longIdleApp = await spawnApp({
      resourcesFile: '_format_version: "2"\n',
      extra: { downstream: { idle_timeout_secs: 300 } },
    });
    shortIdleApp = await spawnApp({
      resourcesFile: '_format_version: "2"\n',
      extra: { downstream: { idle_timeout_secs: SHORT_IDLE_S } },
      proxyListeners: [{}, { tls: { cert_file: certFile, key_file: keyFile } }],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await longIdleApp?.exit();
    await shortIdleApp?.exit();
    if (dir) await rm(dir, { recursive: true, force: true });
  });

  test(
    "after 60 seconds, while an idle keep-alive connection stays open",
    async () => {
      const plainPort = Number(new URL(app!.proxyUrl).port);
      const tlsPort = Number(new URL(app!.proxyUrls[1]).port);
      const startedAt = Date.now();

      const longIdlePort = Number(new URL(longIdleApp!.proxyUrl).port);
      const [silent, stalledHandshake, silentAfterHandshake, idleKeepAlive, silentUnderLongIdle] = await Promise.all([
        watch(connect(plainPort, "127.0.0.1"), startedAt, "connect", () => {}),
        // The first bytes of a TLS record header, and never the rest.
        watch(connect(tlsPort, "127.0.0.1"), startedAt, "connect", (s) => s.write(Buffer.from([0x16, 0x03, 0x01]))),
        watch(
          tlsConnect({ host: "127.0.0.1", port: tlsPort, rejectUnauthorized: false, ALPNProtocols: ["http/1.1"] }),
          startedAt,
          "secureConnect",
          () => {},
        ),
        watch(connect(plainPort, "127.0.0.1"), startedAt, "connect", (s) =>
          s.write("GET /livez HTTP/1.1\r\nHost: e2e\r\nConnection: keep-alive\r\n\r\n"),
        ),
        watch(connect(longIdlePort, "127.0.0.1"), startedAt, "connect", () => {}),
      ]);

      for (const [name, probe] of Object.entries({ silent, stalledHandshake, silentAfterHandshake, silentUnderLongIdle })) {
        // A probe that never got going (a TLS handshake that never
        // completed) would be closed for some other reason than its own.
        expect(probe.ready, `${name} never connected`).toBe(true);
        expect(probe.closedAfterMs, `${name} was never closed`).not.toBeNull();
        expect(probe.closedAfterMs!, name).toBeGreaterThanOrEqual(NEW_CONNECTION_TIMEOUT_MS - 1_000);
        expect(probe.closedAfterMs!, name).toBeLessThan(NEW_CONNECTION_TIMEOUT_MS + 10_000);
      }
      expect(idleKeepAlive.received).toContain("HTTP/1.1 200");
      expect(idleKeepAlive.closedAfterMs, "the idle keep-alive connection was closed").toBeNull();
    },
    OBSERVE_MS + 30_000,
  );

  test("within a shorter idle_timeout_secs, on a TLS listener too", async () => {
    const plainPort = Number(new URL(shortIdleApp!.proxyUrl).port);
    const tlsPort = Number(new URL(shortIdleApp!.proxyUrls[1]).port);
    const startedAt = Date.now();
    const probes = await Promise.all([
      watch(connect(plainPort, "127.0.0.1"), startedAt, "connect", () => {}),
      // Connected to the TLS port and never sent a ClientHello.
      watch(connect(tlsPort, "127.0.0.1"), startedAt, "connect", () => {}),
    ]);
    for (const [i, probe] of probes.entries()) {
      expect(probe.ready, `probe ${i} never connected`).toBe(true);
      expect(probe.closedAfterMs, `probe ${i} was never closed`).not.toBeNull();
      expect(probe.closedAfterMs!, `probe ${i}`).toBeGreaterThanOrEqual(SHORT_IDLE_S * 1000 - 500);
      expect(probe.closedAfterMs!, `probe ${i}`).toBeLessThan(SHORT_IDLE_S * 1000 + 5_000);
    }
  }, OBSERVE_MS + 30_000);
});
