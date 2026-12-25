import { createServer, type Server } from "node:net";
import { afterEach, describe, expect, test } from "vitest";
import { pickFreePorts, spawnApp, suiteThreadPerCore, type SpawnedApp } from "../harness/index.js";
import { waitForReady } from "../harness/app.js";

// A listener whose address is taken stops the gateway at start, with an
// error naming the listener and the address. It used to be decided by a
// race: an address was probed, released, and bound again in the listener's
// own task, so the gateway sometimes came up without its metrics endpoint
// and reported the failure only when it was shut down. The debug listener is
// optional and never stops the gateway.
//
// File mode throughout: none of this involves the configuration source.

// The original failure hit one start in ten, so one start proves nothing.
const STARTS = 40;
const PARALLEL = 8;

const RESOURCES = '_format_version: "2"\nmodels: []\n';

interface Addrs {
  proxy: string;
  metrics: string;
  admin?: string;
  debug?: string;
}

describe("listener address conflicts at startup", () => {
  const apps: SpawnedApp[] = [];
  const holders: Server[] = [];

  afterEach(async () => {
    await Promise.all(apps.splice(0).map((a) => a.exit()));
    await Promise.all(
      holders.splice(0).map((s) => new Promise<void>((resolve) => s.close(() => resolve()))),
    );
  });

  async function start(addrs: Addrs, extraEnv: Record<string, string> = {}): Promise<SpawnedApp> {
    const app = await spawnApp({
      resourcesFile: RESOURCES,
      awaitListeners: false,
      admin: addrs.admin !== undefined,
      extraEnv: { ...(addrs.admin ? { AISIX_ADMIN__ADDR: addrs.admin } : {}), ...extraEnv },
      extra: {
        // `extra` replaces the whole block, the suite's serving mode included.
        proxy: {
          addr: addrs.proxy,
          ...(suiteThreadPerCore !== undefined ? { thread_per_core: suiteThreadPerCore } : {}),
        },
        observability: {
          log_level: "info",
          metrics: { prometheus: { enabled: true, addr: addrs.metrics } },
          debug: addrs.debug ? { enabled: true, addr: addrs.debug } : { enabled: false },
        },
      },
    });
    apps.push(app);
    return app;
  }

  async function holdPort(): Promise<number> {
    const server = createServer((socket) => socket.destroy());
    holders.push(server);
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", resolve);
    });
    return (server.address() as { port: number }).port;
  }

  async function expectRefusedStart(app: SpawnedApp, message: string): Promise<void> {
    await app.waitForExit();
    expect(app.exitCode()).toBe(1);
    // The exit can be seen before the last of the output is read. The prefix
    // tells a refusal at start from a listener task's later failure, which
    // reads "Error: proxy serve error: ...".
    await expect.poll(() => app.output()).toContain(`Error: ${message}`);
  }

  /** Runs `attempt` STARTS times, a few at once. */
  async function repeatedly(attempt: () => Promise<void>): Promise<void> {
    for (let done = 0; done < STARTS; done += PARALLEL) {
      await Promise.all(Array.from({ length: PARALLEL }, attempt));
    }
  }

  test("proxy and metrics on one address never start", { timeout: 120_000 }, async () => {
    await repeatedly(async () => {
      const [port] = await pickFreePorts(1);
      const addr = `127.0.0.1:${port}`;
      const app = await start({ proxy: addr, metrics: addr });
      await expectRefusedStart(app, `proxy listener bind ${addr} failed`);
    });
  });

  test("admin and metrics on one address never start", async () => {
    const [proxy, shared] = await pickFreePorts(2);
    const addr = `127.0.0.1:${shared}`;
    const app = await start({ proxy: `127.0.0.1:${proxy}`, metrics: addr, admin: addr });
    await expectRefusedStart(app, `metrics listener bind ${addr} failed`);
  });

  for (const label of ["proxy", "metrics", "admin"] as const) {
    test(`the ${label} address held by another process stops the start`, async () => {
      const [proxy, metrics, admin] = await pickFreePorts(3);
      const addrs = {
        proxy: `127.0.0.1:${proxy}`,
        metrics: `127.0.0.1:${metrics}`,
        admin: `127.0.0.1:${admin}`,
        [label]: `127.0.0.1:${await holdPort()}`,
      };
      const app = await start(addrs);
      await expectRefusedStart(app, `${label} listener bind ${addrs[label]} failed`);
    });
  }

  for (const shared of ["proxy", "metrics"] as const) {
    test(
      `the debug listener gives way on the ${shared} address`,
      { timeout: 120_000 },
      async () => {
        await repeatedly(async () => {
          const [proxy, metrics] = await pickFreePorts(2);
          const addrs = { proxy: `127.0.0.1:${proxy}`, metrics: `127.0.0.1:${metrics}` };
          const app = await start({ ...addrs, debug: addrs[shared] });
          await waitForReady(`http://${addrs.proxy}/livez`, 10_000);
          await waitForReady(`http://${addrs.metrics}/metrics`, 10_000);
          await expect.poll(() => app.output()).toContain("debug listener bind failed");
          await app.exit();
        });
      },
    );
  }

  async function startOverlapping(threadPerCore: boolean): Promise<[SpawnedApp, number]> {
    const [port, metrics] = await pickFreePorts(2);
    const app = await spawnApp({
      resourcesFile: RESOURCES,
      awaitListeners: false,
      extra: {
        proxy: {
          addr: `127.0.0.1:${port}`, // required, and ignored beside `listeners`
          thread_per_core: threadPerCore,
          ...(threadPerCore ? { workers: 2 } : {}),
          listeners: [{ addr: `0.0.0.0:${port}` }, { addr: `127.0.0.1:${port}` }],
        },
        observability: {
          log_level: "info",
          metrics: { prometheus: { enabled: true, addr: `127.0.0.1:${metrics}` } },
          debug: { enabled: false },
        },
      },
    });
    apps.push(app);
    return [app, port];
  }

  test("overlapping proxy listeners start under thread-per-core", async () => {
    const [, port] = await startOverlapping(true);
    await waitForReady(`http://127.0.0.1:${port}/livez`, 10_000);
  });

  test("overlapping proxy listeners are refused before any of them binds otherwise", async () => {
    const [app, port] = await startOverlapping(false);
    await expectRefusedStart(app, `proxy listener bind 127.0.0.1:${port} failed`);
  });

  // Nothing joins this task before shutdown, so the log is the only sign.
  test("a listener that fails after its bind is logged while the gateway runs", async () => {
    const [proxy, metrics, admin] = await pickFreePorts(3);
    const app = await start(
      {
        proxy: `127.0.0.1:${proxy}`,
        metrics: `127.0.0.1:${metrics}`,
        admin: `127.0.0.1:${admin}`,
      },
      {
        AISIX_ADMIN__TLS__CERT_FILE: "/nonexistent/admin.crt",
        AISIX_ADMIN__TLS__KEY_FILE: "/nonexistent/admin.key",
      },
    );
    await expect.poll(() => app.output(), { timeout: 10_000 }).toMatch(/ERROR.*listener stopped.*admin\.tls/);
    await waitForReady(`http://127.0.0.1:${proxy}/livez`, 10_000);
  });
});
