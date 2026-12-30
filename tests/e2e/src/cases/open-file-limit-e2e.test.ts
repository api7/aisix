import { connect, type Socket } from "node:net";
import { afterEach, describe, expect, test } from "vitest";
import { scrapeMetrics, spawnApp, waitForLogLine, type SpawnedApp } from "../harness/index.js";

// E2E: the open-file limit the gateway runs under. A container starts with a
// soft limit far below its hard one (Docker: 1024 of 524288), and every
// connection takes a descriptor, so the gateway raises the soft limit to the
// hard one at startup. When it does run out, it says so in the log.

const RESOURCES = '_format_version: "2"\n';

describe("open-file limit", () => {
  let app: SpawnedApp | undefined;
  const sockets: Socket[] = [];

  afterEach(async () => {
    for (const s of sockets.splice(0)) s.destroy();
    await app?.exit();
    app = undefined;
  });

  /** `n` connections that send nothing, once the kernel has completed them. */
  async function openConnections(url: string, n: number) {
    const { hostname, port } = new URL(url);
    await Promise.all(
      Array.from(
        { length: n },
        () =>
          new Promise<void>((resolve, reject) => {
            const socket = connect(Number(port), hostname, () => resolve());
            socket.once("error", reject);
            sockets.push(socket);
          }),
      ),
    );
  }

  const maxFds = async () =>
    (await scrapeMetrics(app!.metricsUrl)).find((s) => s.name === "process_max_fds")?.value;

  test("a low soft limit is raised to the hard one, and connections past it are served", async () => {
    app = await spawnApp({
      resourcesFile: RESOURCES,
      openFiles: { soft: 256, hard: 4096 },
      logLevel: "info",
    });
    const line = await waitForLogLine(app, (l) => l.includes("open-file limit"), "the limit line");
    expect(line).toMatch(/\b256\b/);
    expect(line).toMatch(/\b4096\b/);
    expect(await maxFds()).toBe(4096);

    await openConnections(app.proxyUrl, 600);
    const res = await fetch(`${app.proxyUrl}/livez`, { signal: AbortSignal.timeout(3_000) });
    expect(res.status).toBe(200);
  });

  test("running out of descriptors is warned about once, with the limit", async () => {
    app = await spawnApp({ resourcesFile: RESOURCES, openFiles: { soft: 200, hard: 200 } });
    await openConnections(app.proxyUrl, 300);
    const exhausted = (l: string) => l.includes("WARN") && l.includes("out of file descriptors");
    const line = await waitForLogLine(app, exhausted, "the exhaustion warning");
    expect(line).toMatch(/\b200\b/);
    // The listener keeps failing to accept for as long as they are held.
    await new Promise((r) => setTimeout(r, 1_000));
    expect(app.output().split("\n").filter(exhausted)).toHaveLength(1);

    for (const s of sockets.splice(0)) s.destroy();
    const res = await fetch(`${app.proxyUrl}/livez`, { signal: AbortSignal.timeout(5_000) });
    expect(res.status).toBe(200);
  });
});
