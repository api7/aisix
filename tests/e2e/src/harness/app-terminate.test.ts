import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, test, vi } from "vitest";

const dirs: string[] = [];
const apps: Array<{ exit(): Promise<void> }> = [];

afterEach(async () => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  const exits = await Promise.allSettled(apps.splice(0).map((app) => app.exit()));
  vi.resetModules();
  const removals = await Promise.allSettled(dirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
  const failed = [...exits, ...removals].flatMap((r) => (r.status === "rejected" ? [r.reason] : []));
  if (failed.length > 0) throw new AggregateError(failed, "teardown failed");
});

async function fakeGateway(source: string) {
  const dir = await mkdtemp(join(tmpdir(), "aisix-harness-terminate-"));
  dirs.push(dir);
  const executable = join(dir, "process.cjs");
  await writeFile(executable, `#!/usr/bin/env node\n${source}`);
  await chmod(executable, 0o755);
  vi.stubEnv("AISIX_BIN", executable);
  vi.resetModules();
  const { spawnApp } = await import("./app.js");
  // No listener to wait for: the fake only has to be a running process.
  const app = await spawnApp({ resourcesFile: '_format_version: "2"\n', awaitListeners: false });
  apps.push(app);
  return app;
}

// A restart spec stop()s a gateway and later exit()s it to reclaim its tmp
// dir. A child that ended by a signal has exitCode null, so a check on
// exitCode alone re-signals it and waits for an `exit` event that already
// fired — an afterAll that never returns.
test.each([
  ["ignores SIGTERM and is SIGKILLed", 'process.on("SIGTERM", () => {});', "SIGKILL"],
  ["dies to SIGTERM", "", "SIGTERM"],
])("exit() after stop() returns when the gateway %s", async (_, handler, endedBy) => {
  const app = await fakeGateway(
    `${handler}\nrequire("node:fs").writeFileSync(2, "ready\\n");\nsetInterval(() => {}, 1000);`,
  );
  // SIGTERM sent before the fake has installed its handler would kill it
  // by default and never reach the SIGKILL path.
  await vi.waitFor(() => expect(app.output()).toContain("ready"), { timeout: 5_000 });
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  await app.stop();
  const started = Date.now();
  await app.exit();
  await app.waitForExit(100);
  expect(Date.now() - started).toBeLessThan(1_000);
  expect(warn.mock.calls.some(([m]) => String(m).includes("sending SIGKILL"))).toBe(endedBy === "SIGKILL");
}, 15_000);
