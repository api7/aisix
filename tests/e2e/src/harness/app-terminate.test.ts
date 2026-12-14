import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, test, vi } from "vitest";

const dirs: string[] = [];

afterEach(async () => {
  vi.unstubAllEnvs();
  vi.resetModules();
  await Promise.all(dirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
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
  return spawnApp({ resourcesFile: '_format_version: "2"\n', awaitListeners: false });
}

// A restart spec stop()s a gateway and later exit()s it to reclaim its tmp
// dir. A child that ended by a signal has exitCode null, so a check on
// exitCode alone re-signals it and waits for an `exit` event that already
// fired — an afterAll that never returns.
test.each([
  ["ignores SIGTERM and is SIGKILLed", 'process.on("SIGTERM", () => {});'],
  ["dies to SIGTERM", ""],
])("exit() after stop() returns when the gateway %s", async (_, handler) => {
  const app = await fakeGateway(`${handler}\nsetInterval(() => {}, 1000);`);
  await app.stop();
  const started = Date.now();
  await app.exit();
  await app.waitForExit(100);
  expect(Date.now() - started).toBeLessThan(1_000);
}, 15_000);
