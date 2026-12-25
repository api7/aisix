import { defineConfig } from "vitest/config";

import { forkBudget } from "./src/harness/forks.js";
import { DurationSequencer, ShardReporter } from "./src/harness/shard-plan.js";

// CI asks for a shard report (see ShardReporter); naming any reporter drops
// vitest's defaults, so they are listed again alongside it.
const reporters = process.env.E2E_SHARD_REPORT
  ? {
      reporters: [
        "default",
        ...(process.env.GITHUB_ACTIONS === "true" ? ["github-actions"] : []),
        new ShardReporter(),
      ],
    }
  : {};

export default defineConfig({
  test: {
    // Fails the run when a configured etcd is not answering. Case files
    // skip themselves when etcd is unreachable, which with four clusters
    // means a dead one silently drops the quarter of the suite bound to
    // it while the leg still reports green.
    globalSetup: "./src/harness/global-setup.ts",
    // Keeps mock servers from closing idle connections under the gateway.
    setupFiles: "./src/harness/mock-keepalive.ts",

    // E2E tests spin up the aisix binary, so what bounds concurrency is
    // the shared infrastructure underneath. CPU is the thing to suspect
    // first if the wall-clock assertions in audio-timeout /
    // ttft-first-frame / per-attempt-telemetry start flaking — each
    // fork's gateway sizes its proxy pool to the whole machine, so four
    // forks put appreciably more threads on the same cores than two.
    // Measured over three CI runs at four forks, those three files pass
    // with stable timings (audio-timeout 1283/1409/1543ms against a
    // 2800ms bound, ttft-first-frame 24.59/24.65/24.65s); if that stops
    // holding, lower the budget rather than widening the assertions.
    // Both constraints that forced two forks are removed at the source
    // rather than by serialising:
    //
    //   - ports: harness/ports.ts carves a disjoint port range per fork
    //     off VITEST_POOL_ID, so no two forks can be issued the same one.
    //
    //   - etcd watch dispatch: every file's `aisix` opened watches
    //     against ONE shared etcd, and at 4 forks over 20+ files the
    //     dispatch latency for the last resource of a write batch blew
    //     past even a 10s `waitConfigPropagation` (#157, still flaky
    //     after the budget bump). harness/etcd.ts now gives each fork
    //     its own cluster from AISIX_E2E_ETCD_ENDPOINTS, which is what
    //     CI sets; the watchers per cluster go back to what they were
    //     at two forks.
    //
    // The cap is DERIVED (see forkBudget) rather than written down next
    // to the endpoint list, so a shortened list cannot silently double
    // forks onto one cluster and bring #157 back.
    pool: "forks",
    maxWorkers: forkBudget(),
    testTimeout: 60_000,
    hookTimeout: 60_000,
    // Tests marked concurrent mostly wait for an exporter's one-second flush,
    // so how many share a flush decides how long their file takes.
    maxConcurrency: 20,
    globals: false,
    // `--shard` splits by recorded duration when CI supplies timings.
    sequence: { sequencer: DurationSequencer },
    ...reporters,
    coverage: {
      provider: "v8",
      reporter: ["text", "lcov"],
      reportsDirectory: "coverage",
    },
  },
});
