import { describe, expect, test } from "vitest";

import { longestFirst, planShards } from "./shard-plan.js";

const files = Array.from({ length: 41 }, (_, i) => `src/cases/f${i}.test.ts`);
const timings = Object.fromEntries(files.map((f, i) => [f, ((i * 7919) % 13) * 1000 + 500]));

describe("e2e shard plan", () => {
  test("puts every file in exactly one shard, including files with no timing", () => {
    const added = ["src/cases/new-a.test.ts", "src/cases/new-b.test.ts"];
    const plan = planShards([...files, ...added], timings, 4);
    expect(plan).toHaveLength(4);
    expect(plan.flat().sort()).toEqual([...files, ...added].sort());
  });

  test("ignores files that no longer exist", () => {
    const plan = planShards(files.slice(1), timings, 4);
    expect(plan.flat().sort()).toEqual(files.slice(1).sort());
  });

  test("is the same plan whatever order the files arrive in", () => {
    const shuffled = [...files].reverse();
    shuffled.push(shuffled.shift()!);
    expect(planShards(shuffled, timings, 4)).toEqual(planShards(files, timings, 4));
  });

  test("balances recorded duration across shards", () => {
    const load = (shard: string[]) => shard.reduce((sum, f) => sum + timings[f], 0);
    const loads = planShards(files, timings, 4).map(load);
    expect(Math.max(...loads) - Math.min(...loads)).toBeLessThanOrEqual(
      Math.max(...Object.values(timings)),
    );
  });

  test("starts files with no timing first, spread over the shards", () => {
    const added = ["src/cases/new-a.test.ts", "src/cases/new-b.test.ts"];
    const all = [...files, ...added];
    expect(longestFirst(all, timings).slice(0, 2)).toEqual(added);
    const holding = planShards(all, timings, 4).filter((shard) => shard.some((f) => added.includes(f)));
    expect(holding).toHaveLength(2);
  });
});
