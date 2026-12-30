import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitStatusConfigSynced,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER_PLAINTEXT = "sk-least-busy-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function okBody(content: string) {
  return {
    id: `cmpl-${content}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "gpt-4o-mini",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
}

describe("least-busy (least_busy) routing e2e", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  async function createOpenAiModel(
    displayName: string,
    upstream: OpenAiUpstream,
    extra: Record<string, unknown> = {},
  ): Promise<void> {
    if (!seed) throw new Error("seed client not initialized");
    const providerKey = await seed.createProviderKey({
      display_name: `${displayName}-pk`,
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: displayName,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: providerKey.id,
      ...extra,
    });
  }

  function client(): OpenAI {
    return new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app?.proxyUrl}/v1`,
      maxRetries: 0,
    });
  }

  test("routes away from an in-flight target to the idle one", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    // Target A responds slowly, so a request to it stays in flight; B is fast.
    const slow = await startOpenAiUpstream({
      responseDelayMs: 800,
      nonStreamBody: okBody("a-served"),
    });
    const fast = await startOpenAiUpstream({ nonStreamBody: okBody("b-served") });
    upstreams.push(slow, fast);

    await createOpenAiModel("busy-a", slow);
    await createOpenAiModel("busy-b", fast);
    await seed.createModel({
      display_name: "busy-virtual",
      routing: {
        strategy: "least_busy",
        targets: [{ model: "busy-a" }, { model: "busy-b" }],
      },
    });

    const c = client();
    // Gate on the virtual dispatching through the DP snapshot. The probe (both
    // targets idle → declaration order) lands on A and completes before we
    // proceed, so its transient in-flight count is released.
    await waitConfigPropagation(async () => {
      try {
        const p = await c.chat.completions.create({
          model: "busy-virtual",
          messages: [{ role: "user", content: "warmup" }],
        });
        return ["a-served", "b-served"].includes(
          p.choices[0]?.message.content ?? "",
        );
      } catch {
        return false;
      }
    });

    const slowBase = slow.receivedRequests.length;
    const fastBase = fast.receivedRequests.length;

    // Fire a request that lands on A (both idle → declaration order) and stays
    // in flight because A is slow. Do NOT await it yet.
    const inflight = c.chat.completions.create({
      model: "busy-virtual",
      messages: [{ role: "user", content: "occupy-a" }],
    });
    // Give it time to reach A and raise A's in-flight count.
    await new Promise((r) => setTimeout(r, 200));

    // A now has 1 in-flight, B has 0 → least_busy routes this request to B.
    const diverted = await c.chat.completions.create({
      model: "busy-virtual",
      messages: [{ role: "user", content: "should-divert-to-b" }],
    });
    expect(diverted.choices[0]?.message.content).toBe("b-served");

    const first = await inflight;
    expect(first.choices[0]?.message.content).toBe("a-served");

    // A took only the occupy request; B took the diverted one.
    expect(slow.receivedRequests.length - slowBase).toBe(1);
    expect(fast.receivedRequests.length - fastBase).toBe(1);
  });

  test("counts a stream from the moment it is sent, not from its first chunk", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const event = JSON.stringify({
      id: "c",
      object: "chat.completion.chunk",
      created: 1,
      model: "gpt-4o-mini",
      choices: [{ index: 0, delta: { content: "ok" }, finish_reason: "stop" }],
    });
    let answer!: () => void;
    const respondAfter = new Promise<void>((resolve) => (answer = resolve));
    const targets = await Promise.all(
      [0, 1].map(() =>
        startOpenAiUpstream({ streamEvents: [event, "[DONE]"], respondAfter }),
      ),
    );
    upstreams.push(...targets);
    for (const [i, upstream] of targets.entries()) {
      await createOpenAiModel(`busy-stream-${i}`, upstream);
    }
    await seed.createModel({
      display_name: "busy-stream",
      routing: {
        strategy: "least_busy",
        targets: [{ model: "busy-stream-0" }, { model: "busy-stream-1" }],
      },
    });
    await waitStatusConfigSynced(app.metricsUrl, seed);
    const stream = async () => {
      const chunks = await client().chat.completions.create({
        model: "busy-stream",
        messages: [{ role: "user", content: "hi" }],
        stream: true,
      });
      for await (const _ of chunks);
    };
    const received = () => targets.reduce((n, u) => n + u.receivedRequests.length, 0);
    const streams = [];
    for (const sent of [1, 2]) {
      streams.push(stream());
      await waitConfigPropagation(async () => received() === sent);
    }
    answer();
    await Promise.all(streams);
    expect(targets.map((u) => u.receivedRequests.length)).toEqual([1, 1]);
  });
});
