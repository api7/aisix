import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (#519 B.2): per-exporter `sample_rate` + content capture for
// kind=otlp_http.
//
//   1. Defaults unchanged — an exporter with neither knob ships spans
//      for every request and never carries prompt/response content.
//   2. `content_mode: full` attaches the captured chat as the GenAI
//      conventions' structured `gen_ai.input.messages` /
//      `gen_ai.output.messages`; a capture cut to `content_max_bytes` cannot
//      be a well-formed message list, so it rides `aisix.content.prompt`
//      with `aisix.content_truncated` instead.
//   3. `sample_rate: 0` ships nothing; the same traffic against a
//      rate-1.0 exporter (positive control) ships spans — proving the
//      absence was the sampler, not a broken pipeline.
//   4. The rate in force when a request arrives holds until it ends, in
//      both directions: a stream in flight is neither exported by a rate
//      raised meanwhile nor lost to one lowered meanwhile.

const callerKey = (route: string) => `sk-${route}-caller-PLAINTEXT`;
const PROVIDER_SECRET = "sk-mock-otlp-knobs";

interface OtlpReceiver {
  url: string;
  spanAttrs: Array<Record<string, string>>;
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spanAttrs: Array<Record<string, string>> = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      try {
        const body = JSON.parse(raw);
        for (const rs of body.resourceSpans ?? []) {
          for (const ss of rs.scopeSpans ?? []) {
            for (const span of ss.spans ?? []) {
              const attrs: Record<string, string> = {};
              for (const a of span.attributes ?? []) {
                const v = a.value ?? {};
                attrs[a.key] =
                  v.stringValue ?? String(v.intValue ?? v.boolValue ?? "");
              }
              spanAttrs.push(attrs);
            }
          }
        }
      } catch {
        // ignore malformed bodies — assertions fail on missing spans
      }
      res.statusCode = 200;
      res.end("{}");
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}/v1/traces`,
    spanAttrs,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

/** A model of its own on `upstream`, and a key that may call it. */
async function seedRouting(seed: SeedClient, upstream: OpenAiUpstream, route = "otlp-knobs") {
  const pk = await seed.createProviderKey({
    display_name: `${route}-pk`,
    api_key: PROVIDER_SECRET,
    api_base: `${upstream.baseUrl}/v1`,
  });
  await seed.createModel({
    display_name: `${route}-model`,
    provider: "openai",
    model_name: "gpt-4o-mini",
    provider_key_id: pk.id,
  });
  await seed.createApiKey({
    key_hash: createHash("sha256").update(callerKey(route)).digest("hex"),
    allowed_models: [`${route}-model`],
  });
}

async function chat(
  app: SpawnedApp,
  content: string,
  { route = "otlp-knobs", stream = false } = {},
) {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${callerKey(route)}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({
      model: `${route}-model`,
      messages: [{ role: "user", content }],
      ...(stream ? { stream: true, seed: 7 } : {}),
    }),
  });
}

async function waitForSpan(
  recv: OtlpReceiver,
  predicate: (attrs: Record<string, string>) => boolean,
  timeoutMs = 10_000,
): Promise<Record<string, string>> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const hit = recv.spanAttrs.find(predicate);
    if (hit) return hit;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(
    `no matching OTLP span recorded within timeout; ${recv.spanAttrs.length} spans seen; ` +
      `sample keys: ${JSON.stringify(recv.spanAttrs.slice(0, 2).map((a) => Object.keys(a)))}; ` +
      `prompts: ${JSON.stringify(recv.spanAttrs.slice(0, 3).map((a) => a["gen_ai.input.messages"] ?? a["aisix.content.prompt"]))}`,
  );
}

describe("otlp exporter knobs e2e (#519 B.2): sample_rate + content capture", () => {
  let etcdReachable = false;
  let upstream: OpenAiUpstream | undefined;
  const apps: SpawnedApp[] = [];
  const receivers: OtlpReceiver[] = [];

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream();
  });

  afterAll(async () => {
    await Promise.all(apps.map((a) => a.exit()));
    await Promise.all(receivers.map((r) => r.close()));
    await upstream?.close();
  });

  test(
    "defaults unchanged: knobless exporter ships every span, no content",
    async (ctx) => {
      if (!etcdReachable || !upstream) {
        ctx.skip();
        return;
      }
      const otlp = await startOtlpReceiver();
      receivers.push(otlp);
      const app = await spawnApp();
      apps.push(app);
      const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
      await seed.createObservabilityExporter({
        name: "otlp-defaults",
        enabled: true,
        kind: "otlp_http",
        endpoint: otlp.url,
      });
      await seedRouting(seed, upstream);
      await waitConfigPropagation(async () => {
        try {
          const r = await chat(app, "default-probe");
          await r.text();
          return r.status === 200;
        } catch {
          return false;
        }
      });

      const span = await waitForSpan(otlp, (a) => "gen_ai.operation.name" in a);
      for (const key of [
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "aisix.content.prompt",
        "aisix.content.response",
        "gen_ai.prompt",
        "gen_ai.completion",
      ]) {
        expect(span[key], key).toBeUndefined();
      }
    },
    60_000,
  );

  test(
    "content_mode=full attaches prompt/completion, truncated to content_max_bytes",
    async (ctx) => {
      if (!etcdReachable || !upstream) {
        ctx.skip();
        return;
      }
      const otlp = await startOtlpReceiver();
      receivers.push(otlp);
      const app = await spawnApp();
      apps.push(app);
      const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
      await seed.createObservabilityExporter({
        name: "otlp-full",
        enabled: true,
        kind: "otlp_http",
        endpoint: otlp.url,
        content_mode: "full",
        // The captured prompt is the serialized request JSON (model +
        // messages wrapper ≈ 60 bytes before the user text), so the cap
        // must leave room for the probe to stay visible untruncated.
        content_max_bytes: 200,
      });
      await seedRouting(seed, upstream);
      await waitConfigPropagation(async () => {
        try {
          const r = await chat(app, "content-probe");
          await r.text();
          return r.status === 200;
        } catch {
          return false;
        }
      });

      // Short prompt: captured whole, so it is reported in the conventions'
      // message schema — never the retired flat `gen_ai.prompt`.
      const shortSpan = await waitForSpan(
        otlp,
        (a) => (a["gen_ai.input.messages"] ?? "").includes("content-probe"),
      );
      expect(JSON.parse(shortSpan["gen_ai.input.messages"])).toEqual([
        { role: "user", parts: [{ type: "text", content: "content-probe" }] },
      ]);
      const output = JSON.parse(shortSpan["gen_ai.output.messages"]);
      expect(output).toHaveLength(1);
      expect(output[0].role).toBe("assistant");
      expect(output[0].parts[0].type).toBe("text");
      expect(typeof output[0].finish_reason).toBe("string");
      expect(shortSpan["aisix.content_truncated"]).toBeUndefined();
      expect(shortSpan["gen_ai.prompt"]).toBeUndefined();
      expect(shortSpan["aisix.content.prompt"]).toBeUndefined();

      // Oversized prompt: captured but cut at the 200-byte cap.
      const long = "long-content-".repeat(40); // ~520 bytes
      const res = await chat(app, long);
      expect(res.status).toBe(200);
      await res.text();
      const longSpan = await waitForSpan(
        otlp,
        (a) =>
          (a["aisix.content.prompt"] ?? "").includes("long-content-") &&
          a["aisix.content_truncated"] === "true",
      );
      expect(longSpan["aisix.content.prompt"].length).toBeLessThanOrEqual(200);
      expect(longSpan["gen_ai.input.messages"]).toBeUndefined();
    },
    60_000,
  );

  test(
    "sample_rate=0 ships nothing while a rate-1.0 exporter ships the same traffic",
    async (ctx) => {
      if (!etcdReachable || !upstream) {
        ctx.skip();
        return;
      }
      const otlpZero = await startOtlpReceiver();
      const otlpAll = await startOtlpReceiver();
      receivers.push(otlpZero, otlpAll);
      const app = await spawnApp();
      apps.push(app);
      const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
      await seed.createObservabilityExporter({
        name: "otlp-sample-zero",
        enabled: true,
        kind: "otlp_http",
        endpoint: otlpZero.url,
        sample_rate: 0,
      });
      await seed.createObservabilityExporter({
        name: "otlp-sample-all",
        enabled: true,
        kind: "otlp_http",
        endpoint: otlpAll.url,
        sample_rate: 1.0,
      });
      await seedRouting(seed, upstream);
      await waitConfigPropagation(async () => {
        try {
          const r = await chat(app, "sampling-probe");
          await r.text();
          return r.status === 200;
        } catch {
          return false;
        }
      });

      for (let i = 0; i < 5; i++) {
        const r = await chat(app, `sampling-probe-${i}`);
        expect(r.status).toBe(200);
        await r.text();
      }

      // Positive control first: the rate-1.0 exporter saw the traffic …
      await waitForSpan(otlpAll, (a) => "aisix.request_id" in a, 15_000);
      // … so the rate-0 silence is the sampler, not a dead pipeline.
      expect(otlpZero.spanAttrs).toHaveLength(0);
    },
    60_000,
  );

  test(
    "a rate edited during a stream applies to later requests only",
    async (ctx) => {
      if (!etcdReachable || !upstream) {
        ctx.skip();
        return;
      }
      let finish!: () => void;
      const finished = new Promise<void>((resolve) => (finish = resolve));
      const chunk = (delta: object, finish_reason: string | null) =>
        JSON.stringify({
          id: "chatcmpl-held", object: "chat.completion.chunk", created: 1, model: "gpt-4o-mini",
          choices: [{ index: 0, delta, finish_reason }],
        });
      const held = await startOpenAiUpstream({
        streamEvents: [
          chunk({ role: "assistant", content: "held " }, null),
          chunk({ content: "answer" }, null),
          chunk({}, "stop"),
          "[DONE]",
        ],
        afterFirstEvent: finished,
      });
      const [raised, lowered] = [await startOtlpReceiver(), await startOtlpReceiver()];
      receivers.push(raised, lowered);
      const app = await spawnApp();
      apps.push(app);
      try {
        const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
        const exporter = (name: string, recv: OtlpReceiver, sample_rate: number) =>
          seed.createObservabilityExporter({
            name, enabled: true, kind: "otlp_http", endpoint: recv.url, sample_rate, content_mode: "full",
          });
        const up = await exporter("otlp-raised", raised, 0);
        const down = await exporter("otlp-lowered", lowered, 1);
        await seedRouting(seed, held, "otlp-held");
        const live = (route: string) => {
          const probe = new ProxyClient(app.proxyUrl, callerKey(route));
          return waitConfigPropagation(async () => (await probe.listModels()).status === 200);
        };
        // Written last, so everything before it is live once it answers.
        await seedRouting(seed, upstream, "otlp-before");
        await live("otlp-before");

        const stream = await chat(app, "in flight while the rates change", {
          route: "otlp-held", stream: true,
        });
        expect(stream.status).toBe(200);
        const streamed = stream.headers.get("x-aisix-request-id")!;
        const reader = stream.body!.getReader();
        await reader.read();

        await seed.update("observability_exporters", up.id, { ...up.value, sample_rate: 1 });
        await seed.update("observability_exporters", down.id, { ...down.value, sample_rate: 0 });
        await seedRouting(seed, upstream, "otlp-after");
        await live("otlp-after");

        finish();
        while (!(await reader.read()).done);
        const of = (id: string) => (a: Record<string, string>) => a["aisix.request_id"] === id;
        const span = await waitForSpan(lowered, (a) => of(streamed)(a) && "gen_ai.input.messages" in a);
        expect(span["gen_ai.input.messages"]).toContain("in flight while the rates change");
        expect(span["gen_ai.output.messages"]).toContain("held answer");
        expect(span["gen_ai.request.seed"]).toBe("7");

        const last = await chat(app, "after the stream", { route: "otlp-after" });
        await last.text();
        const lastId = last.headers.get("x-aisix-request-id")!;
        await waitForSpan(raised, of(lastId));
        // Stopping sends what is still queued, so what is missing now never comes.
        await app.stop();
        expect(raised.spanAttrs.some(of(streamed))).toBe(false);
        expect(lowered.spanAttrs.some(of(lastId))).toBe(false);
      } finally {
        finish();
        await held.close();
      }
    },
    60_000,
  );
});
