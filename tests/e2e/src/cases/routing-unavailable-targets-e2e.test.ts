import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  AdminClient,
  EtcdClient,
  ProxyClient,
  SeedClient,
  awaitWindowHeadroom,
  completeLines,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// Which targets of a model group a request may reach when some of them
// cannot serve: a target that is cooling down takes no `max_fallbacks` slot,
// one that is not configured leaves the others serving, and a group with
// nothing left answers for itself. A semantic router treats its targets alike.

const CALLER = "sk-routing-unavailable-targets";
const THRIFTY = "sk-routing-unavailable-targets-two-a-minute";
const once = (router: string, endpoint: string) => `sk-once-${router}-${endpoint}`;
// Targets no request can be served by: absent, on an absent key, or of a kind
// a router does not dispatch to.
const UNSERVABLE = ["ghost", "keyless", "embedder", "router"];
const STRATEGIES = ["failover", "round_robin", "least_latency", "least_busy", "least_cost"];

/**
 * Answers by path. A model named `bad-*` fails with 503; every other one
 * serves with its own name as the text.
 */
async function startUpstream() {
  const calls: string[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const { model, input } = JSON.parse(raw) as { model: string; input?: string | string[] };
      calls.push(model);
      const reply = (status: number, body: unknown) => {
        res.writeHead(status, { "content-type": "application/json" });
        res.end(JSON.stringify(body));
      };
      if (model.startsWith("bad-")) {
        return reply(503, { error: { message: "overloaded", type: "server_error" } });
      }
      if (req.url!.endsWith("/embeddings")) {
        const inputs = Array.isArray(input) ? input : [input ?? ""];
        return reply(200, {
          object: "list", model,
          data: inputs.map((_, index) => ({ object: "embedding", index, embedding: [1, 0] })),
          usage: { prompt_tokens: 1, total_tokens: 1 },
        });
      }
      if (req.url!.endsWith("/responses")) {
        return reply(200, {
          id: "resp_1", object: "response", status: "completed", model,
          output: [{
            type: "message", id: "msg_1", role: "assistant", status: "completed",
            content: [{ type: "output_text", text: model, annotations: [] }],
          }],
          usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
        });
      }
      reply(200, {
        id: "cmpl-1", object: "chat.completion", created: 1, model,
        choices: [{ index: 0, message: { role: "assistant", content: model }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      });
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
    calls: (model: string) => calls.filter((m) => m === model).length,
    async close() {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

const messages = [{ role: "user", content: "hi" }];
const ENDPOINTS: Record<string, [string, Record<string, unknown>]> = {
  chat: ["/v1/chat/completions", { messages }],
  messages: ["/v1/messages", { messages, max_tokens: 16 }],
  responses: ["/v1/responses", { input: "hi" }],
  "count tokens": ["/v1/messages/count_tokens", { messages }],
  embeddings: ["/v1/embeddings", { input: "hi" }],
};
/** The endpoints a semantic router serves. */
const ROUTED: Record<string, [string, Record<string, unknown>]> = {
  chat: ENDPOINTS.chat!,
  "chat-stream": ["/v1/chat/completions", { messages, stream: true }],
  messages: ENDPOINTS.messages!,
  responses: ENDPOINTS.responses!,
  gemini: ["/v1beta/models/{model}:generateContent", { contents: [{ role: "user", parts: [{ text: "hi" }] }] }],
};

describe("model group targets that cannot serve", () => {
  let app: SpawnedApp | undefined;
  let admin: AdminClient | undefined;
  let upstream: Awaited<ReturnType<typeof startUpstream>> | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = await startUpstream();
    app = await spawnApp({ admin: false });
    admin = new AdminClient(app.adminUrl, app.adminKey, app.metricsUrl);
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "unavailable-pk", api_key: "sk-mock", api_base: upstream.url,
    });
    const direct = (name: string, extra: Record<string, unknown> = {}) =>
      seed.createModel({
        display_name: name, provider: "openai", model_name: name, provider_key_id: pk.id, ...extra,
      });
    const cools = (name: string, seconds = 120) =>
      direct(name, { cooldown: { enabled: true, default_seconds: seconds } });
    const group = (name: string, targets: string[], routing: Record<string, unknown> = {}) =>
      seed.createModel({
        display_name: name,
        routing: { strategy: "failover", retries: 0, targets: targets.map((model) => ({ model })), ...routing },
      });

    await direct("good");
    await direct("embedder", { embedding: { dimensions: 2 } });
    for (const name of ["keyless", "keyless-too"]) await direct(name, { provider_key_id: randomUUID() });

    for (const strategy of STRATEGIES) {
      await cools(`bad-slot-${strategy}`);
      await group(`slot-${strategy}`, [`bad-slot-${strategy}`, "good"], { strategy, max_fallbacks: 0 });
    }
    await cools("bad-first-budget");
    await direct("bad-second-budget", { cooldown: { enabled: false } });
    await direct("reserve");
    await group("one-fallback", ["bad-first-budget", "bad-second-budget", "reserve"], { max_fallbacks: 1 });
    await cools("bad-long", 300);
    await cools("bad-short", 60);
    await group("all-cooling", ["bad-long", "bad-short"]);
    await group("all-cooling-try", ["bad-long", "bad-short"], { when_all_unavailable: "try_anyway" });
    await cools("bad-sole");
    await group("sole", ["bad-sole"]);
    await cools("bad-routed-a");
    await cools("bad-routed-b");
    await group("routed-group", ["bad-routed-a", "bad-routed-b"]);
    await seed.createModel({
      display_name: "router",
      semantic: {
        embedding_model: "embedder", default: "good", match: { threshold: 0.5 },
        routes: [{ name: "only", target: "routed-group", examples: ["hi"] }],
      },
    });

    await group("some-missing", ["ghost", "keyless", "good"], { max_fallbacks: 0 });
    await group("ghosts", ["ghost", "keyless"]);
    await group("one-ghost", ["ghost"]);
    await group("one-keyless", ["keyless"]);
    await group("two-keyless", ["keyless", "keyless-too"]);

    const router = (name: string, target: string, fallback: string) =>
      seed.createModel({
        display_name: name,
        semantic: {
          embedding_model: "embedder", default: fallback, match: { threshold: 0.5 },
          routes: [{ name: "only", target, examples: ["hi"] }],
        },
      });
    for (const target of UNSERVABLE) await router(`router-to-${target}`, target, "good");
    await router("router-to-nothing", "ghost", "keyless");
    await seed.createModel({
      display_name: "undecided",
      semantic: {
        embedding_model: "ghost", default: "good", match: { threshold: 0.5 }, on_embedding_failure: "fail",
        routes: [{ name: "only", target: "good", examples: ["hi"] }],
      },
    });
    // A key whose provider the gateway has no adapter for.
    const noAdapter = await seed.createProviderKey({
      display_name: "no-adapter-pk", provider: "in-house", adapter: undefined,
      api_key: "sk-mock", api_base: upstream.url,
    });
    await direct("no-adapter", { provider_key_id: noAdapter.id });
    await router("router-to-no-adapter", "no-adapter", "no-adapter");
    await direct("minute-limited", { rate_limit: { rpm: 1 } });
    await direct("day-limited", { rate_limit: { rpd: 1 } });
    await group("limited", ["minute-limited", "day-limited"]);

    for (const [key, extra] of [
      [CALLER, {}],
      ...Object.keys(ROUTED).flatMap((endpoint) =>
        ["router-to-nothing", "router-to-no-adapter"].map(
          (name) => [once(name, endpoint), { rate_limit: { rpm: 1 } }] as const,
        )),
      [THRIFTY, { rate_limit: { rpm: 2 } }],
    ] as const) {
      await seed.createApiKey({
        key_hash: createHash("sha256").update(key).digest("hex"), allowed_models: ["*"], ...extra,
      });
    }
    const proxy = new ProxyClient(app.proxyUrl, THRIFTY);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  async function post(model: string, endpoint = "chat", extra: Record<string, unknown> = {}, key = CALLER) {
    const [path, body] = (ENDPOINTS[endpoint] ?? ROUTED[endpoint])!;
    const res = await fetch(`${app!.proxyUrl}${path.replace("{model}", model)}`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify({ model, ...body, ...extra }),
    });
    return { status: res.status, text: await res.text(), retryAfter: res.headers.get("retry-after") };
  }

  /** Send `model` one request that fails, and see it cool down. */
  async function cool(model: string) {
    expect((await post(model)).status).toBe(502);
    const row = (await admin!.listModelStatuses()).find((r) => r.display_name === model);
    expect(row?.status).toBe("cooldown");
  }

  test.for(STRATEGIES)("a cooling target takes no max_fallbacks slot under %s", async (strategy, ctx) => {
    if (!app) return ctx.skip();
    const bad = `bad-slot-${strategy}`;
    await cool(bad);
    const calls = upstream!.calls(bad);
    for (let i = 0; i < 4; i++) {
      const { status, text } = await post(`slot-${strategy}`);
      expect(status, text).toBe(200);
      expect(text).toContain('"content":"good"');
    }
    expect(upstream!.calls(bad)).toBe(calls);
  });

  test("one fallback permits two attempts even when the first target is cooling", async (ctx) => {
    if (!app) return ctx.skip();
    const calls = () => ["bad-first-budget", "bad-second-budget", "reserve"].map((m) => upstream!.calls(m));

    const first = await post("one-fallback");
    expect(first.status, first.text).toBe(502);
    expect(calls()).toEqual([1, 1, 0]);

    const second = await post("one-fallback");
    expect(second.status, second.text).toBe(200);
    expect(JSON.parse(second.text).choices[0].message.content).toBe("reserve");
    expect(calls()).toEqual([1, 2, 1]);
  });

  test("a group that is all cooling down answers 503 with the shortest wait", async (ctx) => {
    if (!app) return ctx.skip();
    await cool("bad-long");
    await cool("bad-short");
    const calls = () => upstream!.calls("bad-long") + upstream!.calls("bad-short");
    const before = calls();
    for (const endpoint of Object.keys(ENDPOINTS)) {
      const { status, text, retryAfter } = await post("all-cooling", endpoint);
      expect(status, `${endpoint}: ${text}`).toBe(503);
      expect(text).toContain("all routing candidates are unavailable");
      expect(text).not.toContain("bad-");
      expect(Number(retryAfter)).toBeGreaterThan(30);
      expect(Number(retryAfter)).toBeLessThanOrEqual(60);
    }
    expect(calls()).toBe(before);

    // `try_anyway` still sends the request out.
    expect((await post("all-cooling-try")).text).toContain("overloaded");
    expect(calls()).toBeGreaterThan(before);
  });

  test("a group of one still sends to its target while it cools down", async (ctx) => {
    if (!app) return ctx.skip();
    await cool("bad-sole");
    const before = upstream!.calls("bad-sole");
    expect((await post("sole")).text).toContain("overloaded");
    expect(upstream!.calls("bad-sole")).toBeGreaterThan(before);
  });

  test("a semantic router uses its default when the group it matched is all cooling down", async (ctx) => {
    if (!app) return ctx.skip();
    await cool("bad-routed-a");
    await cool("bad-routed-b");
    const { status, text } = await post("router");
    expect(status, text).toBe(200);
    expect(text).toContain('"content":"good"');
  });

  test.for(Object.keys(ENDPOINTS))("targets that are not configured leave the others serving on %s", async (endpoint, ctx) => {
    if (!app) return ctx.skip();
    const { status, text } = await post("some-missing", endpoint);
    expect(status, text).toBe(200);
  });

  /** How many lines match once every request answered so far is logged. */
  async function countLogged(matches: (line: string) => boolean): Promise<number> {
    const last = (await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model: "good", messages: [{ role: "user", content: "hi" }] }),
    }));
    const id = last.headers.get("x-aisix-request-id")!;
    await last.text();
    await waitForLogLine(
      app!, (l) => l.includes("proxy request completed") && l.includes(id), "the last request's access-log line",
    );
    return completeLines(app!).filter(matches).length;
  }

  test("a target left out for its configuration is named in the log", async (ctx) => {
    if (!app) return ctx.skip();
    for (let i = 0; i < 2; i++) expect((await post("some-missing")).status).toBe(200);
    for (const [target, reason] of [["ghost", "model_not_configured"], ["keyless", "provider_key_not_configured"]]) {
      const names = (l: string) =>
        l.includes("routing candidate excluded before dispatch")
        && l.includes("some-missing") && l.includes(`${target}`) && l.includes(reason!);
      expect(await waitForLogLine(app, names, reason!)).toContain("WARN");
      expect(await countLogged(names)).toBe(1);
    }
  });

  test.for(["one-ghost", "one-keyless", "two-keyless", "ghosts"])(
    "a group with no configured target answers a configuration error: %s",
    async (group, ctx) => {
      if (!app) return ctx.skip();
      for (const [endpoint, extra] of [
        ...Object.keys(ENDPOINTS).map((e) => [e, {}] as const),
        ["chat", { stream: true }] as const,
      ]) {
        const { status, text } = await post(group, endpoint, extra);
        expect(status, `${endpoint}: ${text}`).toBe(500);
        // The caller addressed the group; its targets are named in the log.
        expect(text).not.toContain("keyless");
        expect(text).not.toContain("ghost");
      }
    },
  );

  const DECIDED = ["chat", "messages", "responses"];

  test.for(UNSERVABLE)("a semantic route whose target cannot be dispatched to is served by the default: %s", async (target, ctx) => {
    if (!app) return ctx.skip();
    for (const endpoint of DECIDED) {
      const { status, text } = await post(`router-to-${target}`, endpoint);
      expect(status, `${endpoint}: ${text}`).toBe(200);
    }
    const names = (l: string) =>
      l.includes("semantic target excluded before dispatch") && l.includes(`router-to-${target}`);
    expect(await waitForLogLine(app, names, `${target} named in the log`)).toContain("WARN");
    expect(await countLogged(names)).toBe(1);
  });

  test("a semantic router with no target it can dispatch to answers a configuration error", async (ctx) => {
    if (!app) return ctx.skip();
    for (const endpoint of DECIDED) {
      const { status, text } = await post("router-to-nothing", endpoint);
      expect(status, `${endpoint}: ${text}`).toBe(500);
      expect(text).not.toContain("ghost");
      expect(text).not.toContain("keyless");
    }
  });

  test("targets that are all over their limits answer with the wait that ends first", async (ctx) => {
    if (!app) return ctx.skip();
    await awaitWindowHeadroom();
    for (let i = 0; i < 2; i++) expect((await post("limited")).status).toBe(200);
    for (const endpoint of ["chat", "messages", "responses", "embeddings"]) {
      for (const extra of endpoint === "chat" ? [{}, { stream: true }] : [{}]) {
        const { status, text, retryAfter } = await post("limited", endpoint, extra);
        expect(status, `${endpoint}: ${text}`).toBe(429);
        expect(Number(retryAfter), endpoint).toBeGreaterThan(0);
        expect(Number(retryAfter), endpoint).toBeLessThanOrEqual(60);
      }
    }
  });

  test("a request turned away for its group's configuration leaves the key's limit alone", async (ctx) => {
    if (!app) return ctx.skip();
    await awaitWindowHeadroom();
    for (const endpoint of ["chat", "messages", "responses", "embeddings"]) {
      const { status, text } = await post("ghosts", endpoint, {}, THRIFTY);
      expect(status, `${endpoint}: ${text}`).toBe(500);
    }
    const statuses = [];
    for (let i = 0; i < 3; i++) statuses.push((await post("good", "chat", {}, THRIFTY)).status);
    expect(statuses).toEqual([200, 200, 429]);
  });

  test.for(Object.keys(ROUTED))("a request whose router asked the deciding model and found no target counts: %s", async (endpoint, ctx) => {
    if (!app) return ctx.skip();
    await awaitWindowHeadroom();
    const key = once("router-to-nothing", endpoint);
    // Refused before any call: its deciding model is not configured.
    expect((await post("undecided", endpoint, {}, key)).status).toBe(503);
    expect((await post("router-to-nothing", endpoint, {}, key)).status).toBe(500);
    expect((await post("router-to-nothing", endpoint, {}, key)).status).toBe(429);
  });

  // Responses reaches such a target without an adapter, and Gemini finds it
  // incompatible while it still looks for a target.
  test.for(["chat", "chat-stream", "messages"])("a request whose routed target has no adapter does not count: %s", async (endpoint, ctx) => {
    if (!app) return ctx.skip();
    await awaitWindowHeadroom();
    const key = once("router-to-no-adapter", endpoint);
    for (let i = 0; i < 2; i++) {
      const { status, text } = await post("router-to-no-adapter", endpoint, {}, key);
      expect(status, text).toBe(503);
    }
  });

  test("a model addressed directly still names the key it lacks", async (ctx) => {
    if (!app) return ctx.skip();
    expect((await post("keyless")).status).toBe(400);
  });
});
