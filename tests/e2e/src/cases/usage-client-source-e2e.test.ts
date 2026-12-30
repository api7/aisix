import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startMcpUpstream,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (#492): the proxy logs the downstream client's source IP + client
// type (User-Agent) on every usage event.
//
// Usage telemetry has no cp-api receiver in DP e2e, so we observe the
// emitted field VALUES through the per-env OTLP/HTTP fan-out: register a
// mock OTLP receiver as an `observability_exporter`, drive one chat
// request, and assert the request's SERVER span carries them under the
// OpenTelemetry names `client.address` / `user_agent.original`.
//
// IP resolution mirrors nginx set_real_ip_from + real_ip_recursive:
//   - peer 127.0.0.1 is a trusted proxy (the e2e client is loopback),
//   - 10.0.0.0/8 is trusted too,
//   - so walking `x-forwarded-for: 203.0.113.7, 10.0.0.1` right-to-left
//     skips 10.0.0.1 (trusted) and yields 203.0.113.7 as the client.
// The negative case (no trusted_proxies) proves XFF is ignored and the
// TCP peer (127.0.0.1) is logged instead.

const CALLER_PLAINTEXT = "sk-client-source-caller-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const PROVIDER_SECRET = "sk-mock-client-source";
const PROBE_UA = "aisix-e2e-probe/1.0";

interface OtlpReceiver {
  url: string;
  /** All span attribute maps recorded across every posted batch. */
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

async function seedRouting(seed: SeedClient, upstream: OpenAiUpstream) {
  const pk = await seed.createProviderKey({
    display_name: "client-source-pk",
    api_key: PROVIDER_SECRET,
    api_base: `${upstream.baseUrl}/v1`,
  });
  await seed.createModel({
    display_name: "client-source-model",
    provider: "openai",
    model_name: "gpt-4o-mini",
    provider_key_id: pk.id,
  });
  await seed.createApiKey({
    key_hash: CALLER_KEY_HASH,
    allowed_models: ["client-source-model"],
  });
}

async function chat(app: SpawnedApp, headers: Record<string, string>) {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
      ...headers,
    },
    body: JSON.stringify({
      model: "client-source-model",
      messages: [{ role: "user", content: "hello" }],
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
  throw new Error("no matching OTLP span recorded within timeout");
}

describe("usage client source e2e (#492): source IP + User-Agent on usage events", () => {
  let etcdReachable = false;
  let upstream: OpenAiUpstream | undefined;
  let otlp: OtlpReceiver | undefined;
  const apps: SpawnedApp[] = [];

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream();
    otlp = await startOtlpReceiver();
  });

  afterAll(async () => {
    await Promise.all(apps.map((a) => a.exit()));
    await upstream?.close();
    await otlp?.close();
  });

  test(
    "trusted-proxy XFF resolves the real client IP and records the User-Agent",
    async (ctx) => {
      if (!etcdReachable || !upstream || !otlp) {
        ctx.skip();
        return;
      }
      const app = await spawnApp({
        realIp: { trusted_proxies: ["127.0.0.1/32", "10.0.0.0/8"], recursive: true },
      });
      apps.push(app);
      const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
      await seed.createObservabilityExporter({
        name: "mock-otlp",
        enabled: true,
        kind: "otlp_http",
        endpoint: otlp.url,
      });
      await seedRouting(seed, upstream);

      await waitConfigPropagation(async () => {
        try {
          const r = await chat(app, {});
          await r.text();
          return r.status === 200;
        } catch {
          return false;
        }
      });

      const res = await chat(app, {
        "x-forwarded-for": "203.0.113.7, 10.0.0.1",
        "user-agent": PROBE_UA,
      });
      expect(res.status).toBe(200);
      await res.text();

      const span = await waitForSpan(otlp, (a) => {
        return (
          a["user_agent.original"] === PROBE_UA &&
          a["client.address"] === "203.0.113.7"
        );
      });
      expect(span["client.address"]).toBe("203.0.113.7");
      expect(span["user_agent.original"]).toBe(PROBE_UA);
    },
    60_000,
  );

  for (const [recursive, cases] of [
    [true, [
      ["203.0.113.7, unknown, 10.0.0.1", "10.0.0.1"], // stops where the chain is unreadable
      ["198.51.100.1, 203.0.113.7,, 10.0.0.1,", "203.0.113.7"],
      ["\u00e9, 203.0.113.7", "203.0.113.7"], // a byte outside ASCII spoils its own hop only
      ["::ffff:203.0.113.7", "203.0.113.7"],
      ["unknown", "127.0.0.1"],
    ]],
    [false, [
      ["203.0.113.7, 10.0.0.1", "10.0.0.1"],
      ["203.0.113.7, unknown", "127.0.0.1"],
      ["203.0.113.7, ", "203.0.113.7"],
    ]],
  ] as [boolean, [string, string][]][]) {
    test(`X-Forwarded-For is walked from the right, recursive: ${recursive}`, async (ctx) => {
      if (!etcdReachable || !upstream || !otlp) return ctx.skip();
      const app = await spawnApp({
        realIp: { trusted_proxies: ["127.0.0.1/32", "10.0.0.0/8"], recursive },
      });
      apps.push(app);
      const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
      await seed.createObservabilityExporter({
        name: `mock-otlp-walk-${recursive}`, enabled: true, kind: "otlp_http", endpoint: otlp.url,
      });
      await seedRouting(seed, upstream);
      await waitConfigPropagation(async () => {
        const r = await fetch(`${app.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` } });
        await r.text();
        return r.status === 200;
      });
      for (const [i, [forwarded, client]] of cases.entries()) {
        const marker = `aisix-e2e-walk/${recursive}.${i}`;
        const res = await chat(app, { "x-forwarded-for": forwarded, "user-agent": marker });
        expect(res.status).toBe(200);
        await res.text();
        const span = await waitForSpan(otlp, (a) => a["user_agent.original"] === marker);
        expect(span["client.address"], forwarded).toBe(client);
      }
    }, 60_000);
  }

  test.concurrent("MCP and A2A calls carry both too, also when the caller hangs up", async (ctx) => {
    if (!etcdReachable || !otlp) return ctx.skip();
    const mcp = await startMcpUpstream("source");
    const asked: string[] = [];
    // Answers one path and leaves the other waiting.
    const agent = createServer((req, res) => {
      req.resume();
      asked.push(req.url ?? "");
      if (req.url === "/hangs") return;
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { id: "t", status: { state: "completed" } } }));
    });
    agent.keepAliveTimeout = 120_000;
    agent.headersTimeout = 125_000;
    await new Promise<void>((resolve) => agent.listen(0, "127.0.0.1", resolve));
    const agentUrl = `http://127.0.0.1:${(agent.address() as { port: number }).port}`;
    try {
      const app = await spawnApp({ realIp: { trusted_proxies: ["127.0.0.1/32"], recursive: true } });
      apps.push(app);
      const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
      await seed.createObservabilityExporter({
        name: "mock-otlp-mcp-a2a", enabled: true, kind: "otlp_http", endpoint: otlp.url,
      });
      await seed.update("mcp_servers", randomUUID(), {
        name: "source", url: mcp.url, enabled: true,
      });
      for (const name of ["answers", "hangs"]) {
        await seed.update("a2a_agents", randomUUID(), {
          name, url: `${agentUrl}/${name}`, auth_type: "none", enabled: true,
        });
      }
      await seed.createApiKey({
        key_hash: CALLER_KEY_HASH, allowed_models: [], allowed_agents: ["*"], mcp_access: { allow: ["*"] },
      });
      const send = (path: string, method: string, params: unknown, marker: string, signal?: AbortSignal) =>
        fetch(`${app.proxyUrl}${path}`, {
          method: "POST",
          headers: {
            authorization: `Bearer ${CALLER_PLAINTEXT}`,
            "content-type": "application/json",
            accept: "application/json, text/event-stream",
            "x-forwarded-for": "203.0.113.7",
            "user-agent": marker,
          },
          body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
          signal,
        });
      await waitConfigPropagation(async () => {
        const r = await fetch(`${app.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` } });
        await r.text();
        return r.status === 200;
      });

      const message = { message: { role: "user", parts: [] } };
      const tool = await send("/mcp", "tools/call", { name: "source__echo", arguments: { text: "hi" } }, "source/mcp");
      expect(tool.status).toBe(200);
      expect(await tool.text()).toContain("source:hi");
      const reply = await send("/a2a/answers", "message/send", message, "source/a2a");
      expect(reply.status).toBe(200);
      await reply.text();
      const gone = new AbortController();
      const left = send("/a2a/hangs", "message/send", message, "source/gone", gone.signal);
      await expect.poll(() => asked.includes("/hangs"), { timeout: 10_000 }).toBe(true);
      gone.abort();
      await expect(left).rejects.toThrow();

      for (const marker of ["source/mcp", "source/a2a", "source/gone"]) {
        const span = await waitForSpan(otlp, (a) => a["user_agent.original"] === marker);
        expect(span["client.address"], marker).toBe("203.0.113.7");
      }
    } finally {
      await mcp.close();
      agent.closeAllConnections();
      await new Promise<void>((resolve) => agent.close(() => resolve()));
    }
  }, 60_000);

  test(
    "without trusted proxies, XFF is ignored and the TCP peer is logged",
    async (ctx) => {
      if (!etcdReachable || !upstream || !otlp) {
        ctx.skip();
        return;
      }
      const app = await spawnApp(); // no real_ip → trust nothing
      apps.push(app);
      const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
      await seed.createObservabilityExporter({
        name: "mock-otlp-2",
        enabled: true,
        kind: "otlp_http",
        endpoint: otlp.url,
      });
      await seedRouting(seed, upstream);

      const marker = "aisix-e2e-peer-probe/9.9";
      await waitConfigPropagation(async () => {
        try {
          const r = await chat(app, {});
          await r.text();
          return r.status === 200;
        } catch {
          return false;
        }
      });

      const res = await chat(app, {
        "x-forwarded-for": "203.0.113.7",
        "user-agent": marker,
      });
      expect(res.status).toBe(200);
      await res.text();

      const span = await waitForSpan(
        otlp,
        (a) => a["user_agent.original"] === marker,
      );
      // Peer is loopback; XFF must be ignored because 127.0.0.1 is not
      // a configured trusted proxy.
      expect(span["client.address"]).toBe("127.0.0.1");
    },
    60_000,
  );
});
