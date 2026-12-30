import { createHash, randomUUID } from "node:crypto";
import { createServer, type IncomingHttpHeaders, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// What the gateway relays of the tools its upstreams list, against a raw HTTP
// upstream: a tool list in pages, everything the server says about a tool, and
// an address that answers with a redirect.

const CALLER = "sk-mcp-upstream-tool-list";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

/** Everything a server may say about a tool besides what a model needs. */
const DETAILS = {
  title: "First tool",
  annotations: { readOnlyHint: true, destructiveHint: false },
  outputSchema: { type: "object", properties: { n: { type: "number" } } },
  icons: [{ src: "https://example.com/i.png", mimeType: "image/png" }],
  _meta: { "example.com/tier": "gold" },
};

interface Seen {
  path: string;
  method?: string;
  headers: IncomingHttpHeaders;
}

interface Upstream {
  url: string;
  seen: Seen[];
  close(): Promise<void>;
}

/**
 * Lists `t1`..`t6`, two a page. By path:
 * - `/broken` fails after the first page;
 * - `/stuck` always sends its first page, and an empty cursor the second time;
 * - `/loop` always hands out the same cursor;
 * - `/moved` and `/away` redirect with 307, to `/mcp` here and to `awayTo`;
 * - `/found` redirects with 302 to `/mcp`.
 */
async function startUpstream(awayTo = ""): Promise<Upstream> {
  const seen: Seen[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (chunk: Buffer) => (raw += chunk.toString("utf8")));
    req.on("end", () => {
      const path = req.url ?? "/";
      const message = raw ? JSON.parse(raw) : {};
      seen.push({ path, method: message.method, headers: req.headers });
      const redirects: Record<string, [number, string]> = {
        "/moved": [307, "/mcp"],
        "/found": [302, "/mcp?found"],
        "/away": [307, awayTo],
      };
      if (redirects[path]) {
        res.writeHead(redirects[path][0], { location: redirects[path][1] }).end();
        return;
      }
      const answer = (result: unknown) =>
        res
          .writeHead(200, { "content-type": "application/json" })
          .end(JSON.stringify({ jsonrpc: "2.0", id: message.id, result }));
      switch (message.method) {
        case "initialize":
          return answer({
            protocolVersion: "2025-06-18",
            capabilities: { tools: {} },
            serverInfo: { name: "paged", version: "0" },
          });
        case "tools/list": {
          const cursor = message.params?.cursor;
          const from = path === "/stuck" ? 0 : Number(cursor ?? 0);
          if (path === "/broken" && from > 0) {
            res.writeHead(500).end("no");
            return;
          }
          const tool = (n: number) => ({
            name: `t${n}`,
            description: `tool ${n}`,
            inputSchema: { type: "object" },
            ...(n === 1 ? DETAILS : {}),
          });
          return answer({
            tools: [tool(from + 1), tool(from + 2)],
            ...(path === "/loop"
              ? { nextCursor: "2" }
              : path === "/stuck"
                ? { nextCursor: cursor === undefined ? "more" : "" }
                : from < 4 ? { nextCursor: `${from + 2}` } : {}),
          });
        }
        case "tools/call":
          return answer({ content: [{ type: "text", text: "ran" }] });
        default:
          res.writeHead(message.id === undefined ? 202 : 405).end();
      }
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${(server.address() as { port: number }).port}`,
    seen,
    close: () => new Promise((resolve) => server.close(() => resolve())),
  };
}

describe("tools of upstream MCP servers", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let upstream: Upstream | undefined;
  let elsewhere: Upstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    elsewhere = await startUpstream();
    upstream = await startUpstream(`${elsewhere.url}/mcp`);
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const servers = ["mcp", "broken", "loop", "stuck", "moved", "found", "away"];
    for (const path of servers) {
      await seed.update("mcp_servers", randomUUID(), {
        name: path,
        url: `${upstream.url}/${path}`,
        auth_type: "api_key",
        secret: "gateway-held-key",
        enabled: true,
        timeout_ms: 5_000,
      });
    }
    await seed.createApiKey({
      key_hash: hash(CALLER),
      allowed_models: [],
      mcp_access: { allow: ["*"] },
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      await res.arrayBuffer();
      return res.status === 200;
    });
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await elsewhere?.close();
  });

  const rpc = async (method: string, params: unknown, path = "/mcp") => {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
    });
    return (await res.json()) as {
      result?: { tools?: Array<Record<string, unknown>>; content?: Array<{ text?: string }> };
      error?: { code: number; message: string };
    };
  };

  test("a list in pages is fetched whole, and servers keep one order", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const { result } = await rpc("tools/list", {});
    const six = ["t1", "t2", "t3", "t4", "t5", "t6"];
    expect(result?.tools?.map((tool) => tool.name)).toEqual([
      // The pages before the one that failed are kept.
      "broken__t1",
      "broken__t2",
      // Asked with its cursor once.
      "loop__t1",
      "loop__t2",
      "loop__t3",
      "loop__t4",
      ...six.map((tool) => `mcp__${tool}`),
      ...six.map((tool) => `moved__${tool}`),
      "stuck__t1",
      "stuck__t2",
    ]);
    await waitForLogLine(
      app!,
      (line) => line.includes("upstream tools/list stopped before its last page"),
      "warning about the page that failed",
    );
  });

  test("a tool arrives with everything its server says about it", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const tool = { description: "tool 1", inputSchema: { type: "object" }, ...DETAILS };
    const scoped = await rpc("tools/list", {}, "/mcp/mcp");
    expect(scoped.result?.tools?.[0]).toEqual({ name: "t1", ...tool });
    const all = await rpc("tools/list", {});
    expect(all.result?.tools?.find(({ name }) => name === "mcp__t1")).toEqual({
      name: "mcp__t1",
      ...tool,
    });
  });

  test("only a redirect on the configured host that keeps the message is followed", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const moved = await rpc("tools/call", { name: "moved__t1", arguments: {} });
    expect(moved.result?.content?.[0]?.text).toBe("ran");

    for (const server of ["away", "found"]) {
      const answer = await rpc("tools/call", { name: `${server}__t1`, arguments: { a: "b" } });
      expect(answer.error?.message, server).toContain(`'${server}'`);
    }
    expect(elsewhere!.seen).toEqual([]);
    expect(upstream!.seen.map(({ path }) => path)).not.toContain("/mcp?found");
  });

  test("the gateway names itself to the upstream", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const calls = () => upstream!.seen.filter(({ method }) => method === "tools/call");
    const before = calls().length;
    const { result } = await rpc("tools/call", { name: "mcp__t1", arguments: {} });
    expect(result?.content?.[0]?.text).toBe("ran");
    expect(calls()).toHaveLength(before + 1);
    expect(calls().at(-1)!.headers["user-agent"]).toMatch(/^aisix\//);
  });
});
