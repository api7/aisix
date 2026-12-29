import { createHash, randomUUID } from "node:crypto";
import { once } from "node:events";
import { createServer } from "node:http";
import { text } from "node:stream/consumers";
import { setTimeout as sleep } from "node:timers/promises";
import { promisify } from "node:util";
import type { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  startRestUpstream,
  waitConfigPropagation,
  type McpUpstream,
  type RestUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { connectMcpClient } from "../harness/mcp-oauth-client.js";

const API_KEY = "sk-mcp-client-credentials";
const CLIENT_ID = "client:id+ /%";
const CLIENT_SECRET = "secret:?&= +/%";
const BASIC_AUTH = `Basic ${Buffer.from(
  "client%3Aid%2B+%2F%25:secret%3A%3F%26%3D+%2B%2F%25",
).toString("base64")}`;

const cases = [
  {
    name: "remotebasic",
    type: "mcp",
    method: "client_secret_basic",
    scopes: ["tools:read", "tools:write"],
  },
  { name: "openapibasic", type: "openapi", method: "client_secret_basic" },
  { name: "explicitpost", type: "openapi", method: "client_secret_post" },
  { name: "defaultpost", type: "openapi" },
] as const;

/** Its token endpoint takes longer than the server's own `timeout_ms`. */
const slow = { name: "slowtoken", type: "openapi", timeout_ms: 500 } as const;
const SLOW_TOKEN_MS = 1500;

const rejectedBasic = {
  name: "rejectedbasic",
  type: "mcp",
  method: "client_secret_basic",
  tokenEndpoint: "explicitpost",
} as const;

interface TokenRequest {
  url: string | undefined;
  method: string | undefined;
  authorization: string | undefined;
  form?: string;
}

const spec = {
  openapi: "3.0.0",
  info: { title: "ERP", version: "1.0.0" },
  paths: {
    "/items/{id}": {
      get: {
        operationId: "getItem",
        parameters: [{ name: "id", in: "path", required: true, schema: { type: "integer" } }],
        responses: { "200": { description: "OK" } },
      },
    },
  },
};

describe("MCP OAuth 2.0 client credentials", () => {
  let app: SpawnedApp | undefined;
  let remote: McpUpstream | undefined;
  let rest: RestUpstream | undefined;
  let closeTokenEndpoint: (() => Promise<void>) | undefined;
  let client: Client | undefined;
  const tokenRequests: TokenRequest[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    rest = await startRestUpstream();
    const token = rest.token;
    remote = await startMcpUpstream("remote", {
      rejectAuthorization: (authorization) => authorization !== `Bearer ${token}`,
    });
    const tokenEndpoint = createServer(async (req, res) => {
      const request: TokenRequest = {
        url: req.url,
        method: req.method,
        authorization: req.headers.authorization,
      };
      tokenRequests.push(request);
      const config = [...cases, slow].find(({ name }) => req.url === `/${name}/token`);
      if (
        !config ||
        req.method !== "POST" ||
        req.headers["content-type"] !== "application/x-www-form-urlencoded"
      ) {
        res.writeHead(400).end();
        return;
      }
      let form: URLSearchParams;
      try {
        form = new URLSearchParams(await text(req));
      } catch (error) {
        console.warn("Could not read the token request body", error);
        if (!res.destroyed && !req.socket.destroyed) res.writeHead(400).end();
        return;
      }
      const expected = new URLSearchParams({ grant_type: "client_credentials" });
      if ("scopes" in config) expected.set("scope", config.scopes.join(" "));
      const basic = "method" in config && config.method === "client_secret_basic";
      if (!basic) {
        expected.set("client_id", CLIENT_ID);
        expected.set("client_secret", CLIENT_SECRET);
      }
      form.sort();
      request.form = form.toString();
      expected.sort();
      if (
        request.form !== expected.toString() ||
        request.authorization !== (basic ? BASIC_AUTH : undefined)
      ) {
        res.writeHead(401).end();
        return;
      }
      if (config.name === slow.name) await sleep(SLOW_TOKEN_MS);
      res.writeHead(200, { "content-type": "application/json" }).end(
        JSON.stringify({
          access_token: token,
          token_type: "Bearer",
          expires_in: 3600,
        }),
      );
    });
    tokenEndpoint.keepAliveTimeout = 120_000;
    tokenEndpoint.headersTimeout = 125_000;
    const listening = once(tokenEndpoint, "listening");
    tokenEndpoint.listen(0, "127.0.0.1");
    await listening;
    closeTokenEndpoint = promisify(tokenEndpoint.close.bind(tokenEndpoint));
    const address = tokenEndpoint.address();
    if (!address || typeof address === "string") throw new Error("token endpoint did not bind");

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const config of [...cases, rejectedBasic, slow]) {
      const endpoint = "tokenEndpoint" in config ? config.tokenEndpoint : config.name;
      await seed.update("mcp_servers", randomUUID(), {
        name: config.name,
        type: config.type,
        ...(config.type === "mcp" ? { url: remote.url } : { url: rest.baseUrl, spec }),
        auth_type: "oauth2",
        client_id: CLIENT_ID,
        secret: CLIENT_SECRET,
        token_url: `http://127.0.0.1:${address.port}/${endpoint}/token`,
        ...("timeout_ms" in config ? { timeout_ms: config.timeout_ms } : {}),
        ...("scopes" in config ? { scopes: config.scopes } : {}),
        ...("method" in config ? { token_endpoint_auth_method: config.method } : {}),
      });
    }
    await seed.createApiKey({
      key_hash: createHash("sha256").update(API_KEY).digest("hex"),
      allowed_models: [],
      mcp_access: { allow: ["*"] },
    });
    const gate = new ProxyClient(app.proxyUrl, API_KEY);
    await waitConfigPropagation(async () => (await gate.listModels()).status === 200);
    ({ client } = await connectMcpClient(`${app.proxyUrl}/mcp`, { authorization: `Bearer ${API_KEY}` }));
  }, 120_000);

  afterAll(async () => {
    const errors: unknown[] = [];
    for (const cleanup of [
      () => client?.close(),
      () => app?.exit(),
      () => remote?.close(),
      () => rest?.close(),
      () => closeTokenEndpoint?.(),
    ]) {
      try {
        await cleanup();
      } catch (error) {
        errors.push(error);
      }
    }
    if (errors.length) throw new AggregateError(errors, "MCP client credentials fixture cleanup failed");
  });

  test.for(cases)("executes a tool using $name token endpoint credentials", async ({ name, type }, ctx) => {
    if (!client) return ctx.skip();
    const args = type === "mcp" ? { text: "verified" } : { id: 42 };
    const tool = type === "mcp" ? "echo" : "getitem";
    const result = await client.callTool({ name: `${name}__${tool}`, arguments: args });
    expect(result.isError, JSON.stringify(result)).not.toBe(true);
    const text = (result.content as Array<{ type: string; text: string }>)[0].text;
    if (type === "mcp") {
      expect(text).toBe("remote:verified");
    } else {
      expect(JSON.parse(text)).toEqual({ id: "42", query: {} });
    }
  });

  test("a token that arrives after its call gave up serves the next one", async (ctx) => {
    if (!client) return ctx.skip();
    const call = () => client!.callTool({ name: `${slow.name}__getitem`, arguments: { id: 7 } });
    const asked = () => tokenRequests.filter(({ url }) => url === `/${slow.name}/token`).length;

    const [first, second] = await Promise.allSettled([call(), call()]);
    expect([first.status, second.status]).toEqual(["rejected", "rejected"]);
    expect(asked()).toBe(1);

    await sleep(SLOW_TOKEN_MS);
    const result = await call();
    expect(result.isError, JSON.stringify(result)).not.toBe(true);
    expect(asked()).toBe(1);
  });

  test("rejected Basic credentials fail the tool call without trying body credentials", async (ctx) => {
    if (!client || !remote) return ctx.skip();
    const attempts = tokenRequests.length;
    const upstreamRequests = remote.received.length;

    await expect(client.callTool({
      name: `${rejectedBasic.name}__echo`,
      arguments: { text: "rejected" },
    })).rejects.toThrow(`upstream MCP server '${rejectedBasic.name}' failed to call tool`);

    expect(tokenRequests.slice(attempts)).toEqual([{
      url: `/${rejectedBasic.tokenEndpoint}/token`,
      method: "POST",
      authorization: BASIC_AUTH,
      form: "grant_type=client_credentials",
    }]);
    expect(remote.received).toHaveLength(upstreamRequests);
  });
});
