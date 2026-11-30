import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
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
  let idp: Server | undefined;
  let client: Client | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    const remoteToken = "tok-mcp-client-credentials";
    remote = await startMcpUpstream("remote", {
      rejectAuthorization: (authorization) => authorization !== `Bearer ${remoteToken}`,
    });
    rest = await startRestUpstream();
    const restToken = rest.token;
    const tokenEndpoint = createServer(async (req, res) => {
      const config = cases.find(({ name }) => req.url === `/${name}/token`);
      if (
        !config ||
        req.method !== "POST" ||
        req.headers["content-type"] !== "application/x-www-form-urlencoded"
      ) {
        res.writeHead(400).end();
        return;
      }
      let body = "";
      req.setEncoding("utf8");
      for await (const chunk of req) body += chunk;
      const form = new URLSearchParams(body);
      const expected = new URLSearchParams({ grant_type: "client_credentials" });
      if ("scopes" in config) expected.set("scope", config.scopes.join(" "));
      const basic = "method" in config && config.method === "client_secret_basic";
      if (!basic) {
        expected.set("client_id", CLIENT_ID);
        expected.set("client_secret", CLIENT_SECRET);
      }
      form.sort();
      expected.sort();
      if (
        form.toString() !== expected.toString() ||
        req.headers.authorization !== (basic ? BASIC_AUTH : undefined)
      ) {
        res.writeHead(401).end();
        return;
      }
      res.writeHead(200, { "content-type": "application/json" }).end(
        JSON.stringify({
          access_token: config.type === "mcp" ? remoteToken : restToken,
          token_type: "Bearer",
          expires_in: 3600,
        }),
      );
    });
    idp = tokenEndpoint;
    await new Promise<void>((resolve) => tokenEndpoint.listen(0, "127.0.0.1", resolve));
    const address = tokenEndpoint.address();
    if (!address || typeof address === "string") throw new Error("token endpoint did not bind");

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const config of cases) {
      await seed.update("mcp_servers", randomUUID(), {
        name: config.name,
        type: config.type,
        ...(config.type === "mcp" ? { url: remote.url } : { url: rest.baseUrl, spec }),
        auth_type: "oauth2",
        client_id: CLIENT_ID,
        secret: CLIENT_SECRET,
        token_url: `http://127.0.0.1:${address.port}/${config.name}/token`,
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
    await client?.close();
    await app?.exit();
    await remote?.close();
    await rest?.close();
    await new Promise<void>((resolve) => {
      if (idp) idp.close(() => resolve());
      else resolve();
    });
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
});
