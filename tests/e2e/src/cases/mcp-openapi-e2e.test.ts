import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startRestUpstream,
  waitConfigPropagation,
  type RestUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { OVERSIZED_ITEM } from "../harness/upstream-rest.js";

// E2E: an OpenAPI-backed MCP server (`type: openapi`) against a real gateway
// + etcd + a real (fake-ERP) REST upstream. No MCP upstream exists — the
// gateway generates the tools from the registered OpenAPI document and
// executes tool calls as plain HTTP requests.
//
// Pinned contract (the issue's acceptance criteria at the binary level):
//   - `tools/list` exposes one namespaced tool per spec operation, with the
//     input schema generated from the spec (params + `body` property);
//   - `tools/call` performs the REST request: path substitution, query
//     serialization, JSON body, and the gateway-held bearer credential the
//     agent never sees;
//   - a non-2xx REST response surfaces as a tool-level `isError` result with
//     the status and body;
//   - the per-tool ACL governs generated tools exactly like real MCP tools:
//     a key scoped to one tool neither lists nor calls the others.

const KEY_FULL = "sk-mcp-openapi-full";
const KEY_SCOPED = "sk-mcp-openapi-scoped";

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

interface ToolDef {
  name: string;
  description?: string;
  inputSchema?: {
    type?: string;
    properties?: Record<string, { type?: string; description?: string }>;
    required?: string[];
  };
}

interface RpcReply {
  status: number;
  json?: {
    result?: {
      tools?: ToolDef[];
      content?: Array<{ type: string; text?: string }>;
      isError?: boolean;
    };
    error?: { code: number; message: string };
  };
}

describe("mcp openapi e2e: REST API exposed as MCP tools", () => {
  let app: SpawnedApp | undefined;
  let erp: RestUpstream | undefined;
  let etcdReachable = false;

  const post = async (token: string, body: unknown): Promise<RpcReply> => {
    const res = await fetch(`${app!.proxyUrl}/mcp`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${token}`,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
      },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    let json: RpcReply["json"];
    try {
      json = text ? JSON.parse(text) : undefined;
    } catch {
      json = undefined;
    }
    return { status: res.status, json };
  };

  /** Spec-faithful per-operation handshake (the endpoint is stateless). */
  const initialize = async (token: string): Promise<number> => {
    const init = await post(token, {
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
        protocolVersion: "2025-11-25",
        capabilities: {},
        clientInfo: { name: "mcp-openapi-e2e", version: "0.1" },
      },
    });
    await post(token, { jsonrpc: "2.0", method: "notifications/initialized" });
    return init.status;
  };

  const listTools = async (token: string): Promise<ToolDef[]> => {
    await initialize(token);
    const r = await post(token, {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/list",
      params: {},
    });
    expect(r.status).toBe(200);
    return r.json?.result?.tools ?? [];
  };

  const callTool = async (
    token: string,
    name: string,
    args: unknown,
  ): Promise<{
    status: number;
    isError?: boolean;
    text?: string;
    rpcError?: string;
  }> => {
    const r = await post(token, {
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name, arguments: args },
    });
    return {
      status: r.status,
      isError: r.json?.result?.isError,
      text: r.json?.result?.content?.[0]?.text,
      rpcError: r.json?.error?.message,
    };
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    erp = await startRestUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    await seed.update("mcp_servers", randomUUID(), {
      name: "erp",
      type: "openapi",
      url: erp.baseUrl,
      auth_type: "bearer",
      secret: erp.token,
      enabled: true,
      spec: {
        openapi: "3.0.0",
        info: { title: "ERP", version: "1.0.0" },
        paths: {
          "/items/{id}": {
            get: {
              operationId: "getItem",
              summary: "Fetch one item",
              parameters: [
                {
                  name: "id",
                  in: "path",
                  required: true,
                  schema: { type: "integer" },
                },
                {
                  name: "verbose",
                  in: "query",
                  description: "Include details",
                  schema: { type: "boolean" },
                },
              ],
            },
          },
          "/orders": {
            post: {
              operationId: "createOrder",
              requestBody: {
                required: true,
                content: {
                  "application/json": {
                    schema: {
                      type: "object",
                      properties: { note: { type: "string" } },
                      required: ["note"],
                    },
                  },
                },
              },
            },
          },
          "/fail": { get: { operationId: "failOp" } },
        },
      },
    });

    await seed.createApiKey({
      key_hash: sha256(KEY_FULL),
      allowed_models: [],
      mcp_access: { allow: ["*"] },
    });
    await seed.createApiKey({
      key_hash: sha256(KEY_SCOPED),
      allowed_models: [],
      mcp_access: { allow: ["erp__getitem"] },
    });

    // The last key authenticating implies the earlier key and server landed.
    const gate = new ProxyClient(app.proxyUrl, KEY_SCOPED);
    await waitConfigPropagation(async () => (await gate.listModels()).status === 200);
  }, 120_000);

  afterAll(async () => {
    await app?.exit();
    await erp?.close();
  });

  test("tools/list exposes generated tools with spec-derived schemas", async () => {
    if (!etcdReachable) return;
    const tools = await listTools(KEY_FULL);
    const names = tools.map((t) => t.name).sort();
    expect(names).toEqual(["erp__createorder", "erp__failop", "erp__getitem"]);

    const getItem = tools.find((t) => t.name === "erp__getitem")!;
    expect(getItem.description).toBe("Fetch one item");
    expect(getItem.inputSchema?.properties?.id?.type).toBe("integer");
    expect(getItem.inputSchema?.properties?.verbose?.type).toBe("boolean");
    expect(getItem.inputSchema?.properties?.verbose?.description).toBe(
      "Include details",
    );
    expect(getItem.inputSchema?.required).toEqual(["id"]);

    const createOrder = tools.find((t) => t.name === "erp__createorder")!;
    expect(createOrder.inputSchema?.properties?.body?.type).toBe("object");
    expect(createOrder.inputSchema?.required).toEqual(["body"]);
  });

  test("tools/call executes GET with path + query + gateway-held auth", async () => {
    if (!etcdReachable) return;
    await initialize(KEY_FULL);
    const r = await callTool(KEY_FULL, "erp__getitem", {
      id: 42,
      verbose: true,
    });
    expect(r.status).toBe(200);
    expect(r.isError).not.toBe(true);
    const echoed = JSON.parse(r.text ?? "{}");
    // The REST server 401s without the gateway-held bearer, so a successful
    // echo proves the credential was injected gateway-side.
    expect(echoed.id).toBe("42");
    expect(echoed.query.verbose).toBe("true");
  });

  test("tools/call executes POST with the body argument as JSON body", async () => {
    if (!etcdReachable) return;
    await initialize(KEY_FULL);
    const r = await callTool(KEY_FULL, "erp__createorder", {
      body: { note: "from-e2e" },
    });
    expect(r.status).toBe(200);
    expect(r.isError).not.toBe(true);
    const echoed = JSON.parse(r.text ?? "{}");
    expect(echoed.created.note).toBe("from-e2e");
  });

  test("non-2xx REST response surfaces as a tool-level error result", async () => {
    if (!etcdReachable) return;
    await initialize(KEY_FULL);
    const r = await callTool(KEY_FULL, "erp__failop", {});
    expect(r.status).toBe(200);
    expect(r.isError).toBe(true);
    expect(r.text).toContain("HTTP 500");
    expect(r.text).toContain("boom");
  });

  test("missing required path parameter is a readable tool-level error", async () => {
    if (!etcdReachable) return;
    await initialize(KEY_FULL);
    const r = await callTool(KEY_FULL, "erp__getitem", { verbose: true });
    expect(r.status).toBe(200);
    expect(r.isError).toBe(true);
    expect(r.text).toContain("missing required path parameter 'id'");
  });

  test("per-tool ACL applies to generated tools", async () => {
    if (!etcdReachable) return;
    const scoped = await listTools(KEY_SCOPED);
    expect(scoped.map((t) => t.name)).toEqual(["erp__getitem"]);

    await initialize(KEY_SCOPED);
    const denied = await callTool(KEY_SCOPED, "erp__createorder", {
      body: { note: "nope" },
    });
    expect(denied.rpcError ?? "").toContain("not available");

    const allowed = await callTool(KEY_SCOPED, "erp__getitem", { id: 7 });
    expect(allowed.isError).not.toBe(true);
    expect(JSON.parse(allowed.text ?? "{}").id).toBe("7");
  });

  // A document the gateway can turn into no tool would register a server
  // that serves nothing; it is rejected at load and reported like any other
  // rejected row. Operation ids that collide after sanitization are not a
  // rejection: both operations are served, one under a `_2` suffix.
  test("an openapi server yielding no tools is rejected; colliding operationIds load", async () => {
    if (!etcdReachable) return;
    const etcd = new EtcdClient();
    const badId = randomUUID();
    const dupId = randomUUID();
    const server = (name: string, spec: unknown) =>
      JSON.stringify({
        name,
        type: "openapi",
        url: erp!.baseUrl,
        auth_type: "bearer",
        secret: erp!.token,
        spec,
      });
    await etcd.put(
      `${app!.etcdPrefix}/mcp_servers/${badId}`,
      server("empty", {
        openapi: "3.0.0",
        paths: {
          "/upload": {
            post: {
              operationId: "upload",
              requestBody: { content: { "multipart/form-data": {} } },
            },
          },
        },
      }),
    );
    await etcd.put(
      `${app!.etcdPrefix}/mcp_servers/${dupId}`,
      server("dup", {
        openapi: "3.0.0",
        paths: {
          "/items/{id}": { get: { operationId: "items/get" } },
          "/items": { get: { operationId: "items.get" } },
        },
      }),
    );
    try {
      let rejected: Array<{ resource_kind: string; resource_id: string }> = [];
      let names: string[] = [];
      await waitConfigPropagation(async () => {
        const res = await fetch(`${app!.metricsUrl}/status/config`);
        rejected = ((await res.json()) as { rejected: typeof rejected }).rejected;
        names = (await listTools(KEY_FULL)).map((t) => t.name);
        return (
          rejected.some((r) => r.resource_id === badId) &&
          names.some((n) => n.startsWith("dup__"))
        );
      });
      expect(rejected.find((r) => r.resource_id === badId)!.resource_kind).toBe(
        "mcp_servers",
      );
      expect(rejected.some((r) => r.resource_id === dupId)).toBe(false);
      expect(names.filter((n) => n.startsWith("dup__")).sort()).toEqual([
        "dup__items_get",
        "dup__items_get_2",
      ]);
      expect(names.some((n) => n.startsWith("empty__"))).toBe(false);

      const metrics = await (await fetch(`${app!.metricsUrl}/metrics`)).text();
      expect(metrics).toMatch(/aisix_config_rejected_resources\{kind="mcp_servers"\} 1\b/);
    } finally {
      await etcd.delete(`${app!.etcdPrefix}/mcp_servers/${badId}`);
      await etcd.delete(`${app!.etcdPrefix}/mcp_servers/${dupId}`);
    }
  });

  test("an answer over 64 MiB once decompressed is a tool error", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    await initialize(KEY_FULL);
    const reply = await callTool(KEY_FULL, "erp__getitem", { id: OVERSIZED_ITEM });
    expect(reply.isError, reply.rpcError).toBe(true);
    expect(reply.text).toContain("larger than");
  });
});

// The input schema `tools/list` serves for each operation keeps what the
// document says about the argument: an explicitly empty (or `true`) schema
// accepts any value, only a missing one gets a default type, and under
// OpenAPI 3.1 a constraint written beside a schema `$ref` applies on top of
// the referenced schema's own rather than replacing it.
describe("mcp openapi e2e: tools/list input schemas follow the document", () => {
  const KEY = "sk-mcp-openapi-schemas";
  let app: SpawnedApp | undefined;
  let etcdReachable = false;

  const item = {
    type: "object",
    description: "A catalog item",
    properties: { id: { type: "string" }, label: { type: "string" } },
    required: ["id"],
  };
  const spec = (openapi: string) => ({
    openapi,
    info: { title: "Schemas", version: "1.0.0" },
    components: { schemas: { Item: item } },
    paths: {
      "/free": {
        post: {
          operationId: "freeForm",
          parameters: [{ name: "filter", in: "query", schema: {} }],
          requestBody: { content: { "application/json": { schema: {} } } },
        },
      },
      "/defaults": {
        post: {
          operationId: "defaults",
          parameters: [{ name: "filter", in: "query" }],
          requestBody: { content: { "application/json": {} } },
        },
      },
      "/items": {
        post: {
          operationId: "createItem",
          requestBody: {
            content: {
              "application/json": {
                schema: {
                  $ref: "#/components/schemas/Item",
                  required: ["label"],
                  description: "The item to create",
                },
              },
            },
          },
        },
      },
    },
  });
  const oas31Base = spec("3.1.0");
  // Boolean schemas exist only from 3.1 on.
  const oas31 = {
    ...oas31Base,
    paths: {
      ...oas31Base.paths,
      "/anything": {
        post: {
          operationId: "anything",
          parameters: [{ name: "filter", in: "query", schema: true }],
          requestBody: { content: { "application/json": { schema: true } } },
        },
      },
      "/closed": {
        post: {
          operationId: "closedItem",
          requestBody: {
            content: {
              "application/json": {
                schema: {
                  $ref: "#/components/schemas/Item",
                  unevaluatedProperties: false,
                  summary: "Closed item",
                },
              },
            },
          },
        },
      },
    },
  };

  const listTools = async (): Promise<
    Array<{ name: string; inputSchema?: Record<string, unknown> }>
  > => {
    const post = (body: unknown) =>
      fetch(`${app!.proxyUrl}/mcp`, {
        method: "POST",
        headers: {
          authorization: `Bearer ${KEY}`,
          "content-type": "application/json",
          accept: "application/json, text/event-stream",
        },
        body: JSON.stringify(body),
      });
    await post({
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
        protocolVersion: "2025-11-25",
        capabilities: {},
        clientInfo: { name: "mcp-openapi-e2e", version: "0.1" },
      },
    });
    await post({ jsonrpc: "2.0", method: "notifications/initialized" });
    const res = await post({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} });
    expect(res.status).toBe(200);
    return ((await res.json()) as { result: { tools: never[] } }).result.tools;
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [name, document] of [
      ["oas30", spec("3.0.3")],
      ["oas31", oas31],
    ] as const) {
      await seed.update("mcp_servers", randomUUID(), {
        name,
        type: "openapi",
        url: "http://127.0.0.1:1/",
        enabled: true,
        spec: document,
      });
    }
    await seed.createApiKey({
      key_hash: sha256(KEY),
      allowed_models: [],
      mcp_access: { allow: ["*"] },
    });
    const gate = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await gate.listModels()).status === 200);
  }, 120_000);

  afterAll(async () => {
    await app?.exit();
  });

  test("explicit empty schemas accept anything; missing ones get defaults", async () => {
    if (!etcdReachable) return;
    const tools = await listTools();
    const schemaOf = (name: string) => tools.find((t) => t.name === name)?.inputSchema;

    for (const server of ["oas30", "oas31"]) {
      expect(schemaOf(`${server}__freeform`)).toEqual({
        type: "object",
        properties: { filter: {}, body: {} },
        required: [],
      });
      expect(schemaOf(`${server}__defaults`)).toEqual({
        type: "object",
        properties: { filter: { type: "string" }, body: { type: "object" } },
        required: [],
      });
    }
    expect(schemaOf("oas31__anything")).toEqual({
      type: "object",
      properties: { filter: {}, body: {} },
      required: [],
    });
  });

  test("a constraint beside a schema $ref adds to the target under 3.1 only", async () => {
    if (!etcdReachable) return;
    const tools = await listTools();
    const bodyOf = (name: string) =>
      (tools.find((t) => t.name === name)?.inputSchema?.properties as
        | Record<string, unknown>
        | undefined)?.body;

    // 3.1: the item must carry both `id` (target) and `label` (sibling);
    // the nearer description wins.
    expect(bodyOf("oas31__createitem")).toEqual({
      ...item,
      description: "The item to create",
      allOf: [{ required: ["label"] }],
    });
    // 3.0: `$ref` replaces its object, so only the annotation applies.
    expect(bodyOf("oas30__createitem")).toEqual({
      ...item,
      description: "The item to create",
    });
    // `unevaluatedProperties` must see the target's properties, so it sits
    // on the copy itself rather than in an allOf entry; `summary` is an
    // annotation and replaces rather than constrains.
    expect(bodyOf("oas31__closeditem")).toEqual({
      ...item,
      summary: "Closed item",
      unevaluatedProperties: false,
    });
  });
});
