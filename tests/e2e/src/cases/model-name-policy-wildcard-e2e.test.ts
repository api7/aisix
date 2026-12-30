import { createHash } from "node:crypto";
import { once } from "node:events";
import { createServer, type Server } from "node:http";
import { WebSocket as WsClient, WebSocketServer } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a rate limit policy whose condition names one concrete model applies
// when a wildcard Model serves that name, on the endpoints whose request
// names the model outside a JSON body. The name the caller sent is what the
// condition compares.

const KEY = "sk-model-name-policy-caller";

type Send = (app: SpawnedApp, model: string) => Promise<number>;

const auth = { authorization: `Bearer ${KEY}` };

const ENDPOINTS: Array<{ name: string; send: Send }> = [
  {
    name: "file-upload",
    send: async (app, model) => {
      const form = new FormData();
      form.set("purpose", "fine-tune");
      form.set("file", new Blob(["{}\n"]), "input.jsonl");
      const res = await fetch(`${app.proxyUrl}/v1/files`, {
        method: "POST", headers: { ...auth, "x-aisix-model": model }, body: form,
      });
      await res.text();
      return res.status;
    },
  },
  ...["batches", "fine_tuning/jobs"].map((path) => ({
    name: `list-${path.split("/")[0]}`,
    send: async (app: SpawnedApp, model: string) => {
      const res = await fetch(`${app.proxyUrl}/v1/${path}?model=${encodeURIComponent(model)}`, { headers: auth });
      await res.text();
      return res.status;
    },
  })),
  {
    name: "realtime",
    send: (app, model) => new Promise((resolve, reject) => {
      const url = `${app.proxyUrl.replace("http", "ws")}/v1/realtime?model=${encodeURIComponent(model)}`;
      const ws = new WsClient(url, { headers: auth });
      ws.once("open", () => { ws.close(); resolve(101); });
      ws.once("unexpected-response", (_req, res) => { res.resume(); resolve(res.statusCode ?? 0); });
      ws.once("error", reject);
    }),
  },
];

describe("model_name policies on a wildcard-served model", () => {
  let app: SpawnedApp | undefined;
  let server: Server | undefined;
  let wss: WebSocketServer | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    server = createServer((req, res) => {
      req.resume();
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify(req.method === "POST"
        ? { id: "file-1", object: "file", purpose: "fine-tune", filename: "input.jsonl", bytes: 3 }
        : { object: "list", data: [], has_more: false }));
    });
    wss = new WebSocketServer({ server });
    await once(server.listen(0, "127.0.0.1"), "listening");
    const address = server.address();
    if (address === null || typeof address === "string") throw new Error("no port");

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "wild-pk", api_key: "sk-mock", api_base: `http://127.0.0.1:${address.port}/v1`,
    });
    await seed.createModel({
      display_name: "wild/*", provider: "openai", model_name: "*", provider_key_id: pk.id,
    });
    for (const { name } of ENDPOINTS) {
      await seed.createRateLimitPolicy({
        name: `one-per-minute-${name}`, enabled: true,
        conditions: [{ dimension: "model_name", operator: "==", value: `wild/${name}` }],
        group_by: ["api_key"], limits: { rpm: 1 },
      });
    }
    await seed.createApiKey({
      key_hash: createHash("sha256").update(KEY).digest("hex"), allowed_models: ["*"],
    });
    const proxy = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    wss?.close();
    server?.close();
    server?.closeAllConnections();
  });

  test.for(ENDPOINTS)("$name counts the concrete model name", async ({ name, send }, ctx) => {
    if (!app) return ctx.skip();
    await awaitWindowHeadroom();
    const accepted = name === "realtime" ? 101 : 200;
    expect(await send(app, `wild/${name}`)).toBe(accepted);
    expect(await send(app, `wild/${name}`)).toBe(429);
    // Another name the same Model serves is not the policy's.
    expect(await send(app, `wild/${name}-other`)).toBe(accepted);
  });
});
