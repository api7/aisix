import { createHash } from "node:crypto";
import { WebSocket as WsClient, WebSocketServer } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  signedJobId,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a Provider Key may name its `provider` and leave `adapter` out. The
// endpoints that call the upstream directly serve an `openai` key like that
// the way chat completions does.

const CALLER = "sk-provider-only-key";

describe("a provider key without an adapter", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let http: OpenAiUpstream | undefined;
  let ws: WebSocketServer | undefined;
  let callerId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    http = await startOpenAiUpstream({ nonStreamBody: { object: "list", data: [], has_more: false } });
    ws = new WebSocketServer({ host: "127.0.0.1", port: 0 });
    ws.on("connection", (socket) => socket.send(JSON.stringify({ type: "session.created" })));
    await new Promise<void>((resolve) => ws!.on("listening", resolve));

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [name, base] of [
      ["http", `${http.baseUrl}/v1`],
      ["ws", `http://127.0.0.1:${(ws.address() as { port: number }).port}/v1`],
    ]) {
      const pk = await seed.createProviderKey({
        display_name: `no-adapter-${name}-pk`,
        provider: "openai",
        adapter: undefined,
        api_key: "sk-upstream",
        api_base: base,
      });
      await seed.createModel({
        display_name: `no-adapter-${name}`,
        provider: "openai",
        model_name: "gpt-mock",
        provider_key_id: pk.id,
      });
    }
    callerId = (
      await seed.createApiKey({
        key_hash: createHash("sha256").update(CALLER).digest("hex"),
        allowed_models: ["*"],
      })
    ).id;
    const client = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await client.listModels()).status === 200);
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await http?.close();
    ws?.close();
  });

  test("opens a realtime session", async () => {
    if (!etcdReachable || !app) return;
    const client = new WsClient(`${app.proxyUrl.replace("http://", "ws://")}/v1/realtime?model=no-adapter-ws`, {
      headers: { authorization: `Bearer ${CALLER}` },
    });
    const first = await new Promise<string>((resolve, reject) => {
      client.on("message", (d) => resolve(d.toString()));
      client.on("unexpected-response", (_q, res) => reject(new Error(`upgrade refused: ${res.statusCode}`)));
      client.on("error", reject);
    });
    client.terminate();
    expect(JSON.parse(first).type).toBe("session.created");
  });

  test.each(["files", "batches", "fine_tuning/jobs"])("retrieves from /v1/%s", async (route) => {
    if (!etcdReachable || !app || !http) return;
    const id = signedJobId("obj-1", "no-adapter-http", callerId);
    const res = await fetch(`${app.proxyUrl}/v1/${route}/${id}`, { headers: { authorization: `Bearer ${CALLER}` } });
    expect(res.status, await res.text()).toBe(200);
    expect(http.receivedRequests.at(-1)?.path).toBe(`/v1/${route}/obj-1`);
  });
});
