import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// The form the gateway rebuilds from an upload, on every route that takes
// one: an upload of many parts goes through whole, and a Content-Type among
// the provider key's default headers does not go out beside the form's own.

const CALLER_PLAINTEXT = "sk-multipart-upstream-form";
const PARTS = 20_000;

interface Received {
  contentTypes: string[];
  contentLength: string | undefined;
  body: Buffer;
}

const ROUTES = [
  {
    path: "/v1/audio/transcriptions",
    file: "file",
    reply: { text: "hello", usage: { type: "duration", seconds: 1 } },
  },
  {
    path: "/v1/images/edits",
    file: "image",
    reply: { created: 1, data: [{ b64_json: "aGk=" }] },
  },
  {
    path: "/v1/files",
    file: "file",
    reply: { id: "file-1", object: "file", bytes: 1, created_at: 1, filename: "a", purpose: "batch" },
  },
];

describe("the form rebuilt for the upstream", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let received: Received | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const names = req.rawHeaders.filter((_, i) => i % 2 === 0);
        received = {
          contentTypes: names.flatMap((name, i) =>
            name.toLowerCase() === "content-type" ? [req.rawHeaders[i * 2 + 1]] : [],
          ),
          contentLength: req.headers["content-length"],
          body: Buffer.concat(chunks),
        };
        const route = ROUTES.find((r) => r.path === req.url);
        res.statusCode = route ? 200 : 404;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(route?.reply ?? {}));
      });
    });
    const port = await pickFreePort();
    await new Promise<void>((resolve) => upstream!.listen(port, "127.0.0.1", resolve));

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "multipart-form-pk",
      api_key: "sk-mock",
      api_base: `http://127.0.0.1:${port}/v1`,
      request: { default_headers: { "Content-Type": "application/x-operator" } },
    });
    await seed.createModel({
      display_name: "multipart-form",
      provider: "openai",
      model_name: "upstream-model",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER_PLAINTEXT).digest("hex"),
      allowed_models: ["*"],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    upstream?.closeAllConnections();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  test.for(ROUTES)("$path", async ({ path, file }, ctx) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return;
    }
    const form = new FormData();
    form.set("model", "multipart-form");
    form.set("prompt", "a cat");
    form.set(file, new Blob(["bytes"], { type: "image/png" }), "a.png");
    for (let i = 0; i < PARTS; i++) form.append("extra[]", String(i));

    received = undefined;
    const resp = await fetch(`${app.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      body: form,
    });
    expect(resp.status, await resp.text()).toBe(200);

    const { contentTypes, contentLength, body } = received!;
    expect(contentTypes).toHaveLength(1);
    expect(contentTypes[0]).toMatch(/^multipart\/form-data; boundary=/);
    expect(contentLength).toBe(String(body.length));
    const sent = await new Response(body, { headers: { "content-type": contentTypes[0] } }).formData();
    expect(sent.getAll("extra[]")).toEqual(Array.from({ length: PARTS }, (_, i) => String(i)));
    expect(sent.get("prompt")).toBe("a cat");
    const upload = sent.get(file) as File;
    expect([upload.name, upload.type, await upload.text()]).toEqual(["a.png", "image/png", "bytes"]);
    // A file belongs to an account, not to a model.
    expect(sent.get("model")).toBe(path === "/v1/files" ? null : "upstream-model");
  });
});
