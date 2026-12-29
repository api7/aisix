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
// the provider key's default headers does not go out beside the form's own,
// nor beside that of the JSON requests on the same surfaces.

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

const JSON_REPLIES: Record<string, unknown> = {
  "/v1/batches": { id: "batch_1", object: "batch", status: "validating", input_file_id: "file-1" },
  "/v1/videos": { id: "video_1", object: "video", status: "queued", model: "upstream-model" },
};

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
        const reply = ROUTES.find((r) => r.path === req.url)?.reply ?? JSON_REPLIES[req.url!];
        res.statusCode = reply ? 200 : 404;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(reply ?? {}));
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

  test("a JSON request on these surfaces has one Content-Type too", async (ctx) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return;
    }
    const post = async (path: string, body: BodyInit, contentType?: string) => {
      const resp = await fetch(`${app!.proxyUrl}${path}`, {
        method: "POST",
        headers: {
          authorization: `Bearer ${CALLER_PLAINTEXT}`,
          ...(contentType && { "content-type": contentType }),
        },
        body,
      });
      expect(resp.status, path).toBe(200);
      return (await resp.json()) as { id: string };
    };
    const form = new FormData();
    form.set("model", "multipart-form");
    form.set("purpose", "batch");
    form.set("file", new Blob(["{}\n"]), "a.jsonl");
    const file = await post("/v1/files", form);

    const json = "application/json";
    await post(
      "/v1/batches",
      JSON.stringify({
        input_file_id: file.id,
        endpoint: "/v1/chat/completions",
        completion_window: "24h",
      }),
      json,
    );
    expect(received!.contentTypes).toEqual([json]);
    await post("/v1/videos", JSON.stringify({ model: "multipart-form", prompt: "a cat" }), json);
    expect(received!.contentTypes).toEqual([json]);
  });
});
