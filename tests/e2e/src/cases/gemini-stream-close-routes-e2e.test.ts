import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer, type Server } from "node:https";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp,
} from "../harness/index.js";

// E2E: a Gemini stream answered as a close-delimited HTTP/1.1 body over
// HTTPS, whose server closes TCP without TLS close_notify after its last
// event. Every route that reads a Gemini stream — Chat Completions,
// Messages and Responses translated to Gemini, and the Gemini ingress — on
// both the Gemini API and Vertex AI ends the downstream stream normally
// once the final event arrived, and still reports the failure when the
// connection closes before it.

const CALLER = "gemini-stream-close-routes-caller";
const STUDIO_MODEL = "studio-close";
const VERTEX_MODEL = "vertex-close";
const STUDIO_UPSTREAM = "upstream-model";
const VERTEX_UPSTREAM = "gemini-2.5-flash";
const PROJECT = "proj-close";
const LOCATION = "us-central1";
const STUDIO_PATH = `/v1/models/${STUDIO_UPSTREAM}:streamGenerateContent?alt=sse`;
const VERTEX_PATH =
  `/v1/projects/${PROJECT}/locations/${LOCATION}/publishers/google/models/${VERTEX_UPSTREAM}:streamGenerateContent?alt=sse`;
const TEXT = "Hello from Gemini.";
const USAGE = { promptTokenCount: 4, candidatesTokenCount: 3, totalTokenCount: 7 };
const frame = (value: object) => `data: ${JSON.stringify(value)}\n\n`;
const ERROR = /event: error|"error":\{|response\.failed/;

type Ingress = "chat" | "messages" | "responses" | "gemini";

function request(ingress: Ingress, model: string, prompt: string): { path: string; body: object } {
  switch (ingress) {
    case "chat":
      return {
        path: "/v1/chat/completions",
        body: { model, stream: true, messages: [{ role: "user", content: prompt }] },
      };
    case "messages":
      return {
        path: "/v1/messages",
        body: { model, max_tokens: 64, stream: true, messages: [{ role: "user", content: prompt }] },
      };
    case "responses":
      return { path: "/v1/responses", body: { model, stream: true, input: prompt } };
    case "gemini":
      return {
        path: `/v1beta/models/${model}:streamGenerateContent?alt=sse`,
        body: { contents: [{ role: "user", parts: [{ text: prompt }] }] },
      };
  }
}

/** The stream reached the end its protocol defines, with no error. */
function completed(ingress: Ingress, body: string): boolean {
  if (ERROR.test(body) || !body.includes(TEXT)) return false;
  switch (ingress) {
    case "chat":
      return body.includes("data: [DONE]");
    case "messages":
      return body.includes("event: message_stop");
    case "responses":
      return body.includes("event: response.completed");
    case "gemini":
      return body.includes('"finishReason":"STOP"');
  }
}

describe("Gemini streams that close without TLS close_notify, every route", () => {
  let dir: string | undefined;
  let upstream: Server | undefined;
  let app: SpawnedApp | undefined;
  const seen: string[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    dir = mkdtempSync(join(tmpdir(), "aisix-gemini-stream-close-"));
    const keyFile = join(dir, "server.key");
    const certFile = join(dir, "server.crt");
    execFileSync("openssl", [
      "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
      "-nodes", "-keyout", keyFile, "-out", certFile, "-days", "1", "-subj", "/CN=127.0.0.1",
      "-addext", "subjectAltName=IP:127.0.0.1", "-addext", "basicConstraints=critical,CA:FALSE",
    ], { stdio: "pipe" });
    const cert = readFileSync(certFile, "utf8");
    const server = createServer({ key: readFileSync(keyFile), cert }, async (req, res) => {
      const path = req.url ?? "";
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(chunk);
      if (path !== STUDIO_PATH && path !== VERTEX_PATH) {
        res.writeHead(404).end();
        return;
      }
      seen.push(path);
      const truncated = Buffer.concat(chunks).toString("utf8").includes("truncated");
      const content = { candidates: [{ content: { role: "model", parts: [{ text: TEXT }] }, index: 0 }] };
      const final = { candidates: [{ index: 0, finishReason: "STOP" }], usageMetadata: USAGE };
      const stream = frame(content) + (truncated ? "" : frame(final));
      res.useChunkedEncodingByDefault = false;
      res.writeHead(200, { connection: "close", "content-type": "text/event-stream" });
      // Close TCP after flushing the data without sending TLS close_notify.
      res.write(stream, () => req.socket.destroy());
    });
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    upstream = server;
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const origin = `https://127.0.0.1:${(server.address() as AddressInfo).port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const studio = await seed.createProviderKey({
      display_name: STUDIO_MODEL, provider: "openai", adapter: "openai", api_key: "gemini-fixture-key",
      api_base: origin, tls: { ca_cert: cert },
      apis: { chat_completions: { enabled: false }, gemini: { base: `${origin}/v1` } },
    });
    await seed.createModel({
      display_name: STUDIO_MODEL, provider: "openai", model_name: STUDIO_UPSTREAM,
      provider_key_id: studio.id, cooldown: { enabled: false },
    });
    const vertex = await seed.createProviderKey({
      display_name: VERTEX_MODEL, provider: "google-vertex", adapter: "vertex",
      api_key: JSON.stringify({ access_token: "ya29.close", project: PROJECT, region: LOCATION }),
      api_base: origin, tls: { ca_cert: cert },
    });
    await seed.createModel({
      display_name: VERTEX_MODEL, provider: "google-vertex", model_name: VERTEX_UPSTREAM,
      provider_key_id: vertex.id, cooldown: { enabled: false },
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: [STUDIO_MODEL, VERTEX_MODEL],
    });
    const client = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await client.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    if (upstream) await new Promise<void>((resolve) => upstream!.close(() => resolve()));
    if (dir) rmSync(dir, { recursive: true, force: true });
  });

  async function stream(ingress: Ingress, model: string, prompt: string): Promise<string> {
    const { path, body } = request(ingress, model, prompt);
    const offset = seen.length;
    const response = await fetch(app!.proxyUrl + path, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    expect(response.status).toBe(200);
    const text = await response.text();
    expect(seen.slice(offset)).toEqual([model === VERTEX_MODEL ? VERTEX_PATH : STUDIO_PATH]);
    return text;
  }

  const routes = (["chat", "messages", "responses", "gemini"] as const).flatMap((ingress) =>
    [STUDIO_MODEL, VERTEX_MODEL].map((model) => ({ ingress, model })));

  test.for(routes)("$ingress to $model finishes after the final event", async ({ ingress, model }, ctx) => {
    if (!app) return ctx.skip();
    const body = await stream(ingress, model, "complete");
    expect(completed(ingress, body), body).toBe(true);
  });

  test.for(routes)("$ingress to $model reports a close before the final event", async ({ ingress, model }, ctx) => {
    if (!app) return ctx.skip();
    const body = await stream(ingress, model, "truncated");
    expect(body).toContain(TEXT);
    expect(completed(ingress, body), body).toBe(false);
    expect(body).toMatch(ERROR);
  });
});
