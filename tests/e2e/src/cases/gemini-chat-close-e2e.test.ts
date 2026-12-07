import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer, type Server } from "node:https";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { gzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp,
} from "../harness/index.js";

const CALLER = "gemini-chat-close-caller";
const MODEL = "gemini-chat-close";
const COMPRESSED_MODEL = "gemini-chat-close-gzip";
const UPSTREAM_MODEL = "upstream-model";
const TEXT = "Hello from Gemini.";
const USAGE = { promptTokenCount: 4, candidatesTokenCount: 1, totalTokenCount: 5 };
const CANDIDATE = { content: { role: "model", parts: [{ text: TEXT }] }, index: 0 };
const STOP = { index: 0, finishReason: "STOP" };
const frame = (value: object) => `data: ${JSON.stringify(value)}\n\n`;

describe("Gemini Chat over a close-delimited HTTPS response", () => {
  let dir: string | undefined;
  let upstream: Server | undefined;
  let app: SpawnedApp | undefined;
  let encoding: string | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    dir = mkdtempSync(join(tmpdir(), "aisix-gemini-chat-close-"));
    const keyFile = join(dir, "server.key");
    const certFile = join(dir, "server.crt");
    execFileSync("openssl", [
      "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
      "-nodes", "-keyout", keyFile, "-out", certFile, "-days", "1", "-subj", "/CN=127.0.0.1",
      "-addext", "subjectAltName=IP:127.0.0.1", "-addext", "basicConstraints=critical,CA:FALSE",
    ], { stdio: "pipe" });
    const cert = readFileSync(certFile, "utf8");
    const server = createServer({ key: readFileSync(keyFile), cert }, async (req, res) => {
      if (req.url !== `/v1/models/${UPSTREAM_MODEL}:streamGenerateContent?alt=sse`) {
        res.writeHead(404).end();
        return;
      }
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(chunk);
      const prompt = JSON.parse(Buffer.concat(chunks).toString("utf8")).contents[0].parts[0].text;
      encoding = req.headers["accept-encoding"];
      const tail = {
        candidates: prompt === "missing finish" ? undefined : [STOP],
        usageMetadata: prompt === "missing usage" ? undefined : USAGE,
      };
      const stream = frame({}) + frame({ candidates: [CANDIDATE] }) + frame(tail)
        + (prompt === "partial next frame" ? 'data: {"candidates":' : "");
      const bytes = prompt === "gzip length" ? gzipSync(stream) : Buffer.from(stream);
      const headers: Record<string, string | number> = {
        connection: "close",
        "content-type": "text/event-stream",
      };
      if (prompt === "wrong length" || prompt === "gzip length") {
        headers["content-length"] = bytes.length + 64;
      } else if (prompt === "missing final chunk") {
        headers["transfer-encoding"] = "chunked";
      }
      if (prompt === "gzip length") headers["content-encoding"] = "gzip";
      res.useChunkedEncodingByDefault = false;
      res.writeHead(200, headers);
      // Close TCP after flushing the data without sending TLS close_notify.
      res.write(bytes, () => req.socket.destroy());
    });
    upstream = server;
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const origin = `https://127.0.0.1:${(server.address() as AddressInfo).port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const model of [MODEL, COMPRESSED_MODEL]) {
      const pk = await seed.createProviderKey({
        display_name: model, provider: "openai", adapter: "openai", api_key: "gemini-fixture-key",
        api_base: origin, tls: { ca_cert: cert },
        apis: { chat_completions: { enabled: false }, gemini: { base: `${origin}/v1` } },
        ...(model === COMPRESSED_MODEL ? { request: { default_headers: { "accept-encoding": "gzip" } } } : {}),
      });
      await seed.createModel({
        display_name: model, provider: "openai", model_name: UPSTREAM_MODEL,
        provider_key_id: pk.id, cooldown: { enabled: false },
      });
    }
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: [MODEL, COMPRESSED_MODEL],
    });
    const client = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await client.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    if (upstream) await new Promise<void>((resolve) => upstream!.close(() => resolve()));
    if (dir) rmSync(dir, { recursive: true, force: true });
  });

  async function chat(prompt: string, model = MODEL): Promise<string> {
    const response = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({
        model, stream: true, stream_options: { include_usage: true },
        messages: [{ role: "user", content: prompt }],
      }),
    });
    expect(response.status).toBe(200);
    return response.text();
  }

  test("finishes after a complete candidate and usage frame", async (ctx) => {
    if (!app) return ctx.skip();
    const body = await chat("complete");
    expect(body).toContain(TEXT);
    expect(body).toContain('"finish_reason":"stop"');
    expect(body).toContain('"prompt_tokens":4');
    expect(body).toContain('"completion_tokens":1');
    expect(body).toContain('"total_tokens":5');
    expect(body).toContain("data: [DONE]");
    expect(body).not.toContain("event: error");
    expect(encoding).toBe("identity");
  });

  for (const prompt of ["missing finish", "missing usage", "partial next frame", "wrong length", "missing final chunk", "gzip length"]) {
    test(`keeps a transport error for ${prompt}`, async (ctx) => {
      if (!app) return ctx.skip();
      const body = await chat(prompt, prompt === "gzip length" ? COMPRESSED_MODEL : MODEL);
      expect(body).toContain(TEXT);
      expect(body).toContain('"type":"transport_error"');
      expect(body).not.toContain("data: [DONE]");
      if (prompt === "gzip length") expect(encoding).toBe("gzip");
    });
  }
});
