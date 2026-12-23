import { execFileSync } from "node:child_process";
import { createHash, generateKeyPairSync, randomUUID, X509Certificate } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer as createHttpsServer } from "node:https";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: Vertex AI and Azure OpenAI provider keys with
// `auth_type: "default_chain"` take their token from the gateway's own
// environment. Every identity endpoint is a mock reached through the
// endpoint-override variables Google's and Microsoft's client libraries
// read (GCE_METADATA_HOST, AZURE_POD_IDENTITY_AUTHORITY_HOST,
// AZURE_AUTHORITY_HOST, IDENTITY_ENDPOINT, and the URLs inside the
// credential files).
//
// Four gateways, one per environment:
// - metadata: Vertex through the metadata server; Azure through managed
//   identity, system-assigned and user-assigned (client_id on the key).
// - federation: Vertex through a workload identity federation file
//   (file-sourced subject token, STS exchange, service account
//   impersonation); Azure through AKS workload identity.
// - static env: Vertex through a service-account key file; Azure through
//   client credentials in AZURE_TENANT_ID / AZURE_CLIENT_ID / AZURE_CLIENT_SECRET.
// - app service: Azure through the App Service / Container Apps managed
//   identity endpoint (IDENTITY_ENDPOINT + IDENTITY_HEADER), chosen over
//   the instance metadata service the same gateway can also reach.
// - service fabric: Azure through the Service Fabric managed identity
//   endpoint (IDENTITY_SERVER_THUMBPRINT beside the App Service pair),
//   served over TLS with a self-signed certificate named only by that
//   thumbprint.
// - arc: Azure Arc (IDENTITY_ENDPOINT + IMDS_ENDPOINT). The agent's
//   challenge key file lives in a fixed system directory a test cannot
//   write, so this gateway only shows Arc is asked instead of the instance
//   metadata service; the key-file exchange is covered by the crate's tests.

const CALLER = "sk-default-chain-auth-e2e";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const LEAK = "LEAKMARKER-default-chain";

type Received = { method: string; path: string; headers: Record<string, string>; raw: string };

type Reply = { status?: number; body: unknown; sse?: boolean; headers?: Record<string, string> };

async function listen(handler: (r: Received) => Reply) {
  const received: Received[] = [];
  const server = createServer((req: IncomingMessage, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const r: Received = {
        method: req.method ?? "",
        path: req.url ?? "",
        headers: Object.fromEntries(
          Object.entries(req.headers).map(([k, v]) => [k, Array.isArray(v) ? v.join(",") : (v ?? "")]),
        ),
        raw,
      };
      received.push(r);
      const reply = handler(r);
      res.writeHead(reply.status ?? 200, {
        "content-type": reply.sse ? "text/event-stream" : "application/json",
        ...reply.headers,
      });
      res.end(typeof reply.body === "string" ? reply.body : JSON.stringify(reply.body));
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return { server, url: `http://127.0.0.1:${addr.port}`, host: `127.0.0.1:${addr.port}`, received };
}

async function close(server: Server | undefined) {
  if (server) await new Promise<void>((resolve) => server.close(() => resolve()));
}

const GEMINI_REPLY = {
  candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }],
  usageMetadata: { promptTokenCount: 3, candidatesTokenCount: 1, totalTokenCount: 4 },
};
const CHAT_REPLY = {
  id: "chatcmpl-1",
  object: "chat.completion",
  created: 1,
  model: "gpt-4o",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
};

/** One mock answering both model APIs and every identity endpoint. */
async function startCloud() {
  return listen((r) => {
    const path = r.path.split("?")[0];
    if (path.includes(":streamGenerateContent")) {
      return { sse: true, body: `data: ${JSON.stringify(GEMINI_REPLY)}\r\n\r\n` };
    }
    if (path.includes(":generateContent")) return { body: GEMINI_REPLY };
    if (path.endsWith("/chat/completions")) return { body: CHAT_REPLY };
    if (path === "/computeMetadata/v1/instance/service-accounts/default/token") {
      return r.headers["metadata-flavor"] === "Google"
        ? { body: { access_token: "ya29.gce-metadata", expires_in: 3599, token_type: "Bearer" } }
        : { status: 403, body: { error: "missing Metadata-Flavor" } };
    }
    if (path === "/metadata/identity/oauth2/token") {
      if (r.headers.metadata !== "true") return { status: 400, body: { error: "missing Metadata" } };
      const q = new URL(r.path, "http://x").searchParams;
      const id = q.get("client_id");
      return {
        body: {
          access_token: id ? `entra.mi-user-${id}` : "entra.mi-system",
          expires_in: "3599",
          resource: q.get("resource"),
          token_type: "Bearer",
        },
      };
    }
    if (path === "/msi/token") {
      const q = new URL(r.path, "http://x").searchParams;
      if (r.headers["x-identity-header"] !== "app-service-secret" || q.get("api-version") !== "2019-08-01") {
        return { status: 400, body: { error: "bad identity request" } };
      }
      const id = q.get("client_id");
      return {
        body: {
          access_token: id ? `entra.app-service-user-${id}` : "entra.app-service-system",
          expires_on: String(Math.floor(Date.now() / 1000) + 3600),
          resource: q.get("resource"),
          token_type: "Bearer",
        },
      };
    }
    if (path === "/arc/token") {
      return {
        status: 401,
        headers: { "www-authenticate": "Basic realm=/var/opt/azcmagent/tokens/aisix-e2e.key" },
        body: { error: "unauthorized" },
      };
    }
    if (path === "/sts/v1/token") {
      const form = new URLSearchParams(r.raw);
      return form.get("subject_token") === "oidc-subject-token"
        ? { body: { access_token: "ya29.federated", expires_in: 3600, token_type: "Bearer" } }
        : { status: 400, body: { error: "invalid_grant" } };
    }
    if (path.endsWith(":generateAccessToken")) {
      return r.headers.authorization === "Bearer ya29.federated"
        ? {
            body: {
              accessToken: "ya29.impersonated",
              expireTime: new Date(Date.now() + 3600_000).toISOString(),
            },
          }
        : { status: 401, body: { error: "unauthenticated" } };
    }
    if (path === "/google/token") {
      return new URLSearchParams(r.raw).get("grant_type") === "urn:ietf:params:oauth:grant-type:jwt-bearer"
        ? { body: { access_token: "ya29.sa-key-file", expires_in: 3600, token_type: "Bearer" } }
        : { status: 400, body: { error: "unsupported_grant_type" } };
    }
    if (path === "/tenant-e2e/oauth2/v2.0/token") {
      const form = new URLSearchParams(r.raw);
      if (form.get("scope") !== "https://cognitiveservices.azure.com/.default") {
        return { status: 400, body: { error: "invalid_scope" } };
      }
      if (form.get("client_assertion") === "aks-projected-token") {
        return { body: { access_token: "entra.workload", expires_in: 3600, token_type: "Bearer" } };
      }
      if (form.get("client_secret") === "env-client-secret") {
        return { body: { access_token: "entra.client-secret", expires_in: 3600, token_type: "Bearer" } };
      }
      return { status: 401, body: { error: "invalid_client" } };
    }
    return { status: 404, body: { error: `unexpected ${path}` } };
  });
}

/**
 * A Service Fabric managed identity endpoint: HTTPS with a self-signed
 * certificate whose CN is not the address the gateway dials. Returns the
 * endpoint, the certificate's SHA-1 thumbprint as Node prints it (with
 * colons), and the requests it received.
 */
async function startServiceFabric(dir: string) {
  const p = (name: string) => join(dir, name);
  execFileSync(
    "openssl",
    ["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", p("sf.key"), "-out", p("sf.crt"),
      "-days", "1", "-subj", "/CN=sf-cluster-node"],
    { stdio: ["ignore", "pipe", "pipe"] },
  );
  const cert = readFileSync(p("sf.crt"), "utf8");
  const received: Received[] = [];
  const server = createHttpsServer({ key: readFileSync(p("sf.key"), "utf8"), cert }, (req, res) => {
    const q = new URL(req.url ?? "", "https://x").searchParams;
    received.push({ method: req.method ?? "", path: req.url ?? "", headers: {}, raw: "" });
    const ok =
      req.headers.secret === "sf-secret" &&
      q.get("api-version") === "2019-07-01-preview" &&
      q.get("resource") === "https://cognitiveservices.azure.com";
    res.writeHead(ok ? 200 : 401, { "content-type": "application/json" });
    res.end(
      JSON.stringify(
        ok
          ? {
              access_token: "entra.service-fabric",
              expires_on: String(Math.floor(Date.now() / 1000) + 3600),
              resource: q.get("resource"),
              token_type: "Bearer",
            }
          : { error: { code: "SecretHeaderNotFound" } },
      ),
    );
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    server,
    endpoint: `https://127.0.0.1:${addr.port}/metadata/identity/oauth2/token`,
    thumbprint: new X509Certificate(cert).fingerprint,
    received,
  };
}

function opensslAvailable(): boolean {
  try {
    execFileSync("openssl", ["version"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}

/** Identity variables a CI runner might carry, cleared for every gateway. */
const CLEARED_ENV = {
  GOOGLE_APPLICATION_CREDENTIALS: "",
  GCE_METADATA_HOST: "",
  GCE_METADATA_ROOT: "",
  // A per-run directory that does not exist, so a developer's own
  // `gcloud auth application-default login` is never picked up.
  CLOUDSDK_CONFIG: join(tmpdir(), `aisix-default-chain-no-gcloud-${randomUUID()}`),
  AZURE_TENANT_ID: "",
  AZURE_CLIENT_ID: "",
  AZURE_CLIENT_SECRET: "",
  AZURE_FEDERATED_TOKEN_FILE: "",
  AZURE_AUTHORITY_HOST: "",
  AZURE_POD_IDENTITY_AUTHORITY_HOST: "",
  IDENTITY_ENDPOINT: "",
  IDENTITY_HEADER: "",
  IDENTITY_SERVER_THUMBPRINT: "",
  IMDS_ENDPOINT: "",
  MSI_ENDPOINT: "",
  MSI_SECRET: "",
};

type Key = { name: string; adapter: "vertex" | "azure-openai"; secret: Record<string, unknown> };

const vertexKey = (name: string, extra: Record<string, unknown> = {}): Key => ({
  name,
  adapter: "vertex",
  secret: { auth_type: "default_chain", project: "proj-e2e", region: "us-central1", ...extra },
});
const azureKey = (name: string, extra: Record<string, unknown> = {}): Key => ({
  name,
  adapter: "azure-openai",
  secret: { auth_type: "default_chain", ...extra },
});

async function gateway(env: Record<string, string>, keys: Key[], cloudUrl: string) {
  const etcd = new EtcdClient();
  const app = await spawnApp({ extraEnv: { ...CLEARED_ENV, ...env } });
  try {
    await provision(app, etcd, keys, cloudUrl);
  } catch (err) {
    await app.exit();
    throw err;
  }
  return app;
}

async function provision(app: SpawnedApp, etcd: EtcdClient, keys: Key[], cloudUrl: string) {
  const seed = new SeedClient(etcd, app.etcdPrefix);
  for (const key of keys) {
    const pk = await seed.createProviderKey({
      display_name: `${key.name}-pk`,
      provider: key.adapter === "vertex" ? "google" : "azure",
      adapter: key.adapter,
      api_key: JSON.stringify(key.secret),
      api_base: cloudUrl,
    });
    await seed.createModel({
      display_name: key.name,
      provider: key.adapter === "vertex" ? "google" : "azure",
      model_name: key.adapter === "vertex" ? "gemini-2.5-flash" : "gpt4o-deployment",
      provider_key_id: pk.id,
    });
  }
  await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] });
  await waitConfigPropagation(async () => {
    const r = await fetch(`${app.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
    await r.text();
    return r.status === 200;
  });
}

describe("default_chain provider-key authentication", () => {
  let cloud: Awaited<ReturnType<typeof startCloud>> | undefined;
  let fabric: Awaited<ReturnType<typeof startServiceFabric>> | undefined;
  const apps: Record<string, SpawnedApp> = {};
  let dir: string | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    cloud = await startCloud();
    dir = mkdtempSync(join(tmpdir(), "aisix-default-chain-"));

    apps.metadata = await gateway(
      { GCE_METADATA_HOST: cloud.host, AZURE_POD_IDENTITY_AUTHORITY_HOST: cloud.url },
      [
        vertexKey("vertex-metadata"),
        azureKey("azure-mi-system"),
        azureKey("azure-mi-user", { client_id: "uami-e2e" }),
        vertexKey("vertex-bad", { access_token: LEAK }),
        azureKey("azure-bad", { client_secret: LEAK }),
      ],
      cloud.url,
    );

    const subject = join(dir, "oidc-token");
    writeFileSync(subject, "oidc-subject-token\n");
    const wif = join(dir, "wif.json");
    writeFileSync(
      wif,
      JSON.stringify({
        type: "external_account",
        audience: "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/pool/providers/prov",
        subject_token_type: "urn:ietf:params:oauth:token-type:jwt",
        token_url: `${cloud.url}/sts/v1/token`,
        service_account_impersonation_url: `${cloud.url}/v1/projects/-/serviceAccounts/gw@proj-e2e.iam.gserviceaccount.com:generateAccessToken`,
        credential_source: { file: subject, format: { type: "text" } },
      }),
    );
    const aksToken = join(dir, "azure-identity-token");
    writeFileSync(aksToken, "aks-projected-token");
    apps.federation = await gateway(
      {
        GOOGLE_APPLICATION_CREDENTIALS: wif,
        AZURE_TENANT_ID: "tenant-e2e",
        AZURE_CLIENT_ID: "app-e2e",
        AZURE_FEDERATED_TOKEN_FILE: aksToken,
        AZURE_AUTHORITY_HOST: cloud.url,
      },
      [vertexKey("vertex-wif"), azureKey("azure-workload")],
      cloud.url,
    );

    const { privateKey } = generateKeyPairSync("rsa", { modulusLength: 2048 });
    const saFile = join(dir, "sa.json");
    writeFileSync(
      saFile,
      JSON.stringify({
        type: "service_account",
        client_email: "gw@proj-e2e.iam.gserviceaccount.com",
        private_key: privateKey.export({ type: "pkcs8", format: "pem" }),
        token_uri: `${cloud.url}/google/token`,
      }),
    );
    apps.staticEnv = await gateway(
      {
        GOOGLE_APPLICATION_CREDENTIALS: saFile,
        AZURE_TENANT_ID: "tenant-e2e",
        AZURE_CLIENT_ID: "app-e2e",
        AZURE_CLIENT_SECRET: "env-client-secret",
        AZURE_AUTHORITY_HOST: cloud.url,
      },
      [vertexKey("vertex-sa-file"), azureKey("azure-env-secret")],
      cloud.url,
    );

    apps.appService = await gateway(
      {
        IDENTITY_ENDPOINT: `${cloud.url}/msi/token`,
        IDENTITY_HEADER: "app-service-secret",
        AZURE_POD_IDENTITY_AUTHORITY_HOST: cloud.url,
      },
      [azureKey("azure-app-service-system"), azureKey("azure-app-service-user", { client_id: "uami-as" })],
      cloud.url,
    );

    if (opensslAvailable()) {
      fabric = await startServiceFabric(dir);
      apps.serviceFabric = await gateway(
        {
          IDENTITY_ENDPOINT: fabric.endpoint,
          IDENTITY_HEADER: "sf-secret",
          IDENTITY_SERVER_THUMBPRINT: fabric.thumbprint,
          AZURE_POD_IDENTITY_AUTHORITY_HOST: cloud.url,
        },
        [azureKey("azure-sf-system"), azureKey("azure-sf-user", { client_id: "uami-sf" })],
        cloud.url,
      );
    }

    apps.arc = await gateway(
      {
        IDENTITY_ENDPOINT: `${cloud.url}/arc/token`,
        IMDS_ENDPOINT: "http://localhost:40342",
        AZURE_POD_IDENTITY_AUTHORITY_HOST: cloud.url,
      },
      [azureKey("azure-arc")],
      cloud.url,
    );
  }, 120_000);

  afterAll(async () => {
    for (const app of Object.values(apps)) await app.exit();
    await close(cloud?.server);
    await close(fabric?.server);
    if (dir) rmSync(dir, { recursive: true, force: true });
  });

  async function call(app: string, path: string, body: Record<string, unknown>) {
    const before = cloud!.received.length;
    const res = await fetch(`${apps[app].proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    const sent = cloud!.received.slice(before);
    const model = sent.filter((r) => /generatecontent|chat\/completions/i.test(r.path));
    return { status: res.status, text, sent, model };
  }

  const chat = (app: string, model: string, stream = false) =>
    call(app, "/v1/chat/completions", { model, stream, messages: [{ role: "user", content: "hi" }] });
  const messages = (app: string, model: string) =>
    call(app, "/v1/messages", { model, max_tokens: 16, messages: [{ role: "user", content: "hi" }] });

  test.for([
    ["metadata", "vertex-metadata", "Bearer ya29.gce-metadata"],
    ["metadata", "azure-mi-system", "Bearer entra.mi-system"],
    ["metadata", "azure-mi-user", "Bearer entra.mi-user-uami-e2e"],
    ["federation", "vertex-wif", "Bearer ya29.impersonated"],
    ["federation", "azure-workload", "Bearer entra.workload"],
    ["staticEnv", "vertex-sa-file", "Bearer ya29.sa-key-file"],
    ["staticEnv", "azure-env-secret", "Bearer entra.client-secret"],
    ["appService", "azure-app-service-system", "Bearer entra.app-service-system"],
    ["appService", "azure-app-service-user", "Bearer entra.app-service-user-uami-as"],
    ["serviceFabric", "azure-sf-system", "Bearer entra.service-fabric"],
  ])("%s gateway: %s authenticates with the environment's token", async ([app, model, bearer], ctx) => {
    if (!etcdReachable || !apps[app]) return ctx.skip();
    for (const [label, run] of [
      ["chat", () => chat(app, model)],
      ["chat stream", () => chat(app, model, true)],
      ["messages", () => messages(app, model)],
    ] as const) {
      const r = await run();
      expect(r.status, `${label}: ${r.text}`).toBe(200);
      expect(r.model.length, `${label}: ${r.text} ${JSON.stringify(r.sent.map((s) => s.path))}`).toBe(1);
      expect(r.model[0].headers.authorization, label).toBe(bearer);
      expect(r.model[0].headers["api-key"], label).toBeUndefined();
    }
  });

  test("service fabric: a client_id is refused without asking any identity endpoint", async (ctx) => {
    if (!etcdReachable || !apps.serviceFabric) return ctx.skip();
    const before = fabric!.received.length;
    const r = await chat("serviceFabric", "azure-sf-user");
    expect(r.status, r.text).toBeGreaterThanOrEqual(400);
    expect(r.text).toContain("client_id");
    expect(r.sent).toEqual([]);
    expect(fabric!.received.length).toBe(before);
  });

  test("arc: the Arc agent is asked, not the instance metadata service", async (ctx) => {
    if (!etcdReachable || !apps.arc) return ctx.skip();
    const r = await chat("arc", "azure-arc");
    expect(r.status, r.text).toBeGreaterThanOrEqual(400);
    const paths = r.sent.map((s) => s.path.split("?")[0]);
    expect(paths).toContain("/arc/token");
    expect(paths).not.toContain("/metadata/identity/oauth2/token");
    expect(r.model).toEqual([]);
    const arc = r.sent.find((s) => s.path.startsWith("/arc/token"))!;
    expect(arc.headers.metadata).toBe("true");
    expect(new URL(arc.path, "http://x").searchParams.get("api-version")).toBe("2020-06-01");
  });

  test("tokens are cached: one identity call serves repeated requests", async (ctx) => {
    if (!etcdReachable || !apps.metadata) return ctx.skip();
    for (const model of ["vertex-metadata", "azure-mi-system"]) {
      const warm = await chat("metadata", model);
      expect(warm.status, warm.text).toBe(200);
    }
    const r1 = await chat("metadata", "vertex-metadata");
    const r2 = await chat("metadata", "azure-mi-system");
    for (const r of [r1, r2]) {
      expect(r.status, r.text).toBe(200);
      expect(r.sent.filter((s) => s.path.includes("token")).length).toBe(0);
    }
  });

  test.for(["vertex-bad", "azure-bad"])(
    "%s: a static credential field beside default_chain is refused without calling out",
    async (model, ctx) => {
      if (!etcdReachable || !apps.metadata) return ctx.skip();
      const r = await chat("metadata", model);
      expect(r.status).toBeGreaterThanOrEqual(400);
      expect(r.sent).toEqual([]);
      expect(r.text).not.toContain(LEAK);
    },
  );
});
