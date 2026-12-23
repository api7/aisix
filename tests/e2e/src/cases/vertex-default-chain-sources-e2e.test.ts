import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { createServer as createHttpsServer } from "node:https";
import type { TLSSocket } from "node:tls";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: every Google Application Default Credentials source a Vertex AI
// provider key with `auth_type: "default_chain"` can use, each ending in a
// token exchange against a mock that checks what it was given:
//
// - the credential file named by GOOGLE_APPLICATION_CREDENTIALS, rewritten
//   per case: external_account with url, executable, aws and x509 sources,
//   authorized_user, external_account_authorized_user and
//   impersonated_service_account;
// - the gcloud well-known file under CLOUDSDK_CONFIG;
// - an executable source without GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES
//   is refused before anything runs.
//
// The mocks issue 30-second tokens, which the gateway refreshes on the next
// request, so each case re-reads the rewritten file.

const CALLER = "sk-vertex-default-chain-sources-e2e";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const AUDIENCE = "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/pool/providers/prov";

type Received = { method: string; path: string; headers: Record<string, string>; raw: string; peerCert?: Buffer };
type Reply = { status?: number; body: unknown; sse?: boolean; text?: boolean };

function handle(received: Received[], handler: (r: Received) => Reply) {
  return (req: IncomingMessage, res: ServerResponse) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const socket = req.socket as TLSSocket;
      const peer = typeof socket.getPeerCertificate === "function" ? socket.getPeerCertificate() : undefined;
      const r: Received = {
        method: req.method ?? "",
        path: req.url ?? "",
        headers: Object.fromEntries(
          Object.entries(req.headers).map(([k, v]) => [k, Array.isArray(v) ? v.join(",") : (v ?? "")]),
        ),
        raw,
        peerCert: peer?.raw,
      };
      received.push(r);
      const reply = handler(r);
      res.writeHead(reply.status ?? 200, {
        "content-type": reply.sse ? "text/event-stream" : reply.text ? "text/plain" : "application/json",
      });
      res.end(typeof reply.body === "string" ? reply.body : JSON.stringify(reply.body));
    });
  };
}

async function listenOn(server: Server) {
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return addr.port;
}

async function close(server: Server | undefined) {
  if (server) await new Promise<void>((resolve) => server.close(() => resolve()));
}

const GEMINI_REPLY = {
  candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }],
  usageMetadata: { promptTokenCount: 3, candidatesTokenCount: 1, totalTokenCount: 4 },
};
const token = (access_token: string): Reply => ({
  body: { access_token, expires_in: 30, token_type: "Bearer" },
});
const denied: Reply = { status: 400, body: { error: "invalid_grant" } };

/** The decoded subject token of an AWS-sourced exchange. */
function awsRequest(subjectToken: string): any {
  return JSON.parse(decodeURIComponent(subjectToken));
}

function openssl(args: string[], cwd: string) {
  execFileSync("openssl", args, { cwd, stdio: "pipe" });
}

/** A CA, a server certificate for 127.0.0.1 and a workload client certificate. */
function issueCertificates(dir: string) {
  openssl(
    [
      "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
      "-keyout", "ca.key", "-out", "ca.crt", "-days", "2", "-subj", "/CN=aisix-e2e-wif-ca",
      "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign",
    ],
    dir,
  );
  for (const [name, ext] of [
    ["server", "basicConstraints=CA:FALSE\nsubjectAltName=IP:127.0.0.1\nextendedKeyUsage=serverAuth\n"],
    ["workload", "basicConstraints=CA:FALSE\nsubjectAltName=URI:spiffe://e2e/workload\nextendedKeyUsage=clientAuth\n"],
  ]) {
    openssl(
      [
        "req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
        "-keyout", `${name}.key`, "-out", `${name}.csr`, "-subj", `/CN=${name}`,
      ],
      dir,
    );
    writeFileSync(join(dir, `${name}.ext`), ext);
    openssl(
      [
        "x509", "-req", "-in", `${name}.csr`, "-CA", "ca.crt", "-CAkey", "ca.key", "-CAcreateserial",
        "-days", "2", "-out", `${name}.crt`, "-extfile", `${name}.ext`,
      ],
      dir,
    );
  }
  // Base64 DER of the workload certificate, as the subject token carries it.
  const pem = readFileSync(join(dir, "workload.crt"), "utf8");
  return pem.replace(/-----[^-]+-----/g, "").replace(/\s+/g, "");
}

describe("Vertex default_chain: every Application Default Credentials source", () => {
  let cloud: Server | undefined;
  let mtls: Server | undefined;
  let cloudUrl = "";
  let mtlsUrl = "";
  const received: Received[] = [];
  const apps: Record<string, SpawnedApp> = {};
  let dir = "";
  let workloadDer = "";
  let etcdReachable = false;

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    dir = mkdtempSync(join(tmpdir(), "aisix-vertex-adc-"));
    workloadDer = issueCertificates(dir);

    cloud = createServer(
      handle(received, (r) => {
        const path = r.path.split("?")[0];
        const form = new URLSearchParams(r.raw);
        if (path.includes(":streamGenerateContent")) {
          return { sse: true, body: `data: ${JSON.stringify(GEMINI_REPLY)}\r\n\r\n` };
        }
        if (path.includes(":generateContent")) return { body: GEMINI_REPLY };
        if (path === "/subject") {
          return r.headers["x-subject-auth"] === "yes"
            ? { body: { token: "url-subject" } }
            : { status: 401, body: { error: "no header" } };
        }
        if (path === "/latest/api/token" && r.method === "PUT") return { text: true, body: "imds-session" };
        if (path === "/latest/meta-data/placement/availability-zone") {
          return r.headers["x-aws-ec2-metadata-token"] === "imds-session"
            ? { text: true, body: "us-east-2a" }
            : { status: 401, body: "" };
        }
        if (path === "/latest/meta-data/iam/security-credentials") return { text: true, body: "gw-role" };
        if (path === "/latest/meta-data/iam/security-credentials/gw-role") {
          return { body: { AccessKeyId: "ASIAE2EROLE000000001", SecretAccessKey: "s", Token: "aws-session" } };
        }
        if (path === "/sts/v1/token") {
          const subject = form.get("subject_token") ?? "";
          if (form.get("audience") !== AUDIENCE) return denied;
          if (subject === "url-subject") return token("ya29.from-url");
          if (subject === "exe-subject") return token("ya29.from-executable");
          if (form.get("subject_token_type") === "urn:ietf:params:aws:token-type:aws4_request") {
            const signed = awsRequest(subject);
            const header = (k: string) =>
              signed.headers.find((h: any) => h.key.toLowerCase() === k)?.value as string | undefined;
            const ok =
              signed.url === "https://sts.us-east-2.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15" &&
              signed.method === "POST" &&
              header("x-goog-cloud-target-resource") === AUDIENCE &&
              header("x-amz-security-token") === "aws-session" &&
              /^AWS4-HMAC-SHA256 Credential=ASIAE2EROLE000000001\/\d{8}\/us-east-2\/sts\/aws4_request/.test(
                header("authorization") ?? "",
              );
            return ok ? token("ya29.from-aws") : denied;
          }
          return denied;
        }
        if (path === "/oauth/token" && form.get("grant_type") === "refresh_token") {
          if (form.get("refresh_token") === "user-rt" && form.get("client_secret") === "user-secret") {
            return token("ya29.authorized-user");
          }
          if (form.get("refresh_token") === "source-rt") return token("ya29.source");
          const basic = Buffer.from("wf-client:wf-secret").toString("base64");
          if (form.get("refresh_token") === "workforce-rt" && r.headers.authorization === `Basic ${basic}`) {
            return token("ya29.workforce-user");
          }
          return denied;
        }
        if (path.endsWith(":generateAccessToken")) {
          return r.headers.authorization === "Bearer ya29.source"
            ? {
                body: {
                  accessToken: "ya29.impersonated-sa",
                  expireTime: new Date(Date.now() + 30_000).toISOString(),
                },
              }
            : { status: 401, body: { error: "unauthenticated" } };
        }
        return { status: 404, body: { error: `unexpected ${path}` } };
      }),
    );
    cloud.keepAliveTimeout = 120_000;
    cloud.headersTimeout = 125_000;
    cloudUrl = `http://127.0.0.1:${await listenOn(cloud)}`;

    mtls = createHttpsServer(
      {
        key: readFileSync(join(dir, "server.key")),
        cert: readFileSync(join(dir, "server.crt")),
        ca: readFileSync(join(dir, "ca.crt")),
        requestCert: true,
        rejectUnauthorized: true,
      },
      handle(received, (r) => {
        const form = new URLSearchParams(r.raw);
        const chain = JSON.parse(form.get("subject_token") ?? "[]");
        const presented = r.peerCert?.toString("base64");
        return form.get("subject_token_type") === "urn:ietf:params:oauth:token-type:mtls" &&
          chain[0] === workloadDer &&
          presented === workloadDer
          ? token("ya29.from-x509")
          : denied;
      }),
    ) as unknown as Server;
    mtls.keepAliveTimeout = 120_000;
    mtls.headersTimeout = 125_000;
    mtlsUrl = `https://127.0.0.1:${await listenOn(mtls)}`;

    const cleared = {
      GOOGLE_APPLICATION_CREDENTIALS: "",
      GCE_METADATA_HOST: "127.0.0.1:9",
      GCE_METADATA_ROOT: "",
      CLOUDSDK_CONFIG: join(dir, "no-gcloud"),
      GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES: "",
      GOOGLE_API_CERTIFICATE_CONFIG: "",
      AWS_REGION: "",
      AWS_DEFAULT_REGION: "",
      AWS_ACCESS_KEY_ID: "",
      AWS_SECRET_ACCESS_KEY: "",
      AWS_SESSION_TOKEN: "",
    };
    const gateway = async (env: Record<string, string>, extra?: Record<string, unknown>) => {
      const etcd = new EtcdClient();
      const app = await spawnApp({ extraEnv: { ...cleared, ...env }, extra });
      try {
        const seed = new SeedClient(etcd, app.etcdPrefix);
        const pk = await seed.createProviderKey({
          display_name: "vertex-adc-pk",
          provider: "google",
          adapter: "vertex",
          api_key: JSON.stringify({ auth_type: "default_chain", project: "proj-e2e", region: "us-central1" }),
          api_base: cloudUrl,
        });
        await seed.createModel({
          display_name: "vertex-adc",
          provider: "google",
          model_name: "gemini-2.5-flash",
          provider_key_id: pk.id,
        });
        await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] });
        await waitConfigPropagation(async () => {
          const r = await fetch(`${app.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
          await r.text();
          return r.status === 200;
        });
      } catch (err) {
        await app.exit();
        throw err;
      }
      return app;
    };
    apps.file = await gateway(
      { GOOGLE_APPLICATION_CREDENTIALS: join(dir, "adc.json"), GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES: "1" },
      { upstream: { tls: { ca_file: join(dir, "ca.crt") } } },
    );
    apps.wellKnown = await gateway({ CLOUDSDK_CONFIG: dir });
  }, 120_000);

  afterAll(async () => {
    for (const app of Object.values(apps)) await app.exit();
    await close(cloud);
    await close(mtls);
    if (dir) rmSync(dir, { recursive: true, force: true });
  });

  async function chat(app: string) {
    const before = received.length;
    const res = await fetch(`${apps[app].proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model: "vertex-adc", messages: [{ role: "user", content: "hi" }] }),
    });
    const text = await res.text();
    const sent = received.slice(before);
    return { status: res.status, text, sent, model: sent.filter((r) => /generatecontent/i.test(r.path)) };
  }

  const external = (credential_source: Record<string, unknown>, extra: Record<string, unknown> = {}) => ({
    type: "external_account",
    audience: AUDIENCE,
    subject_token_type: "urn:ietf:params:oauth:token-type:jwt",
    token_url: `${cloudUrl}/sts/v1/token`,
    credential_source,
    ...extra,
  });

  const cases: Array<[string, () => Record<string, unknown>, string]> = [
    [
      "external_account, url source",
      () =>
        external({
          url: `${cloudUrl}/subject`,
          headers: { "x-subject-auth": "yes" },
          format: { type: "json", subject_token_field_name: "token" },
        }),
      "ya29.from-url",
    ],
    [
      "external_account, executable source",
      () => {
        const script = join(dir, "issue-subject.sh");
        writeFileSync(
          script,
          '#!/bin/sh\n[ "$GOOGLE_EXTERNAL_ACCOUNT_AUDIENCE" = "' +
            AUDIENCE +
            '" ] || exit 3\nprintf \'{"version":1,"success":true,"token_type":"urn:ietf:params:oauth:token-type:jwt","id_token":"exe-subject","expiration_time":%s}\' "$(($(date +%s)+600))"\n',
        );
        chmodSync(script, 0o755);
        return external({ executable: { command: script, timeout_millis: 10000 } });
      },
      "ya29.from-executable",
    ],
    [
      "external_account, aws source through IMDSv2",
      () =>
        external(
          {
            environment_id: "aws1",
            region_url: `${cloudUrl}/latest/meta-data/placement/availability-zone`,
            url: `${cloudUrl}/latest/meta-data/iam/security-credentials`,
            regional_cred_verification_url:
              "https://sts.{region}.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15",
            imdsv2_session_token_url: `${cloudUrl}/latest/api/token`,
          },
          { subject_token_type: "urn:ietf:params:aws:token-type:aws4_request" },
        ),
      "ya29.from-aws",
    ],
    [
      "external_account, x509 source over mutual TLS",
      () => {
        writeFileSync(
          join(dir, "certificate_config.json"),
          JSON.stringify({
            cert_configs: { workload: { cert_path: join(dir, "workload.crt"), key_path: join(dir, "workload.key") } },
          }),
        );
        return external(
          { certificate: { certificate_config_location: join(dir, "certificate_config.json") } },
          { subject_token_type: "urn:ietf:params:oauth:token-type:mtls", token_url: `${mtlsUrl}/v1/token` },
        );
      },
      "ya29.from-x509",
    ],
    [
      "authorized_user",
      () => ({
        type: "authorized_user",
        client_id: "user-client",
        client_secret: "user-secret",
        refresh_token: "user-rt",
        token_uri: `${cloudUrl}/oauth/token`,
      }),
      "ya29.authorized-user",
    ],
    [
      "external_account_authorized_user",
      () => ({
        type: "external_account_authorized_user",
        audience: "//iam.googleapis.com/locations/global/workforcePools/wf/providers/p",
        client_id: "wf-client",
        client_secret: "wf-secret",
        refresh_token: "workforce-rt",
        token_url: `${cloudUrl}/oauth/token`,
      }),
      "ya29.workforce-user",
    ],
    [
      "impersonated_service_account",
      () => ({
        type: "impersonated_service_account",
        service_account_impersonation_url: `${cloudUrl}/v1/projects/-/serviceAccounts/gw@proj-e2e.iam.gserviceaccount.com:generateAccessToken`,
        source_credentials: {
          type: "authorized_user",
          client_id: "c",
          client_secret: "s",
          refresh_token: "source-rt",
          token_uri: `${cloudUrl}/oauth/token`,
        },
      }),
      "ya29.impersonated-sa",
    ],
  ];

  test.for(cases)("GOOGLE_APPLICATION_CREDENTIALS: %s", async ([, file, bearer], ctx) => {
    if (!etcdReachable || !apps.file) return ctx.skip();
    writeFileSync(join(dir, "adc.json"), JSON.stringify(file()));
    const r = await chat("file");
    expect(r.status, r.text).toBe(200);
    expect(r.model.length).toBe(1);
    expect(r.model[0].headers.authorization).toBe(`Bearer ${bearer}`);
  });

  test("the gcloud well-known file under CLOUDSDK_CONFIG", async (ctx) => {
    if (!etcdReachable || !apps.wellKnown) return ctx.skip();
    writeFileSync(
      join(dir, "application_default_credentials.json"),
      JSON.stringify({
        type: "authorized_user",
        client_id: "user-client",
        client_secret: "user-secret",
        refresh_token: "user-rt",
        token_uri: `${cloudUrl}/oauth/token`,
      }),
    );
    const r = await chat("wellKnown");
    expect(r.status, r.text).toBe(200);
    expect(r.model[0]?.headers.authorization).toBe("Bearer ya29.authorized-user");
  });

  test("an executable source is refused unless the environment allows executables", async (ctx) => {
    if (!etcdReachable || !apps.wellKnown) return ctx.skip();
    const marker = join(dir, "ran");
    const script = join(dir, "must-not-run.sh");
    writeFileSync(script, `#!/bin/sh\ntouch ${marker}\n`);
    chmodSync(script, 0o755);
    writeFileSync(
      join(dir, "application_default_credentials.json"),
      JSON.stringify(external({ executable: { command: script } })),
    );
    // The cached token from the case above expires within its refresh margin.
    const r = await chat("wellKnown");
    expect(r.status).toBeGreaterThanOrEqual(400);
    expect(r.text).toContain("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES");
    expect(r.model).toEqual([]);
    expect(() => readFileSync(marker)).toThrow();
  });
});
