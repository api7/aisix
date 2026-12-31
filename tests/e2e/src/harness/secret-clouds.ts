import { createHash, createHmac, createSign, randomUUID } from "node:crypto";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";

/**
 * A cloud's real secret service, with the two test secrets this repository's
 * CI may read and write. They are shared by every run: write a value and wait
 * for that value, never for "the" value.
 */
export interface SecretCloud {
  type: "aws" | "azure" | "gcp";
  /** The `secret_stores` connections to read it with, by what they show. */
  connections: Record<string, unknown>;
  /** What makes the test identity the gateway's own, for `ambient`. Files go to `dir`. */
  environment(dir: string): Promise<Record<string, string>>;
  /** A plain secret, and one whose JSON has `primary_api_key` and `secondary_api_key`. */
  plain: string;
  json: string;
  write(name: string, value: string): Promise<void>;
}

/** `AISIX_E2E_SECRETS_<cloud>_<name>` for every name, or nothing when none is set. */
function settings<N extends string>(cloud: string, names: readonly N[]): Record<N, string> | undefined {
  const found = names.map((name) => [name, process.env[`AISIX_E2E_SECRETS_${cloud}_${name}`] ?? ""] as const);
  if (found.every(([, value]) => value === "")) return undefined;
  const missing = found.filter(([, value]) => value === "").map(([name]) => name);
  if (missing.length > 0) throw new Error(`AISIX_E2E_SECRETS_${cloud}_*: ${missing.join(", ")} not set`);
  return Object.fromEntries(found) as Record<N, string>;
}

async function call(what: string, url: string, init: RequestInit): Promise<any> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`${what}: HTTP ${res.status}${errorCodes(await res.text())}`);
  return res.json();
}

/**
 * The codes a cloud gives for an error, from the fields that hold nothing
 * else. The rest of an answer stays out: it can repeat the value written.
 */
export function errorCodes(answer: string): string {
  let body: any;
  try {
    body = JSON.parse(answer);
  } catch {
    return "";
  }
  const { error } = body ?? {};
  const details = Array.isArray(error?.details) ? error.details : [];
  const codes = [
    // AWS: `com.amazonaws.secretsmanager#AccessDeniedException`
    body?.__type,
    // Entra and Google token endpoints: `invalid_client`, and Entra's number
    typeof error === "string" ? error : undefined,
    ...(Array.isArray(body?.error_codes) ? body.error_codes : []),
    // Key Vault: `Forbidden`, `ForbiddenByRbac`
    error?.code,
    error?.innererror?.code,
    // Google: `PERMISSION_DENIED`, `SERVICE_DISABLED`
    error?.status,
    ...details.map((detail: any) => detail?.reason),
  ];
  const shown = codes.filter((code) => /^[\w.#]{1,100}$/.test(String(code ?? "")));
  return shown.length > 0 ? ` (${shown.join(", ")})` : "";
}

function aws(): SecretCloud | undefined {
  const env = settings("AWS", [
    "ACCESS_KEY_ID", "SECRET_ACCESS_KEY", "REGION", "ROLE_ARN", "EXTERNAL_ID", "PLAIN_SECRET_NAME", "JSON_SECRET_NAME",
  ]);
  if (!env) return undefined;
  const auth = { type: "static", access_key_id: env.ACCESS_KEY_ID, secret_access_key: env.SECRET_ACCESS_KEY };
  const sha256 = (text: string) => createHash("sha256").update(text).digest("hex");
  const hmac = (key: string | Buffer, text: string) => createHmac("sha256", key).update(text).digest();
  return {
    type: "aws",
    connections: {
      user: { region: env.REGION, auth },
      role: { region: env.REGION, auth: { ...auth, role_arn: env.ROLE_ARN, external_id: env.EXTERNAL_ID } },
      ambient: { region: env.REGION, auth: { type: "default_chain" } },
    },
    environment: async () => ({
      AWS_ACCESS_KEY_ID: env.ACCESS_KEY_ID,
      AWS_SECRET_ACCESS_KEY: env.SECRET_ACCESS_KEY,
    }),
    plain: env.PLAIN_SECRET_NAME,
    json: env.JSON_SECRET_NAME,
    async write(name, value) {
      const host = `secretsmanager.${env.REGION}.amazonaws.com`;
      const body = JSON.stringify({ SecretId: name, SecretString: value, ClientRequestToken: randomUUID() });
      const now = new Date().toISOString().replace(/[-:]|\.\d{3}/g, "");
      const scope = `${now.slice(0, 8)}/${env.REGION}/secretsmanager/aws4_request`;
      const headers = {
        "content-type": "application/x-amz-json-1.1",
        host,
        "x-amz-date": now,
        "x-amz-target": "secretsmanager.PutSecretValue",
      };
      const names = Object.keys(headers).join(";");
      const lines = Object.entries(headers).map(([k, v]) => `${k}:${v}\n`).join("");
      const request = ["POST", "/", "", lines, names, sha256(body)].join("\n");
      const key = scope.split("/").reduce<string | Buffer>(hmac, `AWS4${env.SECRET_ACCESS_KEY}`);
      const signature = hmac(key, ["AWS4-HMAC-SHA256", now, scope, sha256(request)].join("\n")).toString("hex");
      await call("PutSecretValue", `https://${host}/`, {
        method: "POST",
        headers: {
          ...headers,
          authorization: `AWS4-HMAC-SHA256 Credential=${env.ACCESS_KEY_ID}/${scope}, SignedHeaders=${names}, Signature=${signature}`,
        },
        body,
      });
    },
  };
}

function azure(): SecretCloud | undefined {
  const env = settings("AZURE", [
    "VAULT_URL", "TENANT_ID", "CLIENT_ID", "CLIENT_SECRET", "PLAIN_SECRET_NAME", "JSON_SECRET_NAME",
  ]);
  if (!env) return undefined;
  return {
    type: "azure",
    connections: {
      application: {
        vault_url: env.VAULT_URL,
        auth: {
          type: "client_secret",
          tenant_id: env.TENANT_ID,
          client_id: env.CLIENT_ID,
          client_secret: env.CLIENT_SECRET,
        },
      },
      ambient: { vault_url: env.VAULT_URL, auth: { type: "default_chain" } },
    },
    environment: async () => ({
      AZURE_TENANT_ID: env.TENANT_ID,
      AZURE_CLIENT_ID: env.CLIENT_ID,
      AZURE_CLIENT_SECRET: env.CLIENT_SECRET,
    }),
    plain: env.PLAIN_SECRET_NAME,
    json: env.JSON_SECRET_NAME,
    async write(name, value) {
      const { access_token } = await call("Entra token", `https://login.microsoftonline.com/${env.TENANT_ID}/oauth2/v2.0/token`, {
        method: "POST",
        body: new URLSearchParams({
          grant_type: "client_credentials",
          client_id: env.CLIENT_ID,
          client_secret: env.CLIENT_SECRET,
          scope: "https://vault.azure.net/.default",
        }),
      });
      await call("Set Secret", `${env.VAULT_URL.replace(/\/$/, "")}/secrets/${name}?api-version=7.4`, {
        method: "PUT",
        headers: { authorization: `Bearer ${access_token}`, "content-type": "application/json" },
        body: JSON.stringify({ value }),
      });
    },
  };
}

function gcp(): SecretCloud | undefined {
  const env = settings("GCP", ["PROJECT_ID", "SERVICE_ACCOUNT_JSON", "PLAIN_SECRET_NAME", "JSON_SECRET_NAME"]);
  if (!env) return undefined;
  const token = async () => {
    const key = JSON.parse(env.SERVICE_ACCOUNT_JSON) as Record<string, string>;
    const now = Math.floor(Date.now() / 1000);
    const part = (value: unknown) => Buffer.from(JSON.stringify(value)).toString("base64url");
    const claims = {
      iss: key.client_email,
      scope: "https://www.googleapis.com/auth/cloud-platform",
      aud: key.token_uri,
      iat: now,
      exp: now + 600,
    };
    const unsigned = `${part({ alg: "RS256", typ: "JWT" })}.${part(claims)}`;
    const signature = createSign("RSA-SHA256").update(unsigned).sign(key.private_key, "base64url");
    const { access_token } = await call("Google token", key.token_uri, {
      method: "POST",
      body: new URLSearchParams({
        grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer",
        assertion: `${unsigned}.${signature}`,
      }),
    });
    return access_token as string;
  };
  return {
    type: "gcp",
    connections: {
      account: {
        project_id: env.PROJECT_ID,
        auth: { type: "service_account", service_account_json: env.SERVICE_ACCOUNT_JSON },
      },
      ambient: { project_id: env.PROJECT_ID, auth: { type: "default_chain" } },
    },
    async environment(dir) {
      const file = join(dir, "google.json");
      await writeFile(file, env.SERVICE_ACCOUNT_JSON, { mode: 0o600 });
      return { GOOGLE_APPLICATION_CREDENTIALS: file };
    },
    plain: env.PLAIN_SECRET_NAME,
    json: env.JSON_SECRET_NAME,
    async write(name, value) {
      const secret = `https://secretmanager.googleapis.com/v1/projects/${env.PROJECT_ID}/secrets/${name}`;
      const headers = { authorization: `Bearer ${await token()}`, "content-type": "application/json" };
      const added = (await call("addVersion", `${secret}:addVersion`, {
        method: "POST",
        headers,
        body: JSON.stringify({ payload: { data: Buffer.from(value).toString("base64") } }),
      })) as { name: string };
      // Every version that is not destroyed is billed.
      const { versions } = (await call("versions", `${secret}/versions?pageSize=100`, { headers })) as {
        versions: { name: string; state: string }[];
      };
      const number = (version: string) => Number(version.split("/").at(-1));
      for (const version of versions) {
        if (version.state === "DESTROYED" || number(version.name) >= number(added.name)) continue;
        await call("destroy", `https://secretmanager.googleapis.com/v1/${version.name}:destroy`, {
          method: "POST",
          headers,
          body: "{}",
        });
      }
    },
  };
}

/** Each cloud, `undefined` where its settings are not in the environment. */
export const secretClouds = { aws, azure, gcp };
