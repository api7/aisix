import { onCI } from "./etcd.js";

/** The root token CI's development server is started with. */
const ROOT_TOKEN = "aisix-e2e-vault";

/**
 * The HashiCorp Vault development server the secret store cases read from:
 * `AISIX_E2E_VAULT`, or `http://127.0.0.1:8200`. To start one:
 * `docker run --rm -p 8200:8200 -e VAULT_DEV_ROOT_TOKEN_ID=aisix-e2e-vault hashicorp/vault:1.21.2`
 */
export class VaultClient {
  readonly address = process.env.AISIX_E2E_VAULT ?? "http://127.0.0.1:8200";
  readonly token = ROOT_TOKEN;

  /** Whether the server answers. Throws instead of `false` on CI and when one is named. */
  async ping(): Promise<boolean> {
    try {
      const res = await fetch(`${this.address}/v1/sys/health`, { signal: AbortSignal.timeout(2000) });
      if (res.ok) return true;
    } catch {
      // Reported below.
    }
    if (onCI() || process.env.AISIX_E2E_VAULT) {
      throw new Error(`Vault not reachable at ${this.address}; its cases would skip silently.`);
    }
    return false;
  }

  /** One API call, failing on any status but a success. */
  async call(method: string, path: string, body?: unknown): Promise<Record<string, any>> {
    const res = await fetch(`${this.address}/v1/${path}`, {
      method,
      headers: { "x-vault-token": this.token, "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await res.text();
    if (!res.ok) throw new Error(`Vault ${method} ${path}: ${res.status} ${text}`);
    return text === "" ? {} : (JSON.parse(text) as Record<string, any>);
  }

  /** Write a new version of a secret of the KV version 2 engine at `secret/`. */
  async write(name: string, data: Record<string, unknown>): Promise<void> {
    await this.call("POST", `secret/data/${name}`, { data });
  }
}
