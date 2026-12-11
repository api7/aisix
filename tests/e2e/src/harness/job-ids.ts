import { createHmac } from "node:crypto";

/**
 * The startup `id_signing_key` every spawned gateway gets unless a case
 * opts out (`spawnApp({ idSigningKey: null })`).
 */
export const E2E_ID_SIGNING_KEY = "aisix-e2e-id-signing-key-0123456789abcdef";

/**
 * The id the gateway hands API key `keyId` (of team `teamId`) for provider
 * object `raw` routed through Model `model` on the files / batches /
 * fine-tuning surface — for a case whose subject is not that surface's id
 * scheme but which needs an id the gateway accepts without first creating
 * the object through it.
 */
export function signedJobId(
  raw: string,
  model: string,
  keyId: string,
  teamId: string | null = null,
  secret: string = E2E_ID_SIGNING_KEY,
): string {
  const payload = Buffer.from(JSON.stringify([raw, model, keyId, teamId])).toString("base64url");
  const tag = createHmac("sha256", secret)
    .update("aisix/jobs/id\0")
    .update(payload)
    .digest()
    .subarray(0, 16)
    .toString("base64url");
  return `aisix-${payload}.${tag}`;
}
