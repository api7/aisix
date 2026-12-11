import { createCipheriv, createHmac, hkdfSync } from "node:crypto";

/**
 * The startup `id_signing_key` every spawned gateway gets unless a case
 * opts out (`spawnApp({ idSigningKey: null })`).
 */
export const E2E_ID_SIGNING_KEY = "aisix-e2e-id-signing-key-0123456789abcdef";

/**
 * `base64url(nonce || ciphertext || tag)`: the payload sealed with
 * ChaCha20-Poly1305 under a key derived from `secret`, with `domain` as the
 * associated data and a keyed hash of the payload as the nonce — what the
 * gateway hands out, so a case can build an id it accepts.
 */
function seal(secret: string, domain: string, payload: unknown[]): string {
  const derive = (label: string) =>
    Buffer.from(hkdfSync("sha256", secret, "aisix/id-signing-key", label, 32));
  const plaintext = Buffer.from(JSON.stringify(payload));
  const nonce = createHmac("sha256", derive("aisix/ids/nonce-key/v1"))
    .update(domain)
    .update(plaintext)
    .digest()
    .subarray(0, 12);
  const cipher = createCipheriv("chacha20-poly1305", derive("aisix/ids/aead-key/v1"), nonce, {
    authTagLength: 16,
  });
  cipher.setAAD(Buffer.from(domain), { plaintextLength: plaintext.length });
  const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  return Buffer.concat([nonce, ciphertext, cipher.getAuthTag()]).toString("base64url");
}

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
  return `aisix-${seal(secret, "aisix/jobs/id\0", [raw, model, keyId, teamId, null])}`;
}

/**
 * The `/v1/videos` id the gateway hands API key `keyId` for provider task
 * `task`, accepted by Model entry `modelId` under the requested name
 * `alias` — for a case whose subject is not the id scheme.
 */
export function signedVideoId(
  modelId: string,
  alias: string,
  task: string,
  keyId: string,
  teamId: string | null = null,
  secret: string = E2E_ID_SIGNING_KEY,
): string {
  return seal(secret, "aisix/videos/id\0", [modelId, alias, task, keyId, teamId]);
}
