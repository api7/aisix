import { createCipheriv, createDecipheriv, hkdfSync, randomBytes } from "node:crypto";

import { E2E_ID_SIGNING_KEY } from "./job-ids.js";

/**
 * What every reasoning-state envelope the gateway writes starts with:
 * `aisix_enc_v1:state_v2.` and the base64url of a 12-byte nonce and the
 * AES-256-GCM sealing of the state's JSON, with the prefix as associated
 * data, under a key derived from the environment's `id_signing_key`.
 */
export const ENVELOPE_PREFIX = "aisix_enc_v1:state_v2.";

/**
 * The earlier envelope: the same layout sealed with ChaCha20-Poly1305 under
 * a key of its own. Every build but the FIPS one still opens it.
 */
export const LEGACY_ENVELOPE_PREFIX = "aisix_enc_v1:state_v1.";

const key = (secret: string, version: "v1" | "v2") =>
  Buffer.from(hkdfSync("sha256", secret, "aisix/id-signing-key", `aisix/reasoning-state/aead-key/${version}`, 32));

const FORMATS = {
  [ENVELOPE_PREFIX]: { cipher: "aes-256-gcm", version: "v2" },
  [LEGACY_ENVELOPE_PREFIX]: { cipher: "chacha20-poly1305", version: "v1" },
} as const;

function seal(prefix: keyof typeof FORMATS, state: unknown, secret: string): string {
  const { cipher: algorithm, version } = FORMATS[prefix];
  const nonce = randomBytes(12);
  const cipher = createCipheriv(algorithm as "aes-256-gcm", key(secret, version), nonce, { authTagLength: 16 });
  const plain = Buffer.from(JSON.stringify(state));
  cipher.setAAD(Buffer.from(prefix), { plaintextLength: plain.length });
  const sealed = Buffer.concat([cipher.update(plain), cipher.final(), cipher.getAuthTag()]);
  return prefix + Buffer.concat([nonce, sealed]).toString("base64url");
}

/** An envelope the gateway accepts, carrying `state`. */
export function sealEnvelope(state: unknown, secret: string = E2E_ID_SIGNING_KEY): string {
  return seal(ENVELOPE_PREFIX, state, secret);
}

/** An envelope as a release before the current format wrote it. */
export function sealLegacyEnvelope(state: unknown, secret: string = E2E_ID_SIGNING_KEY): string {
  return seal(LEGACY_ENVELOPE_PREFIX, state, secret);
}

/** The JSON an envelope the gateway wrote carries. */
export function openEnvelope(envelope: string, secret: string = E2E_ID_SIGNING_KEY): string {
  const raw = Buffer.from(envelope.slice(ENVELOPE_PREFIX.length), "base64url");
  const decipher = createDecipheriv("aes-256-gcm", key(secret, "v2"), raw.subarray(0, 12), {
    authTagLength: 16,
  });
  decipher.setAAD(Buffer.from(ENVELOPE_PREFIX), { plaintextLength: raw.length - 28 });
  decipher.setAuthTag(raw.subarray(raw.length - 16));
  return Buffer.concat([decipher.update(raw.subarray(12, raw.length - 16)), decipher.final()]).toString();
}
