import { createCipheriv, createDecipheriv, createHmac, hkdfSync } from "node:crypto";

/**
 * The startup `id_signing_key` every spawned gateway gets unless a case
 * opts out (`spawnApp({ idSigningKey: null })`).
 */
export const E2E_ID_SIGNING_KEY = "aisix-e2e-id-signing-key-0123456789abcdef";

/** The kinds of sealed value, each with a key of its own. */
const DOMAINS = {
  id: "aisix/jobs/id\0",
  owner: "aisix/jobs/owner\0",
  cursor: "aisix/jobs/cursor\0",
  video: "aisix/videos/id\0",
  response: "aisix/responses/id\0",
} as const;
type Domain = keyof typeof DOMAINS;

const WRAP_IV = Buffer.from("A65959A6", "hex");

const wrapKey = (secret: string, domain: Domain) =>
  Buffer.from(
    hkdfSync(
      "sha256",
      secret,
      "aisix/id-signing-key",
      Buffer.concat([Buffer.from("aisix/ids/kwp-key/v2/"), Buffer.from(DOMAINS[domain])]),
      32,
    ),
  );

/**
 * `v2.` and the base64url of the payload wrapped with AES-256 key wrap with
 * padding (RFC 5649) under a key derived from `secret` for `domain` — what
 * the gateway hands out, so a case can build a value it accepts.
 */
function seal(secret: string, domain: Domain, payload: unknown[]): string {
  const cipher = createCipheriv("id-aes256-wrap-pad", wrapKey(secret, domain), WRAP_IV);
  const wrapped = Buffer.concat([cipher.update(JSON.stringify(payload)), cipher.final()]);
  return `v2.${wrapped.toString("base64url")}`;
}

/**
 * The format releases before the FIPS work issued:
 * `base64url(nonce || ciphertext || tag)`, the payload sealed with
 * ChaCha20-Poly1305 under a key derived from `secret`, with the domain as
 * associated data and a keyed hash of the payload as the nonce. Every build
 * but the FIPS one still accepts it.
 */
function legacySeal(secret: string, domain: Domain, payload: unknown[]): string {
  const derive = (label: string) =>
    Buffer.from(hkdfSync("sha256", secret, "aisix/id-signing-key", label, 32));
  const plaintext = Buffer.from(JSON.stringify(payload));
  const nonce = createHmac("sha256", derive("aisix/ids/nonce-key/v1"))
    .update(DOMAINS[domain])
    .update(plaintext)
    .digest()
    .subarray(0, 12);
  const cipher = createCipheriv("chacha20-poly1305", derive("aisix/ids/aead-key/v1"), nonce, {
    authTagLength: 16,
  });
  cipher.setAAD(Buffer.from(DOMAINS[domain]), { plaintextLength: plaintext.length });
  const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  return Buffer.concat([nonce, ciphertext, cipher.getAuthTag()]).toString("base64url");
}

/**
 * The id the gateway hands API key `keyId` (of team `teamId`) for provider
 * object `raw` routed through Model `model` on the files / batches /
 * fine-tuning surface — for a case whose subject is not that surface's id
 * scheme but which needs an id the gateway accepts without first creating
 * the object through it. It records the model by name alone, as every release
 * did before ids carried the model's own id too.
 */
export function signedJobId(
  raw: string,
  model: string,
  keyId: string,
  teamId: string | null = null,
  secret: string = E2E_ID_SIGNING_KEY,
): string {
  return `aisix-${seal(secret, "id", [raw, model, keyId, teamId, null])}`;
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
  return seal(secret, "video", [modelId, alias, task, keyId, teamId]);
}

/**
 * What a `/v1/responses` id the gateway sealed wraps: the id the caller would
 * get unsealed, and whom it was issued to. `undefined` for an unsealed id.
 */
export function openResponseId(
  id: string,
  secret: string = E2E_ID_SIGNING_KEY,
): { id: string; model: string; keyId: string; teamId: string | null } | undefined {
  const prefix = "resp_aisix-v2.";
  if (!id.startsWith(prefix)) return undefined;
  const decipher = createDecipheriv("id-aes256-wrap-pad", wrapKey(secret, "response"), WRAP_IV);
  const payload = Buffer.concat([decipher.update(id.slice(prefix.length), "base64url"), decipher.final()]);
  const [inner, model, keyId, teamId] = JSON.parse(payload.toString("utf8"));
  return { id: inner, model, keyId, teamId };
}

/** The values an earlier release issued, for the cases that pin they still work. */
export const legacy = {
  jobId: (raw: string, model: string, keyId: string, teamId: string | null, secret: string) =>
    `aisix-${legacySeal(secret, "id", [raw, model, keyId, teamId, null])}`,
  videoId: (modelId: string, alias: string, task: string, keyId: string, teamId: string | null, secret: string) =>
    legacySeal(secret, "video", [modelId, alias, task, keyId, teamId]),
  /** A batch's `metadata.aisix_owner`. */
  ownerToken: (model: string, keyId: string, teamId: string | null, secret: string) =>
    legacySeal(secret, "owner", [model, keyId, teamId, null]),
  /** A list's `after` cursor, naming upstream position `raw` for key `keyId`. */
  cursor: (raw: string, keyId: string, secret: string) => `aisix-cursor-${legacySeal(secret, "cursor", [raw, keyId])}`,
};
