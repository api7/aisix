import { createHash } from "node:crypto";

/** What every thought signature the Gemini ingress tags starts with, encoded. */
export const TAGGED_THOUGHT_SIGNATURE_PREFIX = Buffer.from("aisix:").toString("base64");

/**
 * A Gemini thought signature as the gateway's Gemini `generateContent`
 * ingress hands it to a client: the standard base64 of a fixed marker, the
 * issuing provider key's origin tag and the signature's own bytes.
 */
export function taggedThoughtSignature(signature: string, providerKeyId: string): string {
  const origin = createHash("sha256").update(providerKeyId).digest().subarray(0, 6).toString("base64url");
  return Buffer.concat([
    Buffer.from("aisix:thought-signature-origin:v1:"),
    Buffer.from(origin),
    Buffer.from(signature, "base64"),
  ]).toString("base64");
}

/** Google's documented placeholder for a call replayed without its own signature. */
export const PLACEHOLDER_THOUGHT_SIGNATURE = Buffer.from("skip_thought_signature_validator").toString("base64");
