import { randomBytes } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "vitest";
import {
  fileId,
  keyHash,
  outputUpTo,
  secretClouds,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: secrets read from the real AWS Secrets Manager, Azure Key Vault and
// Google Secret Manager. Only the secret-stores-real-cloud workflow has the
// credentials; without a cloud's `AISIX_E2E_SECRETS_*` its test skips.

const CALLER = "sk-secret-stores-real-cloud";
/** One refresh, its jitter, and what the service takes to show a write. */
const SEEN_MS = 90_000;
/** A name no test identity may read. No such secret exists either. */
const DENIED = "aisix-e2e-denied";

describe("credentials read from a cloud's secret service", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let dir: string | undefined;

  afterEach(async () => {
    await app?.exit();
    await upstream?.close();
    if (dir) await rm(dir, { recursive: true });
    app = upstream = dir = undefined;
  });

  test.for(["aws", "azure", "gcp"] as const)(
    "%s: plain and by key, followed when it is replaced, and a denied one refused",
    { timeout: 2 * SEEN_MS + 60_000 },
    async (type, ctx) => {
      const cloud = secretClouds[type]();
      if (!cloud) return ctx.skip();
      const version = async () => {
        const [plain, primary, secondary] = [0, 0, 0].map(() => randomBytes(16).toString("hex"));
        await cloud.write(cloud.plain, plain);
        await cloud.write(cloud.json, JSON.stringify({ primary_api_key: primary, secondary_api_key: secondary }));
        return { plain, primary, secondary };
      };
      const first = await version();

      upstream = await startOpenAiUpstream();
      const connections = Object.entries(cloud.connections);
      const references = connections.flatMap(([store]) => [
        [`${store}-plain`, `$secret://${store}/${cloud.plain}`],
        [`${store}-primary`, `$secret://${store}/${cloud.json}#primary_api_key`],
        [`${store}-secondary`, `$secret://${store}/${cloud.json}#secondary_api_key`],
        [`${store}-denied`, `$secret://${store}/${DENIED}`],
      ]);
      dir = await mkdtemp(join(tmpdir(), "aisix-e2e-cloud-"));
      app = await spawnApp({
        logLevel: "info",
        extraEnv: await cloud.environment(dir),
        resourcesFile: JSON.stringify({
          _format_version: "2",
          secret_stores: connections.map(([name, config]) => ({
            id: fileId(name),
            name,
            type,
            refresh_interval_seconds: 30,
            [type]: config,
          })),
          provider_keys: references.map(([name, api_key]) => ({
            id: fileId(`${name}-pk`),
            display_name: name,
            provider: "openai",
            api_base: `${upstream!.baseUrl}/v1`,
            api_key,
          })),
          models: references.map(([name]) => ({
            id: fileId(name),
            display_name: name,
            provider: "openai",
            model_name: "g",
            provider_key_id: fileId(`${name}-pk`),
          })),
          api_keys: [{ id: fileId("caller"), key_hash: keyHash(CALLER), allowed_models: ["*"] }],
        }),
      });

      const chat = async (model: string) => {
        const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
          method: "POST",
          headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
          body: JSON.stringify({ model, messages: [{ role: "user", content: "hi" }] }),
        });
        return { status: res.status, text: await res.text(), res };
      };
      const serves = async (values: Record<string, string>) => {
        for (const [store] of connections) {
          for (const [key, value] of Object.entries(values)) {
            const { status, text } = await chat(`${store}-${key}`);
            expect(status, text).toBe(200);
            if (upstream!.receivedRequests.at(-1)!.headers.authorization !== `Bearer ${value}`) return false;
          }
        }
        return true;
      };

      await waitConfigPropagation(() => serves(first), SEEN_MS);
      for (const [store] of connections) {
        const { status, text } = await chat(`${store}-denied`);
        expect(status, text).toBe(401);
        expect(text).toContain("permission_denied");
        expect(text).toContain(store);
        expect(text).not.toContain("$secret");
      }

      const second = await version();
      await waitConfigPropagation(() => serves(second), SEEN_MS);
      const output = await outputUpTo(app, (await chat(`${connections[0][0]}-denied`)).res);
      for (const value of [...Object.values(first), ...Object.values(second)]) {
        expect(output).not.toContain(value);
      }
    },
  );
});
