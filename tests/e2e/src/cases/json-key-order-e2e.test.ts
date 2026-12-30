import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// A model fills a structured answer or a tool call in the order its schema
// lists the fields, so a schema that puts the reasoning before the verdict
// depends on that order reaching the upstream.

const CALLER = "sk-json-key-order";

const PROPERTIES = {
  steps: { type: "string", description: "Work through it first" },
  confidence: { type: "string", enum: ["low", "high"] },
  answer: { type: "string" },
};
const SCHEMA = { type: "object", properties: PROPERTIES, required: ["steps", "confidence", "answer"], additionalProperties: false };

const chatTool = { type: "function", function: { name: "solve", description: "d", parameters: SCHEMA } };
const user = { role: "user", content: "hi" };

const REQUESTS: Record<string, { path: (model: string) => string; body: (model: string) => object }> = {
  chat: {
    path: () => "/v1/chat/completions",
    body: (model) => ({
      model, messages: [user], tools: [chatTool],
      response_format: { type: "json_schema", json_schema: { name: "solution", schema: SCHEMA, strict: true } },
    }),
  },
  messages: {
    path: () => "/v1/messages",
    body: (model) => ({
      model, max_tokens: 64, messages: [user], tools: [{ name: "solve", description: "d", input_schema: SCHEMA }],
      output_config: { format: { type: "json_schema", schema: SCHEMA } },
    }),
  },
  responses: {
    path: () => "/v1/responses",
    body: (model) => ({
      model, input: "hi", tools: [{ type: "function", name: "solve", parameters: SCHEMA, strict: true }],
      text: { format: { type: "json_schema", name: "solution", schema: SCHEMA, strict: true } },
    }),
  },
  gemini: {
    path: (model) => `/v1beta/models/${model}:generateContent`,
    body: () => ({
      contents: [{ role: "user", parts: [{ text: "hi" }] }],
      tools: [{ functionDeclarations: [{ name: "solve", description: "d", parametersJsonSchema: SCHEMA }] }],
      generationConfig: { responseMimeType: "application/json", responseJsonSchema: SCHEMA },
    }),
  },
};

/** The `properties` object of every schema in `value`, serialized. */
function propertyLists(value: unknown): string[] {
  if (value === null || typeof value !== "object") return [];
  return Object.entries(value).flatMap(([key, child]) => (key === "properties" ? [JSON.stringify(child)] : propertyLists(child)));
}

describe("JSON key order e2e", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  const bodies: string[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    // Only what the upstream receives matters, so it refuses every request.
    upstream = createServer(async (req, res) => {
      const parts: Buffer[] = [];
      for await (const part of req) parts.push(part as Buffer);
      bodies.push(Buffer.concat(parts).toString("utf8"));
      res.writeHead(400, { "content-type": "application/json" }).end(JSON.stringify({ error: { message: "refused" } }));
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${(upstream.address() as AddressInfo).port}`;
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [provider, model_name, api_base] of [
      ["openai", "gpt-4o", `${base}/v1`],
      ["anthropic", "claude-sonnet-4-5", base],
      ["google", "gemini-2.5-flash", base],
    ]) {
      const pk = await seed.createProviderKey({ display_name: `${provider}-pk`, provider, api_key: "sk-mock", api_base });
      await seed.createModel({ display_name: `order-${provider}`, provider, model_name, provider_key_id: pk.id });
    }
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      return res.status === 200 && (await res.text()).includes("order-google");
    });
  });

  afterAll(async () => {
    await app?.exit();
    upstream?.closeAllConnections();
    await new Promise((resolve) => (upstream ? upstream.close(resolve) : resolve(undefined)));
  });

  for (const [entry, { path, body }] of Object.entries(REQUESTS)) {
    // The Gemini entry has no Anthropic target.
    for (const provider of entry === "gemini" ? ["openai", "google"] : ["openai", "anthropic", "google"]) {
      test(`${entry} to ${provider}: schemas reach the upstream in the caller's field order`, async (ctx) => {
        if (!app) return ctx.skip();
        const model = `order-${provider}`;
        bodies.length = 0;
        const res = await fetch(`${app.proxyUrl}${path(model)}`, {
          method: "POST",
          headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
          body: JSON.stringify(body(model)),
        });
        const answer = await res.text();
        expect(bodies.length, answer).toBeGreaterThan(0);
        const expected = JSON.stringify(PROPERTIES);
        expect(propertyLists(JSON.parse(bodies[0]!)), bodies[0]).toEqual([expected, expected]);
      });
    }
  }
});
