import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// Structured outputs for Amazon (Nova) and Meta (Llama) models on Bedrock
// Converse. Their models refuse `outputConfig` ("This model doesn't support
// the outputConfig field"), so the caller's schema rides a tool the model
// is asked to call, and the call comes back to the caller as the JSON
// content they asked for — never as a tool call. Amazon's models are
// forced onto the tool with `toolChoice.tool`; Meta's take no tool choice
// and are only offered it. A streamed request gets the same answer as an
// event stream. Every ingress that reaches Converse with a schema behaves
// the same: chat `response_format`, Responses `text.format`, and Messages
// `output_config.format`. A caller's `strict: true` is not put on the tool,
// which these models refuse.

const CALLER_PLAINTEXT = "sk-bedrock-json-tool-e2e";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const PERSON_SCHEMA = {
  type: "object",
  properties: { name: { type: "string" }, nickname: { type: "string" } },
  required: ["name"],
};
const PERSON = { name: "Ada", nickname: "Countess" };

interface Recorded {
  path: string;
  body: Record<string, any>;
}

/**
 * A Converse upstream that answers by calling whatever single tool the
 * request offered, with `PERSON` as its input — after a line of prose, the
 * way a model that was not forced onto the tool tends to answer.
 */
async function startConverseUpstream(): Promise<{
  baseUrl: string;
  received: Recorded[];
  close(): Promise<void>;
}> {
  const received: Recorded[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
      received.push({ path: (req.url ?? "/").split("?")[0], body });
      const tool = body.toolConfig?.tools?.[0]?.toolSpec?.name;
      // A prompt naming an upstream stop reason ends the answer with it.
      const prompt = JSON.stringify(body.messages ?? []);
      const forced = ["max_tokens", "content_filtered"].find((r) => prompt.includes(`stop:${r}`));
      const content: unknown[] = [{ text: "Here is the person." }];
      if (tool) content.push({ toolUse: { toolUseId: "tooluse_1", name: tool, input: PERSON } });
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          output: { message: { role: "assistant", content } },
          stopReason: forced ?? (tool ? "tool_use" : "end_turn"),
          usage: { inputTokens: 7, outputTokens: 11, totalTokens: 18 },
          metrics: { latencyMs: 1 },
        }),
      );
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    received,
    close: () => new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}

function sseData(text: string): any[] {
  return text
    .split("\n")
    .filter((l) => l.startsWith("data: ") && l !== "data: [DONE]")
    .map((l) => JSON.parse(l.slice(6)));
}

const MODELS = [
  { alias: "json-tool-nova", id: "us.amazon.nova-lite-v1:0", forced: true },
  { alias: "json-tool-llama", id: "meta.llama3-3-70b-instruct-v1:0", forced: false },
];

describe("Bedrock Converse structured output for Amazon and Meta models", () => {
  let app: SpawnedApp | undefined;
  let upstream: Awaited<ReturnType<typeof startConverseUpstream>> | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startConverseUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "json-tool-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-json-tool-e2e",
        secret_access_key: "sk-json-tool-e2e",
        region: "us-west-2",
      }),
      api_base: upstream.baseUrl,
    });
    for (const m of MODELS) {
      await seed.createModel({ display_name: m.alias, provider: "bedrock", model_name: m.id, provider_key_id: pk.id });
    }
    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      const text = await res.text();
      return res.status === 200 && text.includes("json-tool-llama");
    });
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  async function post(path: string, body: unknown): Promise<{ status: number; text: string }> {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "x-api-key": CALLER_PLAINTEXT,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    return { status: res.status, text: await res.text() };
  }

  /** The request the gateway sent upstream: the synthetic tool, never `outputConfig`. */
  function expectToolShape(forced: boolean): void {
    const sent = upstream!.received.at(-1)!;
    // A streamed request is answered from a completed call, so it goes to
    // /converse as well.
    expect(sent.path).toMatch(/\/converse$/);
    expect(sent.body.outputConfig).toBeUndefined();
    const tools = sent.body.toolConfig.tools;
    expect(tools).toHaveLength(1);
    expect(tools[0].toolSpec.inputSchema.json).toEqual(PERSON_SCHEMA);
    // These models refuse toolSpec.strict, which the callers' strict schema
    // (the OpenAI SDKs' default) would otherwise put there.
    expect(tools[0].toolSpec.strict).toBeUndefined();
    if (forced) {
      expect(sent.body.toolConfig.toolChoice).toEqual({ tool: { name: tools[0].toolSpec.name } });
    } else {
      expect(sent.body.toolConfig.toolChoice).toBeUndefined();
    }
  }

  const responseFormat = {
    type: "json_schema",
    json_schema: { name: "person", schema: PERSON_SCHEMA, strict: true },
  };

  test.for(MODELS)("chat response_format on $alias, not streamed", async (m, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const r = await post("/v1/chat/completions", {
      model: m.alias,
      messages: [{ role: "user", content: "who is Ada" }],
      response_format: responseFormat,
    });
    expect(r.status, r.text).toBe(200);
    const choice = JSON.parse(r.text).choices[0];
    expect(JSON.parse(choice.message.content)).toEqual(PERSON);
    expect(choice.message.tool_calls).toBeUndefined();
    expect(choice.finish_reason).toBe("stop");
    expectToolShape(m.forced);
  });

  test.for(MODELS)("chat response_format on $alias, streamed", async (m, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const r = await post("/v1/chat/completions", {
      model: m.alias,
      messages: [{ role: "user", content: "who is Ada" }],
      response_format: responseFormat,
      stream: true,
    });
    expect(r.status, r.text).toBe(200);
    const chunks = sseData(r.text);
    const content = chunks.map((c) => c.choices?.[0]?.delta?.content ?? "").join("");
    expect(JSON.parse(content)).toEqual(PERSON);
    expect(chunks.some((c) => c.choices?.[0]?.delta?.tool_calls)).toBe(false);
    expect(chunks.map((c) => c.choices?.[0]?.finish_reason).filter(Boolean)).toEqual(["stop"]);
    expectToolShape(m.forced);
  });

  // An answer the upstream cut off or filtered must not read as complete.
  test.for([
    { stop: "max_tokens", finish: "length" },
    { stop: "content_filtered", finish: "content_filter" },
  ])("a synthetic-tool answer ending in $stop keeps its finish reason", async (c, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const r = await post("/v1/chat/completions", {
      model: "json-tool-nova",
      messages: [{ role: "user", content: `stop:${c.stop}` }],
      response_format: responseFormat,
    });
    expect(r.status, r.text).toBe(200);
    const choice = JSON.parse(r.text).choices[0];
    expect(JSON.parse(choice.message.content)).toEqual(PERSON);
    expect(choice.finish_reason).toBe(c.finish);
  });

  const textFormat = { format: { type: "json_schema", name: "person", schema: PERSON_SCHEMA, strict: true } };

  test.for(MODELS)("responses text.format on $alias, not streamed", async (m, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const r = await post("/v1/responses", { model: m.alias, input: "who is Ada", text: textFormat });
    expect(r.status, r.text).toBe(200);
    const body = JSON.parse(r.text);
    expect(body.output.some((o: any) => o.type === "function_call")).toBe(false);
    const message = body.output.find((o: any) => o.type === "message");
    expect(JSON.parse(message.content[0].text)).toEqual(PERSON);
    expectToolShape(m.forced);
  });

  test.for(MODELS)("responses text.format on $alias, streamed", async (m, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const r = await post("/v1/responses", { model: m.alias, input: "who is Ada", text: textFormat, stream: true });
    expect(r.status, r.text).toBe(200);
    const events = sseData(r.text);
    const text = events
      .filter((e) => e.type === "response.output_text.delta")
      .map((e) => e.delta)
      .join("");
    expect(JSON.parse(text)).toEqual(PERSON);
    expect(events.some((e) => e.type === "response.function_call_arguments.delta")).toBe(false);
    expectToolShape(m.forced);
  });

  test.for(MODELS)("messages output_config.format on $alias", async (m, ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const r = await post("/v1/messages", {
      model: m.alias,
      max_tokens: 256,
      messages: [{ role: "user", content: "who is Ada" }],
      output_config: { format: { type: "json_schema", schema: PERSON_SCHEMA } },
    });
    expect(r.status, r.text).toBe(200);
    const body = JSON.parse(r.text);
    expect(body.content.some((b: any) => b.type === "tool_use")).toBe(false);
    expect(JSON.parse(body.content.find((b: any) => b.type === "text").text)).toEqual(PERSON);
    expect(body.stop_reason).toBe("end_turn");
    expectToolShape(m.forced);
  });
});
