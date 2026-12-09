import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// Structured outputs on Anthropic-protocol upstreams. A chat caller (or a
// `/v1/responses` caller, whose `text.format` the bridge turns into
// `response_format`) that asks for JSON used to get prose: the field was
// consumed and dropped. It now becomes `output_config.format`, the
// Messages API's structured-output control, for every model — older Claude
// families and non-Claude models behind Anthropic-compatible endpoints
// included; whether a model honours it is the upstream's answer.

const CALLER_PLAINTEXT = "sk-anthropic-structured-output";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PERSON_SCHEMA = {
  type: "object",
  properties: {
    name: { type: "string" },
    age: { type: "integer" },
  },
};

const RESPONSE_FORMAT = {
  type: "json_schema",
  json_schema: { name: "person", schema: PERSON_SCHEMA, strict: true },
};

// What a Claude 4.5+ model returns once `output_config.format` constrains
// it: ordinary text that happens to be the JSON document.
const NATIVE_REPLY = {
  id: "msg_native_json",
  type: "message",
  role: "assistant",
  model: "claude-sonnet-4-5-20250929",
  content: [{ type: "text", text: '{"name":"Ada","age":36}' }],
  stop_reason: "end_turn",
  usage: { input_tokens: 14, output_tokens: 9 },
};

// The same reply from an older Claude family.
const LEGACY_REPLY = { ...NATIVE_REPLY, id: "msg_legacy_json", model: "claude-3-5-haiku-20241022" };

function lastBody(upstream: OpenAiUpstream): Record<string, unknown> {
  const last = upstream.receivedRequests.at(-1);
  expect(last?.path).toBe("/v1/messages");
  return JSON.parse(last!.body);
}

function chat(app: SpawnedApp, body: unknown): Promise<Response> {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

describe("chat response_format → Anthropic structured outputs", () => {
  let app: SpawnedApp | undefined;
  let nativeUpstream: OpenAiUpstream | undefined;
  let toolUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    nativeUpstream = await startOpenAiUpstream({ nonStreamBody: NATIVE_REPLY });
    toolUpstream = await startOpenAiUpstream({ nonStreamBody: LEGACY_REPLY });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const nativePk = await seed.createProviderKey({
      display_name: "structured-native-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-mock",
      api_base: nativeUpstream.baseUrl,
    });
    // The alias is deliberately not the upstream name: the family gate
    // reads the model the gateway dispatches to, not what the caller
    // typed.
    await seed.createModel({
      display_name: "json-native",
      provider: "anthropic",
      model_name: "claude-sonnet-4-5",
      provider_key_id: nativePk.id,
    });
    const toolPk = await seed.createProviderKey({
      display_name: "structured-tool-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-mock",
      api_base: toolUpstream.baseUrl,
    });
    await seed.createModel({
      display_name: "json-legacy",
      provider: "anthropic",
      model_name: "claude-3-5-haiku-20241022",
      provider_key_id: toolPk.id,
    });
    await seed.createModel({
      display_name: "json-compatible",
      provider: "anthropic",
      model_name: "deepseek-chat",
      provider_key_id: toolPk.id,
    });
    // Seeded last, so this key authenticating implies the whole seed
    // set has reached the gateway's snapshot.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["json-native", "json-legacy", "json-compatible"],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    await waitConfigPropagation(
      async () => (await proxy.listModels()).status === 200,
    );
  });

  afterAll(async () => {
    await app?.exit();
    await nativeUpstream?.close();
    await toolUpstream?.close();
  });

  test("claude 4.5+ takes the native path: output_config.format, no response_format", async (ctx) => {
    if (!etcdReachable || !app || !nativeUpstream) {
      ctx.skip();
      return;
    }
    const res = await chat(app, {
      model: "json-native",
      messages: [{ role: "user", content: "who is Ada" }],
      response_format: RESPONSE_FORMAT,
    });
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.choices[0].message.content).toBe('{"name":"Ada","age":36}');

    const sent = lastBody(nativeUpstream);
    const format = (sent.output_config as Record<string, any>)?.format;
    expect(format?.type).toBe("json_schema");
    expect(format?.schema?.properties?.name?.type).toBe("string");
    // Anthropic rejects an open object schema.
    expect(format?.schema?.additionalProperties).toBe(false);
    // The OpenAI spelling never reaches the Anthropic body, and the
    // native path adds no tool.
    expect(sent.response_format).toBeUndefined();
    expect(sent.tools).toBeUndefined();
    expect(sent.tool_choice).toBeUndefined();
  });

  test.for(["json-legacy", "json-compatible"])(
    "%s takes output_config.format too, streamed or not",
    async (model, ctx) => {
      if (!etcdReachable || !app || !toolUpstream) {
        ctx.skip();
        return;
      }
      const res = await chat(app, {
        model,
        messages: [{ role: "user", content: "who is Ada" }],
        response_format: RESPONSE_FORMAT,
      });
      expect(res.status).toBe(200);
      const body = await res.json();
      expect(body.choices[0].message.content).toBe('{"name":"Ada","age":36}');
      expect(body.choices[0].finish_reason).toBe("stop");

      const sent = lastBody(toolUpstream);
      const format = (sent.output_config as Record<string, any>)?.format;
      expect(format?.type).toBe("json_schema");
      expect(format?.schema?.additionalProperties).toBe(false);
      expect(sent.response_format).toBeUndefined();
      expect(sent.tools).toBeUndefined();
      expect(sent.tool_choice).toBeUndefined();

      // A streaming request streams upstream with the same field.
      await (
        await chat(app, {
          model,
          messages: [{ role: "user", content: "who is Ada" }],
          response_format: RESPONSE_FORMAT,
          stream: true,
        })
      ).text();
      const streamed = lastBody(toolUpstream);
      expect(streamed.stream).toBe(true);
      expect((streamed.output_config as Record<string, any>)?.format?.type).toBe("json_schema");
      expect(streamed.tools).toBeUndefined();
    },
  );

  test("/v1/responses text.format reaches Anthropic as output_config.format", async (ctx) => {
    if (!etcdReachable || !app || !nativeUpstream) {
      ctx.skip();
      return;
    }
    const res = await fetch(`${app.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({
        model: "json-native",
        input: "who is Ada",
        text: {
          format: {
            type: "json_schema",
            name: "person",
            schema: PERSON_SCHEMA,
            strict: true,
          },
        },
      }),
    });
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.output[0].content[0].text).toBe('{"name":"Ada","age":36}');

    const sent = lastBody(nativeUpstream);
    const format = (sent.output_config as Record<string, any>)?.format;
    expect(format?.type).toBe("json_schema");
    expect(format?.schema?.additionalProperties).toBe(false);
    expect(sent.response_format).toBeUndefined();
  });
});
