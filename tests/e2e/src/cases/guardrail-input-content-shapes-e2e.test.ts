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

// E2E: the shapes a request may carry text in besides a string or a `text`
// part. Each is masked in what the upstream receives, with the rest of the
// request untouched, and refused by a blocking row.

const KEY = "sk-input-content-shapes-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const EMAIL = "jane.doe@example.com";
const MASKED = "[EMAIL_REDACTED]";
const PIXEL = "data:image/png;base64,iVBORw0KGgo=";

type Body = Record<string, unknown>;
const responses = (...input: unknown[]): [string, Body] => ["/v1/responses", { input }];
const call = (type: string, body: Body) => ({ type, call_id: "call_1", ...body });
const chat = (...messages: unknown[]): [string, Body] => ["/v1/chat/completions", { messages }];

const SHAPES: Record<string, [string, Body]> = {
  "a refusal part": responses(
    { type: "message", role: "assistant", content: [{ type: "refusal", refusal: `I will not mail ${EMAIL}.` }] },
    { type: "message", role: "user", content: "Why?" },
  ),
  "a function result that is an object": responses(
    call("function_call", { name: "lookup", arguments: "{}" }),
    call("function_call_output", { output: { user: { mail: EMAIL }, age: 41 } }),
  ),
  "a function result that is a list of records": responses(
    call("function_call", { name: "lookup", arguments: "{}" }),
    call("function_call_output", { output: [{ mail: EMAIL }, { mail: null }] }),
  ),
  "a function result of parts": responses(
    call("function_call", { name: "lookup", arguments: "{}" }),
    call("function_call_output", { output: [{ type: "input_text", text: EMAIL }, { type: "input_image", image_url: PIXEL }] }),
  ),
  "a custom tool result that is an object": responses(
    call("custom_tool_call", { name: "lookup", input: "go" }),
    call("custom_tool_call_output", { output: { mail: EMAIL } }),
  ),
  "a tool search's arguments": responses(
    call("tool_search_call", { execution: "client", status: "completed", arguments: { query: `mail ${EMAIL}` } }),
    call("tool_search_output", { execution: "client", status: "completed", tools: [] }),
  ),
  "Chat input_text and output_text parts": chat(
    { role: "user", content: [{ type: "input_text", text: `I am ${EMAIL}` }] },
    { role: "assistant", content: [{ type: "output_text", text: `Hello ${EMAIL}` }] },
    { role: "user", content: [{ type: "text", text: "Who am I?" }] },
  ),
};

describe("guardrails read every shape a request carries text in", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "resp_1", object: "response", created_at: 1, status: "completed", model: "gpt-4o-mini",
        output: [{ id: "msg_1", type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text: "ok", annotations: [] }] }],
        choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
        usage: { input_tokens: 5, output_tokens: 1, prompt_tokens: 5, completion_tokens: 1, total_tokens: 6 },
      },
    });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({ display_name: "content-shapes", api_key: "sk-mock", api_base: `${upstream.baseUrl}/v1` });
    const guards = {
      mask: { kind: "pii", detectors: [{ type: "email", action: "mask" }] },
      block: { kind: "keyword", patterns: [{ kind: "literal", value: EMAIL }] },
    };
    for (const [name, row] of Object.entries(guards)) {
      const guard = await seed.createGuardrail(
        { name: `content-shapes-${name}`, enabled: true, hook_point: "input", ...row }, { attach: false });
      const model = await seed.createModel({
        display_name: `shapes-${name}`, provider: "openai", model_name: "gpt-4o-mini", provider_key_id: pk.id,
      });
      await seed.attachGuardrailToModel(guard.id, model.id);
    }
    // Seeded last: this key authenticating implies the whole seed set landed.
    await seed.createApiKey({ key_hash: sha256(KEY), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  const post = (path: string, body: Body) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${KEY}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });

  test.for(Object.entries(SHAPES))("%s", async ([, [path, body]], ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();

    const before = upstream.receivedRequests.length;
    const masked = await post(path, { model: "shapes-mask", ...body });
    expect(masked.status, await masked.text()).toBe(200);
    expect(upstream.receivedRequests).toHaveLength(before + 1);
    const sent = JSON.parse(upstream.receivedRequests.at(-1)!.body) as Body;
    expect(sent).toMatchObject(JSON.parse(JSON.stringify(body).replaceAll(EMAIL, MASKED)) as Body);

    const blocked = await post(path, { model: "shapes-block", ...body });
    expect(blocked.status, await blocked.text()).toBe(422);
    expect(upstream.receivedRequests).toHaveLength(before + 1);
  });
});
